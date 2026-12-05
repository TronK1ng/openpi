"""Expose frozen OpenPI prefix features alongside native action chunks on loopback."""

import argparse
from http import HTTPStatus
import json
import logging
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request

import numpy as np

from policy_http import HttpPolicy, OBSERVATION_KEYS, load_policy, make_server, pack_arrays, unpack_arrays


MAX_FEATURE_PAYLOAD = 16 * 1024 * 1024
NATIVE_STATE_DIM = 8


class OpenPIFeatureClient(HttpPolicy):
    def _model_request(self, endpoint, observation):
        arrays = {key: np.asarray(observation[key]) for key in OBSERVATION_KEYS}
        request = Request(self.url + endpoint, data=pack_arrays(arrays),
                          headers={'Content-Type': 'application/octet-stream'})
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                data = response.read(MAX_FEATURE_PAYLOAD + 1)
        except HTTPError as error:
            reason = error.read(4096).decode('utf-8', errors='replace')
            raise RuntimeError(f'OpenPI feature endpoint {endpoint} failed: {reason}') from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f'OpenPI feature endpoint {endpoint} unavailable') from error
        if len(data) > MAX_FEATURE_PAYLOAD:
            raise ValueError('OpenPI feature response exceeded the size limit')
        return unpack_arrays(data)

    def features(self, observation, *, pooled=False):
        return self._model_request('/pooled' if pooled else '/prefix', observation)

    def infer_with_prefix(self, observation):
        return self._model_request('/infer-with-prefix', observation)


def build_prefix_forward(model):
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_api
    from openpi.models.pi0 import make_attn_mask

    graph, state = nnx.split(model)

    def forward(model_state, observation):
        current_model = nnx.merge(graph, model_state)
        observation = model_api.preprocess_observation(None, observation, train=False)
        tokens, mask, autoregressive = current_model.embed_prefix(observation)
        layers, _ = current_model.PaliGemma.llm(
            [tokens, None], mask=make_attn_mask(mask, autoregressive),
            positions=jnp.cumsum(mask, axis=1) - 1,
        )
        prefix = layers[0]
        safe = jnp.where(mask[..., None], prefix.astype(jnp.float32), 0)
        pooled = jnp.sum(safe, axis=1) / jnp.maximum(jnp.sum(mask, axis=1, keepdims=True), 1)
        return prefix.astype(jnp.float16), mask, pooled

    compiled = jax.jit(forward)
    return lambda observation: compiled(state, observation)


class OpenPIFeaturePolicy:
    def __init__(self, policy, seed):
        if policy._is_pytorch_model:
            raise ValueError('Expected the pinned OpenPI JAX policy')
        self.policy = policy
        self.seed = seed
        self.forward = build_prefix_forward(policy._model)
        self.reset()

    def reset(self):
        import jax

        self.policy._rng = jax.random.key(self.seed)

    def infer(self, observation):
        return self.policy.infer(observation)

    def features(self, observation, *, pooled=False):
        return {key: array[0] for key, array in self.features_batch([observation], pooled=pooled).items()}

    def features_batch(self, observations, *, pooled=False):
        import jax
        import jax.numpy as jnp
        from openpi.models.model import Observation

        if not observations:
            raise ValueError('OpenPI feature batch must be nonempty')
        transformed = [self.policy._input_transform(dict(observation)) for observation in observations]
        batch = jax.tree.map(lambda *values: jnp.asarray(np.stack(values)), *transformed)
        prefix, mask, mean = self.forward(Observation.from_dict(batch))
        result = {'proprio': np.asarray(batch['state'][:, :NATIVE_STATE_DIM], dtype=np.float32)}
        if pooled:
            return result | {'features': np.asarray(mean, dtype=np.float32)}
        return result | {'prefix': np.asarray(prefix), 'mask': np.asarray(mask, dtype=bool)}


def feature_server(port, feature_policy):
    server = make_server(port, feature_policy)

    class FeatureHandler(server.RequestHandlerClass):
        def do_POST(self):
            if self.path not in ('/prefix', '/pooled', '/infer-with-prefix'):
                return super().do_POST()
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_FEATURE_PAYLOAD:
                    raise ValueError('Invalid OpenPI feature request length')
                observation = unpack_arrays(self.rfile.read(size))
                if observation.keys() != set(OBSERVATION_KEYS):
                    raise ValueError('Invalid OpenPI observation keys')
                observation['prompt'] = str(observation['prompt'].item())
                result = feature_policy.features(observation, pooled=self.path == '/pooled')
                if self.path == '/infer-with-prefix':
                    result['actions'] = np.asarray(feature_policy.infer(observation)['actions'], dtype=np.float32)
                self._send(HTTPStatus.OK, pack_arrays(result))
            except Exception as error:
                logging.exception('OpenPI feature request failed')
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, json.dumps({'error': str(error)[:1000]}).encode(),
                           'application/json')

    server.RequestHandlerClass = FeatureHandler
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', default='openpi_policy:make_policy')
    parser.add_argument('--policy-config', required=True, type=Path)
    parser.add_argument('--port', required=True, type=int)
    parser.add_argument('--seed', default=42, type=int)
    args = parser.parse_args()
    policy = OpenPIFeaturePolicy(load_policy(args.policy, args.policy_config), args.seed)
    with feature_server(args.port, policy) as server:
        print(f'OpenPI feature policy ready port={server.server_port}', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()

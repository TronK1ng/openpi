"""Move the LIBERO policy call between two virtual environments on one host."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib
from io import BytesIO
import json
import logging
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np


OBSERVATION_KEYS = ("observation/image", "observation/wrist_image", "observation/state", "prompt")
MAX_PAYLOAD = 4 * 1024 * 1024


def load_policy(specification, config_path):
    module, separator, factory = specification.partition(":")
    if not module or not separator or not factory:
        raise ValueError("policy plugin must name a factory as module:function")
    options = json.loads(config_path.read_text(encoding="utf-8")) if config_path else {}
    if not isinstance(options, dict):
        raise ValueError("policy config JSON must be an object")
    policy = getattr(importlib.import_module(module), factory)(options)
    if not callable(getattr(policy, "infer", None)):
        raise TypeError("policy factory must return an object with an infer(observation) method")
    return policy


def reset_policy(policy):
    reset = getattr(policy, "reset", None)
    if reset is not None:
        reset()


def pack_arrays(arrays):
    buffer = BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def unpack_arrays(payload):
    with np.load(BytesIO(payload), allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


class HttpPolicy:
    def __init__(self, url, timeout=300):
        parsed = urlsplit(url)
        if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
                or not parsed.port or parsed.username or parsed.password
                or parsed.query or parsed.fragment or parsed.path not in {"", "/"}):
            raise ValueError("policy URL must be http://127.0.0.1:PORT")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}))

    def _post(self, endpoint, payload=b""):
        request = Request(self.url + endpoint, data=payload, headers={"Content-Type": "application/octet-stream"})
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                data = response.read(MAX_PAYLOAD + 1)
        except HTTPError as exc:
            message = exc.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"policy {endpoint} failed (HTTP {exc.code}): {message}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"could not call policy at {self.url}{endpoint}: {exc}") from exc
        if len(data) > MAX_PAYLOAD:
            raise ValueError("policy response exceeded maximum payload size")
        return data

    def infer(self, observation):
        arrays = {key: np.asarray(observation[key]) for key in OBSERVATION_KEYS}
        return unpack_arrays(self._post("/infer", pack_arrays(arrays)))

    def reset(self):
        self._post("/reset")


def make_server(port, policy):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, content_type="application/octet-stream"):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            self._send(200, b'{"ready":true}', "application/json")

        def do_POST(self):
            if self.path not in {"/reset", "/infer"}:
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
            except ValueError:
                self.send_error(400, "invalid request length")
                return
            if not 0 <= size <= MAX_PAYLOAD:
                self.send_error(413)
                return
            try:
                if self.path == "/reset":
                    reset_policy(policy)
                    data = b""
                else:
                    obs = unpack_arrays(self.rfile.read(size))
                    if obs.keys() != set(OBSERVATION_KEYS):
                        raise ValueError("invalid canonical LIBERO observation keys")
                    obs["prompt"] = str(obs["prompt"].item())
                    result = policy.infer(obs)
                    data = pack_arrays({"actions": np.asarray(result["actions"], dtype=np.float32)})
            except Exception as exc:
                logging.exception("Policy call failed")
                error = {"error": type(exc).__name__, "message": str(exc)[:1000]}
                self._send(500, json.dumps(error).encode("utf-8"), "application/json")
                return
            self._send(200, data)

    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, help="Policy plugin factory as module:function")
    parser.add_argument("--policy-config", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    with make_server(args.port, load_policy(args.policy, args.policy_config)) as server:
        print(f"Policy ready on http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

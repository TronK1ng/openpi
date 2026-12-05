"""Single-process TD3 learner over frozen OpenPI RL-token observations.

Keep reference, commanded, and optional BC actions in the same normalized
native OSC_POSE space. One replay row corresponds to one scene decision.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from importlib.util import module_from_spec, spec_from_file_location
from math import isfinite
import os
from pathlib import Path
import random
from typing import Union
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load_rlt_token_source():
    """Load the pinned Torch module without importing RLinf's scheduler package."""
    checkout = os.environ.get("RLINF_PATH")
    if not checkout:
        raise ValueError("Set RLINF_PATH to the pinned RLinf source checkout")
    source = (Path(checkout) / "rlinf/models/embodiment/modules/rlt_token_transformer.py").resolve()
    if not source.is_file():
        raise FileNotFoundError(f"RLinf token transformer source is missing: {source}")
    spec = spec_from_file_location("nas_rlt_token_transformer", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the RLinf token transformer from {source}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_token_transformer(
    *, input_dim=2048, embed_dim=512, prefix_seq_len=1024, **kwargs
) -> nn.Module:
    """Build RLinf's masked, causal-reconstruction Stage 1 module."""
    return load_rlt_token_source().RLTTokenTransformer(
        input_dim=input_dim, embed_dim=embed_dim, prefix_seq_len=prefix_seq_len, **kwargs
    )


@dataclass(frozen=True)
class RLTConfig:
    z_dim: int = 512
    proprio_dim: int = 8
    chunk_len: int = 20
    action_dim: int = 7
    hidden_dim: int = 256
    hidden_layers: int = 2
    replay_capacity: int = 50_000
    policy_delay: int = 2
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    exploration_std: float = 0.05
    target_noise_std: float = 0.1
    target_noise_clip: float = 0.2
    reference_dropout: float = 0.5
    q_weight: float = 1.0
    bc_weight: float = 1.0
    bootstrap_truncation: bool = False

    def __post_init__(self):
        sizes = (
            self.z_dim, self.proprio_dim, self.chunk_len, self.action_dim,
            self.hidden_dim, self.hidden_layers, self.replay_capacity, self.policy_delay,
        )
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("RLT dimensions, capacity and policy delay must be positive integers")
        if not (0 <= self.gamma <= 1 and 0 < self.tau <= 1 and 0 <= self.reference_dropout <= 1):
            raise ValueError("Invalid gamma, target update rate or reference dropout")
        scales = (
            self.actor_lr, self.critic_lr, self.exploration_std, self.target_noise_std,
            self.target_noise_clip, self.q_weight, self.bc_weight,
        )
        if any(not isfinite(scale) or scale < 0 for scale in scales):
            raise ValueError("RLT learning rates, noise and loss weights must be finite and nonnegative")
        if self.actor_lr == 0 or self.critic_lr == 0 or self.q_weight + self.bc_weight == 0:
            raise ValueError("Learning rates must be positive and the actor needs at least one loss")


Array = Union[np.ndarray, torch.Tensor]


@dataclass(frozen=True)
class RLTObservation:
    z_rl: Array
    proprio: Array
    ref_chunk: Array


@dataclass(frozen=True)
class RLTTransition:
    obs: RLTObservation
    commanded_chunk: Array
    rewards: Array
    terminated: bool
    truncated: bool
    next_obs: RLTObservation | None
    source: str
    bc_target: Array | None = None
    next_use_reference: bool = False


def chunk_td_target(rewards, valid_steps, bootstrap, q_next, *, gamma):
    """Discount actual per-tick rewards and bootstrap only eligible chunks."""
    ticks = torch.arange(rewards.shape[1], device=rewards.device)
    discounts = rewards.new_tensor(gamma) ** ticks
    valid_rewards = torch.where(ticks < valid_steps[:, None], rewards, 0)
    q_next = torch.where(bootstrap, q_next, 0)
    return (valid_rewards * discounts).sum(dim=1) + gamma ** valid_steps * q_next


def _mlp(dim_in, dim_out, config):
    layers = []
    for _ in range(config.hidden_layers):
        layers.extend([nn.Linear(dim_in, config.hidden_dim), nn.ReLU()])
        dim_in = config.hidden_dim
    layers.append(nn.Linear(dim_in, dim_out))
    return nn.Sequential(*layers)


class _TwinCritic(nn.Module):
    def __init__(self, dim_in, config):
        super().__init__()
        self.q1 = _mlp(dim_in, 1, config)
        self.q2 = _mlp(dim_in, 1, config)

    def forward(self, state, action):
        inputs = torch.cat((state, action), dim=-1)
        return torch.cat((self.q1(inputs), self.q2(inputs)), dim=-1)


def _networks(config, backend):
    if backend not in ("auto", "rlinf", "torch"):
        raise ValueError(f"Unknown RLT network backend {backend!r}")
    state_dim = config.z_dim + config.proprio_dim
    chunk_dim = config.chunk_len * config.action_dim
    if backend == "rlinf":
        from rlinf.models.embodiment.mlp_policy.rlt_td3_mlp_policy import (
            DirectGaussianActor, TwinQCritic,
        )

        actor = DirectGaussianActor(state_dim, chunk_dim, config.hidden_dim, config.hidden_layers)
        critic = TwinQCritic(state_dim, chunk_dim, config.hidden_dim, config.hidden_layers)
        # Use the upstream mean network. The learner owns a checkpointed RNG
        # for exploration, target smoothing, and the reference input mask.
        return actor.mlp, critic, "rlinf"
    dim_in = state_dim + chunk_dim
    return _mlp(dim_in, chunk_dim, config), _TwinCritic(dim_in, config), "torch"


def _array(value, shape, name):
    tensor = torch.as_tensor(value, dtype=torch.float32, device="cpu").detach()
    if tensor.shape != shape or not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain finite float values with shape {shape}")
    return tensor.clone()


def _save_checkpoint(state, path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}")
    handle = temporary.open("xb")
    try:
        with handle:
            torch.save(state, handle)
        os.link(temporary, path)
    finally:
        temporary.unlink()


class RLTLearner:
    def __init__(self, config: RLTConfig, *, device="cpu", seed=0, backend="torch"):
        self.config = config
        self.device = torch.device(device)
        self.action_shape = (config.chunk_len, config.action_dim)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            actor, critic, self.backend = _networks(config, backend)
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.target_actor = deepcopy(self.actor).requires_grad_(False).eval()
        self.target_critic = deepcopy(self.critic).requires_grad_(False).eval()
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)
        self.replay = []
        self.replay_cursor = 0
        self.updates = 0
        self.sample_rng = random.Random(seed)
        self.model_rng = torch.Generator(device="cpu").manual_seed(seed)

    def __len__(self):
        return len(self.replay)

    def _observation(self, obs):
        return (
            _array(obs.z_rl, (self.config.z_dim,), "z_rl"),
            _array(obs.proprio, (self.config.proprio_dim,), "proprio"),
            _array(obs.ref_chunk, self.action_shape, "ref_chunk"),
        )

    def _zeros_observation(self):
        return (
            torch.zeros(self.config.z_dim), torch.zeros(self.config.proprio_dim),
            torch.zeros(self.action_shape),
        )

    def _input_batch(self, observations):
        z_rl, proprio, reference = (
            torch.stack(column).to(self.device) for column in zip(*observations)
        )
        return torch.cat((z_rl, proprio), dim=-1), reference.flatten(start_dim=1)

    def _noise(self, like, std):
        noise = torch.randn(like.shape, generator=self.model_rng, dtype=like.dtype, device="cpu")
        return noise.to(self.device) * std

    @torch.no_grad()
    def act(self, obs: RLTObservation, deterministic=False) -> np.ndarray:
        state, reference = self._input_batch([self._observation(obs)])
        action = self.actor(torch.cat((state, reference), dim=-1))
        if not deterministic and self.config.exploration_std:
            action = action + self._noise(action, self.config.exploration_std)
        return action.clamp(-1.0, 1.0).reshape(self.action_shape).cpu().numpy()

    def observe(self, transition: RLTTransition) -> None:
        # A terminal short chunk has a complete selected plan but rewards only
        # for its executed prefix. Retain those rewards without inventing ticks.
        valid_steps = len(transition.rewards)
        if not 1 <= valid_steps <= self.config.chunk_len:
            raise ValueError("rewards must contain one value per executed tick")
        if valid_steps < self.config.chunk_len and not (transition.terminated or transition.truncated):
            raise ValueError("A nonterminal transition must execute a full chunk")
        bootstrap = not transition.terminated and (
            not transition.truncated or self.config.bootstrap_truncation
        )
        if transition.next_obs is None and bootstrap:
            raise ValueError("An eligible bootstrap requires the real next_obs")
        if not isinstance(transition.source, str) or not transition.source:
            raise ValueError("Transition source must be a nonempty string")
        obs = self._observation(transition.obs)
        rewards = _array(transition.rewards, (valid_steps,), "rewards")
        row = {
            "obs": obs,
            "next_obs": self._observation(transition.next_obs) if bootstrap else self._zeros_observation(),
            "next_use_reference": bool(transition.next_use_reference),
            "action": _array(transition.commanded_chunk, self.action_shape, "commanded_chunk"),
            "bc_target": (
                obs[2] if transition.bc_target is None
                else _array(transition.bc_target, self.action_shape, "bc_target")
            ),
            "rewards": F.pad(rewards, (0, self.config.chunk_len - valid_steps)),
            "valid_steps": valid_steps,
            "bootstrap": bootstrap,
            "source": transition.source,
        }
        if len(self.replay) < self.config.replay_capacity:
            self.replay.append(row)
        else:
            self.replay[self.replay_cursor] = row
        self.replay_cursor = (self.replay_cursor + 1) % self.config.replay_capacity

    def _stack(self, rows, key):
        return torch.stack([row[key] for row in rows]).to(self.device)

    def _column(self, rows, key):
        return torch.tensor([row[key] for row in rows], device=self.device)

    @torch.no_grad()
    def _target(self, rows, lengths, rewards, *, bc_only):
        next_state, next_reference = self._input_batch([row["next_obs"] for row in rows])
        next_action = self.target_actor(torch.cat((next_state, next_reference), dim=-1))
        if self.config.target_noise_std:
            noise = self._noise(next_action, self.config.target_noise_std)
            clip = self.config.target_noise_clip
            next_action = next_action + noise.clamp(-clip, clip)
        next_action = next_action.clamp(-1.0, 1.0)
        use_reference = self._column(rows, "next_use_reference")
        next_action = next_reference if bc_only else torch.where(use_reference[:, None], next_reference, next_action)
        q_next = self.target_critic(next_state, next_action).min(dim=-1).values
        return chunk_td_target(
            rewards, lengths, self._column(rows, "bootstrap"), q_next, gamma=self.config.gamma
        )

    def _update_actor(self, state, reference, bc_target, lengths, *, bc_only):
        keep_ref = torch.rand((state.shape[0], 1), generator=self.model_rng, device="cpu").to(self.device)
        keep_ref = keep_ref >= self.config.reference_dropout
        action = self.actor(torch.cat((state, reference * keep_ref), dim=-1)).clamp(-1.0, 1.0)
        valid_steps = torch.arange(self.config.chunk_len, device=self.device) < lengths[:, None]
        squared_error = (action.reshape_as(bc_target) - bc_target).square().mean(dim=-1)
        bc_loss = (squared_error * valid_steps).sum() / valid_steps.sum()
        self.critic.requires_grad_(False)
        try:
            q_loss = -self.critic(state, action).min(dim=-1).values.mean()
            actor_loss = bc_loss if bc_only else self.config.q_weight * q_loss + self.config.bc_weight * bc_loss
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)
        return actor_loss.item(), bc_loss.item()

    @torch.no_grad()
    def _update_targets(self):
        for target, source in ((self.target_actor, self.actor), (self.target_critic, self.critic)):
            for target_param, param in zip(target.parameters(), source.parameters()):
                target_param.lerp_(param, self.config.tau)

    def update(self, batch_size: int, *, bc_only=False) -> dict:
        if not 1 <= batch_size <= len(self):
            raise ValueError(f"Need at least {batch_size} replay rows, have {len(self)}")
        rows = self.sample_rng.sample(self.replay, batch_size)
        state, reference = self._input_batch([row["obs"] for row in rows])
        action = self._stack(rows, "action").flatten(start_dim=1)
        lengths = self._column(rows, "valid_steps")
        target = self._target(rows, lengths, self._stack(rows, "rewards"), bc_only=bc_only)
        critic_loss = F.mse_loss(self.critic(state, action), target[:, None].expand(-1, 2))
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        self.updates += 1
        actor_updated = self.updates % self.config.policy_delay == 0
        metrics = {
            "updates": self.updates, "critic_loss": critic_loss.item(), "actor_updated": actor_updated,
            "actor_samples": sum(row["source"] == "actor" for row in rows),
            "target_q_mean": target.mean().item(), "replay_size": len(self), "bc_only": bc_only,
        }
        if actor_updated:
            actor_loss, bc_loss = self._update_actor(
                state, reference, self._stack(rows, "bc_target"), lengths, bc_only=bc_only
            )
            self._update_targets()
            metrics.update(actor_loss=actor_loss, bc_loss=bc_loss)
        return metrics

    def save(self, path) -> None:
        """Publish a complete new checkpoint and leave an existing path intact."""
        state = {
            "version": 1, "config": asdict(self.config), "backend": self.backend,
            "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
            "target_actor": self.target_actor.state_dict(), "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "updates": self.updates, "replay": self.replay, "replay_cursor": self.replay_cursor,
            "sample_rng": self.sample_rng.getstate(), "model_rng": self.model_rng.get_state(),
        }
        _save_checkpoint(state, path)

    @classmethod
    def load(cls, path, *, device="cpu") -> RLTLearner:
        with Path(path).open("rb") as handle:
            state = torch.load(handle, map_location="cpu", weights_only=True)
        if state["version"] != 1:
            raise ValueError(f"Unsupported RLT checkpoint version {state['version']}")
        learner = cls(RLTConfig(**state["config"]), device=device, backend=state["backend"])
        for name in ("actor", "critic", "target_actor", "target_critic", "actor_optimizer", "critic_optimizer"):
            getattr(learner, name).load_state_dict(state[name])
        learner.updates = state["updates"]
        learner.replay = state["replay"]
        learner.replay_cursor = state["replay_cursor"]
        learner.sample_rng.setstate(state["sample_rng"])
        learner.model_rng.set_state(state["model_rng"])
        return learner

"""Train the RLinf readout on frozen OpenPI prefix embeddings in NPZ shards.

Each shard has prefix[N,T,D], mask[N,T], episode_index[N] and frame_index[N].
Episode indices must identify the same demonstration across every input shard.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path

import numpy as np
import torch

from rlt_learner import _save_checkpoint, build_token_transformer


@dataclass(frozen=True)
class TokenConfig:
    input_dim: int = 2048
    embed_dim: int = 512
    prefix_seq_len: int = 1024
    num_layers: int = 2
    num_heads: int = 8
    mlp_ratio: float = 4.0

    def __post_init__(self):
        dimensions = (self.input_dim, self.embed_dim, self.prefix_seq_len, self.num_layers, self.num_heads)
        if any(type(size) is not int or size < 1 for size in dimensions):
            raise ValueError("Token transformer dimensions must be positive integers")
        if self.embed_dim % self.num_heads or not isfinite(self.mlp_ratio) or self.mlp_ratio <= 0:
            raise ValueError("Token embedding width must divide into attention heads and MLP ratio must be positive")


def _shard_indices(shard, path):
    if not {"prefix", "mask", "episode_index", "frame_index"}.issubset(shard.files):
        raise ValueError(f"Incomplete prefix shard {path}")
    episodes, frames = shard["episode_index"], shard["frame_index"]
    for name, values in (("episode_index", episodes), ("frame_index", frames)):
        if values.ndim != 1 or not values.size or values.dtype.kind not in "iu" or np.any(values < 0):
            raise ValueError(f"Expected nonempty nonnegative integer {name} vector in {path}")
    if frames.shape != episodes.shape:
        raise ValueError(f"Episode and frame index counts differ in {path}")
    return episodes, frames


def split_shards(paths, *, validation_fraction, seed):
    """Pick held-out episodes globally, including episodes spanning shards."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    frames_seen = set()
    episodes_seen = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            episodes, frames = _shard_indices(shard, path)
        pairs = set(zip(episodes.tolist(), frames.tolist()))
        if len(pairs) != episodes.size or frames_seen.intersection(pairs):
            raise ValueError(f"Duplicate episode/frame pair in {path}")
        frames_seen.update(pairs)
        episodes_seen.update(episodes.tolist())
    if len(episodes_seen) < 2:
        raise ValueError("Stage 1 needs at least two episodes for a held-out split")
    shuffled = np.random.default_rng(seed).permutation(sorted(episodes_seen)).tolist()
    count = min(len(shuffled) - 1, max(1, round(len(shuffled) * validation_fraction)))
    return sorted(shuffled[count:]), sorted(shuffled[:count])


def _validate_batch(prefix, mask, config, label):
    if (prefix.ndim != 3 or prefix.shape[2] != config.input_dim
            or not 1 <= prefix.shape[1] <= config.prefix_seq_len or prefix.dtype.kind != "f"):
        raise ValueError(f"Invalid shape or dtype of prefix embeddings in {label}")
    if mask.shape != prefix.shape[:2] or mask.dtype != np.bool_ or not np.all(mask.any(axis=1)):
        raise ValueError(f"Expected a boolean mask with at least one valid token per row in {label}")


def _batches(paths, episode_ids, config, batch_size, rng=None):
    paths = paths if rng is None else [paths[index] for index in rng.permutation(len(paths))]
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            episodes, _ = _shard_indices(shard, path)
            selected = np.flatnonzero(np.isin(episodes, episode_ids))
            if not selected.size:
                continue
            prefix, mask = shard["prefix"], shard["mask"]
        _validate_batch(prefix, mask, config, path)
        if prefix.shape[0] != episodes.size:
            raise ValueError(f"Prefix frame count does not match episode metadata in {path}")
        if rng is not None:
            rng.shuffle(selected)
        for offset in range(0, len(selected), batch_size):
            rows = selected[offset:offset + batch_size]
            values = prefix[rows].astype(np.float32, copy=False)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite prefix embeddings in {path}")
            yield torch.from_numpy(values), torch.from_numpy(mask[rows])
        del prefix, mask


def _epoch(model, batches, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    squared_error_sum = 0.0
    tokens = frames = updates = 0
    with torch.set_grad_enabled(training):
        for prefix, mask in batches:
            valid_tokens = int(mask.sum())
            loss, _ = model.loss(prefix.to(device), mask.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite token reconstruction loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
            squared_error_sum += loss.item() * valid_tokens
            tokens += valid_tokens
            frames += prefix.shape[0]
    if not tokens:
        raise ValueError("No valid token embeddings in the selected episode split")
    return squared_error_sum / tokens, frames, updates


def train_token(paths, output, config: TokenConfig, *, epochs=3, batch_size=4,
                validation_fraction=0.2, learning_rate=3e-4, seed=0, device="cpu", on_epoch=None):
    """Train the encoder and decoder on cached observations and save Stage 1."""
    if epochs < 1 or batch_size < 1 or not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    paths = [Path(path) for path in paths]
    train_ids, validation_ids = split_shards(paths, validation_fraction=validation_fraction, seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = build_token_transformer(**asdict(config))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    total_updates = 0
    history = []
    for index in range(epochs):
        train_loss, train_frames, updates = _epoch(
            model, _batches(paths, train_ids, config, batch_size, rng), device, optimizer
        )
        validation_loss, validation_frames, _ = _epoch(
            model, _batches(paths, validation_ids, config, batch_size), device
        )
        total_updates += updates
        metrics = {
            "epoch": index + 1, "updates": total_updates, "train_loss": train_loss,
            "train_frames": train_frames, "validation_loss": validation_loss,
            "validation_frames": validation_frames,
        }
        history.append(metrics)
        if on_epoch is not None:
            on_epoch(metrics)
    _save_checkpoint({
        "format": "rlinf-rlt-token-v1", "config": asdict(config), "state_dict": model.state_dict(),
        "history": history, "train_episode_indices": train_ids, "validation_episode_indices": validation_ids,
        "input_shards": [str(path.resolve()) for path in paths], "seed": seed,
        "batch_size": batch_size, "learning_rate": learning_rate,
    }, output)
    return history


def load_token_encoder(path, *, device="cpu") -> torch.nn.Module:
    """Load only the feature readout into the rollout process."""
    from rlinf.models.embodiment.modules.rlt_token_transformer import RLTTokenEncoder

    with Path(path).open("rb") as stream:
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    if checkpoint["format"] != "rlinf-rlt-token-v1":
        raise ValueError(f"Unexpected RLT token format {checkpoint['format']}")
    encoder = RLTTokenEncoder(**asdict(TokenConfig(**checkpoint["config"])))
    encoder.load_state_dict({
        key[len("encoder."):]: value for key, value in checkpoint["state_dict"].items()
        if key.startswith("encoder.")
    })
    return encoder.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def encode_prefix(encoder, prefix, mask):
    """Compress one frozen OpenPI prefix into a flat float32 RL state feature."""
    prefix, mask = np.asarray(prefix), np.asarray(mask)
    expected = TokenConfig(input_dim=encoder.input_dim, prefix_seq_len=encoder.prefix_seq_len)
    _validate_batch(prefix[None], mask[None], expected, "rollout")
    if not np.isfinite(prefix).all():
        raise ValueError("Nonfinite rollout prefix embeddings")
    parameter = next(encoder.parameters())
    tokens = torch.tensor(prefix[None], device=parameter.device, dtype=parameter.dtype)
    valid = torch.tensor(mask[None], device=parameter.device)
    return encoder(tokens, valid).reshape(encoder.embed_dim).float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train"])
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-dim", type=int, default=2048)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--prefix-seq-len", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = TokenConfig(args.input_dim, args.embed_dim, args.prefix_seq_len, args.num_layers, args.num_heads)
    train_token(
        args.input, args.output, config, epochs=args.epochs, batch_size=args.batch_size,
        validation_fraction=args.validation_fraction, learning_rate=args.learning_rate, seed=args.seed,
        device=args.device, on_epoch=lambda metrics: print(json.dumps(metrics, allow_nan=False), flush=True),
    )


if __name__ == "__main__":
    main()

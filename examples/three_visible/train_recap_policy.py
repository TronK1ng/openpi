"""Fine-tune the pinned OpenPI JAX LIBERO policy with RECAP prompt conditioning.

Deploy beside the existing run-local train_openpi.py. Launch this entry point
through the same pinned Python, PYTHONPATH, tokenizer cache, and GPU environment.
The mixed LeRobot dataset and frame-keyed target NPZ are inputs. The common SFT
checkpoint supplies both its full LoRA parameter tree and normalization assets.
"""

import argparse
import dataclasses
import hashlib
import json
import logging
from pathlib import Path

import numpy as np


CONFIG_NAME = "pi05_droid_libero_native_recap"
EXPERIMENT = "recap"
ASSET_ID = "franka_three_object"


@dataclasses.dataclass(frozen=True)
class RunConfig:
    root: Path
    dataset: Path
    targets: Path
    baseline_checkpoint: Path
    openpi_root: Path
    steps: int
    batch_size: int
    seed: int = 42
    dropout: float = 0.3

    @property
    def checkpoint(self):
        return self.root / "checkpoints" / CONFIG_NAME / EXPERIMENT / str(self.steps - 1)


def read_config(path):
    path = Path(path).resolve(strict=True)
    root = path.parent.parent if path.parent.name == "configs" else path.parent
    supplied = json.loads(path.read_text(encoding="utf-8"))
    paths = {name: Path(supplied[name]) for name in ("dataset", "targets", "baseline_checkpoint", "openpi_root")}
    if any(not item.is_absolute() for item in paths.values()):
        raise ValueError("dataset, targets, baseline_checkpoint and openpi_root must be absolute paths")
    config = RunConfig(root=root, **paths, steps=supplied["steps"], batch_size=supplied["batch_size"],
                       seed=supplied.get("seed", 42), dropout=supplied.get("dropout", 0.3))
    if any(type(value) is not int or value < 1 for value in (config.steps, config.batch_size)):
        raise ValueError("steps and batch_size must be positive integers")
    if type(config.seed) is not int or not 0 <= config.seed < 2 ** 32:
        raise ValueError("seed must be in [0, 2**32)")
    if type(config.dropout) not in (int, float) or not 0 <= config.dropout <= 1:
        raise ValueError("dropout must be in [0,1]")
    return config


def conditioned_prompt(prompt, positive):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("RECAP requires a nonempty task prompt")
    if "\nAdvantage:" in prompt:
        raise ValueError("RECAP expected an unconditioned input prompt")
    if positive is None:
        return prompt
    condition = "positive" if positive else "negative"
    return f"{prompt.rstrip()}\nAdvantage: {condition}"


class AdvantagePrompt:
    """Use a seeded sequence of dropout draws with the main-process loader."""

    def __init__(self, labels, seed, dropout):
        self.labels = labels
        self.generator = np.random.default_rng(seed)
        self.dropout = dropout

    def __call__(self, row):
        key = (int(row["episode_index"]), int(row["frame_index"]))
        try:
            positive = self.labels[key]
        except KeyError as error:
            raise ValueError(f"No RECAP label for episode/frame {key}") from error
        if self.generator.random() < self.dropout:
            positive = None
        return {**row, "prompt": conditioned_prompt(row["prompt"], positive)}


@dataclasses.dataclass(frozen=True)
class ConditionedDataConfig:
    native: object
    labels: dict
    seed: int
    dropout: float

    def create(self, assets_dirs, model_config):
        data = self.native.create(assets_dirs, model_config)
        condition = AdvantagePrompt(self.labels, self.seed, self.dropout)
        repack = dataclasses.replace(data.repack_transforms, inputs=(condition, *data.repack_transforms.inputs))
        return dataclasses.replace(data, repack_transforms=repack)


def load_labels(targets_path, lengths):
    with np.load(targets_path, allow_pickle=False) as targets:
        episodes, frames, labels = (targets[key] for key in ("episode_index", "frame_index", "adv_ind"))
    count = sum(lengths.values())
    if any(column.shape != (count,) for column in (episodes, frames, labels)):
        raise ValueError(f"targets must have one episode_index/frame_index/adv_ind row for each of {count} frames")
    if episodes.dtype.kind not in "iu" or frames.dtype.kind not in "iu" or labels.dtype.kind != "b":
        raise ValueError("RECAP keys must be integer and adv_ind boolean")
    lookup = {}
    for episode, frame, label in zip(episodes.tolist(), frames.tolist(), labels.tolist(), strict=True):
        if episode not in lengths or not 0 <= frame < lengths[episode]:
            raise ValueError(f"RECAP target references missing episode/frame {(episode, frame)}")
        key = (episode, frame)
        if key in lookup:
            raise ValueError(f"Duplicate RECAP label for episode/frame {key}")
        lookup[key] = label
    return lookup


def read_dataset_lengths(dataset):
    metadata = dataset / "meta"
    info = json.loads((metadata / "info.json").read_text(encoding="utf-8"))
    if info["codebase_version"] != "v2.1" or info["fps"] != 20:
        raise ValueError("expected a LeRobot v2.1 dataset recorded at 20 Hz")
    features = info["features"]
    for key, size in (("observation.state", 8), ("action", 7)):
        if features[key]["dtype"] != "float32" or features[key]["shape"] != [size]:
            raise ValueError(f"Expected {key} as float32[{size}]")
    for key in ("observation.images.image", "observation.images.wrist_image"):
        if features[key]["dtype"] != "video" or features[key]["shape"] != [256, 256, 3]:
            raise ValueError(f"Expected video-backed 256x256 RGB for {key}")
    rows = [json.loads(line) for line in (metadata / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    lengths = {row["episode_index"]: row["length"] for row in rows}
    if (sorted(lengths) != list(range(info["total_episodes"])) or len(rows) != len(lengths) or
            any(type(length) is not int or length < 1 for length in lengths.values()) or
            sum(lengths.values()) != info["total_frames"]):
        raise ValueError("episode lengths or indices disagree with LeRobot metadata")
    return lengths


class FullCheckpointLoader:
    """Restore the baseline without the upstream released-model fallback for missing LoRA."""

    def __init__(self, params_path):
        self.params_path = params_path

    def load(self, expected):
        from flax import traverse_util

        loaded = flat_params(self.params_path)
        expected = traverse_util.flatten_dict(expected)
        if loaded.keys() != expected.keys():
            missing = sorted(set(expected) - set(loaded), key=str)
            extra = sorted(set(loaded) - set(expected), key=str)
            raise ValueError(f"Baseline parameter tree mismatch: missing {missing[:4]!r}; extra {extra[:4]!r}")
        for path, value in loaded.items():
            if value.shape != expected[path].shape:
                raise ValueError(f"Baseline parameter {path} has shape {value.shape}, expected {expected[path].shape}")
            loaded[path] = value.astype(expected[path].dtype, copy=False)
        return traverse_util.unflatten_dict(loaded)


def flat_params(path):
    from flax import traverse_util
    from openpi.models import model

    return traverse_util.flatten_dict(model.restore_params(path, restore_type=np.ndarray))


def lora_fingerprint(path):
    parameters = flat_params(path)
    lora = [key for key in sorted(parameters, key=str) if any("lora" in str(part).lower() for part in key)]
    if not lora:
        raise ValueError(f"No LoRA parameters present in {path}")
    digest = hashlib.sha256()
    for key in lora:
        value = parameters[key]
        digest.update(repr((key, value.dtype.str, value.shape)).encode("utf-8"))
        digest.update(value.tobytes(order="C"))
    return len(lora), digest.hexdigest()


def checkpoint_stats(checkpoint):
    params = checkpoint / "params" / "manifest.ocdbt"
    stats = checkpoint / "assets" / ASSET_ID / "norm_stats.json"
    for path in (params, stats):
        if not path.is_file():
            raise FileNotFoundError(path)
    return stats


def build_train_config(settings, episodes, *, labels=None, inference_checkpoint=None):
    from train_openpi import RunInputs, build_config

    checkpoint = settings.baseline_checkpoint if inference_checkpoint is None else inference_checkpoint
    checkpoint_stats(checkpoint)
    inputs = RunInputs(settings.root, settings.dataset, settings.baseline_checkpoint / "params",
                       settings.openpi_root, episodes, settings.steps, settings.batch_size)
    native = build_config(inputs)
    data = dataclasses.replace(native.data, assets=dataclasses.replace(native.data.assets,
                               assets_dir=str(checkpoint / "assets")))
    if labels is not None:
        data = ConditionedDataConfig(data, labels, settings.seed, settings.dropout)
    return inputs, dataclasses.replace(native, name=CONFIG_NAME, exp_name=EXPERIMENT, data=data, seed=settings.seed,
                                       weight_loader=FullCheckpointLoader(settings.baseline_checkpoint / "params"))


class PositivePolicy:
    def __init__(self, policy):
        self.policy = policy

    def infer(self, observation, **kwargs):
        return self.policy.infer({**observation, "prompt": conditioned_prompt(observation["prompt"], True)}, **kwargs)

    def reset(self):
        reset = getattr(self.policy, "reset", None)
        if reset is not None:
            reset()


def make_policy(options):
    """Factory for policy_http.py --policy train_recap_policy:make_policy."""
    from openpi.policies import policy_config

    settings = read_config(options["training_config"])
    checkpoint = Path(options["checkpoint"]) if "checkpoint" in options else settings.checkpoint
    if not checkpoint.is_absolute():
        raise ValueError("policy checkpoint must be an absolute path")
    _, config = build_train_config(settings, 0, inference_checkpoint=checkpoint)
    return PositivePolicy(policy_config.create_trained_policy(config, checkpoint))


def write_result(root, name, record):
    output = root / "results" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(record, allow_nan=False), flush=True)


def preflight(settings, lengths, labels):
    from train_openpi import load_sample, use_pyav

    # Check both conditions via one raw LeRobot row and the real OpenPI transform chain.
    _, config = build_train_config(settings, len(lengths))
    load_sample(config)
    loader = use_pyav()
    base = config.data.create(config.assets_dirs, config.model)
    dataset = loader.create_torch_dataset(base, config.model.action_horizon, config.model)
    row = dataset[0]
    key = (int(row["episode_index"]), int(row["frame_index"]))
    results = []
    for label in (True, False):
        data = ConditionedDataConfig(config.data, {key: label}, settings.seed, 0).create(config.assets_dirs, config.model)
        sample = loader.transform_dataset(dataset, data)[0]
        results.append(np.asarray(sample["tokenized_prompt"])[np.asarray(sample["tokenized_prompt_mask"], dtype=bool)])
        if np.asarray(sample["actions"]).shape != (20, 32):
            raise ValueError("Expected the 20 x 32 model action chunk after native transforms")
    if np.array_equal(*results):
        raise ValueError("Positive and negative prompts produce identical tokens")
    write_result(settings.root, "preflight.json", {
        "dataset": str(settings.dataset), "episodes": len(lengths), "frames": len(labels),
        "positive": sum(labels.values()), "negative": len(labels) - sum(labels.values()),
        "prompt_tokens_positive": len(results[0]), "prompt_tokens_negative": len(results[1]),
        "conditioning_tokens_distinct": True, "norm_stats": str(checkpoint_stats(settings.baseline_checkpoint)),
    })


def verify(settings, config_path, episodes):
    from train_openpi import load_sample

    baseline_stats = checkpoint_stats(settings.baseline_checkpoint)
    trained_stats = checkpoint_stats(settings.checkpoint)
    if json.loads(baseline_stats.read_text(encoding="utf-8")) != json.loads(trained_stats.read_text(encoding="utf-8")):
        raise ValueError("trained normalization statistics differ from the common baseline")
    baseline_lora = lora_fingerprint(settings.baseline_checkpoint / "params")
    trained_lora = lora_fingerprint(settings.checkpoint / "params")
    if baseline_lora[0] != trained_lora[0] or baseline_lora[1] == trained_lora[1]:
        raise RuntimeError("trained LoRA checkpoint did not show a parameter update")
    _, config = build_train_config(settings, episodes)
    observation = load_sample(config)
    del observation["actions"]
    policy = make_policy({"training_config": str(config_path)})
    actions = np.asarray(policy.infer(observation, noise=np.zeros((20, 32), dtype=np.float32))["actions"])
    if actions.shape != (20, 7) or not np.all(np.isfinite(actions)):
        raise ValueError(f"Expected finite native actions shaped (20, 7), received {actions.shape}")
    write_result(settings.root, "checkpoint_inference.json", {
        "checkpoint": str(settings.checkpoint), "baseline_checkpoint": str(settings.baseline_checkpoint),
        "baseline_lora_sha256": baseline_lora[1], "trained_lora_sha256": trained_lora[1],
        "lora_leaves": trained_lora[0], "lora_updated": True, "same_norm_stats": True,
        "action_shape": list(actions.shape), "finite": True, "condition": "positive",
        "steps": settings.steps, "seed": settings.seed, "dropout": settings.dropout,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("stage", choices=("preflight", "train", "verify"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = read_config(args.config)
    lengths = read_dataset_lengths(settings.dataset)
    if args.stage == "verify":
        verify(settings, args.config, len(lengths))
        return

    labels = load_labels(settings.targets, lengths)
    if args.stage == "preflight":
        preflight(settings, lengths, labels)
        return

    import jax
    from train_openpi import load_upstream_script, use_pyav

    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError(f"Expected one queue-assigned GPU, received {devices}")
    if settings.batch_size > len(labels):
        raise ValueError("batch_size is larger than the mixed dataset")
    if settings.dropout < 1 and len(set(labels.values())) != 2:
        raise ValueError("advantage-conditioned training requires at least one positive and one negative label")
    inputs, config = build_train_config(settings, len(lengths), labels=labels)
    if config.checkpoint_dir.exists():
        raise FileExistsError(f"Use a fresh run directory: {config.checkpoint_dir}")
    use_pyav()
    load_upstream_script(inputs, "train").main(config)
    checkpoint_stats(settings.checkpoint)


if __name__ == "__main__":
    main()

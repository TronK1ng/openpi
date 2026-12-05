"""Run one π0.5-DROID fine-tune with native LIBERO Panda observations and actions."""

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import logging
import os
import sys
import tempfile
from pathlib import Path


CONFIG_NAME = "pi05_droid_libero_native"
ASSET_ID = "franka_three_object"
SEED = 42
HORIZON = 20
STATE_DIM = 8
NATIVE_ACTION_DIM = 7
MODEL_ACTION_DIM = 32
DATASET_SIZES = (20, 40, 80, 100, 200)
SMOKE_DATASET_SIZES = (1, 5)
VIDEO_KEYS = ("observation.images.image", "observation.images.wrist_image")


@dataclasses.dataclass(frozen=True)
class RunInputs:
    root: Path
    dataset: Path
    base_params: Path
    openpi_root: Path
    episodes: int
    steps: int
    batch_size: int

    @property
    def experiment(self):
        return f"n{self.episodes}"

    @property
    def checkpoint(self):
        return self.root / "checkpoints" / CONFIG_NAME / self.experiment / str(self.steps - 1)

    @property
    def stats_dir(self):
        return self.root / "assets" / ASSET_ID


def read_run_inputs(config_file):
    config_file = config_file.resolve(strict=True)
    supplied = json.loads(config_file.read_text(encoding="utf-8"))
    root = config_file.parent
    if root.name == "configs":
        root = root.parent
    dataset_path = Path(supplied["dataset"])
    base_params = Path(supplied["base_params"])
    openpi_root = Path(supplied["openpi_root"])
    if not all(path.is_absolute() for path in (dataset_path, base_params, openpi_root)):
        raise ValueError("dataset, base_params, and openpi_root must be absolute paths")
    if base_params.parts[-2:] != ("pi05_droid", "params"):
        raise ValueError("The initialization path must end in pi05_droid/params")
    if not (base_params / "manifest.ocdbt").is_file():
        raise FileNotFoundError(f"DROID checkpoint manifest missing in {base_params}")
    for script in ("train.py", "compute_norm_stats.py"):
        if not (openpi_root / "scripts" / script).is_file():
            raise FileNotFoundError(f"OpenPI script missing: {script} in {openpi_root}")
    episodes, steps, batch_size = (supplied[key] for key in ("episodes", "steps", "batch_size"))
    smoke = supplied.get("smoke", False)
    if type(smoke) is not bool:
        raise ValueError("smoke must be a JSON boolean")
    allowed_sizes = SMOKE_DATASET_SIZES if smoke else DATASET_SIZES
    if type(episodes) is not int or episodes not in allowed_sizes:
        raise ValueError(f"episodes must be one of {allowed_sizes}")
    if type(steps) is not int or steps < 1 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("steps and batch_size must be positive integers")
    info = json.loads((dataset_path / "meta" / "info.json").read_text(encoding="utf-8"))
    if info["total_episodes"] != episodes:
        raise ValueError(f"Dataset declares {info['total_episodes']} episodes, expected {episodes}")
    if info["fps"] != 20:
        raise ValueError(f"Dataset must be recorded at 20 Hz, got {info['fps']}")
    features = info["features"]
    for key in VIDEO_KEYS:
        if features[key]["dtype"] != "video":
            raise ValueError(f"{key} must be a video-backed feature")
    for key, dimension in (("observation.state", STATE_DIM), ("action", NATIVE_ACTION_DIM)):
        feature = features[key]
        if feature["shape"] != [dimension] or feature["dtype"] != "float32":
            raise ValueError(f"{key} must be float32 with shape [{dimension}], got {feature}")
    return RunInputs(root, dataset_path, base_params, openpi_root, episodes, steps, batch_size)


def build_config(inputs, *, resume=False):
    from openpi import transforms
    from openpi.models.pi0_config import Pi0Config
    from openpi.training import config, optimizer, weight_loaders

    @dataclasses.dataclass(frozen=True)
    class NativeLiberoDataConfig(config.LeRobotLiberoDataConfig):
        def create(self, assets_dirs, model_config):
            base = super().create(assets_dirs, model_config)
            repack = transforms.RepackTransform(
                {
                    "observation/image": VIDEO_KEYS[0],
                    "observation/wrist_image": VIDEO_KEYS[1],
                    "observation/state": "observation.state",
                    "actions": "action",
                    "prompt": "prompt",
                }
            )
            return dataclasses.replace(base, repack_transforms=transforms.Group(inputs=[repack]))

    model = Pi0Config(
        pi05=True,
        action_horizon=HORIZON,
        action_dim=MODEL_ACTION_DIM,
        discrete_state_input=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    return config.TrainConfig(
        name=CONFIG_NAME,
        exp_name=inputs.experiment,
        model=model,
        data=NativeLiberoDataConfig(
            repo_id=str(inputs.dataset),
            assets=config.AssetsConfig(assets_dir=str(inputs.stats_dir.parent), asset_id=ASSET_ID),
            base_config=config.DataConfig(prompt_from_task=True, action_sequence_keys=("action",)),
            extra_delta_transform=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(inputs.base_params)),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=30,
            peak_lr=1e-4,
            decay_steps=max(inputs.steps, 31),
            decay_lr=1e-5,
        ),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        batch_size=inputs.batch_size,
        num_train_steps=inputs.steps,
        seed=SEED,
        num_workers=0,
        log_interval=10,
        save_interval=200,
        checkpoint_base_dir=str(inputs.root / "checkpoints"),
        wandb_enabled=False,
        resume=resume,
    )


def load_upstream_script(inputs, name):
    spec = importlib.util.spec_from_file_location(f"matrix_openpi_{name}", inputs.openpi_root / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def use_pyav():
    from openpi.training import data_loader

    # Use PyAV when the simulation host lacks the FFmpeg libraries that TorchCodec expects.
    data_loader.lerobot_dataset.get_safe_default_codec = lambda: "pyav"
    return data_loader


def load_sample(config):
    import numpy as np
    from openpi import transforms

    loader = use_pyav()
    data = config.data.create(config.assets_dirs, config.model)
    dataset = loader.create_torch_dataset(data, HORIZON, config.model)
    sample = transforms.compose(data.repack_transforms.inputs)(dataset[0])
    for key, shape in (("observation/state", (STATE_DIM,)), ("actions", (HORIZON, NATIVE_ACTION_DIM))):
        value = np.asarray(sample[key])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key}: expected finite {shape}, got {value.shape}")
    for key in ("observation/image", "observation/wrist_image"):
        value = np.asarray(sample[key])
        if value.ndim != 3 or 3 not in (value.shape[0], value.shape[-1]) or not np.isfinite(value).all():
            raise ValueError(f"Invalid camera image: {key} {value.shape}")
    if not isinstance(sample["prompt"], str) or not sample["prompt"].strip():
        raise ValueError("Dataset task metadata produced an empty prompt")
    return sample


def iter_native_stats_batches(dataset, *, horizon, batch_size):
    """Yield the numeric columns of the pinned OpenPI statistics loader in its batch order."""
    import numpy as np
    import pyarrow.parquet as pq

    metadata = dataset / "meta"
    info = json.loads((metadata / "info.json").read_text(encoding="utf-8"))
    episodes = [json.loads(line) for line in (metadata / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    episodes.sort(key=lambda episode: episode["episode_index"])
    if [episode["episode_index"] for episode in episodes] != list(range(info["total_episodes"])):
        raise ValueError("Episode metadata must cover contiguous indices from zero")
    states, actions, lengths = [], [], []
    for episode in episodes:
        index, length = episode["episode_index"], episode["length"]
        path = dataset / info["data_path"].format(episode_chunk=index // info["chunks_size"], episode_index=index)
        table = pq.read_table(path, columns=["observation.state", "action"])
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if length < 1 or state.shape != (length, STATE_DIM) or action.shape != (length, NATIVE_ACTION_DIM):
            raise ValueError(f"Numeric shapes disagree with metadata for episode {index}: {state.shape}, {action.shape}")
        states.append(state)
        actions.append(action)
        lengths.append(length)

    frames = sum(lengths)
    if frames != info["total_frames"] or frames < batch_size:
        raise ValueError(f"Expected {info['total_frames']} frames and at least one batch, found {frames}")
    states = np.concatenate(states)
    actions = np.concatenate(actions)
    episode_last = np.repeat(np.cumsum(lengths) - 1, lengths)
    offsets = np.arange(horizon)
    for start in range(0, frames - frames % batch_size, batch_size):
        anchors = np.arange(start, start + batch_size)
        # Positive action offsets clamp to each episode's last row, including any dropped anchor.
        indices = np.minimum(anchors[:, None] + offsets, episode_last[anchors, None])
        yield {"state": states[anchors], "actions": actions[indices]}


def calculate_stats(inputs, config):
    import numpy as np
    from openpi.shared import normalize

    destination = inputs.stats_dir / "norm_stats.json"
    if destination.exists():
        raise FileExistsError(destination)
    if config.data.extra_delta_transform:
        raise ValueError("Parquet stats require the native LIBERO action transform without extra deltas")
    batches = iter_native_stats_batches(inputs.dataset, horizon=config.model.action_horizon, batch_size=config.batch_size)
    accumulators = {key: normalize.RunningStats() for key in ("state", "actions")}
    for count, batch in enumerate(batches, start=1):
        for key, accumulator in accumulators.items():
            values = np.asarray(batch[key])
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite training value in {key}")
            accumulator.update(values)
    stats = {key: accumulator.get_statistics() for key, accumulator in accumulators.items()}
    inputs.stats_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=inputs.stats_dir) as temporary:
        normalize.save(Path(temporary), stats)
        os.replace(Path(temporary) / destination.name, destination)
    logging.info("Saved normalization from %s training batches to %s", count, destination)


def create_policy(inputs, config):
    from openpi.policies import policy_config

    checkpoint = inputs.checkpoint
    for relative in ("params/manifest.ocdbt", f"assets/{ASSET_ID}/norm_stats.json"):
        if not (checkpoint / relative).is_file():
            raise FileNotFoundError(checkpoint / relative)
    return policy_config.create_trained_policy(config, str(checkpoint))


def write_preflight(inputs, config):
    sample = load_sample(config)
    report = {
        "dataset": str(inputs.dataset),
        "episodes": inputs.episodes,
        "smoke": inputs.episodes in SMOKE_DATASET_SIZES,
        "sample_index": 0,
        "decoded_sample": True,
        "prompt": sample["prompt"],
        "shapes": {key: list(value.shape) for key, value in sample.items() if key != "prompt"},
    }
    output = inputs.root / "results" / "preflight.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    logging.info("Wrote decoded dataset preflight to %s", output)


def verify_checkpoint(inputs, config):
    import numpy as np

    observation = load_sample(config)
    del observation["actions"]
    actions = np.asarray(create_policy(inputs, config).infer(observation)["actions"])
    if actions.shape != (HORIZON, NATIVE_ACTION_DIM) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite {(HORIZON, NATIVE_ACTION_DIM)} native LIBERO actions, got {actions.shape}")
    manifest = inputs.base_params / "manifest.ocdbt"
    report = {
        "initialization": str(inputs.base_params),
        "initialization_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "checkpoint": str(inputs.checkpoint),
        "dataset": str(inputs.dataset),
        "episodes": inputs.episodes,
        "steps": inputs.steps,
        "batch_size": inputs.batch_size,
        "seed": SEED,
        "action_shape": list(actions.shape),
        "finite": True,
    }
    output = inputs.root / "results" / "checkpoint_inference.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Run-local JSON configuration")
    parser.add_argument("stage", choices=("preflight", "stats", "train", "verify", "serve"))
    parser.add_argument("--resume", action="store_true", help="Resume this exact run after interruption")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.resume and args.stage != "train":
        parser.error("--resume applies only to train")
    logging.basicConfig(level=logging.INFO)
    inputs = read_run_inputs(args.config)
    config = build_config(inputs, resume=args.resume)
    match args.stage:
        case "preflight":
            write_preflight(inputs, config)
        case "stats":
            calculate_stats(inputs, config)
        case "train":
            import jax

            devices = jax.devices()
            if len(devices) != 1 or devices[0].platform != "gpu":
                raise RuntimeError(f"Expected a single queue-assigned GPU, found {devices}")
            if not (inputs.stats_dir / "norm_stats.json").is_file():
                raise FileNotFoundError(inputs.stats_dir / "norm_stats.json")
            use_pyav()
            load_upstream_script(inputs, "train").main(config)
        case "verify":
            verify_checkpoint(inputs, config)
        case "serve":
            from openpi.serving import websocket_policy_server

            policy = create_policy(inputs, config)
            websocket_policy_server.WebsocketPolicyServer(
                policy, host="127.0.0.1", port=args.port, metadata={"checkpoint": str(inputs.checkpoint)}
            ).serve_forever()


if __name__ == "__main__":
    main()

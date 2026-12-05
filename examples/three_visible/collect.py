"""Collect native LIBERO expert trajectories for three sequential box placements."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import permutations
import json
from pathlib import Path
import random
import subprocess
from uuid import uuid4

import numpy as np


FPS = 20
IMAGE_SIZE = 256
OBJECTS = ("alphabet_soup", "butter", "chocolate_pudding", "cream_cheese", "tomato_sauce")
DISPLAY_NAMES = {name: name.replace("_", " ") for name in OBJECTS}
TRIPLES = list(permutations(OBJECTS, 3))
random.Random(20261203).shuffle(TRIPLES)
EVENTS = ("spawn_tick", "grasp_tick", "lift_tick", "release_tick", "settled_tick")
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")


@dataclass(frozen=True)
class ObjectStatus:
    fingers: int
    lift: float
    in_box: bool
    stable: bool
    over_box: bool = False


class EpisodeGate:
    def __init__(self, order, stable_steps=5, lift_steps=1):
        if len(order) != 3 or len(set(order)) != 3 or not set(order).issubset(OBJECTS):
            raise ValueError("expected three distinct objects from the fixed pool")
        self.order = tuple(order)
        self.stable_steps = stable_steps
        self.lift_steps = lift_steps
        self.objects = []
        self.escaped = False
        self.dwell = 0
        self.lift_dwell = 0
        self.spawn(0)

    def spawn(self, tick):
        index = len(self.objects)
        if index and not 0 <= self.objects[-1].get("settled_tick", -1) < tick:
            raise ValueError("next object must spawn after the preceding object settles")
        self.objects.append({"name": self.order[index], "spawn_tick": int(tick), "max_lift_m": 0.0})
        self.dwell = 0
        self.lift_dwell = 0

    @property
    def complete(self):
        return len(self.objects) == 3 and "settled_tick" in self.objects[-1] and not self.escaped

    def observe(self, tick, current, previous_inside, gripper_open):
        if not all(previous_inside):
            self.escaped = True
        record = self.objects[-1]
        record["max_lift_m"] = max(record["max_lift_m"], current.lift)
        if self.escaped or tick <= record["spawn_tick"]:
            return None
        if "settled_tick" in record:
            if not current.in_box:
                self.escaped = True
            return None
        if "grasp_tick" not in record:
            if current.fingers == 2 and not gripper_open:
                record["grasp_tick"] = tick
        elif "lift_tick" not in record:
            lifted = current.fingers == 2 and current.lift >= 0.03
            self.lift_dwell = self.lift_dwell + 1 if lifted else 0
            if self.lift_dwell >= self.lift_steps:
                record["lift_tick"] = tick
        elif "release_tick" not in record:
            if current.fingers == 0 and gripper_open and (current.in_box or current.over_box):
                record["release_tick"] = tick
        else:
            if current.in_box and current.stable and current.fingers == 0 and gripper_open:
                self.dwell += 1
            else:
                self.dwell = 0
            if self.dwell >= self.stable_steps:
                record["settled_tick"] = tick
                if len(self.objects) < 3:
                    return self.order[len(self.objects)]
        return None

    def event_ticks(self):
        return [record[event] for record in self.objects for event in EVENTS]


def order_for_seed(seed, seed_start):
    return TRIPLES[(seed - seed_start) % len(TRIPLES)]


def camera_frames(observation):
    return tuple(np.ascontiguousarray(observation[name][::-1, ::-1]) for name in CAMERAS)


def encode_state(observation):
    quat = np.asarray(observation["robot0_eef_quat"], dtype=np.float64)
    w = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(max(0.0, 1.0 - w * w))
    axis_angle = quat[:3] * (2.0 * np.arccos(w) / denominator) if denominator > 1e-8 else np.zeros(3)
    return np.concatenate(
        (observation["robot0_eef_pos"], axis_angle, observation["robot0_gripper_qpos"])
    ).astype(np.float32)


def native_action(position, rotation_delta, current, gripper):
    translation = (np.asarray(position) - current) / 0.05
    rotation = np.asarray(rotation_delta) / 0.5
    return np.r_[np.clip(translation, -1, 1), np.clip(rotation, -1, 1), gripper].astype(np.float32)


def write_video(path, frames):
    from imageio_ffmpeg import get_ffmpeg_exe

    command = [
        get_ffmpeg_exe(), "-n", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-video_size", f"{IMAGE_SIZE}x{IMAGE_SIZE}", "-framerate", str(FPS), "-i", "-", "-an",
        "-vcodec", "libx264", "-preset", "veryfast", "-threads", "2", "-crf", "18", "-pix_fmt",
        "yuv420p", "-movflags", "+faststart", str(path),
    ]
    subprocess.run(command, input=np.stack(frames).tobytes(), check=True)


def save_episode(raw, result, states, actions, videos):
    seed = result["seed"]
    steps = len(states)
    state, action = np.stack(states), np.stack(actions)
    if state.shape != (steps, 8) or action.shape != (steps, 7):
        raise ValueError("native trajectory shape mismatch")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("nonfinite recorded values")
    if not np.all(np.abs(action) <= 1) or any(len(frames) != steps for frames in videos):
        raise ValueError("out-of-range action or camera length mismatch")
    if any(frame.shape != (IMAGE_SIZE, IMAGE_SIZE, 3) or frame.dtype != np.uint8 for view in videos for frame in view):
        raise ValueError("camera record is not 256×256 RGB uint8")
    staging = raw / f".seed_{seed}.{uuid4().hex}.partial"
    staging.mkdir()
    np.savez(staging / "trajectory.npz", state=state, action=action, frame_index=np.arange(steps, dtype=np.int64))
    for name, frames in zip(("image", "wrist_image"), videos):
        write_video(staging / f"{name}.mp4", frames)
    (staging / "episode.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    staging.rename(raw / f"seed_{seed}")


def append_attempt(path, result):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(result, separators=(",", ":")) + "\n")
    print(json.dumps(result, separators=(",", ":")), flush=True)


def run(args):
    from libero_scene import Scene, ExpertFailure

    run_dir = args.run.resolve()
    raw = run_dir / "raw"
    results = run_dir / "results"
    raw.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    attempt_path = results / "attempts.jsonl"
    accepted = {
        result["seed"]: result for result in (
            json.loads(path.read_text(encoding="utf-8")) for path in sorted(raw.glob("seed_*/episode.json"))
        )
    }
    seen = set(accepted)
    if attempt_path.exists():
        seen.update(json.loads(line)["seed"] for line in attempt_path.read_text(encoding="utf-8").splitlines())
    quotas = Counter(order_for_seed(i, 0) for i in range(args.target))
    if args.order is not None:
        quotas = Counter({tuple(args.order): args.target})
    collected = Counter(tuple(result["object_order"]) for result in accepted.values())
    if any(count > quotas[order] for order, count in collected.items()):
        raise ValueError("existing accepted episodes do not match this collection quota")

    scene = Scene()
    try:
        for seed in range(args.seed_start, args.seed_start + args.max_attempts):
            if len(accepted) == args.target:
                break
            order = tuple(args.order) if args.order is not None else order_for_seed(seed, args.seed_start)
            if seed in seen or collected[order] >= quotas[order]:
                continue
            try:
                result, states, actions, videos = scene.collect(seed, order)
            except ExpertFailure as exc:
                append_attempt(attempt_path, {
                    "seed": seed, "object_order": order, "success": False, "reason": str(exc),
                    "objects": scene.gate.objects, "frames": scene.tick,
                })
                continue
            save_episode(raw, result, states, actions, videos)
            accepted[seed] = result
            collected[order] += 1
            append_attempt(attempt_path, result)
    finally:
        scene.close()
    summary = {
        "requested": args.target, "accepted": len(accepted), "fps": FPS,
        "frames": sum(result["frames"] for result in accepted.values()),
        "object_pool": list(OBJECTS), "unique_orders": len(collected),
        "counts_by_order": {"/".join(order): count for order, count in sorted(collected.items())},
    }
    destination = results / "collection.json"
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    if len(accepted) != args.target:
        raise SystemExit(f"collected {len(accepted)} of {args.target}; inspect {attempt_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--target", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=730000)
    parser.add_argument("--max-attempts", type=int, default=3000)
    parser.add_argument("--order", nargs=3, choices=OBJECTS)
    args = parser.parse_args()
    if args.target < 1 or args.max_attempts < args.target or args.seed_start < 0:
        parser.error("positive target, enough candidate seeds, and nonnegative seed start required")
    if args.order is not None and len(set(args.order)) != 3:
        parser.error("exactly three distinct objects required")
    run(args)


if __name__ == "__main__":
    main()

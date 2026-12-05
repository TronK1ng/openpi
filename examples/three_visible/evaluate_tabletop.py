"""Evaluate a frozen OpenPI checkpoint in the native three-object tabletop scene."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from collect import OBJECTS, camera_frames, encode_state
from eval_libero_object import policy_actions, video_writer
from policy_http import HttpPolicy, reset_policy


REPLAN_STEPS = 20
MAX_STEPS = 650


def validate_trials(trials):
    if not isinstance(trials, list) or not trials:
        raise ValueError("The evaluation panel must be a nonempty list of trials")
    seen_seeds = set()
    for index, trial in enumerate(trials):
        if not isinstance(trial, dict) or trial.get("trial_index") != index:
            raise ValueError(f"Expected a panel trial with trial_index {index}")
        seed, order = trial.get("seed"), trial.get("order")
        if type(seed) is not int or not 0 <= seed < 2**32 or seed in seen_seeds:
            raise ValueError(f"Trial {index} requires a unique integer seed")
        seen_seeds.add(seed)
        if (not isinstance(order, list) or len(order) != 3
                or any(not isinstance(name, str) or name not in OBJECTS for name in order)
                or len(set(order)) != 3):
            raise ValueError(f"Trial {index} requires three distinct objects from the native pool")


def digest_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_trial(trial, scene, policy, writer, *, max_steps, observation_hash):
    np.random.seed(trial["seed"])
    obs = scene.reset(trial["seed"], trial["order"])
    reset_policy(policy)
    instruction = scene.instruction
    initial_hash = observation_hash(obs)
    initial_geometry = scene.initial_geometry()
    states = [encode_state(obs)]
    actions, queries = [], []
    plan = None
    for step in range(max_steps):
        writer.append_data(np.concatenate(camera_frames(obs), axis=1))
        plan_index = step % REPLAN_STEPS
        if plan_index == 0:
            state = states[-1]
            if state.shape != (8,) or not np.isfinite(state).all():
                raise ValueError("Tabletop policy requires eight finite state values")
            plan = policy_actions(policy, obs, state, instruction, REPLAN_STEPS)
            queries.append(step)
        action = plan[plan_index]
        obs = scene.step(action.copy())
        actions.append(action)
        states.append(encode_state(obs))
        outcome = scene.outcome()
        if outcome["success"] or outcome["escaped"]:
            break
    writer.append_data(np.concatenate(camera_frames(obs), axis=1))
    if outcome["ticks"] != len(actions):
        raise RuntimeError("Tabletop scene clock and recorded actions differ")
    recorded_states = np.asarray(states, dtype=np.float32)
    if recorded_states.shape != (len(actions) + 1, 8) or not np.isfinite(recorded_states).all():
        raise ValueError("Invalid tabletop state trace")
    termination = "step_limit"
    if outcome["success"]:
        termination = "success"
    elif outcome["escaped"]:
        termination = "escaped"
    row = {
        **trial, **outcome, "instruction": instruction, "steps": len(actions),
        "termination": termination, "initial_observation_sha256": initial_hash,
        "initial_geometry": initial_geometry,
    }
    telemetry = {
        "states": recorded_states, "actions": np.asarray(actions, dtype=np.float32),
        "policy_query_steps": np.asarray(queries, dtype=np.int32),
    }
    return row, telemetry


def run_evaluation(
    trials, make_scene, policy, output_dir, *, max_steps, checkpoint_id, panel_sha256,
    observation_hash, writer_factory=video_writer,
):
    validate_trials(trials)
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    results = output_dir / "results" / "rollout"
    videos = output_dir / "videos"
    if results.exists() or videos.exists():
        raise FileExistsError(f"Results already exist under {output_dir}")
    results.mkdir(parents=True)
    videos.mkdir()
    scene = make_scene()
    rows = []
    try:
        with (results / "episodes.jsonl").open("x", encoding="utf-8") as episodes:
            for trial in trials:
                stem = f"episode_{trial['trial_index']:03d}"
                staging = videos / f"{stem}.partial.mp4"
                media = videos / f"{stem}.mp4"
                telemetry_path = results / f"{stem}.npz"
                with writer_factory(staging) as writer:
                    row, telemetry = run_trial(
                        trial, scene, policy, writer, max_steps=max_steps, observation_hash=observation_hash,
                    )
                if staging.stat().st_size == 0:
                    raise RuntimeError(f"Video encoder produced an empty file for {stem}")
                np.savez_compressed(telemetry_path, **telemetry)
                staging.rename(media)
                row.update(video=(Path("../..") / "videos" / media.name).as_posix(),
                           video_sha256=digest_file(media), telemetry=telemetry_path.name)
                episodes.write(json.dumps(row, allow_nan=False) + "\n")
                episodes.flush()
                rows.append(row)
                print(json.dumps({
                    "completed": len(rows), "planned": len(trials), "seed": row["seed"],
                    "steps": row["steps"], "success": row["success"], "lift_count": row["lift_count"],
                    "failure_stage": row["failure_stage"],
                }), flush=True)
    finally:
        scene.close()

    completed = len(rows)
    successes = sum(row["success"] for row in rows)
    summary = {
        "suite": "franka_three_object_tabletop",
        "checkpoint": checkpoint_id,
        "panel_sha256": panel_sha256,
        "protocol": {"max_steps": max_steps, "wait_steps": 0, "replan_steps": REPLAN_STEPS},
        "requested_episodes": len(trials),
        "completed_episodes": completed,
        "successes": successes,
        "success_rate": successes / completed,
        "task_failures": completed - successes,
        "skipped_episodes": len(trials) - completed,
        "episodes_with_grasp": sum(row["grasp_count"] > 0 for row in rows),
        "episodes_with_lift": sum(row["lift_count"] > 0 for row in rows),
        "objects_planned": 3 * len(trials),
        "objects_grasped": sum(row["grasp_count"] for row in rows),
        "objects_lifted": sum(row["lift_count"] for row in rows),
        "objects_settled": sum(row["settled_count"] for row in rows),
        "failure_stages": dict(Counter(row["failure_stage"] for row in rows if not row["success"])),
        "terminations": dict(Counter(row["termination"] for row in rows)),
        "video_count": completed,
    }
    partial_summary = results / "summary.partial.json"
    with partial_summary.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    partial_summary.rename(results / "summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-url", required=True)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()

    from tabletop_scene import TabletopEpisode, initial_observation_sha256

    panel = args.panel.read_bytes()
    summary = run_evaluation(
        json.loads(panel), TabletopEpisode, HttpPolicy(args.policy_url), args.output_dir,
        max_steps=args.max_steps, checkpoint_id=args.checkpoint_id, panel_sha256=sha256(panel).hexdigest(),
        observation_hash=initial_observation_sha256,
    )
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

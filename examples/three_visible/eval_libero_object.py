"""Roll out a policy on fixed LIBERO-Object tasks and initial states."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
import inspect
import json
from pathlib import Path

import numpy as np

from policy_http import HttpPolicy, load_policy, reset_policy


SUITE = "libero_object"
RESOLUTION = 256
VIDEO_FPS = 20
SETTLE_ACTION = [0.0] * 6 + [-1.0]


@dataclass(frozen=True)
class Protocol:
    trials: int = 20
    seed: int = 1000
    max_steps: int = 280
    wait_steps: int = 10
    replan_steps: int = 20


def state_vector(obs):
    # Same quaternion (x, y, z, w) to axis-angle convention as the upstream rollout.
    quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
    w = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(1.0 - w * w)
    rotation = np.zeros(3) if np.isclose(denominator, 0.0) else quat[:3] * (2.0 * np.arccos(w) / denominator)
    state = np.concatenate([obs["robot0_eef_pos"], rotation, obs["robot0_gripper_qpos"]]).astype(np.float32)
    if state.shape != (8,) or not np.all(np.isfinite(state)):
        raise ValueError(f"LIBERO observation must contain eight finite state values, received {state!r}")
    return state


def camera_pair(obs):
    return (
        np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
        np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
    )


def policy_actions(policy, obs, state, prompt, min_horizon):
    image, wrist_image = camera_pair(obs)
    response = policy.infer({
        "observation/image": image,
        "observation/wrist_image": wrist_image,
        "observation/state": state,
        "prompt": prompt,
    })
    actions = np.asarray(response["actions"], dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(f"policy actions must have shape (horizon, 7), received {actions.shape}")
    if len(actions) < min_horizon:
        raise ValueError(f"policy returned {len(actions)} actions, but replan interval requires at least {min_horizon}")
    if not np.all(np.isfinite(actions)):
        raise ValueError("policy returned non-finite actions")
    return actions


def roll_episode(env, policy, init_state, prompt, protocol, writer):
    env.reset()
    obs = env.set_init_state(init_state)
    reset_policy(policy)
    states = [state_vector(obs)]
    actions, rewards, queries = [], [], []
    success = False
    plan = None
    for step in range(protocol.wait_steps + protocol.max_steps):
        if writer is not None:
            writer.append_data(np.concatenate(camera_pair(obs), axis=1))
        settling = step < protocol.wait_steps
        if settling:
            action = SETTLE_ACTION
        else:
            index = (step - protocol.wait_steps) % protocol.replan_steps
            if index == 0:
                plan = policy_actions(policy, obs, states[-1], prompt, protocol.replan_steps)
                queries.append(step)
            action = plan[index].tolist()
        obs, reward, done, _ = env.step(action)
        states.append(state_vector(obs))
        actions.append(action)
        rewards.append(reward)
        # As in the upstream client, the settle actions are outside the policy trial.
        if not settling and done:
            success = True
            break
    if writer is not None:
        writer.append_data(np.concatenate(camera_pair(obs), axis=1))
    return success, {
        "states": np.asarray(states, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "policy_query_steps": np.asarray(queries, dtype=np.int32),
    }


def video_writer(path):
    import imageio.v2 as imageio

    return imageio.get_writer(path, fps=VIDEO_FPS, codec="libx264", pixelformat="yuv420p")


def run_evaluation(tasks, make_env, policy, output_dir, *, protocol=Protocol(), video=True, metadata=None):
    tasks = list(tasks)
    if not tasks or protocol.trials < 1 or protocol.max_steps < 1 or protocol.replan_steps < 1 or protocol.wait_steps < 0:
        raise ValueError("evaluation requires tasks, positive trials/max steps/replan, and nonnegative settle steps")
    for task_id, _, init_states in tasks:
        if len(init_states) < protocol.trials:
            raise ValueError(f"task {task_id} only has {len(init_states)} initial states for {protocol.trials} trials")

    output_dir.mkdir(parents=True)
    requested = len(tasks) * protocol.trials
    completed = successes = 0
    task_results = []
    np.random.seed(protocol.seed)
    with (output_dir / "episodes.jsonl").open("x", encoding="utf-8") as episodes:
        for task_id, task, init_states in tasks:
            env = make_env(task)
            task_successes = 0
            task_dir = output_dir / f"task_{task_id:02d}"
            task_dir.mkdir()
            try:
                env.seed(protocol.seed)
                for trial in range(protocol.trials):
                    path = task_dir / f"episode_{trial:03d}"
                    temp_video = path.with_suffix(".partial.mp4")
                    with (video_writer(temp_video) if video else nullcontext()) as writer:
                        success, trace = roll_episode(
                            env, policy, init_states[trial], str(task.language), protocol, writer,
                        )
                    media = None
                    if video:
                        media = path.with_suffix(".mp4")
                        if temp_video.stat().st_size == 0:
                            raise RuntimeError(f"video encoder produced an empty file: {temp_video}")
                        temp_video.replace(media)
                    telemetry = path.with_suffix(".npz")
                    np.savez_compressed(telemetry, **trace)
                    row = {
                        "task_id": task_id,
                        "task": task.name,
                        "instruction": task.language,
                        "trial": trial,
                        "initial_state_index": trial,
                        "success": success,
                        "steps": len(trace["actions"]) - protocol.wait_steps,
                        "reward": float(np.sum(trace["rewards"])),
                        "video": media.relative_to(output_dir).as_posix() if media is not None else None,
                        "telemetry": telemetry.relative_to(output_dir).as_posix(),
                    }
                    episodes.write(json.dumps(row, allow_nan=False) + "\n")
                    episodes.flush()
                    completed += 1
                    task_successes += int(success)
                successes += task_successes
                task_results.append({
                    "task_id": task_id,
                    "task": task.name,
                    "instruction": task.language,
                    "episodes": protocol.trials,
                    "successes": task_successes,
                    "success_rate": task_successes / protocol.trials,
                })
            finally:
                env.close()

    summary = {
        "suite": SUITE,
        "protocol": asdict(protocol),
        "requested_episodes": requested,
        "completed_episodes": completed,
        "successes": successes,
        "task_failures": completed - successes,
        "skipped_episodes": requested - completed,
        "success_rate": successes / completed,
        "tasks": task_results,
        "metadata": metadata or {},
    }
    summary_path = output_dir / "summary.json"
    temporary = summary_path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(summary_path)
    return summary


def load_init_states(suite, task_id):
    import torch

    load = torch.load
    if "weights_only" not in inspect.signature(load).parameters:
        return suite.get_task_init_states(task_id)
    # The benchmark's trusted bundled files contain NumPy objects, not just tensors.
    torch.load = partial(load, weights_only=False)
    try:
        return suite.get_task_init_states(task_id)
    finally:
        torch.load = load


def make_libero_env(task):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    return OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=RESOLUTION, camera_widths=RESOLUTION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--policy", help="Policy plugin factory as module:function")
    policy.add_argument("--policy-url", help="Loopback URL for a policy in a different virtual environment")
    parser.add_argument("--policy-config", type=Path)
    parser.add_argument("--checkpoint-id", help="Checkpoint identifier to record with results")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Run one trial of task 0")
    parser.add_argument("--no-video", action="store_true", help="Disable video for a smoke run")
    args = parser.parse_args()
    if args.policy_url and args.policy_config:
        parser.error("--policy-config applies to the process that loads --policy")
    if args.no_video and not args.smoke:
        parser.error("formal evaluation preserves every episode video")

    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[SUITE]()
    if suite.n_tasks != 10:
        raise RuntimeError(f"the official LIBERO-Object suite must have 10 tasks, found {suite.n_tasks}")
    task_ids = [0] if args.smoke else range(suite.n_tasks)
    tasks = [(task_id, suite.get_task(task_id), load_init_states(suite, task_id)) for task_id in task_ids]
    protocol = replace(Protocol(), trials=1) if args.smoke else Protocol()
    policy_instance = HttpPolicy(args.policy_url) if args.policy_url else load_policy(args.policy, args.policy_config)
    summary = run_evaluation(tasks, make_libero_env, policy_instance, args.output_dir,
                             protocol=protocol, video=not args.no_video,
                             metadata={"smoke": args.smoke, "checkpoint_id": args.checkpoint_id,
                                       "policy": args.policy, "policy_url": args.policy_url})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

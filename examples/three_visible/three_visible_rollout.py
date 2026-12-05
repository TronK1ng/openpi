"""Evaluate or collect policy rollouts for the three-visible Franka task."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from collect import FPS, camera_frames, encode_state, save_episode
from eval_libero_object import policy_actions, video_writer
from evaluate_tabletop import digest_file, validate_trials
from policy_http import HttpPolicy, reset_policy
from tabletop_scene import initial_observation_sha256


SUITE = 'franka_three_visible_tabletop'
MAX_STEPS = 650
REPLAN_STEPS = 20


def run_trial(trial, scene, policy, writer, *, max_steps, save_training_data=False):
    np.random.seed(trial['seed'])
    observation = scene.reset(trial['seed'], trial['order'])
    reset_policy(policy)
    instruction = scene.instruction
    initial_hash = initial_observation_sha256(observation)
    initial_geometry = scene.initial_geometry()
    states = [encode_state(observation)]
    actions, queries = [], []
    clipped_components = 0
    termination = 'step_limit'

    for step in range(max_steps):
        writer.append_data(np.concatenate(camera_frames(observation), axis=1))
        plan_index = step % REPLAN_STEPS
        if plan_index == 0:
            state = states[-1]
            if state.shape != (8,) or not np.isfinite(state).all():
                raise ValueError('Expected eight finite state values')
            plan = policy_actions(policy, observation, state, instruction, REPLAN_STEPS)
            queries.append(step)
        proposed = plan[plan_index]
        action = np.clip(proposed, -1.0, 1.0)
        clipped_components += int(np.count_nonzero(proposed != action))
        observation = scene.advance_native(action.copy(), capture=save_training_data)
        actions.append(action)
        states.append(encode_state(observation))
        outcome = scene.outcome()
        if outcome['success']:
            termination = 'success'
            break
        if outcome.get('order_violation') is not None:
            termination = 'order_violation'
            break
        if outcome['escaped']:
            termination = 'escaped'
            break

    writer.append_data(np.concatenate(camera_frames(observation), axis=1))
    if outcome['ticks'] != len(actions):
        raise ValueError('Scene clock and executed action count differ')
    state_array = np.asarray(states, dtype=np.float32)
    if state_array.shape != (len(actions) + 1, 8) or not np.isfinite(state_array).all():
        raise ValueError('Invalid state trace')
    row = {
        **trial, **outcome, 'instruction': instruction, 'steps': len(actions),
        'termination': termination, 'initial_observation_sha256': initial_hash,
        'initial_geometry': initial_geometry, 'clipped_action_components': clipped_components,
    }
    trace = {
        'states': state_array, 'actions': np.asarray(actions, dtype=np.float32),
        'policy_query_steps': np.asarray(queries, dtype=np.int32),
    }
    return row, trace


def save_training_episode(raw, scene, row, trace, checkpoint_id):
    if not np.array_equal(scene.states, trace['states'][:-1]):
        raise ValueError(f'Captured observations differ from the trace for seed {row["seed"]}')
    if not np.array_equal(scene.actions, trace['actions']):
        raise ValueError(f'Captured actions differ from the trace for seed {row["seed"]}')
    audit = {
        **row, 'frames': row['steps'], 'fps': FPS, 'object_order': row['order'],
        'source': 'policy_rollout', 'checkpoint_id': checkpoint_id, 'is_success': row['success'],
    }
    save_episode(raw, audit, scene.states, scene.actions, scene.videos)


def run_evaluation(
    trials, make_scene, policy, output_dir, *, max_steps, checkpoint_id, panel_sha256,
    save_training_data=False, writer_factory=video_writer,
):
    validate_trials(trials)
    if max_steps < 1:
        raise ValueError('max_steps must be positive')
    output_dir.mkdir(parents=True, exist_ok=False)
    results = output_dir / 'results' / 'rollout'
    videos = output_dir / 'videos'
    raw = output_dir / 'raw'
    results.mkdir(parents=True)
    videos.mkdir()
    if save_training_data:
        raw.mkdir()

    scene = make_scene()
    rows = []
    try:
        with (results / 'episodes.jsonl').open('x', encoding='utf-8') as episodes:
            for trial in trials:
                stem = f'episode_{trial["trial_index"]:03d}'
                staging = videos / f'{stem}.partial.mp4'
                media = videos / f'{stem}.mp4'
                telemetry = results / f'{stem}.npz'
                with writer_factory(staging) as writer:
                    row, trace = run_trial(trial, scene, policy, writer, max_steps=max_steps,
                                           save_training_data=save_training_data)
                if staging.stat().st_size == 0:
                    raise RuntimeError(f'Video encoder produced an empty file for {stem}')
                if save_training_data:
                    save_training_episode(raw, scene, row, trace, checkpoint_id)
                np.savez_compressed(telemetry, **trace)
                staging.rename(media)
                row.update(video=f'../../videos/{media.name}', video_sha256=digest_file(media),
                           telemetry=telemetry.name)
                episodes.write(json.dumps(row, allow_nan=False) + '\n')
                episodes.flush()
                rows.append(row)
                print(json.dumps({
                    'completed': len(rows), 'planned': len(trials), 'seed': row['seed'],
                    'steps': row['steps'], 'success': row['success'], 'lift_count': row['lift_count'],
                    'failure_stage': row['failure_stage'], 'termination': row['termination'],
                }), flush=True)
    finally:
        scene.close()

    completed = len(rows)
    successes = sum(row['success'] for row in rows)
    summary = {
        'suite': SUITE, 'checkpoint': checkpoint_id, 'panel_sha256': panel_sha256,
        'protocol': {'max_steps': max_steps, 'wait_steps': 0, 'replan_steps': REPLAN_STEPS},
        'requested_episodes': len(trials), 'completed_episodes': completed, 'successes': successes,
        'success_rate': successes / completed, 'task_failures': completed - successes,
        'skipped_episodes': len(trials) - completed,
        'episodes_with_grasp': sum(row['grasp_count'] > 0 for row in rows),
        'episodes_with_lift': sum(row['lift_count'] > 0 for row in rows),
        'objects_planned': 3 * len(trials),
        'objects_grasped': sum(row['grasp_count'] for row in rows),
        'objects_lifted': sum(row['lift_count'] for row in rows),
        'objects_settled': sum(row['settled_count'] for row in rows),
        'failure_stages': dict(Counter(row['failure_stage'] for row in rows if not row['success'])),
        'terminations': dict(Counter(row['termination'] for row in rows)),
        'clipped_action_components': sum(row['clipped_action_components'] for row in rows),
        'video_count': completed, 'training_episode_count': completed if save_training_data else 0,
    }
    partial = results / 'summary.partial.json'
    with partial.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    partial.rename(results / 'summary.json')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-url', required=True)
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--checkpoint-id', required=True)
    parser.add_argument('--save-training-data', action='store_true')
    parser.add_argument('--max-steps', type=int, default=MAX_STEPS)
    args = parser.parse_args()

    from three_visible_scene import ThreeVisibleScene

    panel = args.panel.read_bytes()
    summary = run_evaluation(json.loads(panel), ThreeVisibleScene, HttpPolicy(args.policy_url), args.output_dir,
                             max_steps=args.max_steps, checkpoint_id=args.checkpoint_id,
                             panel_sha256=sha256(panel).hexdigest(), save_training_data=args.save_training_data)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()

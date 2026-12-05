"""Assemble fixed expert demonstrations and all autonomous Franka rollouts.

Inputs are the raw/seed_* directories produced by collect.save_episode. This
entry point uses the original pack.py to write the native LeRobot v2.1 view and
hard-link both videos. The frame sidecar follows the written parquet keys.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random

import numpy as np
import pyarrow.parquet as pq

import pack


TERMINATIONS = {'success', 'escaped', 'order_violation', 'step_limit'}
FRAME_KEYS = ('episode_index', 'frame_index', 'task_index')


@dataclass(frozen=True)
class Experience:
    episode: pack.Episode
    is_demo: bool
    termination: str

    @property
    def success(self):
        return self.termination == 'success'


def read_raw(raw, *, is_demo):
    if not raw.is_dir():
        raise FileNotFoundError(raw)
    records = []
    for folder in raw.glob('seed_*'):
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f'Expected a raw episode directory: {folder}')
        audit = json.loads((folder / 'episode.json').read_text(encoding='utf-8'))
        seed, length, order = audit['seed'], audit['frames'], audit['object_order']
        success, prompt = audit['success'], audit['instruction']
        if (type(seed) is not int or seed < 0 or folder.name != f'seed_{seed}' or
                type(length) is not int or length < 1 or audit['fps'] != pack.FPS or
                not isinstance(order, list) or len(order) != 3 or any(not isinstance(name, str) for name in order) or
                len(set(order)) != 3 or not isinstance(prompt, str) or not prompt.strip() or type(success) is not bool):
            raise ValueError(f'Invalid collection metadata: {folder}')
        if 'is_success' in audit and audit['is_success'] is not success:
            raise ValueError(f'is_success and success disagree: {folder}')
        termination = audit.get('termination', 'success' if is_demo else None)
        if termination not in TERMINATIONS or success != (termination == 'success'):
            raise ValueError(f'Termination and success disagree: {folder} ({termination!r})')
        if is_demo and (not success or audit.get('source') == 'policy_rollout'):
            raise ValueError(f'Expert inventory contains a non-demonstration: {folder}')
        if not is_demo and (audit.get('source', 'policy_rollout') != 'policy_rollout' or
                            audit.get('steps', length) != length or audit.get('ticks', length) != length):
            raise ValueError(f'Invalid autonomous rollout source or frame count: {folder}')
        if np.any(audit.get('intervention', False)):
            raise ValueError(f'Unexpected intervention in autonomous/expert input: {folder}')
        records.append(Experience(pack.Episode(folder, audit), is_demo, termination))
    if not records:
        raise ValueError(f'No saved episodes found in {raw}')
    return sorted(records, key=lambda record: record.episode.seed)


def rollout_horizon(rollout_raw, rollouts, max_steps):
    catalogue = rollout_raw.parent / 'results' / 'rollout'
    summary_path = catalogue / 'summary.json'
    ledger_path = catalogue / 'episodes.jsonl'
    if not summary_path.exists() and not ledger_path.exists():
        return 650 if max_steps is None else max_steps
    if not (summary_path.is_file() and ledger_path.is_file()):
        raise ValueError(f'Rollout collection is incomplete: {catalogue}')

    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in ledger_path.read_text(encoding='utf-8').splitlines()]
    count = len(rollouts)
    successes = sum(record.success for record in rollouts)
    if (any(summary[key] != count for key in ('requested_episodes', 'completed_episodes', 'training_episode_count')) or
            summary['skipped_episodes'] != 0 or summary['successes'] != successes or
            summary['task_failures'] != count - successes or len(rows) != count):
        raise ValueError('Rollout completion counts do not match the complete raw inventory')
    recorded = {row['seed']: (row['steps'], row['termination'], row['success']) for row in rows}
    materialized = {item.episode.seed: (item.episode.audit['frames'], item.termination, item.success) for item in rollouts}
    if recorded != materialized:
        raise ValueError('Rollout ledger and raw episodes disagree on seeds, outcomes or lengths')
    recorded_horizon = summary['protocol']['max_steps']
    if max_steps is not None and max_steps != recorded_horizon:
        raise ValueError('Requested rollout max-steps differs from the recorded collection protocol')
    return recorded_horizon


def _inspect_inputs(records):
    payloads = {}
    for record in records:
        episode = record.episode
        with np.load(episode.folder / 'trajectory.npz', allow_pickle=False) as trajectory:
            if 'intervention' in trajectory and np.any(trajectory['intervention']):
                raise ValueError(f'Unexpected intervention in {episode.folder}/trajectory.npz')
        payloads[episode.seed] = pack.read_trajectory(episode)
        for camera in pack.CAMERAS:
            video = episode.folder / f'{camera}.mp4'
            if not video.is_file() or video.is_symlink() or video.stat().st_size == 0:
                raise ValueError(f'Invalid raw episode video: {video}')
            pack.probe_video(video, episode.audit['frames'])
    return payloads


def _write_sidecar(dataset, output, records):
    task_rows = (dataset / 'meta' / 'tasks.jsonl').read_text(encoding='utf-8').splitlines()
    tasks = {row['task']: row['task_index'] for row in map(json.loads, task_rows)}
    columns = {key: [] for key in (*FRAME_KEYS, 'is_success', 'terminated', 'truncated', 'intervention', 'is_demo')}
    provenance = []
    for index, record in enumerate(records):
        episode = record.episode
        count, prompt = (episode.audit[key] for key in ('frames', 'instruction'))
        task_index = tasks[prompt]
        parquet = dataset / pack.DATA_PATH.format(episode_chunk=0, episode_index=index)
        table = pq.read_table(parquet, columns=list(FRAME_KEYS))
        keys = {key: table[key].to_numpy() for key in FRAME_KEYS}
        if (table.num_rows != count or not np.all(keys['episode_index'] == index) or
                not np.all(keys['task_index'] == task_index) or not np.array_equal(keys['frame_index'], np.arange(count))):
            raise ValueError(f'Packed episode rows disagree with raw metadata: {parquet}')
        for key in FRAME_KEYS:
            columns[key].append(keys[key])
        for camera in pack.CAMERAS:
            linked = dataset / pack.VIDEO_PATH.format(episode_chunk=0, video_key=pack.video_key(camera), episode_index=index)
            if linked.is_symlink() or not linked.samefile(episode.folder / f'{camera}.mp4'):
                raise ValueError(f'Packed video is not a hard link: {linked}')

        truncated = np.zeros(count, dtype=bool)
        terminated = np.zeros(count, dtype=bool)
        truncated[-1] = record.termination == 'step_limit'
        terminated[-1] = not truncated[-1]
        columns['is_success'].append(np.full(count, record.success, dtype=bool))
        columns['terminated'].append(terminated)
        columns['truncated'].append(truncated)
        columns['intervention'].append(np.zeros(count, dtype=bool))
        columns['is_demo'].append(np.full(count, record.is_demo, dtype=bool))
        provenance.append(dict(episode_index=index, task_index=task_index, seed=episode.seed, frames=count,
                               is_demo=record.is_demo, success=record.success, termination=record.termination,
                               source_episode=str(episode.folder), checkpoint_id=episode.audit.get('checkpoint_id')))
    with (output / 'frames.npz').open('xb') as stream:
        np.savez_compressed(stream, **{key: np.concatenate(values) for key, values in columns.items()})
    pack.write_jsonl(output / 'episodes.jsonl', provenance)
    return sum(row['frames'] for row in provenance)


def assemble(demo_raw, rollout_raw, output, *, demo_count=60, split_seed=7304, max_steps=None):
    demo_raw, rollout_raw, output = (Path(path).resolve() for path in (demo_raw, rollout_raw, output))
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(demo_raw) or output.is_relative_to(rollout_raw):
        raise ValueError('Output must be outside both raw input directories')
    demos = read_raw(demo_raw, is_demo=True)
    rollouts = read_raw(rollout_raw, is_demo=False)
    if not 1 <= demo_count <= len(demos):
        raise ValueError(f'Demo count {demo_count} is outside the inventory of {len(demos)} episodes')
    shared_seeds = {record.episode.seed for record in demos} & {record.episode.seed for record in rollouts}
    if shared_seeds:
        raise ValueError(f'Expert and rollout sets share seeds: {sorted(shared_seeds)[:10]}')
    max_steps = rollout_horizon(rollout_raw, rollouts, max_steps)
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError('The rollout horizon must be a positive integer')
    for record in rollouts:
        frames = record.episode.audit['frames']
        if frames > max_steps or (record.termination == 'step_limit' and frames != max_steps):
            raise ValueError(f'{record.termination} episode {record.episode.seed} has {frames} frames for horizon {max_steps}')

    random.Random(split_seed).shuffle(demos)
    records = demos[:demo_count] + rollouts
    if len(records) > 1000:
        raise ValueError('The existing LeRobot packer accepts at most 1000 episodes in its single chunk')
    payloads = _inspect_inputs(records)
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / 'dataset'
    frames = pack.make_dataset(dataset, 'openpi', [record.episode for record in records], payloads, None)
    sidecar_frames = _write_sidecar(dataset, output, records)
    if frames != sidecar_frames:
        raise ValueError('Packed and sidecar frame counts disagree')

    rollout_successes = sum(record.success for record in rollouts)
    summary = dict(dataset=str(dataset), frames_npz=str(output / 'frames.npz'),
                   episode_provenance=str(output / 'episodes.jsonl'), demo_raw=str(demo_raw), rollout_raw=str(rollout_raw),
                   episodes=len(records), frames=frames, videos=2 * len(records), fps=pack.FPS, split_seed=split_seed,
                   demonstrations_available=len(demos), demonstrations_selected=demo_count,
                   rollout_episodes=len(rollouts), rollout_successes=rollout_successes,
                   rollout_failures=len(rollouts) - rollout_successes,
                   successes=demo_count + rollout_successes, failures=len(rollouts) - rollout_successes,
                   rollout_terminations=dict(Counter(record.termination for record in rollouts)),
                   rollout_max_steps=max_steps, intervention_frames=0)
    with (output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo-raw', type=Path, required=True)
    parser.add_argument('--rollout-raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new directory for dataset, frames, and provenance')
    parser.add_argument('--demo-count', type=int, default=60)
    parser.add_argument('--split-seed', type=int, default=7304)
    parser.add_argument('--max-steps', type=int, help='defaults to rollout summary protocol, or 650 without a summary')
    args = parser.parse_args()
    result = assemble(args.demo_raw, args.rollout_raw, args.output, demo_count=args.demo_count,
                      split_seed=args.split_seed, max_steps=args.max_steps)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()

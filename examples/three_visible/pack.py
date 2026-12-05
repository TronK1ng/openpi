"""Materialize paired LeRobot v2.1 views of the same expert episodes."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


SIZES = (20, 40, 80, 100, 200)
FPS = 20
IMAGE_SIZE = 256
CAMERAS = ('image', 'wrist_image')
DATA_PATH = 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'
VIDEO_PATH = 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'
EVENTS = ('spawn_tick', 'grasp_tick', 'lift_tick', 'release_tick', 'settled_tick')


@dataclass(frozen=True)
class Episode:
    folder: Path
    audit: dict

    @property
    def seed(self):
        return self.audit['seed']


def validate_audit(audit):
    event_ticks = [obj[event] for obj in audit['objects'] for event in EVENTS]
    if (audit['success'] is not True or audit['fps'] != FPS or audit['frames'] < 20
            or not audit['instruction'].strip() or len(set(audit['object_order'])) != 3
            or len(audit['object_order']) != 3 or len(event_ticks) != 15
            or any(not isinstance(tick, int) for tick in event_ticks)
            or any(a >= b for a, b in zip(event_ticks, event_ticks[1:]))):
        raise ValueError(f'Invalid triple-object audit for seed {audit["seed"]}')


def ordered_episodes(episodes, count, split_seed):
    episodes = sorted(episodes, key=lambda ep: ep.seed)
    if len(episodes) != count or len({ep.seed for ep in episodes}) != count:
        raise ValueError(f'Expected exactly {count} episodes with unique seeds')
    objects = {obj for ep in episodes for obj in ep.audit['object_order']}
    if count >= 20 and len(objects) != 5:
        raise ValueError(f'Expected five source objects, got {sorted(objects)}')
    random.Random(split_seed).shuffle(episodes)
    return episodes


def encode_action(raw, model):
    action = raw.copy()
    if model == 'gr00t':
        action[:, 6] = (1 - action[:, 6]) / 2
    return action


def read_trajectory(episode):
    with np.load(episode.folder / 'trajectory.npz', allow_pickle=False) as values:
        state = values['state']
        action = values['action']
        frames = values['frame_index']
    expected = episode.audit['frames']
    if (state.shape != (expected, 8) or action.shape != (expected, 7)
            or not np.array_equal(frames, np.arange(expected))
            or not np.isfinite(state).all() or not np.isfinite(action).all()
            or np.max(np.abs(action)) > 1.00001):
        raise ValueError(f'Invalid trajectory for seed {episode.seed}')
    return state.astype(np.float32), action.astype(np.float32)


def probe_video(path, frames):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context
        details = (codec.width, codec.height, codec.name, codec.pix_fmt, stream.average_rate, stream.frames)
        if details != (IMAGE_SIZE, IMAGE_SIZE, 'h264', 'yuv420p', FPS, frames):
            raise ValueError(f'Video does not match the common image and timing format: {path}: {details}')


def array_stats(arr):
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr[:, None]
    return dict(min=arr.min(axis=0).tolist(), max=arr.max(axis=0).tolist(),
                mean=arr.mean(axis=0).tolist(), std=arr.std(axis=0).tolist(), count=[len(arr)])


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8') as file:
        for row in rows:
            file.write(json.dumps(row) + '\n')


def video_key(camera):
    return f'observation.images.{camera}'


def make_features():
    features = {name: {'dtype': 'int64', 'shape': [1], 'names': None}
                for name in ('task_index', 'episode_index', 'frame_index', 'index')}
    for name, size in (('observation.state', 8), ('action', 7), ('timestamp', 1)):
        features[name] = {'dtype': 'float32', 'shape': [size], 'names': None}
    for camera in CAMERAS:
        features[video_key(camera)] = {'dtype': 'video', 'shape': [IMAGE_SIZE, IMAGE_SIZE, 3],
                                     'names': ['height', 'width', 'channels'], 'info': {
            'video.fps': FPS, 'video.height': IMAGE_SIZE, 'video.width': IMAGE_SIZE,
            'video.channels': 3, 'video.codec': 'h264', 'video.pix_fmt': 'yuv420p',
            'video.is_depth_map': False, 'has_audio': False,
        }}
    return features


def make_dataset(root, model, episodes, payloads, modality):
    meta = root / 'meta'
    meta.mkdir(parents=True, exist_ok=False)
    instructions = sorted({ep.audit['instruction'] for ep in episodes})
    task_index = {prompt: i for i, prompt in enumerate(instructions)}
    episode_rows, stats_rows = [], []
    total = 0
    for index, ep in enumerate(episodes):
        state, raw = payloads[ep.seed]
        action = encode_action(raw, model)
        prompt = ep.audit['instruction']
        frames = len(state)
        columns = {
            'observation.state': state, 'action': action,
            'episode_index': np.full(frames, index, dtype=np.int64),
            'task_index': np.full(frames, task_index[prompt], dtype=np.int64),
            'frame_index': np.arange(frames, dtype=np.int64),
            'timestamp': np.arange(frames, dtype=np.float32) / FPS,
            'index': np.arange(total, total + frames, dtype=np.int64),
        }
        arrays = {key: pa.FixedSizeListArray.from_arrays(pa.array(array.ravel()), array.shape[1])
                  if array.ndim == 2 else pa.array(array) for key, array in columns.items()}
        data_path = root / DATA_PATH.format(episode_chunk=0, episode_index=index)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(arrays), data_path)
        for camera in CAMERAS:
            target = root / VIDEO_PATH.format(episode_chunk=0, video_key=video_key(camera), episode_index=index)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(ep.folder / f'{camera}.mp4', target)
        episode_rows.append(dict(episode_index=index, tasks=[prompt], length=frames))
        stats_rows.append(dict(episode_index=index, stats={key: array_stats(arr) for key, arr in columns.items()}))
        total += frames
    n = len(episodes)
    write_json(meta / 'info.json', dict(codebase_version='v2.1', robot_type='libero_panda', fps=FPS,
               total_episodes=n, total_frames=total, total_tasks=len(instructions), total_videos=n * len(CAMERAS),
               total_chunks=1, chunks_size=1000, splits={'train': f'0:{n}'}, data_path=DATA_PATH,
               video_path=VIDEO_PATH, features=make_features()))
    write_jsonl(meta / 'episodes.jsonl', episode_rows)
    write_jsonl(meta / 'episodes_stats.jsonl', stats_rows)
    write_jsonl(meta / 'tasks.jsonl', [dict(task_index=i, task=prompt) for i, prompt in enumerate(instructions)])
    if model == 'gr00t':
        write_json(meta / 'modality.json', modality)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gr00t-modality', type=Path, required=True)
    parser.add_argument('--split-seed', type=int, default=7304)
    parser.add_argument('--expected-episodes', type=int, default=200)
    parser.add_argument('--sizes', type=int, nargs='+', default=SIZES)
    args = parser.parse_args()
    if sorted(set(args.sizes)) != list(args.sizes) or not 1 <= args.sizes[0] <= args.sizes[-1] <= args.expected_episodes:
        parser.error('sizes must be unique, ascending and within the accepted episode count')
    episodes = []
    for folder in sorted(args.raw.glob('seed_*')):
        if not folder.is_dir():
            continue
        audit = json.loads((folder / 'episode.json').read_text(encoding='utf-8'))
        validate_audit(audit)
        episodes.append(Episode(folder, audit))
    ordered = ordered_episodes(episodes, args.expected_episodes, args.split_seed)
    payloads = {}
    for episode in ordered:
        payloads[episode.seed] = read_trajectory(episode)
        for camera in CAMERAS:
            probe_video(episode.folder / f'{camera}.mp4', episode.audit['frames'])
    modality = json.loads(args.gr00t_modality.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=False)
    splits = {}
    for size in args.sizes:
        split = f'n{size:03d}'
        subset = ordered[:size]
        pairs = {model: make_dataset(args.output / model / split, model, subset, payloads, modality)
                 for model in ('gr00t', 'openpi')}
        assert pairs['gr00t'] == pairs['openpi']
        splits[split] = {'frames': pairs['gr00t'], 'seeds': [ep.seed for ep in subset],
                         'object_orders': [ep.audit['object_order'] for ep in subset]}
    write_json(args.output / 'manifest.json', dict(source=str(args.raw.resolve()), split_seed=args.split_seed,
               episodes=len(ordered), fps=FPS, splits=splits))


if __name__ == '__main__':
    main()

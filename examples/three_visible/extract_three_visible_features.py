"""Extract OpenPI prefix features from synchronized LeRobot v2.1 video and state."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np


def read_jsonl(path):
    with path.open(encoding='utf-8') as fp:
        return [json.loads(row) for row in fp]


def episode_observations(dataset, info, tasks, episode, stride):
    import av
    import pyarrow.parquet as pq

    index = episode['episode_index']
    chunk = index // info['chunks_size']
    path = dataset / info['data_path'].format(episode_chunk=chunk, episode_index=index)
    state_table = pq.read_table(path, columns=['observation.state', 'task_index', 'frame_index'])
    states = state_table['observation.state'].to_pylist()
    prompts = state_table['task_index'].to_pylist()
    frames = state_table['frame_index'].to_pylist()
    length = episode['length']
    if frames != list(range(length)):
        raise ValueError(f'Episode {index} does not have contiguous frames')
    cameras = ('image', 'wrist_image')
    with ExitStack() as stack:
        video_paths = [dataset / info['video_path'].format(episode_chunk=chunk, episode_index=index,
                                                           video_key=f'observation.images.{camera}') for camera in cameras]
        streams = [stack.enter_context(av.open(str(path))).decode(video=0) for path in video_paths]
        for step, front, wrist, state, task_index in zip(frames, *streams, states, prompts, strict=True):
            if step % stride != 0:
                continue
            yield (index, step, {'observation/image': front.to_ndarray(format='rgb24'),
                                 'observation/wrist_image': wrist.to_ndarray(format='rgb24'),
                                 'observation/state': np.asarray(state, dtype=np.float32),
                                 'prompt': tasks[task_index]})


def write_feature_file(path, data):
    with path.open('xb') as fp:
        np.savez(fp, **data)


def extract(args):
    from openpi_feature_service import OpenPIFeaturePolicy
    from policy_http import load_policy

    info = json.loads((args.dataset / 'meta/info.json').read_text())
    episodes = read_jsonl(args.dataset / 'meta/episodes.jsonl')
    tasks = {row['task_index']: row['task'] for row in read_jsonl(args.dataset / 'meta/tasks.jsonl')}
    if len(episodes) != info['total_episodes'] or sum(ep['length'] for ep in episodes) != info['total_frames']:
        raise ValueError('LeRobot episode manifest does not match dataset totals')
    pooled = args.mode == 'pooled'
    if pooled and args.stride != 1:
        raise ValueError('RECAP pooled features must cover every training frame')
    args.output.mkdir(parents=True, exist_ok=False)
    policy = OpenPIFeaturePolicy(load_policy('openpi_policy:make_policy', args.policy_config), args.seed)
    pending = []
    output_parts = []
    keys = ('episode_index', 'frame_index', 'proprio', 'features') if pooled else (
        'episode_index', 'frame_index', 'proprio', 'prefix', 'mask')
    shard_paths = []
    count = 0

    def forward_batch():
        num = len(pending)
        obs = [entry[2] for entry in pending]
        obs += [obs[-1]] * (args.batch_size - num)
        features = policy.features_batch(obs, pooled=pooled)
        part = {key: array[:num] for key, array in features.items()}
        part['episode_index'] = np.array([entry[0] for entry in pending], dtype=np.int64)
        part['frame_index'] = np.array([entry[1] for entry in pending], dtype=np.int64)
        if not all(np.isfinite(part[key]).all() for key in keys):
            raise RuntimeError('Non-finite data returned from the OpenPI feature pass')
        pending.clear()
        return part

    def flush(shard_index):
        data = {key: np.concatenate([part[key] for part in output_parts]) for key in keys}
        path = args.output / ('features.npz' if pooled else f'prefix_{shard_index:04d}.npz')
        write_feature_file(path, data)
        shard_paths.append(path.name)
        output_parts.clear()

    for episode in episodes:
        for sample in episode_observations(args.dataset, info, tasks, episode, args.stride):
            pending.append(sample)
            if len(pending) == args.batch_size:
                output_parts.append(forward_batch())
                count += args.batch_size
                if not pooled and len(output_parts) >= args.batches_per_shard:
                    flush(len(shard_paths))
        print(json.dumps({'episode': episode['episode_index'], 'features': count}), flush=True)
    if pending:
        count += len(pending)
        output_parts.append(forward_batch())
    if output_parts:
        flush(len(shard_paths))
    expected = sum((episode['length'] + args.stride - 1) // args.stride for episode in episodes)
    if count != expected:
        raise RuntimeError(f'Expected exactly {expected} feature rows, extracted {count}')
    with (args.output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump({'frames': count, 'episodes': len(episodes), 'mode': args.mode,
                   'stride': args.stride, 'files': shard_paths}, stream, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--policy-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('pooled', 'tokens'), required=True)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--batches-per-shard', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.stride, args.batch_size, args.batches_per_shard) < 1:
        parser.error('Stride and batching options must be positive')
    extract(args)


if __name__ == '__main__':
    main()

"""Generate disjoint three-object panels and materialize validated expert data."""

import argparse
import json
from pathlib import Path

from collect import FPS, TRIPLES, append_attempt, save_episode


SEED_BASES = {'train': 8040000, 'development': 8140000, 'evaluation': 8240000}
MAX_STEPS = 650
PLACEMENT_EVENTS = ('grasp_tick', 'lift_tick', 'release_tick', 'settled_tick')


def build_trials(split, count):
    if not 1 <= count < 100000:
        raise ValueError('Panel size must be between 1 and 99999')
    start = SEED_BASES[split]
    return [dict(trial_index=i, seed=start+i, order=list(TRIPLES[i % len(TRIPLES)]))
            for i in range(count)]


def validate_expert(audit):
    objects = audit['objects']
    names = [obj['name'] for obj in objects]
    if (audit['success'] is not True or len(names) != 3 or len(set(names)) != 3
            or names != audit['object_order'] or audit['fps'] != FPS
            or not 20 <= audit['frames'] <= MAX_STEPS or not audit['instruction'].strip()
            or any(obj.get('spawn_tick') != 0 or obj.get('inside_at_end') is not True for obj in objects)):
        raise ValueError('Expert episode violates the three-visible scene contract')
    ticks = [obj.get(event) for obj in objects for event in PLACEMENT_EVENTS]
    if (any(type(tick) is not int or not 0 < tick <= audit['frames'] for tick in ticks)
            or any(left >= right for left, right in zip(ticks, ticks[1:]))):
        raise ValueError('Expected all twelve grasp, lift, release and settled events in order')


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as fp:
        json.dump(payload, fp, indent=2, allow_nan=False)
        fp.write('\n')


def expert_preflight(run, trials):
    from functools import partial
    from unittest.mock import patch

    import libero_scene
    from libero.libero.envs.env_wrapper import ControlEnv
    from three_visible_scene import Scene

    class HeadlessScene(Scene):
        def advance_native(self, action, *, capture=False):
            return super().advance_native(action, capture=False)

    backend = partial(ControlEnv, has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    with patch.object(libero_scene, 'OffScreenRenderEnv', backend):
        scene = HeadlessScene()
    rows = []
    try:
        for trial in trials:
            try:
                audit, *_ = scene.collect(trial['seed'], trial['order'])
                validate_expert(audit)
            except (libero_scene.ExpertFailure, ValueError) as exc:
                rows.append(trial | {'success': False, 'reason': str(exc), 'steps': scene.tick})
            else:
                rows.append(trial | {'success': True, 'steps': audit['frames'], 'objects': audit['objects']})
            result = rows[-1]
            print(json.dumps({key: value for key, value in result.items() if key != 'objects'}), flush=True)
    finally:
        scene.close()
    passes = sum(row['success'] for row in rows)
    write_json(run / 'results/expert_positive_control.json', {'trials': len(trials), 'expert_passes': passes,
                                                              'episodes': rows})
    if passes != len(trials):
        raise SystemExit(f'Expert pass count {passes}/{len(trials)}')


def collect_expert(run, target, candidates):
    from collections import Counter

    from libero_scene import ExpertFailure
    from pack import Episode, make_dataset, probe_video, read_trajectory
    from three_visible_scene import Scene

    raw = run / 'raw'
    raw.mkdir(exist_ok=False)
    attempts = run / 'results/attempts.jsonl'
    attempts.parent.mkdir(exist_ok=True)
    quotas = Counter(tuple(trial['order']) for trial in build_trials('train', target))
    counts = Counter()
    episodes = []
    attempted = 0
    scene = Scene()
    try:
        for trial in build_trials('train', candidates):
            order = tuple(trial['order'])
            if counts[order] >= quotas[order]:
                continue
            seed = trial['seed']
            attempted += 1
            try:
                audit, states, actions, videos = scene.collect(seed, order)
                validate_expert(audit)
            except (ExpertFailure, ValueError) as exc:
                append_attempt(attempts, trial | {'success': False, 'reason': str(exc), 'steps': scene.tick})
                continue
            save_episode(raw, audit, states, actions, videos)
            episodes.append(Episode(raw / f'seed_{seed}', audit))
            counts[order] += 1
            append_attempt(attempts, trial | {'success': True, 'steps': audit['frames']})
            if len(episodes) == target:
                break
    finally:
        scene.close()
    write_json(run / 'results/collection.json', {'requested': target, 'attempted': attempted,
                                                'accepted': len(episodes), 'failed': attempted-len(episodes),
                                                'fps': FPS, 'orders': len(counts)})
    if len(episodes) != target:
        raise SystemExit(f'Collected {len(episodes)}/{target} demonstrations')
    payloads = {}
    for ep in episodes:
        for camera in ('image', 'wrist_image'):
            probe_video(ep.folder / f'{camera}.mp4', ep.audit['frames'])
        payloads[ep.seed] = read_trajectory(ep)
    dataset = run / 'dataset'
    frames = make_dataset(dataset, 'openpi', episodes, payloads, None)
    write_json(run / 'results/dataset.json', {'dataset': str(dataset), 'frames': frames,
                                             'episodes': len(episodes), 'seeds': [ep.seed for ep in episodes]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'collect'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--episodes', type=int, required=True)
    parser.add_argument('--candidates', type=int, default=600)
    parser.add_argument('--split', choices=('development', 'evaluation'), default='development')
    args = parser.parse_args()
    if args.mode == 'preflight':
        trials = build_trials(args.split, args.episodes)
        write_json(args.run / 'configs/panel.json', trials)
        expert_preflight(args.run, trials)
    else:
        if args.candidates < args.episodes:
            parser.error('--candidates must cover the requested demonstrations')
        collect_expert(args.run, args.episodes, args.candidates)


if __name__ == '__main__':
    main()

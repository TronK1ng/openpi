"""Held-out same-scene diagnostics using the frozen Franka collection contract."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from collect import EVENTS, OBJECTS, camera_frames, encode_state


PANEL_SEED_START = 202612040
EXPECTED_COLLECTION_SIZE = 200


def _fixed_panel(collection_seeds):
    # The two cyclic groups give all ten unordered triples. Each object appears
    # twice in each sequence position, including as the first visible target.
    orders = [
        [OBJECTS[(start + offset) % len(OBJECTS)] for offset in offsets]
        for offsets in ((0, 1, 2), (0, 2, 4))
        for start in range(len(OBJECTS))
    ]
    panel = [
        {'trial_index': index, 'seed': PANEL_SEED_START + index, 'order': order}
        for index, order in enumerate(orders)
    ]
    overlap = sorted(collection_seeds.intersection(trial['seed'] for trial in panel))
    if overlap:
        raise ValueError(f'Held-out panel seeds overlap the frozen collection: {overlap}')
    return panel


def build_panel(collection_root: Path):
    """Verify the fixed trial seeds against accepted and attempted collection seeds."""
    accepted = set()
    raw = collection_root / 'raw'
    for path in sorted(raw.glob('seed_*/episode.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        seed = record['seed']
        if path.parent.name != f'seed_{seed}' or seed in accepted or record['success'] is not True:
            raise ValueError(f'Invalid accepted collection episode: {path}')
        accepted.add(seed)
    if len(accepted) != EXPECTED_COLLECTION_SIZE:
        raise ValueError(f'Expected {EXPECTED_COLLECTION_SIZE} accepted seeds in {raw}, found {len(accepted)}')
    attempts = collection_root / 'results/attempts.jsonl'
    attempted = {
        json.loads(line)['seed']
        for line in attempts.read_text(encoding='utf-8').splitlines()
        if line.strip()
    }
    return _fixed_panel(accepted | attempted)


def initial_observation_sha256(observation):
    """Hash the exact state and ordered pair of camera inputs at reset."""
    state = np.asarray(encode_state(observation), dtype='<f4')
    inputs = (state, *camera_frames(observation))
    digest = sha256()
    for value in inputs:
        digest.update(json.dumps([value.dtype.str, value.shape]).encode('ascii') + b'\0')
        digest.update(value.tobytes(order='C'))
    return digest.hexdigest()


def _initial_geometry(scene):
    if scene.tick != 0:
        raise ValueError('Initial geometry must be recorded immediately after reset')
    first = scene.gate.objects[0]
    return {
        'state': encode_state(scene.observation).tolist(),
        'first_object': first['name'],
        'object_spawn_position_m': list(first['spawn_position']),
        'object_spawn_orientation_wxyz': list(first['spawn_orientation_wxyz']),
    }


class TabletopEpisode:
    def __init__(self, scene=None):
        from libero_scene import Scene, TAIL_STEPS

        self.scene = Scene() if scene is None else scene
        self.tail_steps = TAIL_STEPS

    @property
    def instruction(self):
        return self.scene.instruction

    def reset(self, seed, order):
        return self.scene.reset(seed, order)

    def initial_geometry(self):
        return _initial_geometry(self.scene)

    def step(self, native_action):
        action = np.asarray(native_action, dtype=np.float32)
        if action.shape != (7,) or not np.all(np.isfinite(action)):
            raise ValueError('Expected one finite 7-axis native LIBERO action')
        return self.scene.advance_native(action)

    def close(self):
        self.scene.close()

    def outcome(self):
        scene = self.scene
        gate = scene.gate
        objects = [dict(record) for record in gate.objects]
        event_counts = {event: sum(event in record for record in objects) for event in EVENTS}
        failure_stage = self._failure_stage(event_counts)
        return {
            'success': failure_stage is None,
            'escaped': gate.escaped,
            'objects': objects,
            'event_count': sum(event_counts.values()),
            'grasp_count': event_counts['grasp_tick'],
            'lift_count': event_counts['lift_tick'],
            'settled_count': event_counts['settled_tick'],
            'ticks': scene.tick,
            'failure_stage': failure_stage,
        }

    def _failure_stage(self, counts):
        scene = self.scene
        gate = scene.gate
        if gate.escaped:
            return 'object_left_box'
        if not gate.complete:
            # The active object's first absent milestone marks its last stage.
            active = gate.objects[-1]
            for event in EVENTS[1:]:
                if event not in active:
                    return event.removesuffix('_tick')
            return 'awaiting_next_object'
        if any(count != len(gate.order) for count in counts.values()):
            return 'event_order'
        ticks = gate.event_ticks()
        if not all(before < after for before, after in zip(ticks, ticks[1:])):
            return 'event_order'
        if scene.tick < gate.objects[-1]['release_tick'] + self.tail_steps:
            return 'post_release_tail'
        for name in gate.order:
            status = scene._object_status(name)
            if not status.in_box or not status.stable:
                return 'final_retention_or_stability'
        return None


def run_expert_preflight(collection_root, max_steps):
    """Execute the original expert on each held-out layout without camera rendering."""
    from functools import partial
    from unittest.mock import patch

    from libero.libero.envs.env_wrapper import ControlEnv
    import libero_scene

    panel = build_panel(collection_root)

    class HeadlessScene(libero_scene.Scene):
        def reset(self, seed, order):
            observation = super().reset(seed, order)
            self.initial_geometry = _initial_geometry(self)
            return observation

        def advance_native(self, action, *, capture=False):
            return super().advance_native(action, capture=False)

    headless_env = partial(ControlEnv, has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    with patch.object(libero_scene, 'OffScreenRenderEnv', headless_env):
        episode = TabletopEpisode(HeadlessScene())
    rows = []
    scene = episode.scene
    try:
        for trial in panel:
            expert_error = None
            try:
                scene.collect(trial['seed'], trial['order'])
            except libero_scene.ExpertFailure as error:
                expert_error = str(error)
            outcome = episode.outcome()
            rows.append(trial | outcome | {
                'initial_geometry': scene.initial_geometry,
                'instruction': episode.instruction,
                'expert_error': expert_error,
                'passed': expert_error is None and outcome['success'] and outcome['ticks'] <= max_steps,
            })
    finally:
        episode.close()
    return {
        'max_steps': max_steps,
        'trials': len(panel),
        'expert_passes': sum(row['passed'] for row in rows),
        'episodes': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection-root', type=Path, required=True)
    parser.add_argument('--max-steps', type=int, default=650)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error('--max-steps must be positive')
    result = run_expert_preflight(args.collection_root, args.max_steps)
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(content)
    print(content, end='', flush=True)
    return int(result['expert_passes'] != result['trials'])


if __name__ == '__main__':
    raise SystemExit(main())

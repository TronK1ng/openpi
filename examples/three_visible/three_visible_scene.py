"""Three simultaneously visible objects with a strict ordered placement task."""

from collections import Counter
from itertools import combinations

import numpy as np

from collect import EVENTS, FPS, DISPLAY_NAMES, EpisodeGate, camera_frames, encode_state
from libero_scene import BOX_CENTER, BOX_HALF, BOX_WALL, OPEN, TAIL_STEPS, ExpertFailure
from libero_scene import Scene as LegacyScene


PICK_SLOTS = np.array([[-.182, -.185], [-.050, -.137], [.082, -.185]])


def placement_xy(seed):
    rng = np.random.default_rng(seed)
    jittered = PICK_SLOTS + rng.uniform(-.009, .009, size=PICK_SLOTS.shape)
    return jittered[rng.permutation(len(PICK_SLOTS))]


class VisibleOrderGate(EpisodeGate):
    """Reuse the physical placement checks and monitor inactive objects too."""

    def __init__(self, order):
        super().__init__(order, stable_steps=6, lift_steps=3)
        self.objects[0]['active_tick'] = 0
        self.all_objects = self.objects + [
            {'name': name, 'spawn_tick': 0, 'max_lift_m': 0.0} for name in self.order[1:]
        ]
        self.order_violation = None
        self.premature_dwell = dict.fromkeys(self.order, 0)

    @property
    def complete(self):
        return self.order_violation is None and super().complete

    def observe_all(self, tick, statuses, gripper_open):
        if self.escaped or self.order_violation is not None:
            return

        for record in self.all_objects[len(self.objects):]:
            name = record['name']
            status = statuses[name]
            grasped_early = status.fingers == 2 and not gripper_open
            stable_placement = status.in_box and status.stable and status.fingers == 0
            self.premature_dwell[name] = self.premature_dwell[name] + 1 if stable_placement else 0
            if grasped_early or self.premature_dwell[name] >= self.stable_steps:
                stage = 'out_of_order_grasp' if grasped_early else 'out_of_order_placement'
                self.order_violation = {'stage': stage, 'name': name, 'tick': tick}
                return

        active = self.objects[-1]['name']
        previous_inside = [statuses[record['name']].in_box for record in self.objects[:-1]]
        next_name = super().observe(tick, statuses[active], previous_inside, gripper_open)
        if next_name is not None:
            next_record = self.all_objects[len(self.objects)]
            next_record['active_tick'] = tick
            self.objects.append(next_record)
            self.dwell = self.lift_dwell = 0

    def event_ticks(self):
        # Every spawn is at reset. Only physical interaction events are ordered.
        return [record[event] for record in self.objects for event in EVENTS[1:] if event in record]


class ThreeVisibleScene(LegacyScene):
    def reset(self, seed, order):
        super().reset(seed, order)
        self.gate = VisibleOrderGate(order)
        self.pick_locations = placement_xy(seed)
        for record, xy in zip(self.gate.all_objects, self.pick_locations):
            name = record['name']
            orientation = self.orientations[name]
            ids = self._geoms[name]
            self.model.geom_contype[ids], self.model.geom_conaffinity[ids] = self._collision_flags[name]
            height = self.table_height + .15
            self._set_joint(name, np.r_[xy, height], orientation)
            self.sim.forward()
            lower, _ = self.bounds(name)
            height += self.table_height + .003 - lower[2]
            self._set_joint(name, np.r_[xy, height], orientation)
            self.sim.forward()
            position = self.data.xpos[self.env.obj_body_id[name]].copy()
            self.origins[name] = float(position[2])
            record['spawn_position'] = position.tolist()
            record['spawn_orientation_wxyz'] = orientation.tolist()

        for name_a, name_b in combinations(self.gate.order, 2):
            lower_a, upper_a = self.bounds(name_a)
            lower_b, upper_b = self.bounds(name_b)
            overlap_xy = np.minimum(upper_a[:2], upper_b[:2]) - np.maximum(lower_a[:2], lower_b[:2])
            if np.all(overlap_xy > 0):
                raise ExpertFailure(f'Initial object bounds overlap: {name_a} and {name_b}')

        self.instruction = 'Put the {}, then the {}, then the {} into the same box.'.format(
            *(DISPLAY_NAMES[name] for name in order)
        )
        self.observation = self.env._get_observations(force_update=True)
        return self.observation

    def initial_geometry(self):
        if self.tick != 0:
            raise ValueError('Initial geometry must be recorded immediately after reset')
        first = self.gate.all_objects[0]
        return {
            'state': encode_state(self.observation).tolist(),
            'first_object': first['name'],
            'object_spawn_position_m': first['spawn_position'],
            'object_spawn_orientation_wxyz': first['spawn_orientation_wxyz'],
            'objects': [
                {'name': record['name'], 'position_m': record['spawn_position'],
                 'orientation_wxyz': record['spawn_orientation_wxyz']}
                for record in self.gate.all_objects
            ],
        }

    def advance_native(self, action, *, capture=False):
        if capture:
            self.states.append(encode_state(self.observation))
            self.actions.append(action.copy())
            for video, frame in zip(self.videos, camera_frames(self.observation)):
                video.append(frame)
        self.observation, _, _, _ = self.wrapped.step(action)
        self.tick += 1
        statuses = {name: self._object_status(name) for name in self.gate.order}
        fingers = self.observation['robot0_gripper_qpos']
        gripper_open = action[-1] < 0 and abs(fingers[0] - fingers[1]) > .045
        self.gate.observe_all(self.tick, statuses, gripper_open)
        return self.observation

    def step(self, native_action):
        action = np.asarray(native_action, dtype=np.float32)
        if action.shape != (7,) or not np.all(np.isfinite(action)):
            raise ValueError('Expected one finite 7-axis native LIBERO action')
        return self.advance_native(action)

    def _step_to(self, position, orientation, gripper):
        super()._step_to(position, orientation, gripper)
        if self.gate.order_violation is not None:
            raise ExpertFailure(f'Strict order violation: {self.gate.order_violation}')

    def outcome(self):
        gate = self.gate
        counts = Counter(event for record in gate.all_objects for event in EVENTS if event in record)
        failure_stage = self._failure_stage()
        return {
            'success': failure_stage is None,
            'escaped': gate.escaped,
            'order_violation': gate.order_violation,
            'objects': [dict(record) for record in gate.all_objects],
            'event_count': sum(counts.values()),
            'grasp_count': counts['grasp_tick'],
            'lift_count': counts['lift_tick'],
            'settled_count': counts['settled_tick'],
            'ticks': self.tick,
            'failure_stage': failure_stage,
        }

    def _failure_stage(self):
        gate = self.gate
        if gate.order_violation is not None:
            return gate.order_violation['stage']
        if gate.escaped:
            return 'object_left_box'
        if not gate.complete:
            active = gate.objects[-1]
            return next(event.removesuffix('_tick') for event in EVENTS[1:] if event not in active)
        ticks = gate.event_ticks()
        if len(ticks) != 12 or not all(a < b for a, b in zip(ticks, ticks[1:])):
            return 'event_order'
        if self.tick < gate.objects[-1]['release_tick'] + TAIL_STEPS:
            return 'post_release_tail'
        for name in gate.order:
            status = self._object_status(name)
            if not status.in_box or not status.stable:
                return 'final_retention_or_stability'
        return None

    def collect(self, seed, order):
        self.reset(seed, order)
        for index, name in enumerate(order):
            self._pick_and_place(name, index)
        position, orientation = self.eef()
        remaining = max(0, self.gate.objects[-1]['release_tick'] + TAIL_STEPS - self.tick)
        self._hold(position, orientation, OPEN, remaining)
        outcome = self.outcome()
        if not outcome['success']:
            raise ExpertFailure(f'Expert did not complete ordered placement: {outcome["failure_stage"]}')
        for record in outcome['objects']:
            lower, upper = self.bounds(record['name'])
            record['final_bbox_m'] = [lower.tolist(), upper.tolist()]
            record['inside_at_end'] = True
        audit = {
            'seed': self.seed, 'instruction': self.instruction, 'object_order': list(order),
            'fps': FPS, 'frames': self.tick, 'success': True, 'objects': outcome['objects'],
            'box_center_xy_m': BOX_CENTER.tolist(), 'box_inner_half_extent_m': BOX_HALF.tolist(),
            'box_floor_z_m': self.floor_height, 'box_wall_height_m': BOX_WALL,
        }
        return audit, self.states, self.actions, self.videos


ThreeVisibleEpisode = ThreeVisibleScene
Scene = ThreeVisibleScene

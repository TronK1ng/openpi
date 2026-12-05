"""Custom tabletop scene using the same Panda observations and controls as LIBERO."""

from pathlib import Path
from xml.etree.ElementTree import SubElement

import numpy as np
from scipy.spatial.transform import Rotation

from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.bddl_base_domain import TASK_MAPPING, register_problem
from libero.libero.envs.regions import REGION_SAMPLERS

from collect import (
    DISPLAY_NAMES, EpisodeGate, FPS, IMAGE_SIZE, OBJECTS, ObjectStatus,
    camera_frames, encode_state, native_action,
)


BOX_CENTER = np.array([-.035, .135])
BOX_HALF = np.array([.145, .100])
BOX_WALL = .079
BOX_BASE = .008
RELEASE_CLEARANCE = .040
SLOTS = ((-.074, -.044), (.074, -.044), (0, .049))
PICK_CENTER = np.array([-.05, -.17])
TAIL_STEPS = 42
OPEN = -1.0
CLOSE = 1.0


class ExpertFailure(Exception):
    pass


def xml_vector(values):
    return " ".join(str(value) for value in values)


class Libero_Three_Object_Box(TASK_MAPPING["libero_tabletop_manipulation"]):
    def _load_fixtures_in_arena(self, arena):
        super()._load_fixtures_in_arena(arena)
        x, y = BOX_CENTER
        h_x, h_y = BOX_HALF
        wall_half = .004
        box = SubElement(arena.worldbody, "body", {
            "name": "three_object_box", "pos": xml_vector((x, y, arena.table_top_abs[2])),
        })

        def geom(name, position, size):
            shape = {"type": "box", "pos": xml_vector(position), "size": xml_vector(size)}
            SubElement(box, "geom", shape | {
                "name": name, "friction": ".8 .005 .0001", "group": "0", "contype": "1", "conaffinity": "1",
            })
            SubElement(box, "geom", shape | {
                "name": name + "_visual", "rgba": ".72 .53 .27 1", "group": "1", "contype": "0", "conaffinity": "0",
            })

        geom("three_object_box_floor", (0, 0, BOX_BASE / 2), (h_x + 2 * wall_half, h_y + 2 * wall_half, BOX_BASE / 2))
        for sign in (-1, 1):
            height = BOX_BASE + BOX_WALL / 2
            geom(f"three_object_box_x{sign}", (sign * (h_x + wall_half), 0, height),
                 (wall_half, h_y + 2 * wall_half, BOX_WALL / 2))
            geom(f"three_object_box_y{sign}", (0, sign * (h_y + wall_half), height),
                 (h_x, wall_half, BOX_WALL / 2))

    def _check_success(self):
        # Dynamic procedural predicates are evaluated by Scene, outside fixed BDDL predicates.
        return False


register_problem(Libero_Three_Object_Box)
REGION_SAMPLERS["libero_three_object_box"] = REGION_SAMPLERS["libero_tabletop_manipulation"]


def _basis(closure, z_axis):
    closure = np.asarray(closure, dtype=float)
    closure = closure - z_axis * np.dot(closure, z_axis)
    closure /= np.linalg.norm(closure)
    return np.column_stack((closure, np.cross(z_axis, closure), z_axis))


class Scene:
    def __init__(self):
        self.wrapped = OffScreenRenderEnv(
            bddl_file_name=str(Path(__file__).with_name("three_object_box.bddl")),
            camera_heights=IMAGE_SIZE, camera_widths=IMAGE_SIZE, control_freq=FPS,
            controller="OSC_POSE", ignore_done=True, hard_reset=False,
        )
        self.env = self.wrapped.env
        self.sim = self.env.sim
        self.robot = self.env.robots[0]
        self.model = self.sim.model._model
        self.data = self.sim.data._data
        self._objects = self.env.objects_dict
        self._geoms = {
            name: np.array([self.sim.model.geom_name2id(key) for key in obj.contact_geoms], dtype=int)
            for name, obj in self._objects.items()
        }
        if set(self._geoms) != set(OBJECTS) or any(ids.size == 0 for ids in self._geoms.values()):
            raise RuntimeError("expected five movable LIBERO object assets with collision meshes")
        self._collision_flags = {
            name: (self.model.geom_contype[ids].copy(), self.model.geom_conaffinity[ids].copy())
            for name, ids in self._geoms.items()
        }
        self.finger_geoms = tuple({self.sim.model.geom_name2id(key) for key in self.robot.gripper.important_geoms[k]}
                                  for k in ("left_finger", "right_finger"))
        self.finger_pads = tuple(self.sim.model.geom_name2id(self.robot.gripper.important_geoms[k][0])
                                 for k in ("left_fingerpad", "right_fingerpad"))
        self.floor_geom = self.sim.model.geom_name2id("three_object_box_floor")
        self.floor_height = float(self.data.geom_xpos[self.floor_geom, 2] + BOX_BASE / 2)
        self.table_height = self.floor_height - BOX_BASE

    def close(self):
        self.wrapped.close()

    def bounds(self, name):
        ids = self._geoms[name]
        matrices = self.data.geom_xmat[ids].reshape(-1, 3, 3)
        aabbs = self.model.geom_aabb[ids]
        centers = self.data.geom_xpos[ids] + np.einsum("nij,nj->ni", matrices, aabbs[:, :3])
        radii = np.einsum("nij,nj->ni", np.abs(matrices), aabbs[:, 3:])
        return np.min(centers - radii, axis=0), np.max(centers + radii, axis=0)

    def eef(self):
        index = self.robot.eef_site_id
        return self.data.site_xpos[index].copy(), self.data.site_xmat[index].reshape(3, 3).copy()

    def _set_joint(self, name, position, orientation):
        joint = self._objects[name].joints[-1]
        self.sim.data.set_joint_qpos(joint, np.r_[position, orientation])
        self.sim.data.set_joint_qvel(joint, np.zeros(6))

    def _activate(self, name, tick):
        index = self.gate.order.index(name)
        xy = self.pick_locations[index]
        orientation = self.orientations[name]
        ids = self._geoms[name]
        self.model.geom_contype[ids], self.model.geom_conaffinity[ids] = self._collision_flags[name]
        self._set_joint(name, np.r_[xy, self.table_height + .15], orientation)
        self.sim.forward()
        lower, _ = self.bounds(name)
        height = self.table_height + .003 - lower[2]
        self._set_joint(name, np.r_[xy, self.table_height + .15 + height], orientation)
        self.sim.forward()
        if index:
            self.gate.spawn(tick)
        record = self.gate.objects[index]
        root = self.env.obj_body_id[name]
        record["spawn_position"] = self.data.xpos[root].tolist()
        record["spawn_orientation_wxyz"] = orientation.tolist()
        self.origins[name] = float(self.data.xpos[root, 2])

    def reset(self, seed, order):
        self.wrapped.seed(seed)
        self.wrapped.reset()
        self.gate = EpisodeGate(order, stable_steps=6, lift_steps=3)
        self.tick = 0
        self.pending = None
        self.origins = {}
        self.states, self.actions, self.videos = [], [], ([], [])
        self.seed = int(seed)
        self.instruction = "Put the {}, then the {}, then the {} into the same box as they appear.".format(
            *(DISPLAY_NAMES[name] for name in order)
        )
        rng = np.random.default_rng(seed)
        self.pick_locations = PICK_CENTER + rng.uniform(-.022, .022, size=(3, 2))
        self.orientations = {}
        for index, name in enumerate(OBJECTS):
            joint = self._objects[name].joints[-1]
            fixed = self.sim.data.get_joint_qpos(joint)[3:].copy()
            yaw = Rotation.from_rotvec([0.0, 0.0, rng.uniform(-.18, .18)])
            orientation = yaw * Rotation.from_quat(fixed[[1, 2, 3, 0]])
            self.orientations[name] = orientation.as_quat()[[3, 0, 1, 2]]
            self._set_joint(name, (-2.0, index * .30 - .6, -1.0), fixed)
            ids = self._geoms[name]
            self.model.geom_contype[ids] = 0
            self.model.geom_conaffinity[ids] = 0
        self._activate(order[0], 0)
        self.observation = self.env._get_observations(force_update=True)
        return self.observation

    def _contacts(self, name):
        targets = set(self._geoms[name])
        touching = set()
        for i in range(self.data.ncon):
            a, b = int(self.data.contact[i].geom1), int(self.data.contact[i].geom2)
            if a in targets:
                touching.add(b)
            if b in targets:
                touching.add(a)
        return sum(bool(ids & touching) for ids in self.finger_geoms), self.floor_geom in touching

    def _contact_summary(self):
        pairs = set()
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            names = (self.sim.model.geom_id2name(int(geom)) or str(geom) for geom in (contact.geom1, contact.geom2))
            pairs.add(tuple(sorted(names)))
        return sorted(pairs)

    def _object_status(self, name):
        lower, upper = self.bounds(name)
        box_left, box_right = BOX_CENTER - BOX_HALF, BOX_CENTER + BOX_HALF
        over_box = bool(np.all(lower[:2] >= box_left - .002) and np.all(upper[:2] <= box_right + .002))
        fingers, on_floor = self._contacts(name)
        in_box = over_box and lower[2] >= self.floor_height - .006 and lower[2] <= self.floor_height + .02 and on_floor
        velocity = self.sim.data.get_joint_qvel(self._objects[name].joints[-1])
        stable = np.linalg.norm(velocity[:3]) < .018 and np.linalg.norm(velocity[3:]) < .20
        lift = self.data.xpos[self.env.obj_body_id[name], 2] - self.origins[name]
        return ObjectStatus(fingers, float(lift), bool(in_box), bool(stable), over_box)

    def advance_native(self, action, *, capture=False):
        if capture:
            self.states.append(encode_state(self.observation))
            self.actions.append(action.copy())
            for video, frame in zip(self.videos, camera_frames(self.observation)):
                video.append(frame)
        self.observation, _, _, _ = self.wrapped.step(action)
        self.tick += 1
        current_name = self.gate.objects[-1]["name"]
        current = self._object_status(current_name)
        previous = [self._object_status(record["name"]).in_box for record in self.gate.objects[:-1]]
        fingers = self.observation["robot0_gripper_qpos"]
        gripper_open = action[-1] < 0 and abs(fingers[0] - fingers[1]) > .045
        next_name = self.gate.observe(self.tick, current, previous, gripper_open)
        if self.pending and not self.gate.escaped:
            self._activate(self.pending, self.tick)
            self.pending = None
            self.observation = self.env._get_observations(force_update=True)
        self.pending = next_name
        return self.observation

    def _step_to(self, position, orientation, gripper):
        current_position, current_rotation = self.eef()
        rotation = Rotation.from_matrix(orientation @ current_rotation.T).as_rotvec()
        action = native_action(position, rotation * .6, current_position, gripper)
        action[:3] = np.clip(action[:3], -.65, .65)
        self.advance_native(action, capture=True)
        if self.gate.escaped:
            raise ExpertFailure("a previously placed object left the box")

    def _move(self, position, orientation, gripper, phase, precision=.009, limit=70):
        for _ in range(limit):
            self._step_to(position, orientation, gripper)
            current_position, current_rotation = self.eef()
            angle = Rotation.from_matrix(orientation @ current_rotation.T).magnitude()
            if np.linalg.norm(current_position - position) < precision and angle < .10:
                return
        raise ExpertFailure(
            f"{phase}: could not reach {position.round(3).tolist()} (at {current_position.round(3).tolist()}, "
            f"rotation error {angle:.3f} rad, contacts={self._contact_summary()})"
        )

    def _hold(self, position, orientation, gripper, count):
        for _ in range(count):
            self._step_to(position, orientation, gripper)

    def _grasp_orientation(self, lower, upper):
        _, current = self.eef()
        pad_axis = self.data.geom_xpos[self.finger_pads[1]] - self.data.geom_xpos[self.finger_pads[0]]
        local_pad_axis = current.T @ pad_axis
        local = _basis(local_pad_axis, np.array([0., 0., 1.]))
        width = upper[:2] - lower[:2]
        closure = np.eye(3)[int(np.argmin(width))]
        if width.min() > .081:
            raise ExpertFailure(f"object width exceeds Panda gripper aperture: {width.round(4).tolist()}")
        poses = [_basis(sign * closure, np.array([0., 0., -1.])) @ local.T for sign in (1, -1)]
        return min(poses, key=lambda pose: Rotation.from_matrix(pose @ current.T).magnitude())

    def _pick_and_place(self, name, index):
        position, rotation = self.eef()
        self._hold(position, rotation, OPEN, 10)
        lower, upper = self.bounds(name)
        if not np.all(np.isfinite([lower, upper])) or np.any(upper <= lower):
            raise ExpertFailure(f"{name}: invalid collision bounds")
        rotation = self._grasp_orientation(lower, upper)
        center = (lower + upper) / 2
        grasp = np.r_[center[:2], lower[2] + np.clip((upper[2] - lower[2]) * .57, .012, .050)]
        pregrasp = grasp + [0, 0, .111]
        self._move(pregrasp, rotation, OPEN, f"{name} approach")
        self._move(grasp, rotation, OPEN, f"{name} descend", precision=.006)
        record = self.gate.objects[index]
        for _ in range(38):
            self._step_to(grasp, rotation, CLOSE)
            if "grasp_tick" in record:
                break
        if "grasp_tick" not in record:
            raise ExpertFailure(f"{name}: no simultaneous two-finger contact")
        self._hold(grasp, rotation, CLOSE, 6)
        lifted = grasp + [0, 0, .155]
        self._move(lifted, rotation, CLOSE, f"{name} lift")
        if "lift_tick" not in record:
            raise ExpertFailure(f"{name}: did not maintain contact while lifting 3 cm")

        slot = BOX_CENTER + SLOTS[index]
        lower, upper = self.bounds(name)
        held = (lower + upper) / 2
        position, _ = self.eef()
        transfer = position + np.r_[slot - held[:2], max(0., self.floor_height + BOX_WALL + .06 - lower[2])]
        self._move(transfer, rotation, CLOSE, f"{name} transfer")
        lower, upper = self.bounds(name)
        held = (lower + upper) / 2
        position, _ = self.eef()
        # Keep the loaded fingers clear of the floor while opening over the slot.
        place = position + np.r_[slot - held[:2], self.floor_height + RELEASE_CLEARANCE - lower[2]]
        self._move(place, rotation, CLOSE, f"{name} lower in box", precision=.006)
        for _ in range(30):
            self._step_to(place, rotation, OPEN)
            if "release_tick" in record:
                break
        if "release_tick" not in record:
            raise ExpertFailure(
                f"{name}: no physical release over the box "
                f"(status={self._object_status(name)}, contacts={self._contact_summary()})"
            )
        retreat = place + [0, 0, .13]
        self._move(retreat, rotation, OPEN, f"{name} retreat")
        for _ in range(40):
            if "settled_tick" in record and (index == 2 or len(self.gate.objects) > index + 1):
                break
            self._step_to(retreat, rotation, OPEN)
        if "settled_tick" not in record or (index < 2 and len(self.gate.objects) != index + 2):
            raise ExpertFailure(f"{name}: did not settle on the box floor before next spawn")

    def collect(self, seed, order):
        self.reset(seed, order)
        for index, name in enumerate(order):
            self._pick_and_place(name, index)
        position, orientation = self.eef()
        remaining = max(0, self.gate.objects[-1]["release_tick"] + TAIL_STEPS - self.tick)
        self._hold(position, orientation, OPEN, remaining)
        ticks = self.gate.event_ticks()
        if not self.gate.complete or len(ticks) != 15 or not all(a < b for a, b in zip(ticks, ticks[1:])):
            raise ExpertFailure("missing or unordered physical events")
        for record in self.gate.objects:
            name = record["name"]
            lower, upper = self.bounds(name)
            status = self._object_status(name)
            if not status.in_box or not status.stable:
                raise ExpertFailure(f"{name}: object not retained on the box floor at the end")
            record["final_bbox_m"] = [lower.tolist(), upper.tolist()]
            record["inside_at_end"] = True
        return {
            "seed": self.seed, "instruction": self.instruction, "object_order": list(order),
            "fps": FPS, "frames": self.tick, "success": True, "objects": self.gate.objects,
            "box_center_xy_m": BOX_CENTER.tolist(), "box_inner_half_extent_m": BOX_HALF.tolist(),
            "box_floor_z_m": self.floor_height, "box_wall_height_m": BOX_WALL,
        }, self.states, self.actions, self.videos

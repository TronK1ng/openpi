"""Prove each target is visible at reset using native camera geometry labels."""

import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

import numpy as np

from collect import OBJECTS


CAMERA = 'agentview'
MIN_PIXELS = 32


def object_geom_ids(scene, names):
    parent = scene.model.body_parentid
    geom_body = np.asarray(scene.model.geom_bodyid, dtype=np.intp)
    result = {}
    claimed = set()
    for name in names:
        body = int(scene.env.obj_body_id[name])
        if not 0 < body < len(parent):
            raise ValueError(f'Invalid root body ID for {name}: {body}')
        descendants = np.zeros(len(parent), dtype=bool)
        descendants[body] = True
        # MuJoCo body indices put each parent before its descendants.
        for child in range(body + 1, len(parent)):
            descendants[child] = descendants[parent[child]]
        ids = np.flatnonzero(descendants[geom_body]).tolist()
        if not ids or claimed.intersection(ids):
            raise ValueError(f'Missing or overlapping geometry IDs for {name}')
        claimed.update(ids)
        result[name] = ids
    return result


def validate_segmentation(labels, height=None, width=None):
    labels = np.asarray(labels)
    if labels.ndim != 3 or labels.shape[2] != 2 or labels.dtype.kind not in 'iu':
        raise ValueError(f'Expected integer [height,width,2] segmentation, got {labels.shape} {labels.dtype}')
    if height is not None and labels.shape[:2] != (height, width):
        raise ValueError(f'Segmentation dimensions {labels.shape[:2]} differ from the camera image {(height, width)}')
    return labels


def geom_pixel_counts(labels, *, geom_type):
    labels = validate_segmentation(labels)
    visible_geom_ids = labels[..., 1][(labels[..., 0] == geom_type) & (labels[..., 1] >= 0)]
    ids, counts = np.unique(visible_geom_ids, return_counts=True)
    return {int(geom): int(count) for geom, count in zip(ids, counts)}


def render_geom_labels(scene, height, width, *, mujoco):
    try:
        # Robosuite 1.4 returns [objtype, objid] from the same render context as RGB.
        labels = scene.sim.render(width=width, height=height, camera_name=CAMERA, segmentation=True)
        return validate_segmentation(labels, height, width), 'robosuite_sim_render'
    except (AttributeError, IndexError, NotImplementedError, OverflowError, TypeError, ValueError) as native_error:
        renderer_type = getattr(mujoco, 'Renderer', None)
        if renderer_type is None:
            raise RuntimeError('No native geometry segmentation renderer is available') from native_error
        context = getattr(scene.sim, '_render_context_offscreen', None)
        options = getattr(context, 'vopt', None)
        if options is None:
            options = mujoco.MjvOption()
            options.geomgroup[0] = scene.env.render_collision_mesh
            options.geomgroup[1] = scene.env.render_visual_mesh
        with renderer_type(scene.model, height=height, width=width) as renderer:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(scene.data, camera=CAMERA, scene_option=options)
            # The official MuJoCo Renderer returns [objid, objtype].
            labels = validate_segmentation(renderer.render(), height, width)[..., ::-1]
        return labels, 'mujoco_renderer'


def verify_panel(scene, trials, *, min_pixels, geom_type, mujoco, rgb_dir=None):
    if not isinstance(trials, list) or not trials or min_pixels < 1:
        raise ValueError('Expected a nonempty trial panel and a positive pixel threshold')
    seen_seeds = set()
    rows = []
    for index, trial in enumerate(trials):
        seed, order = trial['seed'], trial['order']
        if (type(seed) is not int or seed in seen_seeds or not 0 <= seed < 2**32
                or trial['trial_index'] != index or len(order) != 3 or len(set(order)) != 3
                or not set(order).issubset(OBJECTS)):
            raise ValueError(f'Invalid seed or target order at trial {index}')
        seen_seeds.add(seed)

        np.random.seed(seed)
        observation = scene.reset(seed, order)
        if scene.tick != 0:
            raise ValueError(f'Expected visibility at reset tick zero for seed {seed}')
        # Match the exact orientation of the image given to the policy.
        rgb = np.ascontiguousarray(observation[f'{CAMERA}_image'][::-1, ::-1])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f'Expected a uint8 RGB observation for {CAMERA}')
        height, width = rgb.shape[:2]
        labels, backend = render_geom_labels(scene, height, width, mujoco=mujoco)
        counts = geom_pixel_counts(labels, geom_type=geom_type)
        objects = []
        for name, ids in object_geom_ids(scene, order).items():
            visible_geoms = {geom: counts[geom] for geom in ids if geom in counts}
            pixels = sum(visible_geoms.values())
            objects.append({'name': name, 'body_id': int(scene.env.obj_body_id[name]),
                            'geom_ids': ids, 'visible_geom_pixels': visible_geoms,
                            'pixels': pixels, 'visible': pixels >= min_pixels})

        row = {
            'trial_index': index, 'seed': seed, 'order': order, 'backend': backend,
            'resolution_hw': [height, width], 'rgb_sha256': sha256(rgb.tobytes()).hexdigest(),
            'initial_geometry': scene.initial_geometry(), 'objects': objects,
            'passed': all(obj['visible'] for obj in objects),
        }
        if rgb_dir is not None:
            from PIL import Image

            img = rgb_dir / f'seed_{seed}_{CAMERA}.png'
            with img.open('xb') as stream:
                Image.fromarray(rgb).save(stream, format='PNG')
            row['rgb_png'] = f'{rgb_dir.name}/{img.name}'
        rows.append(row)

    passed = sum(row['passed'] for row in rows)
    return {
        'camera': CAMERA, 'method': 'native_geom_segmentation', 'min_pixels_per_target': min_pixels,
        'trials': len(rows), 'passed': passed, 'failed': len(rows) - passed,
        'minimum_target_pixels': min(obj['pixels'] for row in rows for obj in row['objects']),
        'episodes': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--min-pixels', type=int, default=MIN_PIXELS)
    parser.add_argument('--save-rgb', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.min_pixels < 1:
        parser.error('--min-pixels must be positive')

    import mujoco
    from three_visible_scene import ThreeVisibleScene

    panel = args.panel.read_bytes()
    rgb_dir = None
    if args.save_rgb:
        rgb_dir = args.output.parent / f'{args.output.stem}_rgb'
        rgb_dir.mkdir(parents=True, exist_ok=False)
    scene = ThreeVisibleScene()
    try:
        proof = verify_panel(scene, json.loads(panel), min_pixels=args.min_pixels,
                             geom_type=int(mujoco.mjtObj.mjOBJ_GEOM), mujoco=mujoco, rgb_dir=rgb_dir)
    finally:
        scene.close()
    try:
        robosuite_version = version('robosuite')
    except PackageNotFoundError:
        robosuite_version = None
    proof.update(panel=str(args.panel.resolve()), panel_sha256=sha256(panel).hexdigest(),
                 mujoco_version=mujoco.__version__, robosuite_version=robosuite_version)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(proof, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: value for key, value in proof.items() if key != 'episodes'}), flush=True)
    return int(proof['failed'] > 0)


if __name__ == '__main__':
    raise SystemExit(main())

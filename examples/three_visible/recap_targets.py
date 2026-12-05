"""Build frame-keyed RECAP sidecars for finite-horizon tabletop episodes.

Frame NPZ arrays are one-dimensional: episode_index, frame_index, task_index,
is_success, terminated, truncated, and optional intervention. Each episode
occupies one contiguous range with frame_index starting at zero. The final
action row has exactly one of terminated and truncated set. Success can be
marked on the last row or repeated throughout a successful episode.

The tabletop step limit belongs to the task. A timeout receives the same
terminal failure penalty as an escape, and neither bootstraps beyond its last
action. Successful final actions receive zero, and all earlier actions cost
one. Value predictions must be in the same reward units as the MC returns.
"""

import argparse
import math
import os
import tempfile
from pathlib import Path

import numpy as np


KEYS = ("episode_index", "frame_index", "task_index")


def _column(rows, name, *, size=None, kinds):
    if name not in rows:
        raise ValueError(f"missing field: {name}")
    values = np.asarray(rows[name])
    if values.ndim != 1 or (size is not None and len(values) != size):
        raise ValueError(f"{name} must be a one-dimensional array with one row per frame")
    if values.dtype.kind not in kinds:
        raise ValueError(f"{name} has incompatible dtype: {values.dtype}")
    return values


def _flag(rows, name, size):
    values = _column(rows, name, size=size, kinds="biu")
    if not np.all((values == 0) | (values == 1)):
        raise ValueError(f"{name} must contain only boolean or 0/1 values")
    return values.astype(bool, copy=False)


def build_targets(rows, *, values=None, gamma=1.0, failure_penalty=650.0,
                  lookahead=50, positive_fraction=0.4):
    """Compute MC returns and, when values are supplied, advantages and labels."""
    if not math.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    if not math.isfinite(failure_penalty) or failure_penalty <= 0:
        raise ValueError("failure_penalty must be positive and finite")
    if type(lookahead) is not int or lookahead < 1:
        raise ValueError("lookahead must be a positive integer")
    if not 0 < positive_fraction < 1:
        raise ValueError("positive_fraction must be strictly between zero and one")

    episode = _column(rows, "episode_index", kinds="iu")
    size = len(episode)
    if not size:
        raise ValueError("input contains no action rows")
    frame = _column(rows, "frame_index", size=size, kinds="iu")
    task = _column(rows, "task_index", size=size, kinds="iu")
    if np.any(episode < 0) or np.any(task < 0):
        raise ValueError("episode_index and task_index must be nonnegative")
    success = _flag(rows, "is_success", size)
    terminated = _flag(rows, "terminated", size)
    truncated = _flag(rows, "truncated", size)
    corrected = (_flag(rows, "intervention", size) if "intervention" in rows
                 else np.zeros(size, dtype=bool))

    starts = np.r_[0, np.flatnonzero(episode[1:] != episode[:-1]) + 1]
    stops = np.r_[starts[1:], size]
    if len(np.unique(episode[starts])) != len(starts):
        raise ValueError("each episode_index must occupy one contiguous range")
    if np.any(terminated & truncated) or not np.array_equal(
            np.flatnonzero(terminated | truncated), stops - 1):
        raise ValueError("exactly one of terminated/truncated is required on each final action row")

    reward = np.full(size, -1.0)
    returns = np.empty(size)
    for start, stop in zip(starts, stops):
        last = stop - 1
        if not np.array_equal(frame[start:stop], np.arange(stop - start)):
            raise ValueError(f"invalid frame_index in episode {episode[start]}")
        if np.any(task[start:stop] != task[start]):
            raise ValueError(f"task_index changes within episode {episode[start]}")
        if success[last] and truncated[last]:
            raise ValueError(f"truncated episode {episode[start]} cannot be successful")
        if not success[last] and np.any(success[start:stop]):
            raise ValueError(f"is_success conflicts with the final row in episode {episode[start]}")
        reward[last] = 0.0 if success[last] else -failure_penalty
        returns[last] = reward[last]
        for index in range(last - 1, start - 1, -1):
            returns[index] = reward[index] + gamma * returns[index + 1]

    if not np.isfinite(returns).all():
        raise ValueError("return values must be finite")
    result = {
        "episode_index": episode, "frame_index": frame, "task_index": task,
        "reward": reward, "return": returns, "gamma": np.asarray(gamma),
        "failure_penalty": np.asarray(failure_penalty),
    }
    if values is None:
        return result

    value = _column({"value": values}, "value", size=size, kinds="iuf").astype(np.float64)
    if not np.isfinite(value).all():
        raise ValueError("value predictions must be finite")
    advantage = returns - value
    discount = gamma ** lookahead
    for start, stop in zip(starts, stops):
        if stop - start > lookahead:
            # The difference of MC returns equals the discounted N-step reward sum.
            future = slice(start + lookahead, stop)
            advantage[start:stop - lookahead] += discount * (value[future] - returns[future])
    if not np.isfinite(advantage).all():
        raise ValueError("advantages must be finite")

    labels = corrected.copy()
    threshold_tasks = np.unique(task[~corrected])
    thresholds = np.empty(len(threshold_tasks))
    for index, task_id in enumerate(threshold_tasks):
        autonomous = (task == task_id) & ~corrected
        threshold = np.quantile(advantage[autonomous], 1 - positive_fraction)
        thresholds[index] = threshold
        # Match I=1(A>threshold). Ties are not promoted by row order.
        labels[autonomous] = advantage[autonomous] > threshold
    result.update(value=value, advantage=advantage, adv_ind=labels,
                  threshold_task_index=threshold_tasks, threshold=thresholds,
                  lookahead=np.asarray(lookahead), positive_fraction=np.asarray(positive_fraction))
    return result


def _aligned_values(rows, predictions):
    episode = _column(rows, "episode_index", kinds="iu")
    frame = _column(rows, "frame_index", size=len(episode), kinds="iu")
    value_episode = _column(predictions, "episode_index", size=len(episode), kinds="iu")
    value_frame = _column(predictions, "frame_index", size=len(episode), kinds="iu")
    value = _column(predictions, "value", size=len(episode), kinds="iuf")
    frame_order = np.lexsort((frame, episode))
    value_order = np.lexsort((value_frame, value_episode))
    if not (np.array_equal(episode[frame_order], value_episode[value_order]) and
            np.array_equal(frame[frame_order], value_frame[value_order])):
        raise ValueError("value prediction keys do not match the input frame keys")
    aligned = np.empty_like(value)
    aligned[frame_order] = value[value_order]
    return aligned


def _save_new_npz(path, targets):
    # Publish complete files atomically. The hard link refuses an existing destination.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **targets)
        os.link(temporary, path)
    finally:
        temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    returns = commands.add_parser("returns", help="write reward and MC return sidecar")
    label = commands.add_parser("label", help="write returns, N-step advantages, and labels")
    for command in (returns, label):
        command.add_argument("frames", type=Path)
        if command is label:
            command.add_argument("values", type=Path, help="NPZ with episode_index, frame_index, value")
        command.add_argument("output", type=Path, help="path to a new output NPZ")
        command.add_argument("--gamma", type=float, default=1.0)
        command.add_argument("--failure-penalty", type=float, default=650.0)
    label.add_argument("--lookahead", type=int, default=50)
    label.add_argument("--positive-fraction", type=float, default=0.4)
    args = parser.parse_args()

    try:
        with np.load(args.frames, allow_pickle=False) as rows:
            settings = {"gamma": args.gamma, "failure_penalty": args.failure_penalty}
            if args.command == "label":
                with np.load(args.values, allow_pickle=False) as predictions:
                    settings.update(values=_aligned_values(rows, predictions), lookahead=args.lookahead,
                                    positive_fraction=args.positive_fraction)
            targets = build_targets(rows, **settings)
        _save_new_npz(args.output, targets)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(targets['frame_index'])} action rows to {args.output}")


if __name__ == "__main__":
    main()

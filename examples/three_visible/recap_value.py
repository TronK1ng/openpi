"""Train a 201-bin value head on frozen, masked-mean OpenPI prefix features.

The feature NPZ contains episode_index, frame_index, features[N,D], and
optionally proprio[N,8]. The return NPZ comes from recap_targets.py. Train and
validation hold distinct episode IDs. Return support and feature scaling are
fit only on training frames. Exported values are expectations in raw return
units and include the original (episode_index, frame_index) keys.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from recap_targets import _aligned_values, _column, _save_new_npz


NUM_BINS = 201


def read_features(rows):
    features = np.asarray(rows["features"], dtype=np.float32)
    row_count = len(_column(rows, "episode_index", kinds="iu"))
    if features.ndim != 2 or features.shape[0] != row_count or not features.shape[1] or not row_count:
        raise ValueError("features must have nonempty shape [N,D] aligned with frame keys")
    include_proprio = "proprio" in rows
    if include_proprio:
        proprio = np.asarray(rows["proprio"], dtype=np.float32)
        if proprio.shape != (row_count, 8):
            raise ValueError("proprio must have shape [N,8]")
        features = np.concatenate((features, proprio), axis=1)
    for offset in range(0, row_count, 2048):
        if not np.isfinite(features[offset:offset + 2048]).all():
            raise ValueError("features and proprio must be finite")
    return features, include_proprio


def _ranks(values):
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    stops = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.repeat((starts + stops - 1) / 2.0, stops - starts)
    return ranks


def rank_correlation(predictions, targets):
    """Compute Spearman correlation with average ranks for ties."""
    if len(predictions) < 2:
        return None
    predicted_ranks = _ranks(predictions)
    target_ranks = _ranks(targets)
    predicted_ranks -= predicted_ranks.mean()
    target_ranks -= target_ranks.mean()
    denom = np.linalg.norm(predicted_ranks) * np.linalg.norm(target_ranks)
    return float(np.dot(predicted_ranks, target_ranks) / denom) if denom > 0 else None


def _probability(features, head):
    normalized = (features - head["feature_mean"]) / head["feature_scale"]
    logits = normalized @ head["weights"] + head["bias"]
    logits -= logits.max(axis=1, keepdims=True)
    probability = np.exp(logits)
    probability /= probability.sum(axis=1, keepdims=True)
    return probability, normalized


def predict_values(features, head, *, batch_size=256, indices=None):
    if batch_size < 1 or features.shape[1] != head["weights"].shape[0]:
        raise ValueError("invalid batch size or feature width differs from the checkpoint")
    if indices is None:
        indices = np.arange(len(features))
    predictions = np.empty(len(indices), dtype=np.float64)
    for start in range(0, len(indices), batch_size):
        end = start + batch_size
        probability, _ = _probability(features[indices[start:end]], head)
        probability = probability.astype(np.float64)
        predictions[start:end] = (probability @ head["return_support"]) / probability.sum(axis=1)
    if not np.isfinite(predictions).all():
        raise ValueError("value predictions are nonfinite")
    return predictions


def _feature_stats(features, indices):
    sums = np.zeros(features.shape[1], dtype=np.float64)
    squares = np.zeros_like(sums)
    for offset in range(0, len(indices), 2048):
        block = features[indices[offset:offset + 2048]].astype(np.float64)
        sums += block.sum(axis=0)
        squares += np.square(block).sum(axis=0)
    mean = sums / len(indices)
    variance = np.maximum(squares / len(indices) - np.square(mean), 0.0)
    scale = np.sqrt(variance)
    scale[scale < 1e-6] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def train_head(features, returns, episode_indices, *, include_proprio=False, epochs=10,
               batch_size=256, learning_rate=3e-4, validation_fraction=0.2, seed=42):
    if epochs < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs, batch-size, and learning-rate must be positive")
    if not 0 < validation_fraction < 1 or seed < 0:
        raise ValueError("validation_fraction must be in (0, 1) and seed must be nonnegative")
    if not np.isfinite(returns).all():
        raise ValueError("MC returns must be finite")
    episodes = np.unique(episode_indices)
    if len(episodes) < 2:
        raise ValueError("at least two whole episodes are required for validation")
    rng = np.random.default_rng(seed)
    val_count = min(len(episodes) - 1, max(1, round(len(episodes) * validation_fraction)))
    validation_episodes = np.sort(rng.permutation(episodes)[:val_count])
    is_validation = np.isin(episode_indices, validation_episodes)
    train_indices = np.flatnonzero(~is_validation)
    validation_indices = np.flatnonzero(is_validation)
    train_returns = returns[train_indices]
    return_min, return_max = float(train_returns.min()), float(train_returns.max())
    if return_min == return_max:
        raise ValueError("training returns must have a nonconstant support")
    # On the normalized [-1,0] axis, the two endpoints map to bins 0 and 200.
    normalized = np.clip((returns - return_min) / (return_max - return_min) - 1.0, -1.0, 0.0)
    bins = np.rint((normalized + 1.0) * (NUM_BINS - 1)).astype(np.int64)
    mean, scale = _feature_stats(features, train_indices)
    head = {
        "feature_mean": mean, "feature_scale": scale,
        "weights": np.zeros((features.shape[1], NUM_BINS), dtype=np.float32),
        "bias": np.zeros(NUM_BINS, dtype=np.float32),
        "return_support": np.linspace(return_min, return_max, NUM_BINS),
        "include_proprio": np.asarray(include_proprio, dtype=bool),
    }
    parameters = (head["weights"], head["bias"])
    momentum = [np.zeros_like(parameter) for parameter in parameters]
    variance = [np.zeros_like(parameter) for parameter in parameters]
    steps = 0
    for _ in range(epochs):
        shuffled = rng.permutation(train_indices)
        for start in range(0, len(shuffled), batch_size):
            batch = shuffled[start:start + batch_size]
            probability, x = _probability(features[batch], head)
            probability[np.arange(len(batch)), bins[batch]] -= 1.0
            probability /= len(batch)
            gradients = (x.T @ probability, probability.sum(axis=0))
            steps += 1
            for parameter, first, second, gradient in zip(parameters, momentum, variance, gradients):
                first *= 0.9
                first += 0.1 * gradient
                second *= 0.999
                second += 0.001 * np.square(gradient)
                first_corrected = first / (1 - 0.9 ** steps)
                second_corrected = second / (1 - 0.999 ** steps)
                parameter -= learning_rate * first_corrected / (np.sqrt(second_corrected) + 1e-8)

    prediction = predict_values(features, head, batch_size=batch_size, indices=validation_indices)
    validation_targets = returns[validation_indices]
    metrics = {
        "train_episode_indices": episodes[~np.isin(episodes, validation_episodes)].tolist(),
        "validation_episode_indices": validation_episodes.tolist(),
        "train_frames": len(train_indices), "validation_frames": len(validation_indices),
        "validation_mae": float(np.mean(np.abs(prediction - validation_targets))),
        "validation_spearman": rank_correlation(prediction, validation_targets),
        "validation_outside_train_support_frames": int(np.count_nonzero(
            (validation_targets < return_min) | (validation_targets > return_max))),
        "return_min": return_min, "return_max": return_max, "value_bins": NUM_BINS,
        "feature_width": features.shape[1], "include_proprio": include_proprio,
        "seed": seed, "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
        "optimizer_steps": steps,
    }
    return head, metrics


def _read_checkpoint(path):
    names = ("weights", "bias", "feature_mean", "feature_scale", "return_support", "include_proprio")
    with np.load(path, allow_pickle=False) as saved:
        head = {key: saved[key] for key in names}
    weights = head["weights"]
    scale = head["feature_scale"]
    support = head["return_support"]
    if (weights.ndim != 2 or weights.shape[1] != NUM_BINS or not weights.shape[0] or
            head["bias"].shape != (NUM_BINS,) or support.shape != (NUM_BINS,) or
            head["feature_mean"].shape != (weights.shape[0],) or scale.shape != (weights.shape[0],) or
            head["include_proprio"].shape != () or not all(np.isfinite(value).all() for value in head.values()) or
            np.any(scale <= 0) or np.any(np.diff(support) <= 0)):
        raise ValueError("invalid value head checkpoint shapes or values")
    return head


def _write_values(path, rows, features, head, batch_size):
    episode = _column(rows, "episode_index", kinds="iu")
    frame = _column(rows, "frame_index", size=len(episode), kinds="iu")
    _save_new_npz(path, {"episode_index": episode, "frame_index": frame,
                         "value": predict_values(features, head, batch_size=batch_size)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train, reload and score a new value head")
    train.add_argument("features", type=Path)
    train.add_argument("returns", type=Path)
    train.add_argument("checkpoint", type=Path)
    train.add_argument("metrics", type=Path)
    train.add_argument("--values", type=Path, help="optional frame-keyed predictions from the reloaded head")
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--validation-fraction", type=float, default=0.2)
    train.add_argument("--seed", type=int, default=42)
    predict = commands.add_parser("predict", help="write frame-keyed value predictions from a checkpoint")
    predict.add_argument("features", type=Path)
    predict.add_argument("checkpoint", type=Path)
    predict.add_argument("values", type=Path)
    predict.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    try:
        with np.load(args.features, allow_pickle=False) as rows:
            features, include_proprio = read_features(rows)
            if args.command == "predict":
                head = _read_checkpoint(args.checkpoint)
                if bool(head["include_proprio"]) != include_proprio:
                    raise ValueError("proprio input differs from the checkpoint")
                _write_values(args.values, rows, features, head, args.batch_size)
                print(f"Wrote {len(features)} value predictions to {args.values}")
                return

            outputs = [path.resolve() for path in (args.checkpoint, args.metrics, args.values) if path is not None]
            if len(set(outputs)) != len(outputs) or any(path.exists() for path in outputs):
                raise ValueError("checkpoint, metrics and values must be distinct new paths")
            with np.load(args.returns, allow_pickle=False) as targets:
                returns = _aligned_values(rows, {
                    "episode_index": targets["episode_index"], "frame_index": targets["frame_index"],
                    "value": targets["return"],
                })
            head, metrics = train_head(features, returns, rows["episode_index"], include_proprio=include_proprio,
                                       epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                                       validation_fraction=args.validation_fraction, seed=args.seed)
            reference = predict_values(features[:32], head)
            _save_new_npz(args.checkpoint, head)
            reloaded = _read_checkpoint(args.checkpoint)
            if not np.array_equal(reference, predict_values(features[:32], reloaded)):
                raise ValueError("reloaded checkpoint predictions differ from the trained head")
            metrics["checkpoint_reload_verified"] = True
            metrics["checkpoint_reload_frames"] = len(reference)
            if args.values is not None:
                _write_values(args.values, rows, features, reloaded, args.batch_size)
            with args.metrics.open("x", encoding="utf-8") as stream:
                json.dump(metrics, stream, indent=2, allow_nan=False)
                stream.write("\n")
            print(json.dumps(metrics, allow_nan=False))
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

"""One-node RLT collection, learning and evaluation on three-visible Franka."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from rlt_learner import RLTConfig, RLTLearner, RLTObservation, RLTTransition
from train_rlt_token import encode_prefix, load_token_encoder


CHUNK_LEN = 20
MAX_STEPS = 650
ACTION_DIM = 7


@dataclass(frozen=True)
class Decision:
    observation: RLTObservation
    raw_reference: np.ndarray
    command: np.ndarray
    source: str


class StageTwoPolicy:
    def __init__(self, client, encoder, learner, *, use_actor, deterministic):
        self.client = client
        self.encoder = encoder
        self.learner = learner
        self.use_actor = use_actor
        self.deterministic = deterministic
        self.decisions = []

    def reset(self):
        self.decisions.clear()
        self.client.reset()

    def infer(self, observation):
        features = self.client.infer_with_prefix(observation)
        raw_reference = np.asarray(features["actions"], dtype=np.float32)
        if raw_reference.shape != (CHUNK_LEN, ACTION_DIM) or not np.isfinite(raw_reference).all():
            raise ValueError("Expected one finite OpenPI reference chunk of shape [20, 7]")
        proprio = np.asarray(features["proprio"], dtype=np.float32)
        if proprio.shape != (8,) or not np.isfinite(proprio).all():
            raise ValueError("Expected eight finite normalized proprioceptive values")
        z_rl = encode_prefix(self.encoder, features["prefix"], features["mask"])
        obs = RLTObservation(z_rl, proprio.copy(), np.clip(raw_reference, -1.0, 1.0))
        source = "actor" if self.use_actor else "base"
        proposed = self.learner.act(obs, deterministic=self.deterministic) if self.use_actor else raw_reference
        command = np.clip(proposed, -1.0, 1.0)
        self.decisions.append(Decision(obs, raw_reference.copy(), command, source))
        return {"actions": proposed}


class _DiscardVideo:
    def append_data(self, _frame):
        pass


def episode_rewards(outcome, reward_mode):
    if reward_mode not in ("sparse", "settled"):
        raise ValueError(f"Unknown RLT reward mode {reward_mode!r}")
    rewards = np.zeros(outcome["steps"], dtype=np.float32)
    if outcome["success"]:
        rewards[-1] = 1.0
    if reward_mode == "settled":
        for record in outcome["objects"]:
            tick = record.get("settled_tick")
            if tick is not None:
                if type(tick) is not int or not 1 <= tick <= len(rewards):
                    raise ValueError(f"Settled tick {tick!r} is outside the real rollout")
                rewards[tick - 1] += 0.1
    return rewards


def ingest_episode(learner, decisions, outcome, trace, reward_mode):
    """Validate selected chunks against native actions and ingest one real trajectory."""
    steps = outcome["steps"]
    queries = np.arange(0, steps, CHUNK_LEN)
    actions = trace["actions"]
    if not steps or len(decisions) != len(queries) or not np.array_equal(queries, trace["policy_query_steps"]):
        raise ValueError("RLT decisions disagree with the rollout's query ticks")
    if actions.shape != (steps, ACTION_DIM):
        raise ValueError("Invalid executed rollout action shape")
    rewards = episode_rewards(outcome, reward_mode)
    lengths = np.diff(np.r_[queries, steps])
    for position, (start, length) in enumerate(zip(queries, lengths)):
        if not np.array_equal(decisions[position].command[:length], actions[start:start + length]):
            raise ValueError(f"RLT plan differs from executed native actions at tick {start}")
    termination = outcome["termination"]
    if termination not in ("success", "escaped", "order_violation", "step_limit"):
        raise ValueError(f"Unexpected episode termination {termination!r}")
    if bool(outcome["success"]) != (termination == "success"):
        raise ValueError("The scene success flag and termination reason disagree")
    for position, (start, length) in enumerate(zip(queries, lengths)):
        decision = decisions[position]
        last = position == len(decisions) - 1
        learner.observe(RLTTransition(
            obs=decision.observation,
            commanded_chunk=decision.command,
            rewards=rewards[start:start + length],
            terminated=last and termination != "step_limit",
            truncated=last and termination == "step_limit",
            next_obs=None if last else decisions[position + 1].observation,
            source=decision.source,
        ))
    return {
        **trace,
        "rewards": rewards,
        "reward_ticks": np.flatnonzero(rewards) + 1,
        "valid_steps": lengths,
        "source": np.asarray([decision.source for decision in decisions]),
        "commanded_chunk": np.stack([decision.command for decision in decisions]),
        "reference_raw": np.stack([decision.raw_reference for decision in decisions]),
        "reference": np.stack([decision.observation.ref_chunk for decision in decisions]),
        "z_rl": np.stack([decision.observation.z_rl for decision in decisions]),
        "proprio": np.stack([decision.observation.proprio for decision in decisions]),
    }


def _read_panel(path):
    from three_visible_rollout import validate_trials

    content = path.read_bytes()
    if path.suffix == ".jsonl":
        trials = [json.loads(line) for line in content.splitlines() if line.strip()]
    else:
        trials = json.loads(content)
    validate_trials(trials)
    return trials, sha256(content).hexdigest()


def _json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _jsonl(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()


def _paired_eval(trials, panel_hash, make_scene, client, encoder, learner, output, *,
                 checkpoint_id, policy_id, max_steps):
    from three_visible_rollout import run_evaluation

    output.mkdir(parents=True, exist_ok=False)
    summaries, records = {}, {}
    for role, identifier in (("base", policy_id), ("actor", checkpoint_id)):
        policy = StageTwoPolicy(client, encoder, learner, use_actor=role == "actor", deterministic=True)
        arm = output / role
        summaries[role] = run_evaluation(
            trials, make_scene, policy, arm, max_steps=max_steps, checkpoint_id=identifier,
            panel_sha256=panel_hash,
        )
        trace_path = arm / "results/rollout/episodes.jsonl"
        records[role] = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    if not all(len(rows) == len(trials) for rows in records.values()):
        raise ValueError("Paired rollout did not finish every trial")
    matches = []
    for base, actor in zip(records["base"], records["actor"]):
        keys = ("trial_index", "seed", "order", "initial_observation_sha256", "initial_geometry")
        if any(base[key] != actor[key] for key in keys):
            raise ValueError(f"Paired rollout initial state differs at trial {base['trial_index']}")
        matches.append({
            "trial_index": base["trial_index"], "seed": base["seed"], "order": base["order"],
            "initial_observation_sha256": base["initial_observation_sha256"],
            "base_success": base["success"], "actor_success": actor["success"],
            "base_steps": base["steps"], "actor_steps": actor["steps"],
            "base_objects_settled": base["settled_count"], "actor_objects_settled": actor["settled_count"],
        })
    comparison = {"panel_sha256": panel_hash, "episodes": matches, "summaries": summaries}
    _json(output / "comparison.json", comparison)
    return comparison


def _train(args, client, encoder, make_scene):
    from three_visible_rollout import run_trial

    trials, train_hash = _read_panel(args.episodes)
    eval_trials, eval_hash = _read_panel(args.eval_panel)
    if {trial["seed"] for trial in trials} & {trial["seed"] for trial in eval_trials}:
        raise ValueError("Training and evaluation panels contain overlapping reset seeds")
    if not 1 <= args.warmup_episodes < len(trials):
        raise ValueError("Training needs at least one warmup episode and one online actor episode")
    config = RLTConfig(z_dim=encoder.embed_dim, replay_capacity=args.replay_capacity)
    if not 1 <= args.batch_size <= config.replay_capacity:
        raise ValueError("RLT batch size must fit the replay capacity")
    if args.warmup_updates < 0 or args.updates_per_chunk < 1:
        raise ValueError("Warmup updates must be nonnegative and online updates per chunk positive")
    learner = RLTLearner(config, device=args.device, seed=args.seed, backend=args.backend)
    run = args.output
    run.mkdir(parents=True, exist_ok=False)
    rollout = run / "results/rollout"
    rollout.mkdir(parents=True)
    from three_visible_rollout import digest_file

    _json(run / "manifest.json", {
        "train_panel_sha256": train_hash, "eval_panel_sha256": eval_hash, "policy_id": args.policy_id,
        "train_panel_path": str(args.episodes.resolve()), "eval_panel_path": str(args.eval_panel.resolve()),
        "token_path": str(args.token.resolve()), "token_sha256": digest_file(args.token),
        "learner_config": asdict(config), "seed": args.seed, "max_steps": args.max_steps,
        "network_backend": learner.backend, "reward_mode": args.reward_mode, "control": "full",
        "warmup_episodes": args.warmup_episodes, "warmup_updates": args.warmup_updates,
        "updates_per_chunk": args.updates_per_chunk, "batch_size": args.batch_size,
    })
    train_counts = Counter()
    scene = make_scene()
    policy = StageTwoPolicy(client, encoder, learner, use_actor=False, deterministic=False)
    try:
        with (rollout / "episodes.jsonl").open("x", encoding="utf-8") as episodes, \
                (rollout / "updates.jsonl").open("x", encoding="utf-8") as updates:
            for index, trial in enumerate(trials):
                policy.use_actor = index >= args.warmup_episodes
                row, trace = run_trial(trial, scene, policy, _DiscardVideo(), max_steps=args.max_steps)
                audit = ingest_episode(learner, policy.decisions, row, trace, args.reward_mode)
                telemetry = rollout / f"episode_{index:05d}.npz"
                with telemetry.open("xb") as handle:
                    np.savez_compressed(handle, **audit)
                row.update(source="actor" if policy.use_actor else "base", telemetry=telemetry.name,
                           training_reward_sum=float(audit["rewards"].sum()), replay_size=len(learner),
                           chunks=len(policy.decisions), completed=index + 1)
                _jsonl(episodes, row)
                train_counts[f"{row['source']}_episodes"] += 1
                train_counts[f"{row['source']}_chunks"] += len(policy.decisions)
                train_counts[f"{row['source']}_complete_successes"] += row["success"]
                train_counts["episodes_with_positive_full_reward"] += row["success"]
                finish_warmup = index + 1 == args.warmup_episodes
                if finish_warmup and len(learner) < args.batch_size:
                    raise ValueError(f"Warmup collected {len(learner)} chunks for batch size {args.batch_size}")
                count = args.warmup_updates if finish_warmup else 0
                if policy.use_actor:
                    count = args.updates_per_chunk * len(policy.decisions)
                for _ in range(count):
                    metrics = learner.update(args.batch_size, bc_only=finish_warmup)
                    _jsonl(updates, {"episode": index, **metrics})
                    train_counts["updates"] += 1
                    train_counts["actor_updates"] += metrics["actor_updated"]
                    train_counts["actor_updates_with_actor_data"] += bool(
                        metrics["actor_samples"] and metrics["actor_updated"]
                    )
                print(json.dumps({key: row[key] for key in (
                    "completed", "seed", "source", "success", "termination", "settled_count", "steps", "chunks"
                )}), flush=True)
    finally:
        scene.close()
    checkpoint = run / "learner.pt"
    learner.save(checkpoint)
    verified = RLTLearner.load(checkpoint, device=args.device)
    if verified.updates != learner.updates or len(verified) != len(learner):
        raise ValueError("Checkpoint reload did not preserve optimized replay state")
    _json(run / "results/training_summary.json", dict(train_counts))
    if not train_counts["actor_updates_with_actor_data"]:
        raise ValueError("No delayed actor update sampled an online actor transition")
    _paired_eval(eval_trials, eval_hash, make_scene, client, encoder, verified, run / "eval",
                 checkpoint_id=str(checkpoint), policy_id=args.policy_id, max_steps=args.max_steps)


def _eval(args, client, encoder, make_scene):
    trials, panel_hash = _read_panel(args.panel)
    learner = RLTLearner.load(args.learner, device=args.device)
    if learner.config.z_dim != encoder.embed_dim or learner.action_shape != (CHUNK_LEN, ACTION_DIM):
        raise ValueError("Encoder, learner and three-visible action dimensions do not agree")
    manifest = args.learner.parent / "manifest.json"
    if manifest.is_file():
        from three_visible_rollout import digest_file

        training = json.loads(manifest.read_text(encoding="utf-8"))
        expected = (training["eval_panel_sha256"], training["policy_id"], training["token_sha256"], training["max_steps"])
        if (panel_hash, args.policy_id, digest_file(args.token), args.max_steps) != expected:
            raise ValueError("Evaluation inputs differ from the locked training manifest")
    _paired_eval(trials, panel_hash, make_scene, client, encoder, learner, args.output,
                 checkpoint_id=str(args.learner), policy_id=args.policy_id, max_steps=args.max_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Warm up, learn from new simulator episodes, then evaluate the fixed panel")
    evaluate = sub.add_parser("eval", help="Re-run paired reference/actor evaluation")
    for target in (train, evaluate):
        target.add_argument("--policy-url", required=True)
        target.add_argument("--policy-id", required=True, help="Frozen OpenPI checkpoint identifier")
        target.add_argument("--token", required=True, type=Path)
        target.add_argument("--output", required=True, type=Path)
        target.add_argument("--max-steps", type=int, default=MAX_STEPS)
        target.add_argument("--device", default="cpu")
        target.add_argument("--token-device", default="cpu")
    train.add_argument("--episodes", required=True, type=Path, help="Fresh training reset panel JSON or JSONL")
    train.add_argument("--eval-panel", required=True, type=Path)
    train.add_argument("--warmup-episodes", type=int, default=5)
    train.add_argument("--warmup-updates", type=int, default=100)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--updates-per-chunk", type=int, default=5)
    train.add_argument("--replay-capacity", type=int, default=50_000)
    train.add_argument("--reward-mode", choices=("sparse", "settled"), default="sparse")
    train.add_argument("--backend", choices=("auto", "rlinf", "torch"), default="auto")
    train.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--learner", required=True, type=Path)
    evaluate.add_argument("--panel", required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.max_steps <= MAX_STEPS:
        parser.error(f"--max-steps must be between 1 and {MAX_STEPS}")
    from openpi_feature_service import OpenPIFeatureClient
    from three_visible_scene import Scene

    encoder = load_token_encoder(args.token, device=args.token_device)
    client = OpenPIFeatureClient(args.policy_url)
    run = _train if args.command == "train" else _eval
    run(args, client, encoder, Scene)


if __name__ == "__main__":
    main()

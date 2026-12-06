"""Continue RLT from a verified completed-episode state in a fresh output directory."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    result = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unchanged_ledger(path, expected_hash):
    raw = path.read_bytes()
    require(raw.endswith(b'\n') and sha256(raw).hexdigest() == expected_hash,
            f'Source ledger differs from verified reconstruction: {path.name}')
    return raw, [json.loads(line) for line in raw.splitlines()]


def restore_completed_prefix(args, trials, manifest, rollout):
    from dataclasses import asdict
    from rlt_learner import RLTLearner

    source = args.resume_source.resolve(strict=True)
    rebuild = args.resume_directory.resolve(strict=True)
    original = read(source / 'online/manifest.json')
    settings = tuple(key for key in manifest if key not in {'train_panel_path', 'eval_panel_path', 'token_path'})
    require(all(original[key] == manifest[key] for key in settings), 'RLT recovery must retain the original online configuration')
    require(not args.output.resolve().is_relative_to(source), 'RLT continuation requires a separate run')
    proof_path = rebuild / 'rebuild_proof.json'
    checkpoint = rebuild / 'learner.pt'
    proof = read(proof_path)
    require(Path(proof['source_run']) == source and proof['policy_id'] == manifest['policy_id']
            and all(proof[key] == manifest[key] for key in ('train_panel_sha256', 'eval_panel_sha256', 'token_sha256')),
            'Reconstruction is not bound to the original policy, token, and panels')
    require(digest(checkpoint) == proof['checkpoint_sha256'], 'Rebuilt learner hash mismatch')
    require(proof['max_command_abs_error'] == 0, 'Rebuilt policy commands were not bitwise identical')
    original_rollout = source / 'online/results/rollout'
    episode_raw, rows = unchanged_ledger(original_rollout / 'episodes.jsonl', proof['source_episode_ledger_sha256'])
    update_raw, updates = unchanged_ledger(original_rollout / 'updates.jsonl', proof['source_update_ledger_sha256'])
    start = proof['next_trial_index']
    require(args.warmup_episodes < start == len(rows) < len(trials), 'Invalid RLT continuation boundary')
    require(len(updates) == proof['verified_updates'], 'Only fully verified optimizer updates can be restored')
    counts = Counter()
    counts_per_episode = Counter(event['episode'] for event in updates)
    for index, (row, trial) in enumerate(zip(rows, trials[:start], strict=True)):
        role = 'base' if index < args.warmup_episodes else 'actor'
        expected_updates = row['chunks'] * args.updates_per_chunk if role == 'actor' else 0
        if index == args.warmup_episodes - 1:
            expected_updates = args.warmup_updates
        require(all(row[key] == trial[key] for key in ('trial_index', 'seed', 'order')) and row['source'] == role
                and row['completed'] == index + 1 and counts_per_episode[index] == expected_updates,
                f'Reconstruction does not end after a completed training episode: {index}')
        counts[f'{role}_episodes'] += 1
        counts[f'{role}_chunks'] += row['chunks']
        counts[f'{role}_complete_successes'] += row['success']
        counts['episodes_with_positive_full_reward'] += row['success']
    require(not set(counts_per_episode) - set(range(start)), 'Source update ledger exceeds the recovery boundary')
    require(counts['actor_chunks'] == proof['verified_actor_commands'], 'Missing verified exploration commands')
    counts['updates'] = len(updates)
    counts['actor_updates'] = sum(event['actor_updated'] for event in updates)
    counts['actor_updates_with_actor_data'] = sum(event['actor_updated'] and bool(event['actor_samples']) for event in updates)

    learner = RLTLearner.load(checkpoint, device=args.device)
    require(asdict(learner.config) == manifest['learner_config'] and learner.backend == manifest['network_backend']
            and learner.updates == len(updates) and len(learner) == rows[-1]['replay_size'] == proof['replay_size'],
            'Rebuilt learner configuration, update count, or replay size disagrees with source')
    for index, row in enumerate(rows):
        name = f'episode_{index:05d}.npz'
        require(row['telemetry'] == name and digest(original_rollout / name) == proof['telemetry_sha256'][name],
                f'Source telemetry differs from verified reconstruction: {name}')
        # The continuation only appends new episode indices. The original telemetry stays read-only.
        (rollout / name).hardlink_to(original_rollout / name)
    for name, data in (('episodes.jsonl', episode_raw), ('updates.jsonl', update_raw)):
        with (rollout / name).open('xb') as stream:
            stream.write(data)
    manifest['recovered_prefix'] = {'source_run': str(source), 'proof': str(proof_path),
                                    'rebuild_checkpoint_sha256': proof['checkpoint_sha256'],
                                    'episodes': start, 'updates': len(updates)}
    print(json.dumps({'resumed_after': start, 'resumed_updates': len(updates)}), flush=True)
    return learner, start, counts


def patch(source):
    guarded_edits = (
        ('    _json(run / "manifest.json", {\n', '    manifest = {\n'),
        ('    })\n    train_counts = Counter()\n    scene = make_scene()\n',
         '    }\n'
         '    from resume_rlt_state import restore_completed_prefix\n'
         '    learner, start, train_counts = restore_completed_prefix(args, trials, manifest, rollout)\n'
         '    _json(run / "manifest.json", manifest)\n'
         '    progress = run / "checkpoints"\n'
         '    progress.mkdir()\n'
         '    scene = make_scene()\n'),
        ('with (rollout / "episodes.jsonl").open("x", encoding="utf-8") as episodes, \\\n'
         '                (rollout / "updates.jsonl").open("x", encoding="utf-8") as updates:\n'
         '            for index, trial in enumerate(trials):\n',
         'with (rollout / "episodes.jsonl").open("a", encoding="utf-8") as episodes, \\\n'
         '                (rollout / "updates.jsonl").open("a", encoding="utf-8") as updates:\n'
         '            for index, trial in enumerate(trials[start:], start=start):\n'),
        ('                print(json.dumps({key: row[key] for key in (\n',
         '                if (index + 1) % 8 == 0 and index + 1 < len(trials):\n'
         '                    learner.save(progress / f"episode_{index+1:04d}.pt")\n'
         '                print(json.dumps({key: row[key] for key in (\n'),
        ('    train.add_argument("--seed", type=int, default=0)\n',
         '    train.add_argument("--seed", type=int, default=0)\n'
         '    train.add_argument("--resume-source", required=True, type=Path)\n'
         '    train.add_argument("--resume-directory", required=True, type=Path)\n'),
    )
    for old, new in guarded_edits:
        require(source.count(old) == 1, 'Online driver differs from its verified recovery template')
        source = source.replace(old, new)
    return source


if __name__ == '__main__':
    operation, raw_source, raw_destination = sys.argv[1:]
    require(operation == 'patch', 'Expected: patch SOURCE DESTINATION')
    contents = patch(Path(raw_source).read_text(encoding='utf-8'))
    result_path = Path(raw_destination)
    compile(contents, str(result_path), 'exec')
    with result_path.open('x', encoding='utf-8') as stream:
        stream.write(contents)


"""Rebuild a formal RLT learner at the last fully logged training episode."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random
import sys


METRIC_REL_TOL = 1e-6
METRIC_ABS_TOL = 1e-8
TRIAL_KEYS = ('trial_index', 'seed', 'order')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def read_jsonl(path):
    data = path.read_bytes()
    rows = []
    for number, line in enumerate(data.splitlines(keepends=True), 1):
        require(line.endswith(b'\n'), f'Incomplete line {number} in {path.name}')
        rows.append(json.loads(line))
    return rows, sha256(data).hexdigest()


def digest(path):
    value = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def rng_digests(learner):
    return {
        'sample_rng_sha256': sha256(json.dumps(learner.sample_rng.getstate()).encode()).hexdigest(),
        'model_rng_sha256': sha256(learner.model_rng.get_state().numpy().tobytes()).hexdigest(),
    }


def update_plan(episodes, updates, panel, manifest):
    """Require a complete optimizer block for every saved episode."""
    warmup = manifest['warmup_episodes']
    require(0 < warmup < len(episodes) <= len(panel), 'Missing complete online actor episodes')
    plan = []
    offset = 0
    for i, episode in enumerate(episodes):
        actor = i >= warmup
        require(episode['trial_index'] == i and episode['completed'] == i + 1
                and all(episode[key] == panel[i][key] for key in TRIAL_KEYS)
                and episode['source'] == ('actor' if actor else 'base')
                and episode['telemetry'] == f'episode_{i:05d}.npz'
                and 0 < episode['steps'] <= manifest['max_steps'] and episode['chunks'] > 0,
                f'Training record does not match the locked panel at trial {i}')
        bc_only = i + 1 == warmup
        count = manifest['updates_per_chunk'] * episode['chunks'] if actor else (
            manifest['warmup_updates'] if bc_only else 0
        )
        expected = updates[offset:offset + count]
        require(len(expected) == count and all(
            row['episode'] == i and row['updates'] == offset + j + 1 and row['bc_only'] is bc_only
            for j, row in enumerate(expected)
        ), f'Missing or out-of-order optimizer records at trial {i}')
        plan.append((episode, bc_only, expected))
        offset += count
    require(offset == len(updates), 'Unexpected optimizer records after the last complete episode')
    return plan


def compare_metrics(actual, expected, max_errors):
    number = expected['updates']
    require(actual.keys() == expected.keys() - {'episode'}, f'Metric schema mismatch at update {number}')
    for name, observed in actual.items():
        wanted = expected[name]
        if type(observed) is float:
            require(isfinite(observed) and isfinite(wanted)
                    and isclose(observed, wanted, rel_tol=METRIC_REL_TOL, abs_tol=METRIC_ABS_TOL),
                    f'Update {number} {name} mismatch: replayed {observed!r}, recorded {wanted!r}')
            max_errors[name] = max(max_errors.get(name, 0.0), abs(observed - wanted))
        else:
            require(type(observed) is type(wanted) and observed == wanted,
                    f'Update {number} {name} mismatch: replayed {observed!r}, recorded {wanted!r}')


def rebuild(source, output):
    source = Path(source).resolve(strict=True)
    output = Path(output).resolve()
    require(not output.is_relative_to(source) and not output.exists(),
            'Output must be a new directory outside the source run')
    require(output.parent.is_dir(), 'Output parent directory does not exist')
    configs = source / 'configs'
    staged_sources = read_json(source / 'manifest.json')['source_sha256']
    python_files = ('rlt_learner.py', 'run_rlt_online.py', 'train_rlt_token.py')
    for name in python_files:
        require(digest(configs / name) == staged_sources[name], f'Original source hash mismatch: {name}')

    import numpy as np
    import torch

    sys.path.insert(0, str(configs))
    from rlt_learner import RLTConfig, RLTLearner, RLTObservation
    from run_rlt_online import Decision, ingest_episode

    require(torch.get_num_threads() == 2, 'Use the original two CPU threads (OMP_NUM_THREADS=2)')
    online = source / 'online'
    manifest = read_json(online / 'manifest.json')
    require(manifest['network_backend'] == 'torch' and manifest['control'] == 'full',
            'Expected the original full-control Torch RLT learner')
    panel_path = configs / 'online_panel.json'
    token_path = source / 'token.pt'
    require(Path(manifest['train_panel_path']) == panel_path
            and staged_sources['online_panel.json'] == manifest['train_panel_sha256'] == digest(panel_path)
            and Path(manifest['token_path']) == token_path and manifest['token_sha256'] == digest(token_path),
            'Original training panel or token fingerprint mismatch')
    training_panel = read_json(panel_path)
    ledger = online / 'results/rollout'
    episodes_path, updates_path = ledger / 'episodes.jsonl', ledger / 'updates.jsonl'
    episodes, episodes_hash = read_jsonl(episodes_path)
    updates, updates_hash = read_jsonl(updates_path)
    plan = update_plan(episodes, updates, training_panel, manifest)

    learner = RLTLearner(RLTConfig(**manifest['learner_config']), device='cpu',
                         seed=manifest['seed'], backend=manifest['network_backend'])
    sample_audit = Random(manifest['seed'])
    batch_size = manifest['batch_size']
    max_errors = {}
    sources = Counter()
    source_hashes = {}
    for episode, bc_only, expected in plan:
        trial = episode['trial_index']
        source_label = episode['source']
        telemetry_path = ledger / episode['telemetry']
        archive = telemetry_path.read_bytes()
        source_hashes[telemetry_path.name] = sha256(archive).hexdigest()
        with np.load(BytesIO(archive), allow_pickle=False) as saved:
            telemetry = {key: saved[key] for key in saved.files}
        require(all(len(telemetry[key]) == episode['chunks'] for key in (
            'z_rl', 'proprio', 'reference', 'reference_raw', 'commanded_chunk', 'valid_steps', 'source',
        )), f'Telemetry chunk count mismatch at trial {trial}')
        decisions = []
        for index in range(episode['chunks']):
            obs = RLTObservation(telemetry['z_rl'][index], telemetry['proprio'][index],
                                 telemetry['reference'][index])
            raw_ref = telemetry['reference_raw'][index]
            require(telemetry['source'][index] == source_label
                    and np.array_equal(obs.ref_chunk, np.clip(raw_ref, -1.0, 1.0)),
                    f'Action provenance mismatch at trial {trial}, chunk {index}')
            command = learner.act(obs, deterministic=False) if source_label == 'actor' else obs.ref_chunk
            require(np.array_equal(command, telemetry['commanded_chunk'][index]),
                    f'Exact command mismatch at trial {trial}, chunk {index}')
            decisions.append(Decision(obs, raw_ref, command, source_label))
        trace = {key: telemetry[key] for key in ('actions', 'states', 'policy_query_steps')}
        audit = ingest_episode(learner, decisions, episode, trace, manifest['reward_mode'])
        require(len(learner) == episode['replay_size']
                and float(audit['rewards'].sum()) == episode['training_reward_sum']
                and all(np.array_equal(audit[key], telemetry[key]) for key in (
                    'valid_steps', 'rewards', 'reward_ticks',
                )), f'Ingested rewards, durations or replay size differ at trial {trial}')
        sources[source_label] += len(decisions)
        for entry in expected:
            sample_audit.sample(range(len(learner)), batch_size)
            compare_metrics(learner.update(batch_size, bc_only=bc_only), entry, max_errors)
        if (trial + 1) % 10 == 0 or trial + 1 == len(episodes):
            print(json.dumps({'episodes_verified': trial + 1, 'updates_verified': learner.updates}), flush=True)

    require(learner.sample_rng.getstate() == sample_audit.getstate(), 'Replay sampler RNG disagrees with draw audit')
    require(digest(episodes_path) == episodes_hash and digest(updates_path) == updates_hash,
            'Source ledgers changed during recovery')
    rng = rng_digests(learner)
    output.mkdir()
    checkpoint = output / 'learner.pt'
    learner.save(checkpoint)
    reloaded = RLTLearner.load(checkpoint, device='cpu')
    require(reloaded.updates == learner.updates == len(updates) and len(reloaded) == len(learner)
            and reloaded.replay_cursor == learner.replay_cursor and rng_digests(reloaded) == rng,
            'Recovered checkpoint reload did not preserve the replay and RNG boundary')
    next_index = len(episodes)
    proof = {
        'source_run': str(source), 'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint),
        'policy_id': manifest['policy_id'], 'token_sha256': manifest['token_sha256'],
        'train_panel_sha256': manifest['train_panel_sha256'], 'eval_panel_sha256': manifest['eval_panel_sha256'],
        'source_episode_ledger': str(episodes_path), 'source_update_ledger': str(updates_path),
        'source_episode_ledger_sha256': episodes_hash, 'source_update_ledger_sha256': updates_hash,
        'source_train_panel': str(panel_path), 'source_token': str(token_path),
        'telemetry_sha256': source_hashes, 'source_sha256': {name: staged_sources[name] for name in python_files},
        'verified_episodes': next_index, 'verified_updates': learner.updates, 'verified_command_chunks': dict(sources),
        'verified_actor_commands': sources['actor'], 'max_command_abs_error': 0.0,
        'replay_size': len(learner), 'replay_cursor': learner.replay_cursor,
        'next_trial_index': next_index,
        'next_trial_seed': training_panel[next_index]['seed'] if next_index < len(training_panel) else None,
        'metric_relative_tolerance': METRIC_REL_TOL, 'metric_absolute_tolerance': METRIC_ABS_TOL,
        'metric_max_absolute_error': max_errors, 'torch_version': str(torch.__version__),
        'torch_threads': torch.get_num_threads(), **rng,
    }
    pending_proof = output / '.rebuild_proof.json'
    with pending_proof.open('x', encoding='utf-8') as handle:
        json.dump(proof, handle, indent=2, allow_nan=False)
        handle.write('\n')
    pending_proof.replace(output / 'rebuild_proof.json')
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        proof = rebuild(args.source_run, args.output)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, f'RLT replay verification failed: {exc}\n')
    print(json.dumps({key: proof[key] for key in (
        'checkpoint', 'verified_episodes', 'verified_updates', 'next_trial_index', 'next_trial_seed',
    )}), flush=True)


if __name__ == '__main__':
    main()


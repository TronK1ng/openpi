"""Audit and compare per-episode outcomes on the fixed three-object panel."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import median


def read_arm(path, expected, panel_hash):
    outputs = path / 'results/rollout'
    summary = json.loads((outputs / 'summary.json').read_text())
    episodes = [json.loads(line) for line in (outputs / 'episodes.jsonl').read_text().splitlines()]
    n = len(expected)
    if (summary['panel_sha256'] != panel_hash or summary['requested_episodes'] != n
            or summary['skipped_episodes'] != 0 or summary['completed_episodes'] != n or len(episodes) != n):
        raise ValueError(f'Incomplete evaluation or wrong panel at {path}')
    result = []
    for spec, episode in zip(expected, episodes, strict=True):
        if any(episode.get(key) != spec[key] for key in ('trial_index', 'seed', 'order')):
            raise ValueError(f'Per-episode trial identifiers disagree at {path}')
        if type(episode['success']) is not bool or not 0 <= episode['settled_count'] <= 3 or not 1 <= episode['steps'] <= 650:
            raise ValueError(f'Impossible rollout at {path}')
        if episode['success'] and (episode['settled_count'] != 3 or episode['termination'] != 'success'):
            raise ValueError(f'Complete success without three settled placements at {path}')
        telemetry = outputs / episode['telemetry']
        video = outputs / episode['video']
        if not telemetry.is_file() or not video.is_file() or video.stat().st_size == 0:
            raise ValueError(f'Missing telemetry or video at {path}')
        result.append(episode)
    if sum(row['success'] for row in result) != summary['successes']:
        raise ValueError(f'Summary success count does not match rollouts at {path}')
    return result, summary


def arm_metrics(rows):
    successful_steps = [row['steps'] for row in rows if row['success']]
    return {'episodes': len(rows), 'successes': len(successful_steps), 'success_rate': len(successful_steps)/len(rows),
            'reached_placement_prefix': [sum(row['settled_count'] >= prefix for row in rows) for prefix in (1, 2, 3)],
            'success_median_steps': median(successful_steps) if successful_steps else None,
            'terminations': dict(Counter(row['termination'] for row in rows)),
            'mean_steps': sum(row['steps'] for row in rows)/len(rows)}


def compare_pairs(reference, policy):
    paired = list(zip(reference, policy, strict=True))
    if any(base['initial_geometry'] != other['initial_geometry'] for base, other in paired):
        raise ValueError('Paired evaluation initial geometry differs')
    discordant = Counter((row['success'], other['success']) for row, other in paired)
    gained, lost = discordant[False, True], discordant[True, False]
    n = gained + lost
    p_exact = min(1, 2*sum(comb(n, k) for k in range(min(gained, lost)+1))/2**n) if n else 1.0
    return {'gained_successes': gained, 'lost_successes': lost,
            'success_rate_difference_pp': 100*(gained-lost)/len(paired), 'mcnemar_exact_p': p_exact,
            'same_initial_observation_hashes': sum(
                row['initial_observation_sha256'] == other['initial_observation_sha256'] for row, other in paired)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('panel', 'sft', 'recap', 'rlt-reference', 'rlt', 'output'):
        p.add_argument(f'--{name}', type=Path, required=True)
    args = p.parse_args()
    panel = args.panel.read_bytes()
    digest = sha256(panel).hexdigest()
    trials = json.loads(panel)
    if not trials or len({row['seed'] for row in trials}) != len(trials):
        raise ValueError('The shared panel must contain unique trials')
    paths = {'sft': args.sft, 'recap': args.recap, 'rlt_reference': args.rlt_reference, 'rlt': args.rlt}
    evaluations = {name: read_arm(path, trials, digest) for name, path in paths.items()}
    protocol = evaluations['sft'][1]['protocol']
    if any(summary['protocol'] != protocol for _, summary in evaluations.values()):
        raise ValueError('Evaluation control protocols differ')
    metrics = {name: arm_metrics(rows) | {'checkpoint': summary['checkpoint']} for name, (rows, summary) in evaluations.items()}
    comparisons = {f'{candidate}_vs_{reference}': compare_pairs(evaluations[reference][0], evaluations[candidate][0])
                   for candidate, reference in (('recap', 'sft'), ('rlt', 'sft'), ('rlt', 'rlt_reference'))}
    episodes = [dict(trial) | {name: {key: evaluations[name][0][index][key] for key in (
        'success', 'steps', 'settled_count', 'termination')} for name in paths} for index, trial in enumerate(trials)]
    result = {'panel_sha256': digest, 'protocol': protocol, 'metrics': metrics, 'comparisons': comparisons,
              'episodes': episodes}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'metrics': metrics, 'comparisons': comparisons}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()

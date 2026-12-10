"""Independent CSV reconstruction of A/C means, paired contrasts and intervals."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np


KEYS = ('study', 'scale', 'samples', 'delta', 'alpha', 'method', 'steps', 'state', 'teacher_mode')
METRICS = ('true_return', 'objective', 'objective_gap', 'good_rate', 'bad_rate', 'other_rate',
           'movement_mse', 'teacher_mse', 'projected_gradient_mse', 'basin_disagreement')


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='') as f: rows = list(csv.DictReader(f))
    for r in rows:
        for k in ('scale', 'delta', 'alpha'): 
            if k in r: r[k] = float(r[k])
        for k in ('samples', 'steps', 'seed', 'seeds', 'count'):
            if k in r: r[k] = int(r[k])
        for k in (*METRICS, *(m+'_sd' for m in METRICS), 'mean', 'lower', 'upper'):
            if k in r: r[k] = float(r[k]) if r[k] else None
    return rows


def comparison_keys(name, mode):
    def key(study='local', scale=1., n=0, delta=.6, alpha=0., method='student', step=1200):
        return study, scale, n, delta, alpha, method, step, 'mean', mode
    match = re.fullmatch(r'accessible_minus_narrow_(.+)_T(\d+)', name)
    if match:
        method, step = match[1], int(match[2])
        return key(study='accessible', method=method, step=step), key(method=method, step=step)
    match = re.fullmatch(r'neural_minus_independent_pg_gap([\d.]+)_d([\d.]+)_a([\d.]+)', name)
    if match:
        scale, delta, alpha = map(float, match.groups())
        return key(scale=scale, delta=delta, alpha=alpha), key(scale=scale, delta=delta, alpha=alpha, method='pg_0.005')
    match = re.fullmatch(r'student_T6000_minus_T1200_n(\d+)_a([\d.]+)', name)
    if match:
        n, alpha = int(match[1]), float(match[2])
        return key(study='learned', n=n, delta=-1., alpha=alpha, step=6000), key(study='learned', n=n, delta=-1., alpha=alpha)
    match = re.fullmatch(r'student_minus_ranking_n(\d+)_a([\d.]+)_T(\d+)', name)
    if match:
        n, alpha, step = int(match[1]), float(match[2]), int(match[3])
        return key(study='learned', n=n, delta=-1., alpha=alpha, step=step), key(study='learned', n=n, delta=-1., alpha=alpha, method='ranking', step=-1)
    match = re.fullmatch(r'penalty1_minus_0_n(\d+)_(.+)_T(-?\d+)', name)
    assert match, name
    n, method, step = int(match[1]), match[2], int(match[3])
    return key(study='learned', n=n, delta=-1., alpha=1., method=method, step=step), key(study='learned', n=n, delta=-1., method=method, step=step)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, default=Path('outputs/mechanism_learned_v1'))
    args = parser.parse_args(); root = args.output/'results/summary'
    rows = read(root/'per_seed.csv.gz'); means = read(root/'means.csv'); intervals = read(root/'intervals.csv')
    raw = read(root/'contrasts_per_seed.csv'); paired = read(root/'contrasts.csv')
    lookup = {}; groups = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in KEYS)
        assert (key, r['seed']) not in lookup
        lookup[key, r['seed']] = r; groups[key].append(r)
    mean_checks = 0
    for r in means:
        members = groups[tuple(r[k] for k in KEYS)]
        assert r['seeds'] == len(members)
        assert sorted(v['seed'] for v in members) == list(range(1001, 1001+len(members)))
        for metric in METRICS:
            v = np.array([m[metric] for m in members if m[metric] is not None])
            if not len(v): assert r[metric] is None
            else: np.testing.assert_allclose(v.mean(), r[metric], atol=2e-14, rtol=1e-13)
            if len(v)>1: np.testing.assert_allclose(v.std(ddof=1), r[metric+'_sd'], atol=2e-14, rtol=1e-13)
            mean_checks += 1
    draws = {n:np.random.default_rng(2026).integers(n, size=(10000, n)) for n in (10, 20)}
    def verify_interval(record, members):
        members = sorted(members, key=lambda r:r['seed'])
        v = np.array([float(r[record['metric']]) for r in members]); n = len(v)
        lo, hi = np.quantile(np.mean(v[draws[n]], axis=1), [.025, .975])
        np.testing.assert_allclose([v.mean(), lo, hi], [record['mean'], record['lower'], record['upper']], atol=2e-14, rtol=1e-13)
        assert record['seeds'] == n
    for r in intervals: verify_interval(r, groups[tuple(r[k] for k in KEYS)])
    contrast_groups = defaultdict(list)
    for r in raw:
        lkey, rkey = comparison_keys(r['contrast'], r['teacher_mode'])
        left, right = lookup[lkey, r['seed']], lookup[rkey, r['seed']]
        for metric in METRICS:
            if left[metric] is None or right[metric] is None: assert r[metric] is None
            else: np.testing.assert_allclose(left[metric]-right[metric], r[metric], atol=2e-14, rtol=1e-13)
        contrast_groups[r['contrast'], r['teacher_mode']].append(r)
    for r in paired: verify_interval(r, contrast_groups[r['contrast'], r['teacher_mode']])
    diagnostic = read(root/'learned_diagnostics_per_seed.csv')
    diagnostic_intervals = read(root/'learned_diagnostics_intervals.csv')
    diagnostic_groups = defaultdict(list)
    for r in diagnostic: diagnostic_groups[r['samples'], r['state']].append(r)
    for r in diagnostic_intervals: verify_interval(r, diagnostic_groups[r['samples'], r['state']])
    # Direct reward formula, independently reconstructing candidate losses.
    def reward(a):
        g = np.array([-.9, .9, -.6]).reshape((3,)+(1,)*(a.ndim-1))
        b = np.array([.9, -.9, .7]).reshape((3,)+(1,)*(a.ndim-1))
        return .1+.9*np.exp(-.5*((a-g)/.2)**2)+.4*np.exp(-.5*((a-b)/.25)**2)
    roots = json.loads((args.output/'results/mechanism/gap_1/roots_d0.json').read_text())
    maxima = np.array([max(r['score'] for r in roots if r['state'] == s and r['type'] == 'maximum') for s in range(3)])
    for seed in range(1001, 1011):
        folder = args.output/'results/learned_critic'/f'seed_{seed}'
        with np.load(folder/'inputs.npz') as d: best = reward(d['candidates']).max(-1)
        for count in (100, 1000):
            with np.load(folder/f'n{count}/a0.npz') as d: selected = reward(d['selector'])
            for state in range(3):
                r = next(r for r in diagnostic_groups[count, str(state)] if r['seed'] == seed)
                np.testing.assert_allclose([float(r['coverage_loss']), float(r['ranking_loss']), float(r['total_return_loss'])],
                    [(maxima[state]-best[state]).mean(), (best[state]-selected[state]).mean(), (maxima[state]-selected[state]).mean()], atol=2e-14)
    sources = []
    for name in ('per_seed.csv.gz', 'means.csv', 'intervals.csv', 'contrasts_per_seed.csv', 'contrasts.csv', 'critic_diagnostics_per_seed.csv', 'learned_diagnostics_per_seed.csv', 'learned_diagnostics_intervals.csv', 'audit_A.json', 'audit_C.json'):
        path = root/name
        sources.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    result = dict(seed_rows=len(rows), mean_metric_checks=mean_checks, interval_checks=len(intervals),
        paired_seed_checks=len(raw), paired_interval_checks=len(paired), diagnostic_interval_checks=len(diagnostic_intervals),
        candidate_decompositions=60, bootstrap_seed=2026, resamples=10000, sources=sources)
    (root/'independent_check.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k, v in result.items() if k != 'sources'}, indent=2))


if __name__ == '__main__': main()

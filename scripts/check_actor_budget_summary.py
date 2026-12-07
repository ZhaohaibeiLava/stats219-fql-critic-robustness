"""Independently recompute same-budget drops and all paired intervals."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,default=Path('outputs/actor_budget_v1'))
    args = cli.parse_args()
    root = args.output/'results/actor_budget'
    summary = root/'summary'
    manifest = json.loads((root/'config.json').read_text())
    rows = read(summary/'per_seed.csv')
    intervals = read(summary/'intervals.csv')
    key = lambda r:(r['family'],float(r['strength']),float(r['alpha']),int(r['steps']),r['teacher_mode'])
    groups = defaultdict(list)
    lookup = {}
    for row in rows:
        k = (int(row['seed']),*key(row))
        assert k not in lookup
        lookup[k] = row
        groups[key(row)].append(row)
    for (seed,family,t,alpha,step,mode),row in lookup.items():
        clean = lookup[(seed,family,0,alpha,step,mode)]
        baseline = lookup[(seed,family,t,alpha,1200,mode)]
        original_clean = lookup[(seed,family,0,alpha,1200,mode)]
        for metric,computed in [
            ('drop',float(clean['true_return'])-float(row['true_return'])),
            ('selector_drop',float(clean['selector_return'])-float(row['selector_return'])),
            ('reference_drop',float(clean['reference_return'])-float(row['reference_return'])),
            ('return_change_1200',float(row['true_return'])-float(baseline['true_return'])),
            ('gap_reduction_1200',float(baseline['objective_gap'])-float(row['objective_gap'])),
            ('clean_return_change_1200',float(clean['true_return'])-float(original_clean['true_return'])),
            ('drop_change_1200',float(row['drop'])-(float(original_clean['true_return'])-float(baseline['true_return'])))]:
            np.testing.assert_allclose(float(row[metric]),computed,atol=1e-12,rtol=0)
        np.testing.assert_allclose(float(row['objective'])-float(baseline['objective']),
                                   float(row['gap_reduction_1200']),atol=1e-12,rtol=0)
        np.testing.assert_allclose(float(row['drop_change_1200']),
            float(row['clean_return_change_1200'])-float(row['return_change_1200']),atol=1e-12,rtol=0)
    seeds = manifest['seeds']
    draws = np.random.default_rng(manifest['bootstrap_seed']).integers(len(seeds),
        size=(manifest['resamples'],len(seeds)))
    checked = 0
    for row in intervals:
        members = sorted(groups[key(row)],key=lambda r:int(r['seed']))
        assert [int(r['seed']) for r in members] == seeds
        values = np.asarray([float(r[row['metric']]) for r in members])
        actual = [values.mean(),*np.quantile(values[draws].mean(axis=1),[.025,.975])]
        np.testing.assert_allclose(actual,[float(row[k]) for k in ['mean','lower','upper']],atol=2e-12,rtol=0)
        checked += 1
    contrasts = read(summary/'penalty_contrasts_per_seed.csv')
    for row in contrasts:
        seed,family,t,step = int(row['seed']),row['family'],float(row['strength']),int(row['steps'])
        zero = lookup[(seed,family,t,0,step,'all')]
        one = lookup[(seed,family,t,1,step,'all')]
        actor_effect = float(zero['drop'])-float(one['drop'])
        rank_effect = float(zero['selector_drop'])-float(one['selector_drop'])
        np.testing.assert_allclose([float(row[k]) for k in ['penalty_return_difference',
            'penalty_drop_benefit','ranking_penalty_drop_benefit','solver_penalty_interaction']],
            [float(one['true_return'])-float(zero['true_return']),actor_effect,rank_effect,rank_effect-actor_effect],
            atol=1e-12,rtol=0)
    for row in read(summary/'penalty_contrasts.csv'):
        members = sorted([r for r in contrasts if r['family']==row['family'] and
            float(r['strength'])==float(row['strength']) and int(r['steps'])==int(row['steps'])],
            key=lambda r:int(r['seed']))
        assert [int(r['seed']) for r in members] == seeds
        values = np.array([float(r[row['metric']]) for r in members])
        actual = [values.mean(),*np.quantile(values[draws].mean(axis=1),[.025,.975])]
        np.testing.assert_allclose(actual,[float(row[k]) for k in ['mean','lower','upper']],atol=2e-12,rtol=0)
        checked += 1
    for row in read(summary/'training_change_counts.csv'):
        selected = [lookup[(seed,row['family'],float(row['strength']),float(row['alpha']),int(row['steps']),'all')]
                    for seed in seeds]
        improved = np.array([float(r['gap_reduction_1200'])>1e-6 for r in selected])
        down = np.array([float(r['return_change_1200']) < -1e-6 for r in selected])
        up = np.array([float(r['return_change_1200']) > 1e-6 for r in selected])
        assert [int(row[k]) for k in ['objective_improved','return_decreased',
            'objective_improved_return_decreased','objective_improved_return_increased']] == [
                int(improved.sum()),int(down.sum()),int((improved&down).sum()),int((improved&up).sum())]
    files = ['per_seed.csv','intervals.csv','penalty_contrasts.csv','penalty_contrasts_per_seed.csv',
             'training_change_counts.csv','numerical_checks.csv','unpenalized_capacity_witness.csv','audit.json']
    provenance = dict(independently_checked_estimates=checked,seed_rows=len(rows),
        sources=[dict(path=str((summary/name).relative_to(args.output)),
            sha256=hashlib.sha256((summary/name).read_bytes()).hexdigest()) for name in files])
    (summary/'independent_check.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(f'PASS: {len(rows)} seed/subgroup records, {checked} means and paired intervals; same-budget baselines verified.')


if __name__=='__main__':
    main()

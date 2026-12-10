"""Independently recompute phase means and paired seed-level penalty contrasts."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as stream:
        return list(csv.DictReader(stream))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,default=Path('outputs/critical_region_v1'))
    args=cli.parse_args()
    folder=args.output/'results/critical_region/summary'
    rows=read(folder/'per_seed.csv.gz')
    keys=('scale','alpha','delta','method','state','teacher_mode')
    metrics=('true_return','objective_gap','bad_rate','other_rate','center_pred_bad',
             'disagreement','away_disagreement','ambiguity_fraction')
    groups=defaultdict(list)
    lookup={}
    for row in rows:
        key=tuple(row[k] for k in keys)
        groups[key].append(row)
        individual=(row['seed'],*key)
        assert individual not in lookup
        lookup[individual]=row
        if row['count']!='0':
            assert float(row['objective_gap'])>=-1e-10
    checked=0
    for mean in read(folder/'means.csv'):
        members=groups[tuple(mean[k] for k in keys)]
        assert sorted(int(r['seed']) for r in members)==list(range(1001,1021))
        for metric in metrics:
            v=np.array([float(r[metric]) for r in members if r[metric]!=''])
            assert int(mean[metric+'_valid_seeds'])==len(v)
            if len(v):
                np.testing.assert_allclose(float(mean[metric]),v.mean(),rtol=0,atol=1e-12)
                if len(v)>1:
                    np.testing.assert_allclose(float(mean[metric+'_sd']),v.std(ddof=1),rtol=0,atol=1e-12)
                checked+=1
            else:
                assert mean[metric]==''
    raw_contrasts=read(folder/'contrasts_per_seed.csv')
    for row in raw_contrasts:
        seed,scale,a,method,mode=(row[k] for k in ('seed','scale','alpha','method','teacher_mode'))
        def val(alpha,delta,metric):
            return np.mean([float(lookup[seed,scale,alpha,delta,method,str(s),mode][metric]) for s in range(3)])
        effect=val(a,'0.6','true_return')-val('0.0','0.6','true_return')
        baseline=val(a,'0.0','true_return')-val('0.0','0.0','true_return')
        bad=val(a,'0.6','bad_rate')-val('0.0','0.6','bad_rate')
        np.testing.assert_allclose([float(row[k]) for k in ('return_effect','bad_rate_effect','drop_benefit')],
                                   [effect,bad,effect-baseline],rtol=0,atol=1e-12)
    draws=np.random.default_rng(2026).integers(20,size=(10000,20))
    contrasts=read(folder/'contrasts.csv')
    for row in contrasts:
        members=sorted([r for r in raw_contrasts if all(r[k]==row[k] for k in ('scale','method','teacher_mode','alpha','delta'))],
                       key=lambda r:int(r['seed']))
        assert [int(r['seed']) for r in members]==list(range(1001,1021))
        v=np.array([float(r[row['metric']]) for r in members])
        expected=[v.mean(),*np.quantile(v[draws].mean(1),[.025,.975])]
        np.testing.assert_allclose([float(row[k]) for k in ('mean','lower','upper')],expected,rtol=0,atol=2e-12)
    budget=args.output/'results/budget_reference'
    b_rows=read(budget/'per_seed.csv')
    budget_intervals=read(budget/'intervals.csv')
    for row in budget_intervals:
        members=sorted([r for r in b_rows if all(r[k]==row[k] for k in ('family','delta','alpha','steps'))],
                       key=lambda r:int(r['seed']))
        assert [int(r['seed']) for r in members]==list(range(1001,1021))
        v=np.array([float(r[row['metric']]) for r in members])
        expected=[v.mean(),*np.quantile(v[draws].mean(1),[.025,.975])]
        np.testing.assert_allclose([float(row[k]) for k in ('mean','lower','upper')],expected,rtol=0,atol=2e-12)
    accuracy_groups=defaultdict(list)
    for row in rows:
        if row['teacher_mode']=='good' and row['method'] in ('ranking','reference'):
            accuracy_groups[row['seed'],row['scale'],row['state'],row['method']].append(row)
    accuracy=read(folder/'prediction_accuracy_per_seed.csv')
    for row in accuracy:
        selected=accuracy_groups[tuple(row[k] for k in ('seed','scale','state','method'))]
        if row['subset']=='critical':
            selected=[r for r in selected if float(r['alpha'])<=.15 and .45<=float(r['delta'])<=.8]
        count=sum(int(r['count']) for r in selected)
        far=sum(int(r['away_count']) for r in selected)
        wrong=sum(float(r['disagreement'])*int(r['count']) for r in selected)
        far_wrong=sum(float(r['away_disagreement'])*int(r['away_count']) for r in selected if r['away_disagreement'])
        np.testing.assert_allclose([float(row[k]) for k in ('accuracy','away_accuracy','excluded_fraction')],
            [1-wrong/count,1-far_wrong/far,1-far/count],rtol=0,atol=1e-12)
    accuracy_intervals=read(folder/'prediction_accuracy.csv')
    for row in accuracy_intervals:
        members=sorted([r for r in accuracy if all(r[k]==row[k] for k in ('scale','state','method','subset'))],
                       key=lambda r:int(r['seed']))
        assert [int(r['seed']) for r in members]==list(range(1001,1021))
        v=np.array([float(r[row['metric']]) for r in members])
        expected=[v.mean(),*np.quantile(v[draws].mean(1),[.025,.975])]
        np.testing.assert_allclose([float(row[k]) for k in ('mean','lower','upper')],expected,rtol=0,atol=2e-12)
    paths=[*sorted(folder.glob('*.csv')),folder/'per_seed.csv.gz',folder/'audit.json',
           budget/'per_seed.csv',budget/'intervals.csv']
    result=dict(seed_rows=len(rows),checked_phase_mean_metrics=checked,
        checked_paired_contrasts=len(contrasts),checked_existing_budget_intervals=len(budget_intervals),
        checked_prediction_intervals=len(accuracy_intervals),
        sources=[dict(path=str(p.relative_to(args.output)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])
    (folder/'independent_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'PASS: {len(rows)} seed/state/teacher rows, {checked} phase means, '
          f'{len(contrasts)} paired contrasts, {len(budget_intervals)} existing-budget intervals, '
          f'{len(accuracy_intervals)} prediction intervals.')


if __name__=='__main__':
    main()

"""Quantify prediction transfer, keeping seed dependence and grid censoring explicit."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.analyze_critical_region import write_csv
from scripts.run_critical_phase import pooled_inputs
from src.critical_region import Geometry


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,default=Path('outputs/critical_region_v1'))
    args=cli.parse_args()
    root=args.output/'results/critical_region'
    manifest=json.loads((root/'student_config.json').read_text())
    summary=root/'summary'
    groups=defaultdict(list)
    with gzip.open(summary/'per_seed.csv.gz','rt') as stream:
        for row in csv.DictReader(stream):
            if row['method'] in ('ranking','reference') and row['teacher_mode']=='good':
                groups[int(row['seed']),float(row['scale']),int(row['state']),row['method']].append(row)
    raw=[]
    for (seed,scale,state,method),members in sorted(groups.items()):
        for subset in ('full','critical'):
            selected=members if subset=='full' else [r for r in members if float(r['alpha'])<=.15 and .45<=float(r['delta'])<=.8]
            count=sum(int(r['count']) for r in selected)
            far=sum(int(r['away_count']) for r in selected)
            mistakes=sum(float(r['disagreement'])*int(r['count']) for r in selected)
            far_mistakes=sum(float(r['away_disagreement'])*int(r['away_count']) for r in selected if r['away_disagreement'])
            raw.append(dict(seed=seed,scale=scale,state=state,method=method,subset=subset,
                accuracy=1-mistakes/count,away_accuracy=1-far_mistakes/far,excluded_fraction=1-far/count))
    draws=np.random.default_rng(2026).integers(20,size=(10000,20))
    grouped=defaultdict(list)
    for r in raw:grouped[r['scale'],r['state'],r['method'],r['subset']].append(r)
    intervals=[]
    for key,members in sorted(grouped.items()):
        members.sort(key=lambda r:r['seed'])
        assert [r['seed'] for r in members]==manifest['seeds']
        for metric in ('accuracy','away_accuracy','excluded_fraction'):
            v=np.array([r[metric] for r in members])
            low,high=np.quantile(v[draws].mean(1),[.025,.975])
            intervals.append(dict(zip(('scale','state','method','subset'),key),metric=metric,
                mean=float(v.mean()),lower=float(low),upper=float(high)))
    write_csv(summary/'prediction_accuracy_per_seed.csv',raw)
    write_csv(summary/'prediction_accuracy.csv',intervals)

    with (summary/'means.csv').open() as stream:means=list(csv.DictReader(stream))
    lookup={(float(r['scale']),float(r['alpha']),float(r['delta']),r['method'],int(r['state']),r['teacher_mode']):r for r in means}
    with (summary/'boundaries_per_seed.csv').open() as stream:boundaries=list(csv.DictReader(stream))
    boundary_summary=[]
    for scale in manifest['study']['gap_scales']:
        geometry=Geometry(scale)
        candidates,_=pooled_inputs(args.output,manifest,scale)
        teacher=candidates[...,0].reshape(3,20,-1)
        modes=geometry.modes(teacher)
        for alpha in manifest['study']['alphas']:
            threshold=geometry.center_threshold(teacher,alpha)
            for state in range(3):
                # Each seed has equal mass, even when good-window teacher counts differ.
                values=[];weights=[]
                for j in range(20):
                    selected=threshold[state,j,modes[state,j]==0]
                    values.extend(selected);weights.extend(np.full(len(selected),1/(20*len(selected))))
                order=np.argsort(values)
                vv=np.asarray(values)[order];ww=np.asarray(weights)[order]
                median=float(vv[np.searchsorted(np.cumsum(ww),.5)])
                for method in ('ranking','reference'):
                    probs=[float(lookup[scale,alpha,d,method,state,'good']['bad_rate']) for d in manifest['study']['deltas']]
                    crossing=next((k for k,p in enumerate(probs) if p>=.5),None)
                    censor='right' if crossing is None else ('left' if crossing==0 else 'none')
                    lo=manifest['study']['deltas'][-1] if crossing is None else (None if crossing==0 else manifest['study']['deltas'][crossing-1])
                    hi=None if crossing is None else manifest['study']['deltas'][crossing]
                    members=[r for r in boundaries if float(r['scale'])==scale and float(r['alpha'])==alpha and int(r['state'])==state and r['method']==method]
                    observed=[r for r in members if r['censor']=='none']
                    boundary_summary.append(dict(scale=scale,alpha=alpha,state=state,method=method,
                        predicted_median=median,observed_lower=lo,observed_upper=hi,censor=censor,
                        uncensored_seeds=len(observed),right_censored_seeds=sum(r['censor']=='right' for r in members),
                        uncensored_compatible_fraction=float(np.mean([float(r['distance_to_bracket'])<=1e-8 for r in observed])) if observed else None,
                        mean_distance_to_bracket=float(np.mean([float(r['distance_to_bracket']) for r in members]))))
    write_csv(summary/'boundary_summary.csv',boundary_summary)
    print(f'PASS: {len(raw)} seed-level accuracy aggregates, {len(intervals)} paired intervals, '
          f'{len(boundary_summary)} censor-aware boundary summaries; no boundary parameters fitted.')
    for row in boundary_summary:
        if row['state']==0 and row['alpha']==.04:print(row)


if __name__=='__main__':
    main()

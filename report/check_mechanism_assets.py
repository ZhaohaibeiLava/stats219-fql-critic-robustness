"""Independently reconstruct every reported estimate from complete seed rows."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent


def rows(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',newline='') as f: return list(csv.DictReader(f))


def pick(data, **conditions):
    def matches(r):
        return all((float(r[k])==v if isinstance(v,(int,float)) else r[k]==v) for k,v in conditions.items())
    return sorted([r for r in data if matches(r)],key=lambda r:int(r.get('seed',0)))


def main():
    p=HERE/'generated/mechanism_provenance.json'; manifest=json.loads(p.read_text())
    assert manifest['training_updates']==0
    for item in manifest['sources']:
        assert hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()==item['sha256']
    assert hashlib.sha256((HERE/'build_mechanism_assets.py').read_bytes()).hexdigest()==manifest['builder_sha256']
    old=rows(ROOT/'outputs/actor_budget_v1/results/actor_budget/summary/per_seed.csv')
    new=rows(ROOT/'outputs/mechanism_learned_v1/results/summary/per_seed.csv.gz')
    diag=rows(ROOT/'outputs/mechanism_learned_v1/results/summary/learned_diagnostics_per_seed.csv')
    reconstructed={}
    def values(data,metric,**conditions):
        members=pick(data,**conditions)
        assert len(members) in (10,20),(conditions,len(members))
        assert [int(r['seed']) for r in members]==list(range(1001,1001+len(members)))
        return np.array([float(r[metric]) for r in members])
    def add(name,v):
        n=len(v);draw=np.random.default_rng(2026).integers(0,n,(10000,n))
        lo,hi=np.quantile(np.mean(v[draw],axis=1),[.025,.975])
        expected=[float(np.mean(v)),float(lo),float(hi)]
        np.testing.assert_allclose(manifest['reported_estimates'][name]['estimate'],expected,atol=2e-14,rtol=1e-12,err_msg=name)
        reconstructed[name]=expected
    def ov(metric, family='local',strength=.6,alpha=0.,steps=1200):
        return values(old,metric,family=family,strength=strength,alpha=alpha,steps=steps,teacher_mode='all')
    add('RankingPenalty',ov('selector_return',alpha=1.)-ov('selector_return'))
    add('StudentPenaltyShort',ov('true_return',alpha=1.)-ov('true_return'))
    add('SmoothPenaltyLong',ov('true_return','smooth',.3,1.,12000)-ov('true_return','smooth',.3,0.,12000))
    for name,metric in [('LocalBudgetGain','return_change_1200'),('LocalGapReduction','gap_reduction_1200'),('DropIncrease','drop_change_1200')]:
        add(name,ov(metric,steps=12000))
    for name,steps,metric in [('FullLocalShort',1200,'true_return'),('FullLocalLong',12000,'true_return'),('FullDropShort',1200,'drop'),('FullDropLong',12000,'drop')]:
        add(name,ov(metric,steps=steps))
    def nv(study='local',samples=0,alpha=0.,method='student',steps=12000,mode='all',metric='true_return'):
        return values(new,metric,study=study,scale=1.,samples=samples,delta=-1. if study=='learned' else .6,
            alpha=alpha,method=method,steps=steps,state='mean',teacher_mode=mode)
    for name,method,steps,metric,mode in [
        ('ANarrowShort','student',1200,'true_return','all'),('ANarrowLong','student',12000,'true_return','all'),
        ('ANarrowGap','student',12000,'objective_gap','all'),('APGShort','pg_0.005',1200,'true_return','all'),
        ('APGLong','pg_0.005',12000,'true_return','all'),('APGGap','pg_0.005',12000,'objective_gap','all'),
        ('AAdamShort','adam_0.001',1200,'true_return','all'),('ANarrowGoodBad','student',12000,'bad_rate','good')]:
        add(name,nv(method=method,steps=steps,metric=metric,mode=mode))
    add('ABroadLong',nv(study='accessible'))
    add('ABroadGap',nv(study='accessible',metric='objective_gap'))
    add('ASlowBroad',nv(study='accessible',method='pg_0.001'))
    add('ALandscapeEffect',nv(study='accessible')-nv())
    add('ANarrowExcess',nv()-nv(method='reference',steps=-1))
    for count,label in [(100,'Hundred'),(1000,'Thousand')]:
        for suffix,alpha,method,t,metric in [
            ('Rank',0.,'ranking',-1,'true_return'),('Ref',0.,'reference',-1,'true_return'),
            ('Short',0.,'student',1200,'true_return'),('Long',0.,'student',6000,'true_return'),
            ('PenaltyLong',1.,'student',6000,'true_return'),('GapShort',0.,'student',1200,'objective_gap'),
            ('GapLong',0.,'student',6000,'objective_gap'),('PointPG',0.,'pg_0.005',6000,'true_return')]:
            add('C'+label+suffix,nv(study='learned',samples=count,alpha=alpha,method=method,steps=t,metric=metric))
        for metric,suffix in [('grid_value_mse','MSE'),('grid_gradient_mse','GradMSE'),('coverage_loss','Coverage'),('ranking_loss','RankingLoss')]:
            add('C'+label+suffix,values(diag,metric,samples=count,state='mean'))
    add('CPenaltyEffect',nv('learned',1000,1.,steps=6000)-nv('learned',1000,0.,steps=6000))
    add('CThousandDeficit',nv('learned',1000,steps=6000)-nv('learned',1000,method='reference',steps=-1))
    assert set(reconstructed)==set(manifest['reported_estimates'])
    # Check the factorial table's means directly against paired original rows.
    table=(HERE/'generated/mechanism_factorial.tex').read_text()
    for label,metric in [('Student','true_return'),('Ranking','selector_return')]:
        for alpha in (0.,1.):
            cells=[ov(metric,f,t,alpha).mean() for f,t in [('local',0.),('local',.6),('smooth',.3)]]
            line=f'{label} & {alpha:g} & '+' & '.join(f'{x:.4f}' for x in cells)
            assert line in table
    # The prediction is the pooled equal-seed-weighted median, not a mean of medians.
    boundary=rows(ROOT/'outputs/critical_region_v1/results/critical_region/summary/boundary_summary.csv')
    phase=rows(ROOT/'outputs/critical_region_v1/results/critical_region/summary/means.csv')
    for record in manifest['boundary_records']:
        match=pick(boundary,scale=record['scale'],alpha=.04,state='0',method='reference')
        assert len(match)==1 and float(match[0]['predicted_median'])==record['prediction']
        for method,bracket in zip(('reference','ranking'),record['brackets']):
            series=sorted(pick(phase,scale=record['scale'],alpha=.04,state='0',teacher_mode='good',method=method),key=lambda r:float(r['delta']))
            k=next(i for i,r in enumerate(series) if float(r['bad_rate'])>=.5)
            assert f"$({float(series[k-1]['delta']):.3f}, {float(series[k]['delta']):.3f}]$"==bracket
    result=dict(independently_recomputed_estimates=len(reconstructed),checked_factorial_cells=12,
        checked_boundary_predictions=3,checked_switching_brackets=6,bootstrap_seed=2026,resamples=10000,
        provenance_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'generated/mechanism_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()

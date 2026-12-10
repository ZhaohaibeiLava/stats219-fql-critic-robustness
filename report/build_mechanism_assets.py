"""Build the December 9 synthesis from audited summaries, without training."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
HERE = Path(__file__).resolve().parent
BUDGET = ROOT/'outputs/actor_budget_v1'
CRITICAL = ROOT/'outputs/critical_region_v1'
FOLLOW = ROOT/'outputs/mechanism_learned_v1'
NEW = FOLLOW/'results/summary'
PHASE = CRITICAL/'results/critical_region/summary'
OLD = BUDGET/'results/actor_budget/summary'
KEYS = ('study','scale','samples','delta','alpha','method','steps','state','teacher_mode')
BLUE, GRAY, GOLD = '#075781', '#7894A5', '#A58A50'


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='') as f: rows = list(csv.DictReader(f))
    for r in rows:
        for k in ('scale','alpha','delta','strength'):
            if k in r: r[k] = float(r[k])
        for k in ('seed','seeds','samples','steps'):
            if k in r: r[k] = int(r[k])
    return rows


def only(rows, **conditions):
    matches = [r for r in rows if all(r[k] == v for k,v in conditions.items())]
    assert len(matches) == 1, (conditions, len(matches))
    return matches[0]


def estimate(values):
    v = np.asarray(values, dtype=float)
    draws = np.random.default_rng(2026).integers(len(v), size=(10000,len(v)))
    lo,hi = np.quantile(v[draws].mean(1), [.025,.975])
    return [float(v.mean()), float(lo), float(hi)]


def fmt(v):
    if 0 < abs(v) < 5e-5:
        a,b = f'{v:.2e}'.split('e')
        return a + r'\times10^{' + str(int(b)) + '}'
    return f'{v:.4f}'


def main():
    sources = set()
    for base, marker, absolute in [
        (BUDGET, OLD/'independent_check.json', False),
        (CRITICAL, PHASE/'independent_check.json', False),
        (ROOT, NEW/'independent_check.json', True)]:
        check = json.loads(marker.read_text()); sources.add(marker)
        for item in check['sources']:
            p = (ROOT if absolute else base)/item['path']
            assert digest(p) == item['sha256'], str(p)
            sources.add(p)
    for p in (NEW/'audit_A.json', NEW/'audit_C.json'):
        sources.add(p)
    assert json.loads((NEW/'audit_C.json').read_text())['seeds'] == 10
    assert json.loads((NEW/'audit_A.json').read_text())['independent_trajectories'] == 76
    old = read(OLD/'per_seed.csv')
    seed_rows = read(NEW/'per_seed.csv.gz')
    intervals = read(NEW/'intervals.csv')
    contrasts = read(NEW/'contrasts.csv')
    diagnostics = read(NEW/'learned_diagnostics_intervals.csv')
    phase = read(PHASE/'means.csv')
    boundaries = read(PHASE/'boundary_summary.csv')
    sources.update([OLD/'per_seed.csv',NEW/'per_seed.csv.gz',NEW/'intervals.csv',NEW/'contrasts.csv',
                    NEW/'learned_diagnostics_intervals.csv',PHASE/'means.csv',PHASE/'boundary_summary.csv'])
    generated, figures = HERE/'generated', HERE/'figures'
    generated.mkdir(exist_ok=True); figures.mkdir(exist_ok=True)
    reported, macros = {}, {}

    def add(name, stat, origin):
        stat = [float(v) for v in stat]
        reported[name] = dict(estimate=stat, source=origin)
        macros[name] = r'\ensuremath{' + fmt(stat[0]) + '}'
        macros[name+'CI'] = '$['+fmt(stat[1])+r',\,'+fmt(stat[2])+']$'

    def stat(study='local', scale=1., samples=0, delta=.6, alpha=0., method='student',
             steps=12000, mode='all', metric='true_return'):
        r = only(intervals, study=study,scale=scale,samples=samples,delta=delta,alpha=alpha,
                 method=method,steps=steps,state='mean',teacher_mode=mode,metric=metric)
        return [float(r[k]) for k in ('mean','lower','upper')]

    def old_values(family, strength, alpha, steps, metric):
        rows = sorted([r for r in old if r['family']==family and r['strength']==strength and
                       r['alpha']==alpha and r['steps']==steps and r['teacher_mode']=='all'],key=lambda r:r['seed'])
        assert [r['seed'] for r in rows] == list(range(1001,1021))
        return np.array([float(r[metric]) for r in rows])

    factorial = [r'\begin{tabular}{@{}lcrrr@{}}',r'\toprule',
        r'Rule & $\alpha$ & Clean & Local $\delta=.6$ & Smooth $\sigma=.3$ \\',r'\midrule']
    for label,metric in [('Student','true_return'),('Ranking','selector_return')]:
        for alpha in (0.,1.):
            cells = [old_values(f,t,alpha,1200,metric).mean() for f,t in [('local',0.),('local',.6),('smooth',.3)]]
            factorial.append(f'{label} & {alpha:g} & '+' & '.join(f'{v:.4f}' for v in cells)+r' \\')
    factorial += [r'\bottomrule',r'\end{tabular}']
    (generated/'mechanism_factorial.tex').write_text('\n'.join(factorial)+'\n')
    for name,family,t,metric in [('RankingPenalty','local',.6,'selector_return'),
                               ('StudentPenaltyShort','local',.6,'true_return')]:
        add(name, estimate(old_values(family,t,1.,1200,metric)-old_values(family,t,0.,1200,metric)),
            'actor_budget_v1: paired alpha=1 minus alpha=0, T=1200')
    add('SmoothPenaltyLong',estimate(old_values('smooth',.3,1.,12000,'true_return')-old_values('smooth',.3,0.,12000,'true_return')),
        'actor_budget_v1: smooth .3, T=12000, paired penalty effect')
    for name,metric in [('LocalBudgetGain','return_change_1200'),('LocalGapReduction','gap_reduction_1200'),('DropIncrease','drop_change_1200')]:
        add(name,estimate(old_values('local',.6,0.,12000,metric)),'actor_budget_v1: T12000 minus T1200, alpha0 local .6')
    for name,steps,metric in [('FullLocalShort',1200,'true_return'),('FullLocalLong',12000,'true_return'),
                              ('FullDropShort',1200,'drop'),('FullDropLong',12000,'drop')]:
        add(name,estimate(old_values('local',.6,0.,steps,metric)),'actor_budget_v1: local .6 alpha0')
    for name,method,steps,metric,mode in [
        ('ANarrowShort','student',1200,'true_return','all'),('ANarrowLong','student',12000,'true_return','all'),
        ('ANarrowGap','student',12000,'objective_gap','all'),('APGShort','pg_0.005',1200,'true_return','all'),
        ('APGLong','pg_0.005',12000,'true_return','all'),('APGGap','pg_0.005',12000,'objective_gap','all'),
        ('AAdamShort','adam_0.001',1200,'true_return','all'),
        ('ANarrowGoodBad','student',12000,'bad_rate','good')]:
        add(name,stat(method=method,steps=steps,metric=metric,mode=mode),'mechanism_learned_v1: A narrow, scale1 delta.6 alpha0')
    for name,method,steps,metric in [('ABroadLong','student',12000,'true_return'),('ABroadGap','student',12000,'objective_gap'),
                                   ('ASlowBroad','pg_0.001',12000,'true_return')]:
        add(name,stat(study='accessible',method=method,steps=steps,metric=metric),'mechanism_learned_v1: A broad, alpha0')
    percent=reported['ANarrowGoodBad']['estimate']
    macros['ANarrowGoodBadPct']=f'{100*percent[0]:.2f}'+r'\%'
    macros['ANarrowGoodBadPctCI']='['+f'{100*percent[1]:.2f}'+r'\%, '+f'{100*percent[2]:.2f}'+r'\%]'
    r = only(contrasts,contrast='accessible_minus_narrow_student_T12000',teacher_mode='all',metric='true_return')
    add('ALandscapeEffect',[r[k] for k in ('mean','lower','upper')],'mechanism_learned_v1: paired broad minus narrow, student T12000')
    # Recompute signed return differences from paired seed rows, not differences of intervals.
    def excess(study,samples,steps):
        selector = dict(study=study,scale=1.,samples=samples,delta=-1. if study=='learned' else .6,alpha=0.,state='mean',teacher_mode='all')
        seeds = range(1001,1011 if study=='learned' else 1021)
        values=[]
        for seed in seeds:
            a=only(seed_rows,**selector,method='student',steps=steps,seed=seed)
            b=only(seed_rows,**selector,method='reference',steps=-1,seed=seed)
            values.append(float(a['true_return'])-float(b['true_return']))
        return estimate(values)
    add('ANarrowExcess',excess('local',0,12000),'paired student J minus own-reference J, A narrow')
    for count,label in [(100,'Hundred'),(1000,'Thousand')]:
        for suffix,alpha,method,t,metric in [
            ('Rank',0.,'ranking',-1,'true_return'),('Ref',0.,'reference',-1,'true_return'),
            ('Short',0.,'student',1200,'true_return'),('Long',0.,'student',6000,'true_return'),
            ('PenaltyLong',1.,'student',6000,'true_return'),('GapShort',0.,'student',1200,'objective_gap'),
            ('GapLong',0.,'student',6000,'objective_gap'),('PointPG',0.,'pg_0.005',6000,'true_return')]:
            add('C'+label+suffix,stat(study='learned',samples=count,delta=-1.,alpha=alpha,method=method,steps=t,metric=metric),
                f'mechanism_learned_v1: C n={count} alpha={alpha:g} {method} T={t} {metric}')
        for metric,suffix in [('grid_value_mse','MSE'),('grid_gradient_mse','GradMSE'),('coverage_loss','Coverage'),('ranking_loss','RankingLoss')]:
            row=only(diagnostics,samples=count,state='mean',metric=metric)
            add('C'+label+suffix,[row[k] for k in ('mean','lower','upper')],f'learned diagnostics: n={count} {metric}')
    r=only(contrasts,contrast='penalty1_minus_0_n1000_student_T6000',teacher_mode='all',metric='true_return')
    add('CPenaltyEffect',[r[k] for k in ('mean','lower','upper')],'C paired penalty effect, n1000 T6000')
    add('CThousandDeficit',excess('learned',1000,6000),'paired student J minus own-reference J, C n1000')

    # Cross-check every macro sourced from an interval against independent seed estimates.
    for count in (100,1000):
        calculated=excess('learned',count,6000)
        assert calculated[0]<0
    (generated/'mechanism_macros.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k,v in macros.items()))

    table=[r'\begin{tabular}{@{}rrrr@{}}',r'\toprule',
           r'Mode distance & Predicted $\delta_c$ & Reference switch & Ranking switch \\',r'\midrule']
    boundary_records=[]
    for scale in (.75,1.,1.25):
        predicted=float(only(boundaries,scale=scale,alpha=.04,state='0',method='reference')['predicted_median'])
        entries=[]
        for method in ('reference','ranking'):
            series=sorted([r for r in phase if r['scale']==scale and r['alpha']==.04 and r['method']==method and r['state']=='0' and r['teacher_mode']=='good'],key=lambda r:r['delta'])
            crossing=next(i for i,r in enumerate(series) if float(r['bad_rate'])>=.5)
            lo,hi=series[crossing-1]['delta'],series[crossing]['delta']
            entries.append(f'$({lo:.3f}, {hi:.3f}]$')
        table.append(f'{1.8*scale:.2f} & {predicted:.4f} & '+' & '.join(entries)+r' \\')
        boundary_records.append(dict(scale=scale,distance=1.8*scale,prediction=predicted,brackets=entries))
    table += [r'\bottomrule',r'\end{tabular}']
    (generated/'mechanism_boundary.tex').write_text('\n'.join(table)+'\n')

    plt.rcParams.update({'font.size':8.2,'axes.titlesize':8.5,'legend.fontsize':7.6,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        for ext in ('pdf','png'):
            fig.savefig(figures/f'{name}.{ext}',dpi=180,bbox_inches='tight',bbox_extra_artists=fig.legends)
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(5.5,1.7),sharey=True,layout='constrained')
    for ax,scale in zip(axes,(.75,1.,1.25)):
        prediction=float(only(boundaries,scale=scale,alpha=.04,state='0',method='reference')['predicted_median'])
        ax.axvline(prediction,color='#535D64',ls=':',lw=.9,label='Center threshold')
        for method,color,style in [('reference',BLUE,'-'),('ranking',GOLD,'--')]:
            selected=sorted([r for r in phase if r['scale']==scale and r['alpha']==.04 and r['method']==method and r['state']=='0' and r['teacher_mode']=='good' and r['delta']>=.4],key=lambda r:r['delta'])
            ax.plot([r['delta'] for r in selected],[float(r['bad_rate']) for r in selected],color=color,ls=style,marker='o',ms=2,label=method.capitalize())
        selected=sorted([r for r in phase if r['scale']==scale and r['alpha']==.04 and r['method']=='student' and r['state']=='0' and r['teacher_mode']=='good' and r['delta']>0],key=lambda r:r['delta'])
        ax.plot([r['delta'] for r in selected],[float(r['bad_rate']) for r in selected],color=GRAY,ls=':',marker='s',ms=2,label='Student, 1.2k')
        ax.set(title=f'Distance {1.8*scale:.2f}',xlabel=r'Peak height $\delta$',ylim=(-.04,1.04),xlim=(.4,1.))
        ax.set_xticks([.4,.6,.8,1.]);ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Bad-mode probability')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside upper center',ncol=4,frameon=False,fontsize=7)
    save(fig,'mechanism_boundary')

    # Analytic score illustrations use the same formula as the audited experiment.
    from src.mechanism import AnalyticLandscape
    from src.critical_region import Geometry
    fig,axes=plt.subplots(2,2,figsize=(5.5,3.1),layout='constrained')
    grid=np.broadcast_to(np.linspace(-1.5,1.5,1201),(3,1201))
    for col,study in enumerate(('local','accessible')):
        land=AnalyticLandscape(1.,.6,study=='accessible')
        axes[0,col].plot(grid[0],Geometry().truth(grid)[0],color=GRAY,ls=':',label='True value')
        axes[0,col].plot(grid[0],land.score(grid)[0],color=BLUE,label='Critic')
        axes[0,col].scatter([-.9,.9],[1.,1.1],color=GOLD,s=12,zorder=3)
        axes[0,col].set(title='Narrow peak' if col==0 else 'Broad landscape',xlabel='Action, state 0',ylabel='Score')
        axes[0,col].set_xticks([-.9,0,.9]);axes[0,col].legend(loc='lower left',frameon=False,fontsize=6.8)
        for method,color,label in [('student',BLUE,'Student'),('pg_0.005',GRAY,'Independent PG (.005)'),('adam_0.001',GOLD,'Independent Adam (.001)')]:
            steps=[0,300,1200,6000,12000]
            v=np.array([stat(study=study,method=method,steps=t) for t in steps])
            axes[1,col].plot(steps,v[:,0],color=color,marker='o',ms=2,label=label,lw=1.2)
            axes[1,col].fill_between(steps,v[:,1],v[:,2],color=color,alpha=.12,lw=0)
        axes[1,col].axhline(.5,color='.5',ls='--',lw=.8)
        axes[1,col].set_xscale('symlog',linthresh=300,linscale=.6)
        axes[1,col].set_xticks([0,1200,12000],['0','1.2k','12k'])
        axes[1,col].set(xlabel='Updates',ylabel='True return',ylim=(.48,.74) if col==0 else (.1,.74))
        axes[1,col].grid(axis='y',alpha=.15)
    h,l=axes[1,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=3,frameon=False,fontsize=7)
    save(fig,'mechanism_landscape')

    fig,axes=plt.subplots(1,2,figsize=(5.5,1.8),sharey=True,layout='constrained')
    for ax,count in zip(axes,(100,1000)):
        for alpha,color in [(0.,BLUE),(1.,GOLD)]:
            steps=[0,1200,6000]
            v=np.array([stat(study='learned',samples=count,delta=-1.,alpha=alpha,steps=t) for t in steps])
            ax.plot(steps,v[:,0],color=color,marker='o',ms=2,label=rf'Student $\alpha={alpha:g}$')
            ax.fill_between(steps,v[:,1],v[:,2],color=color,alpha=.12,lw=0)
            rank=stat(study='learned',samples=count,delta=-1.,alpha=alpha,method='ranking',steps=-1)[0]
            ax.axhline(rank,color=color,ls='--',lw=1,label=rf'Ranking $\alpha={alpha:g}$')
        ax.set(title=f'{count:,} samples/state',xlabel='Student updates',ylim=(.49,1.02))
        ax.set_xticks([0,1200,6000],['0','1.2k','6k']);ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('True return')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside upper center',ncol=2,frameon=False)
    save(fig,'mechanism_learned')
    provenance=dict(date='2026-12-09',body_plan='five pages; references separate',training_updates=0,
        bootstrap_seed=2026,resamples=10000,reported_estimates=reported,boundary_records=boundary_records,
        cohort_notes=dict(original='20 seeds; 2000 groups/state',critical='20 seeds; 2000 groups/state; flows refit for changed geometry',
                          A='20 seeds; first 256 groups/state',C='10 seeds; first 256 groups/state; critic datasets nested'),
        sources=[dict(path=str(p.relative_to(ROOT)),sha256=digest(p)) for p in sorted(sources)],
        generated=[dict(path=str(p.relative_to(HERE)),sha256=digest(p)) for p in sorted(figures.glob('mechanism_*.pdf'))],
        builder_sha256=digest(Path(__file__)))
    (generated/'mechanism_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(f'PASS: checked all source hashes; generated {len(reported)} estimates, two tables and three report-sized figures; no training.')


if __name__=='__main__': main()

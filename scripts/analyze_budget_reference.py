"""Add reference true returns to existing trajectories, without any model updates."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.run_experiment import write_json


def write_csv(path, rows):
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,default=Path('outputs/actor_budget_v1'))
    cli.add_argument('--output',type=Path,default=Path('outputs/critical_region_v1'))
    args = cli.parse_args()
    summary = args.source/'results/actor_budget/summary'
    audit = json.loads((summary/'independent_check.json').read_text())
    for item in audit['sources']:
        assert hashlib.sha256((args.source/item['path']).read_bytes()).hexdigest() == item['sha256']
    with (summary/'per_seed.csv').open() as stream:
        original = list(csv.DictReader(stream))
    cases = [('local',0.,'Clean critic'),('local',.6,'Local: delta=0.6'),('smooth',.3,'Smooth: sigma=0.3')]
    rows = []
    for row in original:
        if row['teacher_mode'] != 'all' or (row['family'],float(row['strength'])) not in [(f,t) for f,t,_ in cases]:
            continue
        values = {k:float(row[k]) for k in ('true_return','reference_return','objective_gap','drop',
            'return_change_1200','gap_reduction_1200','drop_change_1200')}
        values['student_minus_reference_return'] = values['true_return']-values['reference_return']
        rows.append(dict(seed=int(row['seed']),family=row['family'],delta=float(row['strength']),
                         alpha=float(row['alpha']),steps=int(row['steps']),**values))
    draws = np.random.default_rng(2026).integers(20,size=(10000,20))
    intervals = []
    for family,t,_ in cases:
        for alpha in (0.,1.):
            reference = []
            for steps in (0,300,1200,6000,12000):
                members = sorted([r for r in rows if (r['family'],r['delta'],r['alpha'],r['steps']) ==
                                 (family,t,alpha,steps)],key=lambda r:r['seed'])
                assert [r['seed'] for r in members] == list(range(1001,1021))
                reference.append([r['reference_return'] for r in members])
                for metric in values:
                    v = np.array([r[metric] for r in members])
                    low,high = np.quantile(v[draws].mean(1),[.025,.975])
                    intervals.append(dict(family=family,delta=t,alpha=alpha,steps=steps,
                        metric=metric,mean=float(v.mean()),lower=float(low),upper=float(high)))
            np.testing.assert_array_equal(reference,np.broadcast_to(reference[0],np.asarray(reference).shape))
    destination = args.output/'results/budget_reference'
    destination.mkdir(parents=True,exist_ok=True)
    figures = args.output/'figures/budget_reference'
    figures.mkdir(parents=True,exist_ok=True)
    write_csv(destination/'per_seed.csv',rows)
    write_csv(destination/'intervals.csv',intervals)
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'legend.fontsize':8,
                         'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    colors = {0.:'#A8802D',1.:'#075781'}
    fig,axes = plt.subplots(2,3,figsize=(9.4,5),sharex=True,layout='constrained')
    for col,(family,t,title) in enumerate(cases):
        for alpha in (0.,1.):
            selected = [r for r in intervals if (r['family'],r['delta'],r['alpha'])==(family,t,alpha)]
            for metric,style in [('true_return','-'),('reference_return','--')]:
                series = sorted([r for r in selected if r['metric']==metric],key=lambda r:r['steps'])
                x,y,low,high = ([r[k] for r in series] for k in ('steps','mean','lower','upper'))
                axes[0,col].plot(x,y,ls=style,color=colors[alpha],marker='o' if style=='-' else None,
                                ms=3,label=f'alpha={alpha:g}: '+('student' if style=='-' else 'objective reference'))
                axes[0,col].fill_between(x,low,high,color=colors[alpha],alpha=.10,lw=0)
            series = sorted([r for r in selected if r['metric']=='student_minus_reference_return'],key=lambda r:r['steps'])
            x,y,low,high = ([r[k] for r in series] for k in ('steps','mean','lower','upper'))
            axes[1,col].plot(x,y,color=colors[alpha],marker='o',ms=3)
            axes[1,col].fill_between(x,low,high,color=colors[alpha],alpha=.12,lw=0)
        axes[0,col].set_title(title)
        axes[1,col].axhline(0,color='.45',lw=.8)
        for row in (0,1):
            axes[row,col].set_xscale('symlog',linthresh=300,linscale=.6)
            axes[row,col].set_xticks([0,300,1200,6000,12000],['0','.3k','1.2k','6k','12k'])
            axes[row,col].grid(axis='y',alpha=.15)
        axes[1,col].set_xlabel('Guidance updates')
    axes[0,0].set_ylabel('True return')
    axes[1,0].set_ylabel('Student minus reference true return')
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc='outside upper center',frameon=False)
    for extension in ('png','pdf'):
        fig.savefig(figures/f'reference_trajectories.{extension}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    write_json(destination/'provenance.json',dict(training_updates=0,seed_rows=len(rows),intervals=len(intervals),
        source=str(summary/'per_seed.csv'),source_sha256=hashlib.sha256((summary/'per_seed.csv').read_bytes()).hexdigest(),
        bootstrap_seed=2026,resamples=10000))
    print(f'PASS: {len(rows)} existing trajectory rows, {len(intervals)} paired estimates; zero training updates.')
    for row in intervals:
        if row['steps']==12000 and row['metric']=='student_minus_reference_return':
            print(row)


if __name__=='__main__':
    main()

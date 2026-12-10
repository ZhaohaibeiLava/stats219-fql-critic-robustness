"""Audit phase arrays, compare center predictions, and summarize paired interventions."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.run_critical_phase import pooled_inputs
from scripts.run_critical_students import digest
from scripts.run_experiment import write_json
from src.critical_region import Geometry, safe_name, cell_name
from src.extraction import curvature_bound, regularized_best

METRICS=('true_return','objective_gap','bad_rate','other_rate','center_pred_bad',
         'disagreement','away_disagreement','ambiguity_fraction')
KEYS=('scale','alpha','delta','method','state','teacher_mode')


def write_csv(path,rows):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'wt',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def action_rows(geometry,manifest,alpha,delta,method,actions,teacher,reference_objective):
    shape=(3,len(manifest['seeds']),manifest['training']['groups'])
    actual=geometry.modes(actions).reshape(shape)
    teacher_mode=geometry.modes(teacher).reshape(shape)
    threshold=geometry.center_threshold(teacher,alpha).reshape(shape)
    predicted=delta>threshold
    away=np.abs(delta-threshold)>manifest['study']['prediction_margin']
    objective=geometry.score(delta)(actions)-alpha*(actions-teacher)**2
    arrays=dict(true_return=geometry.truth(actions).reshape(shape),
        objective_gap=(reference_objective-objective).reshape(shape),bad_rate=actual==1,
        other_rate=actual==2,center_pred_bad=predicted,disagreement=predicted!=(actual==1),
        ambiguity_fraction=~away)
    assert np.min(arrays['objective_gap'])>=-1e-10
    rows=[]
    for state in range(3):
        for j,seed in enumerate(manifest['seeds']):
            for category,label in [('all',None),('good',0),('bad',1),('other',2)]:
                mask=np.ones(shape[-1],dtype=bool) if label is None else teacher_mode[state,j]==label
                far=mask&away[state,j]
                values={k:float(a[state,j,mask].mean()) if mask.any() else None for k,a in arrays.items()}
                values['away_disagreement']=float(arrays['disagreement'][state,j,far].mean()) if far.any() else None
                rows.append(dict(seed=seed,scale=geometry.scale,alpha=alpha,delta=delta,method=method,
                    state=state,teacher_mode=category,count=int(mask.sum()),away_count=int(far.sum()),**values))
    return rows


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in KEYS)].append(row)
    means=[]
    for key,members in sorted(groups.items()):
        assert sorted(r['seed'] for r in members)==list(range(1001,1021))
        result=dict(zip(KEYS,key))
        result['seeds']=20
        result['mean_count']=float(np.mean([r['count'] for r in members]))
        result['mean_away_count']=float(np.mean([r['away_count'] for r in members]))
        for metric in METRICS:
            v=np.array([r[metric] for r in members if r[metric] is not None])
            result[metric]=float(v.mean()) if len(v) else None
            result[metric+'_sd']=float(v.std(ddof=1)) if len(v)>1 else None
            result[metric+'_valid_seeds']=len(v)
        means.append(result)
    return means


def make_contrasts(rows,manifest):
    lookup={(r['seed'],r['scale'],r['alpha'],r['delta'],r['method'],r['state'],r['teacher_mode']):r for r in rows}
    draws=np.random.default_rng(2026).integers(20,size=(10000,20))
    raw,intervals=[],[]
    for scale in manifest['study']['gap_scales']:
        for method in ('ranking','reference','student'):
            for mode in ('all','good','bad'):
                for alpha in (.02,.04,.08,1.):
                    members=[]
                    for seed in manifest['seeds']:
                        def value(a,d,metric):
                            return np.mean([lookup[seed,scale,a,d,method,s,mode][metric] for s in range(3)])
                        effect=value(alpha,.6,'true_return')-value(0.,.6,'true_return')
                        bad=value(alpha,.6,'bad_rate')-value(0.,.6,'bad_rate')
                        baseline_effect=value(alpha,0.,'true_return')-value(0.,0.,'true_return')
                        row=dict(seed=seed,scale=scale,method=method,teacher_mode=mode,alpha=alpha,
                                 delta=.6,return_effect=effect,bad_rate_effect=bad,
                                 drop_benefit=effect-baseline_effect)
                        raw.append(row);members.append(row)
                    for metric in ('return_effect','bad_rate_effect','drop_benefit'):
                        v=np.array([r[metric] for r in members])
                        low,high=np.quantile(v[draws].mean(1),[.025,.975])
                        intervals.append(dict(scale=scale,method=method,teacher_mode=mode,alpha=alpha,
                            delta=.6,metric=metric,mean=float(v.mean()),lower=float(low),upper=float(high)))
    return raw,intervals


def boundary_rows(rows,manifest,teachers):
    lookup={(r['seed'],r['scale'],r['alpha'],r['delta'],r['method'],r['state'],r['teacher_mode']):r for r in rows}
    results=[]
    ds=manifest['study']['deltas']
    for scale in manifest['study']['gap_scales']:
        geometry=Geometry(scale)
        teacher=teachers[scale].reshape(3,20,-1)
        teacher_mode=geometry.modes(teacher)
        for alpha in manifest['study']['alphas']:
            threshold=geometry.center_threshold(teacher,alpha)
            for state in range(3):
                for j,seed in enumerate(manifest['seeds']):
                    prediction=float(np.median(threshold[state,j,teacher_mode[state,j]==0]))
                    for method in ('ranking','reference'):
                        probs=[lookup[seed,scale,alpha,d,method,state,'good']['bad_rate'] for d in ds]
                        nonmonotone=int(np.any(np.diff(probs)<-1e-10))
                        crossing=next((k for k,p in enumerate(probs) if p>=.5),None)
                        censor='right' if crossing is None else ('left' if crossing==0 else 'none')
                        lower=ds[-1] if crossing is None else (None if crossing==0 else ds[crossing-1])
                        upper=None if crossing is None else ds[crossing]
                        distance=max((lower-prediction) if lower is not None else 0,
                                     (prediction-upper) if upper is not None else 0,0)
                        results.append(dict(seed=seed,scale=scale,state=state,alpha=alpha,method=method,
                            predicted_median=prediction,lower=lower,upper=upper,censor=censor,
                            distance_to_bracket=distance,nonmonotone=nonmonotone))
    return results


def plot_results(means,figures):
    lookup={tuple(r[k] for k in KEYS):r for r in means}
    scales=[.75,1.,1.25]
    alphas=[0.,.01,.02,.03,.04,.06,.08,.1,.15]
    deltas=[.4,.45,.5,.525,.55,.575,.6,.625,.65,.7,.8,1.]
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'legend.fontsize':8,
                         'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        for extension in ('pdf','png'):
            fig.savefig(figures/f'{name}.{extension}',dpi=180,bbox_inches='tight',
                        bbox_extra_artists=fig.legends)
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(9.4,5.7),sharex=True,sharey=True,layout='constrained')
    for col,scale in enumerate(scales):
        for row,method in enumerate(('ranking','reference')):
            ax=axes[row,col]
            grid=np.array([[lookup[scale,a,d,method,0,'good']['bad_rate'] for a in alphas] for d in deltas])
            mesh=ax.pcolormesh(alphas,deltas,grid,shading='nearest',vmin=0,vmax=1,cmap='Blues')
            g,b=Geometry(scale).centers
            aa=np.linspace(0,.15,201)
            canonical=Geometry(scale).center_threshold(np.broadcast_to(g[:,None],(3,len(aa))),aa[None,:])[0]
            ax.plot(aa,canonical,color='#B09253',ls='--',lw=1.5)
            ax.set_xlim(0,.15);ax.set_ylim(.4,1)
            if row==0: ax.set_title(f'State 0, mode distance {b[0]-g[0]:.2f}')
            if row==1: ax.set_xlabel('Teacher penalty alpha')
            if col==0: ax.set_ylabel(f'{method.capitalize()}\nLocal peak height delta')
    fig.colorbar(mesh,ax=axes.ravel().tolist(),label='Bad-mode probability | good-window teacher',shrink=.8)
    fig.suptitle('Dashed: center-pair prediction for a teacher exactly at the good center',fontsize=10)
    save(fig,'critical_phase_maps')

    fig,axes=plt.subplots(1,3,figsize=(9.4,3.2),sharey=True,layout='constrained')
    colors={'ranking':'#A8802D','reference':'#075781','student':'#73808C'}
    for ax,scale in zip(axes,scales):
        for method in ('ranking','reference'):
            yy=[lookup[scale,.04,d,method,0,'good']['bad_rate'] for d in deltas]
            ax.plot(deltas,yy,marker='o',ms=3,color=colors[method],label=method)
        predicted=[lookup[scale,.04,d,'ranking',0,'good']['center_pred_bad'] for d in deltas]
        ax.plot(deltas,predicted,ls='--',color='#363B40',label='center-pair prediction')
        dd=[.55,.6,.7]
        ax.plot(dd,[lookup[scale,.04,d,'student',0,'good']['bad_rate'] for d in dd],
                marker='s',ls=':',color=colors['student'],label='student: 1,200 updates')
        ax.set(title=f'Gap scale {scale:g}; alpha=0.04',xlabel='Local peak height delta',ylim=(-.02,1.02))
        ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Bad-mode probability | good teacher')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc='outside upper center',frameon=False)
    save(fig,'critical_boundary_curves')

    fig,axes=plt.subplots(2,3,figsize=(9.4,5),sharex=True,layout='constrained')
    aa=[0.,.02,.04,.08,1.]
    for col,scale in enumerate(scales):
        for method in ('ranking','reference','student'):
            yy=[np.mean([lookup[scale,a,.6,method,s,'all']['true_return'] for s in range(3)]) for a in aa]
            axes[0,col].plot(aa,yy,marker='o',ms=3,color=colors[method],label=method)
            yy=[lookup[scale,a,.6,method,0,'good']['bad_rate'] for a in aa]
            axes[1,col].plot(aa,yy,marker='o',ms=3,color=colors[method])
        axes[0,col].set_title(f'Gap scale {scale:g}; delta=0.6')
        for row in (0,1):
            axes[row,col].set_xscale('symlog',linthresh=.02,linscale=.6)
            axes[row,col].set_xticks(aa,['0','.02','.04','.08','1'])
            axes[row,col].grid(axis='y',alpha=.15)
        axes[1,col].set_xlabel('Teacher penalty alpha')
    axes[0,0].set_ylabel('True return\n(three-state mean)')
    axes[1,0].set_ylabel('Bad-mode probability\n(good teacher, state 0)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='outside upper center',frameon=False)
    save(fig,'critical_student_slices')


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,default=Path('outputs/critical_region_v1'))
    args=cli.parse_args()
    root=args.output/'results/critical_region'
    manifest=json.loads((root/'student_config.json').read_text())
    phase=json.loads((root/'phase_config.json').read_text())
    for config in (manifest,phase):
        for path,expected in config['code_sha256'].items(): assert digest(path)==expected,path
    rows,diagnostics,teachers=[],[],{}
    for scale in manifest['study']['gap_scales']:
        geometry=Geometry(scale)
        candidates,inputs=pooled_inputs(args.output,manifest,scale)
        teacher=candidates[...,0];teachers[scale]=teacher
        folder=root/safe_name(scale)/'phase'
        assert json.loads((folder/'complete.json').read_text())['inputs']==inputs
        for alpha in manifest['study']['alphas']:
            for delta in manifest['study']['deltas']:
                name=cell_name(alpha,delta)
                record=json.loads((folder/f'{name}.json').read_text())
                assert digest(folder/f'{name}.npz')==record['raw_sha256']
                with np.load(folder/f'{name}.npz') as raw:
                    indices,selected,_=regularized_best(candidates,geometry.score(delta)(candidates),teacher,alpha)
                    np.testing.assert_array_equal(indices,raw['winner'])
                    reference=raw['reference'].copy();coarse=raw['coarse'].copy()
                score=geometry.score(delta)
                ref_obj=score(reference)-alpha*(reference-teacher)**2
                coarse_obj=score(coarse)-alpha*(coarse-teacher)**2
                certificate=curvature_bound('local',delta,alpha).max()*(4/(2*(record['grid_size']-1)))**2/8
                assert abs(certificate-record['max_certificate'])<1e-15
                assert np.min(ref_obj-coarse_obj)>=-1e-12
                assert np.max(ref_obj-coarse_obj)<=4*certificate+1e-10
                assert np.max(np.abs(reference))<=2
                resolution=float(np.abs(geometry.truth(reference)-geometry.truth(coarse)).mean())
                assert abs(resolution-record['mean_true_resolution_change'])<1e-14
                rows.extend(action_rows(geometry,manifest,alpha,delta,'ranking',selected,teacher,ref_obj))
                rows.extend(action_rows(geometry,manifest,alpha,delta,'reference',reference,teacher,ref_obj))
                if alpha in manifest['study']['student_alphas'] and delta in manifest['study']['student_deltas']:
                    actions=[]
                    for seed in manifest['seeds']:
                        path=root/safe_name(scale)/f'seed_{seed}'/f'{name}.npz'
                        with np.load(path) as saved: actions.append(saved['actions'].copy())
                    action=np.stack(actions,axis=1).reshape(teacher.shape)
                    rows.extend(action_rows(geometry,manifest,alpha,delta,'student',action,teacher,ref_obj))
                diagnostics.append(record)
        print(f'Audited phase and student slice: gap scale {scale:g}',flush=True)
    summary=root/'summary';summary.mkdir(exist_ok=True)
    means=summarize(rows)
    raw_contrasts,contrasts=make_contrasts(rows,manifest)
    boundaries=boundary_rows(rows,manifest,teachers)
    write_csv(summary/'per_seed.csv.gz',rows)
    write_csv(summary/'means.csv',means)
    write_csv(summary/'contrasts_per_seed.csv',raw_contrasts)
    write_csv(summary/'contrasts.csv',contrasts)
    write_csv(summary/'boundaries_per_seed.csv',boundaries)
    write_csv(summary/'numerical_checks.csv',diagnostics)
    figures=args.output/'figures/critical_region';figures.mkdir(parents=True,exist_ok=True)
    plot_results(means,figures)
    audit=dict(phase_cells=len(diagnostics),seed_rows=len(rows),mean_cells=len(means),
        contrast_intervals=len(contrasts),boundary_rows=len(boundaries),
        max_certificate=max(r['max_certificate'] for r in diagnostics),
        max_mean_true_resolution_change=max(r['mean_true_resolution_change'] for r in diagnostics),
        mode_resolution_changes=sum(r['mode_resolution_changes'] for r in diagnostics),
        nonmonotone_boundary_paths=sum(r['nonmonotone'] for r in boundaries))
    write_json(summary/'audit.json',audit)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()

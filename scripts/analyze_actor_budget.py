"""Analyze penalty controls and continuous training trajectories, without editing the report."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as cfg
from scripts.check_actor_budget import audit_seed
from scripts.run_experiment import write_json
from scripts.run_extraction import condition_name, numpy_function
from src.critic import make_critic
from src.evaluation import evaluate_actor
from src.fql import OneStepActor

METRICS = ('true_return', 'objective', 'objective_gap', 'distance_squared',
           'good_mass', 'bad_mass', 'selector_return', 'selector_gap', 'reference_return',
           'drop', 'selector_drop', 'reference_drop', 'return_change_1200', 'gap_reduction_1200',
           'clean_return_change_1200', 'drop_change_1200')
COLORS = {0:'#A8802D', 1:'#075781'}
ALPHA_LABELS = {0:r'No penalty ($\alpha=0$)', 1:r'Teacher penalty ($\alpha=1$)'}


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(raw_rows, seeds, resamples=10000):
    lookup = {(r['seed'],r['family'],r['strength'],r['alpha'],r['steps'],r['teacher_mode']):r
              for r in raw_rows}
    if len(lookup) != len(raw_rows):
        raise ValueError('Duplicate actor-budget rows')
    completed = []
    for row in raw_rows:
        row = dict(row)
        seed,family,t,alpha,step,mode = (row[k] for k in
            ('seed','family','strength','alpha','steps','teacher_mode'))
        clean = lookup[(seed,'local',0,alpha,step,mode)]
        original = lookup[(seed,family,t,alpha,1200,mode)]
        original_clean = lookup[(seed,'local',0,alpha,1200,mode)]
        if any(row[m] is None for m in METRICS[:9]):
            raise ValueError('Empty teacher subgroup in a formal seed')
        row['drop'] = clean['true_return']-row['true_return']
        row['selector_drop'] = clean['selector_return']-row['selector_return']
        row['reference_drop'] = clean['reference_return']-row['reference_return']
        row['return_change_1200'] = row['true_return']-original['true_return']
        row['gap_reduction_1200'] = original['objective_gap']-row['objective_gap']
        row['clean_return_change_1200'] = clean['true_return']-original_clean['true_return']
        row['drop_change_1200'] = row['drop']-(original_clean['true_return']-original['true_return'])
        np.testing.assert_allclose(row['gap_reduction_1200'],row['objective']-original['objective'],
                                   atol=1e-12,rtol=0)
        np.testing.assert_allclose(row['drop_change_1200'],
            row['clean_return_change_1200']-row['return_change_1200'],atol=1e-12,rtol=0)
        completed.append(row)
        if family=='local' and t==0:
            completed.append(dict(row,family='smooth'))
    groups = defaultdict(list)
    for row in completed:
        groups[(row['family'],row['strength'],row['alpha'],row['steps'],row['teacher_mode'])].append(row)
    draws = np.random.default_rng(cfg.BOOTSTRAP_SEED).integers(len(seeds),size=(resamples,len(seeds)))
    intervals = []
    for (family,t,alpha,steps,mode),members in sorted(groups.items()):
        members.sort(key=lambda r:r['seed'])
        assert [r['seed'] for r in members] == list(seeds)
        for metric in METRICS:
            values = np.array([r[metric] for r in members])
            lo,hi = np.percentile(values[draws].mean(1),[2.5,97.5])
            intervals.append(dict(family=family,strength=t,alpha=alpha,steps=steps,
                teacher_mode=mode,metric=metric,mean=values.mean(),lower=lo,upper=hi,seeds=len(seeds)))
    all_rows = {(r['seed'],r['family'],r['strength'],r['alpha'],r['steps']):r
                for r in completed if r['teacher_mode']=='all'}
    contrast_rows,contrast_stats = [],[]
    cells = sorted({(r['family'],r['strength'],r['steps']) for r in completed})
    for family,t,steps in cells:
        cell_rows = []
        for seed in seeds:
            zero = all_rows[(seed,family,t,0,steps)]
            one = all_rows[(seed,family,t,1,steps)]
            values = dict(penalty_return_difference=one['true_return']-zero['true_return'],
                penalty_drop_benefit=zero['drop']-one['drop'],
                ranking_penalty_drop_benefit=zero['selector_drop']-one['selector_drop'])
            values['solver_penalty_interaction'] = values['ranking_penalty_drop_benefit']-values['penalty_drop_benefit']
            contrast_rows.append(dict(seed=seed,family=family,strength=t,steps=steps,**values))
            cell_rows.append(values)
        for metric in cell_rows[0]:
            values = np.array([r[metric] for r in cell_rows])
            lo,hi = np.percentile(values[draws].mean(1),[2.5,97.5])
            contrast_stats.append(dict(family=family,strength=t,steps=steps,metric=metric,
                mean=values.mean(),lower=lo,upper=hi,seeds=len(seeds)))
    counts = []
    for family,t in [('local',0),('local',.6),('smooth',.3)]:
        for alpha in (0,1):
            for steps in (6000,12000):
                members = [all_rows[(seed,family,t,alpha,steps)] for seed in seeds]
                improved = np.array([r['gap_reduction_1200'] > 1e-6 for r in members])
                worsened = np.array([r['return_change_1200'] < -1e-6 for r in members])
                better_return = np.array([r['return_change_1200'] > 1e-6 for r in members])
                counts.append(dict(family=family,strength=t,alpha=alpha,steps=steps,seeds=len(seeds),
                    objective_improved=int(improved.sum()),return_decreased=int(worsened.sum()),
                    objective_improved_return_decreased=int((improved&worsened).sum()),
                    objective_improved_return_increased=int((improved&better_return).sum())))
    return completed,intervals,contrast_rows,contrast_stats,counts


def constant_state_actor(targets,hidden):
    """Construct the same float32 architecture with a latent-independent action.

    This is an analytic capacity witness for alpha=0, not another trained policy.
    Two diagonal SiLU layers encode the three one-hot states exactly in real
    arithmetic. The output maps them to the supplied state-dependent actions.
    """
    actor = OneStepActor(hidden).eval()
    targets = torch.as_tensor(targets,dtype=torch.float32)
    if hidden < 3 or targets.shape != (3,):
        raise ValueError('Expected three state targets and hidden width at least three')
    limit = 2*(1-torch.finfo(torch.float32).eps)
    targets = targets.clamp(-limit,limit)
    c = torch.nn.functional.silu(torch.tensor(1.))
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        for state in range(3):
            actor.model[0].weight[state,state] = 1
            actor.model[2].weight[state,state] = 1/c
            actor.model[4].weight[0,state] = torch.atanh(targets[state]/2)/c
    return actor


def capacity_witnesses(root,manifest):
    """Check that unpenalized reference actions are attainable by the model class."""
    rows = []
    source = Path(manifest['source_run'])
    for seed in manifest['seeds']:
        with np.load(source/'results/formal'/f'seed_{seed}'/'inputs.npz') as data:
            coefficients = data['coefficients']
            z = torch.from_numpy(data['z'][...,0].copy())
        for family,t,_,scale in manifest['conditions']:
            name = condition_name(family,t,0,scale)
            with np.load(root/'results/actor_budget'/f'seed_{seed}'/f'{name}.npz') as data:
                ref = data['reference_actions']
                ref_objective = data['reference_objective']
                score = numpy_function(make_critic(family,t,coefficients,frequency_scale=scale))
                maxima = ref_objective.argmax(axis=1)
                targets = ref[np.arange(3),maxima]
                actor = constant_state_actor(targets,manifest['training']['hidden'])
                actions,_ = evaluate_actor(actor,torch.arange(3)[:,None],z)
                actions = actions.numpy().astype(np.float64)
                objective = score(actions)
                rows.append(dict(seed=seed,family=family,strength=t,
                    mean_reference_minus_witness=float((ref_objective-objective).mean()),
                    max_reference_minus_witness=float((ref_objective-objective).max()),
                    max_target_action_error=float(np.max(np.abs(actions-targets[:,None]))),
                    boundary_states=int(np.sum(np.abs(targets)>=2*(1-np.finfo(np.float32).eps)))))
    return rows


def draw_series(ax, rows, metric, alpha, label=None, linestyle='-'):
    selected = sorted([r for r in rows if r['metric']==metric and r['alpha']==alpha],
                      key=lambda r:r['steps'])
    x,y,lo,hi = ([r[k] for r in selected] for k in ['steps','mean','lower','upper'])
    ax.plot(x,y,marker='o',ms=3,lw=1.3,ls=linestyle,color=COLORS[alpha],label=label or ALPHA_LABELS[alpha])
    ax.fill_between(x,lo,hi,color=COLORS[alpha],alpha=.13,lw=0)


def save(fig,path):
    for suffix in ('pdf','png'):
        fig.savefig(path.with_suffix('.'+suffix),dpi=200,bbox_inches='tight')
    plt.close(fig)


def plot_results(intervals,seed_rows,figures):
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'legend.fontsize':8,
        'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    all_rows = [r for r in intervals if r['teacher_mode']=='all']
    scenarios = [('local',0,'Clean critic'),('local',.6,r'Local $\delta=0.6$'),
                 ('smooth',.3,r'Smooth $\sigma=0.3$')]
    fig,axes = plt.subplots(2,3,figsize=(9.2,4.5),sharex=True,layout='constrained')
    for col,(family,t,title) in enumerate(scenarios):
        selected = [r for r in all_rows if r['family']==family and r['strength']==t]
        for row,(metric,ylabel) in enumerate([('true_return','True return'),('objective_gap','Gap to own objective reference')]):
            ax = axes[row,col]
            for alpha in (0,1):
                draw_series(ax,selected,metric,alpha)
            ax.grid(axis='y',alpha=.15)
            ax.set_xscale('symlog',linthresh=300,linscale=.6)
            ax.set_xticks([0,300,1200,6000,12000],['0','300','1.2k','6k','12k'])
            if row==0:
                ax.set_title(title)
            else:
                ax.set_xlabel('Guidance updates')
            if col==0:
                ax.set_ylabel(ylabel)
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=2,frameon=False)
    save(fig,figures/'budget_trajectories')

    fig,axes = plt.subplots(1,2,figsize=(7.4,2.7),layout='constrained')
    for ax,(family,t,title) in zip(axes,scenarios[1:]):
        selected = [r for r in all_rows if r['family']==family and r['strength']==t]
        for alpha in (0,1):
            draw_series(ax,selected,'drop',alpha)
        ax.set_xscale('symlog',linthresh=300,linscale=.6)
        ax.set_xticks([0,300,1200,6000,12000],['0','300','1.2k','6k','12k'])
        ax.set(title=title,xlabel='Guidance updates')
        ax.axhline(0,color='.6',lw=.7)
    axes[0].set_ylabel('Own-baseline drop at the same budget')
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=2,frameon=False)
    save(fig,figures/'same_budget_drops')

    fig,axes = plt.subplots(1,2,figsize=(7.4,2.8),sharey=True,layout='constrained')
    for ax,family in zip(axes,['local','smooth']):
        for alpha in (0,1):
            for metric,solver,style in [('true_return','Student','-'),('selector_return','Ranking','--')]:
                selected = sorted([r for r in all_rows if r['family']==family and r['steps']==1200
                    and r['alpha']==alpha and r['metric']==metric],key=lambda r:r['strength'])
                x,y,lo,hi = ([r[k] for r in selected] for k in ['strength','mean','lower','upper'])
                ax.plot(x,y,marker='o',ms=2.5,lw=1.2,ls=style,color=COLORS[alpha],
                        label=f'{solver}, '+r'$\alpha=$'+str(alpha))
                ax.fill_between(x,lo,hi,color=COLORS[alpha],alpha=.10,lw=0)
        ax.set(title='Local overestimation' if family=='local' else 'Smooth random error',
               xlabel=r'Peak height $\delta$' if family=='local' else r'Error SD $\sigma$')
        ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('True return at 1,200 student updates')
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=2,frameon=False)
    save(fig,figures/'solver_penalty_controls')

    fig,axes = plt.subplots(1,3,figsize=(9.2,2.8),layout='constrained')
    for ax,(family,t,title) in zip(axes,scenarios):
        for alpha in (0,1):
            selected = [r for r in seed_rows if r['family']==family and r['strength']==t and
                        r['alpha']==alpha and r['steps']==12000 and r['teacher_mode']=='all']
            ax.scatter([r['gap_reduction_1200'] for r in selected],
                       [r['return_change_1200'] for r in selected],s=17,alpha=.75,
                       color=COLORS[alpha],label=ALPHA_LABELS[alpha])
        ax.axvline(0,color='.6',lw=.7)
        ax.axhline(0,color='.6',lw=.7)
        ax.set(title=title,xlabel='Objective-gap reduction')
    axes[0].set_ylabel('True-return change')
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=2,frameon=False)
    save(fig,figures/'paired_training_changes')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('outputs/actor_budget_v1'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = args.output/'results/actor_budget'
    manifest = json.loads((base/'config.json').read_text())
    rows,diagnostics,checkpoint_count = [],[],0
    for seed in manifest['seeds']:
        seed_rows,seed_diagnostics,n = audit_seed(args.output,seed,manifest)
        rows.extend(seed_rows)
        diagnostics.extend(seed_diagnostics)
        checkpoint_count += n
    completed,intervals,contrasts,contrast_stats,counts = summarize(rows,manifest['seeds'],manifest['resamples'])
    summary = base/'summary'
    summary.mkdir(exist_ok=True)
    for name,data in [('per_seed',completed),('intervals',intervals),('penalty_contrasts_per_seed',contrasts),
                      ('penalty_contrasts',contrast_stats),('training_change_counts',counts),
                      ('numerical_checks',diagnostics)]:
        write_csv(summary/f'{name}.csv',data)
    witnesses = capacity_witnesses(args.output,manifest)
    write_csv(summary/'unpenalized_capacity_witness.csv',witnesses)
    figures = args.output/'figures/actor_budget'
    figures.mkdir(parents=True,exist_ok=True)
    plot_results(intervals,completed,figures)
    write_json(summary/'audit.json',dict(seeds=len(manifest['seeds']),condition_penalty_archives=len(diagnostics),
        checkpoints=checkpoint_count,exact_penalized_replays=sum(d['replay_exact'] for d in diagnostics),
        seed_rows=len(completed),intervals=len(intervals),contrast_intervals=len(contrast_stats),
        max_reference_certificate=max(d['max_certificate'] for d in diagnostics),
        max_mean_true_resolution_change=max(d['max_mean_true_resolution_change'] for d in diagnostics),
        max_unpenalized_witness_gap=max(d['max_reference_minus_witness'] for d in witnesses)))
    print(f'PASS: {len(diagnostics)} archives, {checkpoint_count} model/optimizer checkpoints; '
          f'{len(intervals)+len(contrast_stats)} interval estimates. Report unchanged.')


if __name__=='__main__':
    main()

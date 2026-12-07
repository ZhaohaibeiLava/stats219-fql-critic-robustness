"""Audit paired extension arrays, summarize seeds, and draw report figures."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
from scripts.run_extraction import (METHODS, MODES, condition_name, modes,
                                    numpy_function)
from scripts.run_experiment import write_json
from src.critic import make_critic
from src.environment import q_star
from src.extraction import curvature_bound, regularized_best

METRICS = ('true_return', 'drop', 'objective', 'objective_gap', 'penalty',
           'good_mass', 'bad_mass', 'mode_switch')
COLORS = {'actor':'#075781', 'ifql':'#B08524', 'regularized':'#7D98AA', 'reference':'#263F53'}
LABELS = {'actor':'FQL-style actor', 'ifql':'IFQL-style selection',
          'regularized':'Regularized selection', 'reference':'Continuous reference'}


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_seed(root, seed, manifest):
    folder, baseline = root/'results/extraction'/f'seed_{seed}', root/'results/formal'/f'seed_{seed}'
    payload = json.loads((folder/'complete.json').read_text())
    expected = {condition_name(*c) for c in manifest['conditions']}
    assert {condition_name(d['family'], d['strength'], cfg.ALPHA, 1)
            for d in payload['diagnostics']} == expected
    with np.load(baseline/'inputs.npz') as inputs:
        candidates = inputs['candidates'][..., :manifest['n']].astype(np.float64)
        coefficients = inputs['coefficients']
    teacher = candidates[..., 0]
    truth = numpy_function(q_star)
    all_rows, diagnostics, baseline_modes = [], [], None
    for family, strength, alpha, scale in manifest['conditions']:
        name = condition_name(family, strength, alpha, scale)
        record = json.loads((folder/f'{name}.json').read_text())
        with np.load(folder/f'{name}.npz') as data:
            np.testing.assert_array_equal(data['teacher'], teacher)
            score = numpy_function(make_critic(family, strength, coefficients, frequency_scale=scale))
            scores = score(candidates)
            _, plain, _ = regularized_best(candidates, scores, teacher, 0)
            _, constrained, _ = regularized_best(candidates, scores, teacher, alpha)
            actions = data['method_actions']
            with np.load(baseline/f'{name}.npz') as original:
                np.testing.assert_array_equal(actions[0], original['actor'])
            np.testing.assert_array_equal(actions[1], plain)
            np.testing.assert_array_equal(actions[2], constrained)
            assert actions.shape == (4, *teacher.shape) and np.max(np.abs(actions)) <= 2
            returns = np.stack([truth(a) for a in actions])
            objectives = np.stack([score(a)-alpha*(a-teacher)**2 for a in actions])
            np.testing.assert_allclose(returns, data['true_values'], atol=1e-13, rtol=0)
            np.testing.assert_allclose(objectives, data['objectives'], atol=1e-13, rtol=0)
            gaps = objectives[3]-objectives
            np.testing.assert_allclose(gaps, data['objective_gaps'], atol=1e-13, rtol=0)
            assert np.min(gaps) >= -1e-12
            n = record['diagnostics']['grid_size']
            fine_h = 4/(manifest['settings']['resolution_factor']*(n-1))
            bound = curvature_bound(family, strength, alpha, coefficients, scale)
            bound = np.broadcast_to(bound[:, None]*fine_h**2/8, teacher.shape)
            np.testing.assert_allclose(bound, data['reference_bound'], atol=1e-15, rtol=0)
            assert np.max(bound) <= manifest['settings']['objective_tolerance']
            improvement = data['fine_objective']-data['coarse_objective']
            assert np.min(improvement) >= -1e-12
            assert np.max(improvement-4*bound) <= 1e-10
            teacher_modes = modes(teacher)
            method_modes = np.stack([modes(a) for a in actions])
            np.testing.assert_array_equal(teacher_modes, data['teacher_modes'])
            np.testing.assert_array_equal(method_modes, data['method_modes'])
            if strength == 0:
                baseline_modes = method_modes
            values = dict(true_return=returns, objective=objectives, objective_gap=gaps,
                penalty=alpha*(actions-teacher)**2, good_mass=method_modes == 0,
                bad_mass=method_modes == 1, mode_switch=method_modes != baseline_modes)
            assert len(record['rows']) == len(METHODS)*(len(MODES)+1)
            for row in record['rows']:
                m = METHODS.index(row['method'])
                mask = np.ones_like(teacher, dtype=bool) if row['teacher_mode']=='all' else (
                    teacher_modes == MODES.index(row['teacher_mode']))
                assert row['count'] == int(mask.sum())
                for metric, array in values.items():
                    if mask.any():
                        np.testing.assert_allclose(row[metric], array[m][mask].mean(), atol=1e-12, rtol=0)
                all_rows.append(row)
        diagnostics.append(record['diagnostics'])
    assert payload['rows'] == all_rows
    return all_rows, diagnostics


def summarize(rows):
    zero = {(r['seed'], r['method'], r['teacher_mode']):r['true_return']
            for r in rows if r['strength']==0}
    seed_rows = []
    for row in rows:
        row = dict(row)
        baseline = zero[row['seed'],row['method'],row['teacher_mode']]
        row['drop'] = baseline-row['true_return'] if baseline is not None else None
        seed_rows.append(row)
        if row['strength']==0:
            seed_rows.append(dict(row, family='smooth'))
    groups = defaultdict(list)
    for row in seed_rows:
        groups[(row['family'],row['strength'],row['method'],row['teacher_mode'])].append(row)
    draws = np.random.default_rng(cfg.BOOTSTRAP_SEED).integers(20,size=(cfg.RESAMPLES,20))
    intervals = []
    for (family,strength,method,mode), members in sorted(groups.items()):
        members.sort(key=lambda r:r['seed'])
        assert [r['seed'] for r in members] == list(cfg.FORMAL)
        for metric in METRICS:
            if any(r[metric] is None for r in members):
                raise ValueError(f'Empty teacher subgroup: {family,strength,method,mode}')
            values = np.array([r[metric] for r in members])
            lower,upper = np.quantile(values[draws].mean(1), [.025,.975])
            intervals.append(dict(family=family,strength=strength,method=method,teacher_mode=mode,
                metric=metric,mean=values.mean(),lower=lower,upper=upper,seeds=len(members)))
    lookup = {(r['seed'],r['family'],r['strength'],r['method']):r
              for r in seed_rows if r['teacher_mode']=='all'}
    contrast_rows, contrast_intervals = [], []
    for family,strength in sorted({(r['family'],r['strength']) for r in seed_rows}):
        local = []
        for seed in cfg.FORMAL:
            get = lambda m:lookup[(seed,family,strength,m)]['drop']
            values = dict(ifql_minus_regularized=get('ifql')-get('regularized'),
                regularized_minus_reference=get('regularized')-get('reference'),
                reference_minus_actor=get('reference')-get('actor'),
                ifql_minus_actor=get('ifql')-get('actor'))
            np.testing.assert_allclose(sum(values[k] for k in list(values)[:3]),
                                       values['ifql_minus_actor'], atol=1e-12)
            contrast_rows.append(dict(seed=seed,family=family,strength=strength,**values))
            local.append(values)
        for metric in local[0]:
            values = np.array([r[metric] for r in local])
            lower,upper = np.quantile(values[draws].mean(1), [.025,.975])
            contrast_intervals.append(dict(family=family,strength=strength,metric=metric,
                mean=values.mean(),lower=lower,upper=upper,seeds=20))
    return seed_rows,intervals,contrast_rows,contrast_intervals


def plot_results(intervals, figures):
    plt.rcParams.update({'font.size':8.5,'axes.titlesize':9,'legend.fontsize':7,
        'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    for metric, ylabel in [('true_return','True return'),('drop','Own-baseline return drop'),
                           ('objective_gap','Regularized objective gap')]:
        fig,axes=plt.subplots(1,2,figsize=(5.5,2.05),sharey=True,layout='constrained')
        for ax,family in zip(axes,['local','smooth']):
            for method in METHODS:
                if metric=='objective_gap' and method in ('ifql','reference'):
                    continue
                rows=sorted([r for r in intervals if r['family']==family and
                    r['method']==method and r['teacher_mode']=='all' and r['metric']==metric],
                    key=lambda r:r['strength'])
                x,y,lo,hi=([r[k] for r in rows] for k in ['strength','mean','lower','upper'])
                ax.plot(x,y,'o--' if method=='reference' else 'o-',color=COLORS[method],
                        ms=2.5,lw=1.2,label=LABELS[method])
                ax.fill_between(x,lo,hi,color=COLORS[method],alpha=.12,lw=0)
            ax.set(title='Local overestimation' if family=='local' else 'Smooth random error',
                   xlabel=r'Peak height $\delta$' if family=='local' else r'Error SD $\sigma$')
            ax.grid(axis='y',alpha=.15)
        axes[0].set_ylabel(ylabel)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False)
        for suffix in ['pdf','png']:
            fig.savefig(figures/f'{metric}.{suffix}',dpi=200,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(5.5,2.2),sharey=True,layout='constrained')
    for ax,(family,strength) in zip(axes,[('local',.6),('smooth',.3)]):
        for i,method in enumerate(METHODS):
            rows=[next(r for r in intervals if r['family']==family and r['strength']==strength
                and r['method']==method and r['teacher_mode']==mode and r['metric']=='drop') for mode in MODES]
            y=np.array([r['mean'] for r in rows]);lo=np.array([r['lower'] for r in rows]);hi=np.array([r['upper'] for r in rows])
            ax.errorbar(np.arange(3)+(i-1.5)*.15,y,yerr=np.stack((y-lo,hi-y)),fmt='o',
                        ms=3,capsize=2,color=COLORS[method],label=LABELS[method])
        ax.set(xticks=np.arange(3),xticklabels=['Good','Bad','Other'],xlabel='Teacher action window',
               title=r'Local $\delta=0.6$' if family=='local' else r'Smooth $\sigma=0.3$')
        ax.axhline(0,color='.65',lw=.6)
    axes[0].set_ylabel('Conditional return drop')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False)
    for suffix in ['pdf','png']:
        fig.savefig(figures/f'teacher_modes.{suffix}',dpi=200,bbox_inches='tight')
    plt.close(fig)


def baseline_comparison(root):
    with (root/'results/formal/summary/per_seed.csv').open() as f:
        new=list(csv.DictReader(f))
    with Path('outputs/results/formal/summary/per_seed.csv').open() as f:
        old=list(csv.DictReader(f))
    key=lambda r:(r['seed'],r['family'],float(r['strength']))
    old={key(r):r for r in old}
    grouped=defaultdict(list)
    for r in new:
        for method in ('fql','ifql'):
            previous=float(old[key(r)][method]);current=float(r[method])
            grouped[(r['family'],float(r['strength']),method)].append((previous,current))
    result=[]
    for (family,strength,method),values in sorted(grouped.items()):
        values=np.asarray(values)
        result.append(dict(family=family,strength=strength,method=method,
            original_mean=values[:,0].mean(),regenerated_mean=values[:,1].mean(),
            max_seed_difference=np.abs(values[:,1]-values[:,0]).max()))
    return result


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,default=Path('outputs/extraction_v1'))
    args=cli.parse_args()
    root=args.output
    manifest=json.loads((root/'results/extraction/config.json').read_text())
    rows,diagnostics=[],[]
    for seed in manifest['seeds']:
        seed_rows,seed_diag=audit_seed(root,seed,manifest)
        rows.extend(seed_rows);diagnostics.extend(seed_diag)
    assert len(diagnostics)==20*13
    seed_rows,intervals,contrasts,contrast_stats=summarize(rows)
    summary=root/'results/extraction/summary'
    summary.mkdir(exist_ok=True)
    for name,data in [('per_seed',seed_rows),('intervals',intervals),
                      ('contrasts_per_seed',contrasts),('contrasts',contrast_stats),
                      ('numerical_checks',diagnostics),('baseline_comparison',baseline_comparison(root))]:
        write_csv(summary/f'{name}.csv',data)
    figures=root/'figures/extraction'
    figures.mkdir(parents=True,exist_ok=True)
    plot_results(intervals,figures)
    write_json(summary/'audit.json',dict(seeds=20,condition_archives=len(diagnostics),
        seed_rows=len(seed_rows),intervals=len(intervals),
        max_objective_certificate=max(d['max_certificate'] for d in diagnostics),
        max_objective_resolution_change=max(d['max_objective_resolution_change'] for d in diagnostics),
        max_mean_true_resolution_change=max(d['mean_true_resolution_change'] for d in diagnostics),
        precision_selection_changes=sum(d['precision_selection_changes'] for d in diagnostics)))
    print(f'Audited and analyzed {len(diagnostics)} paired condition archives, {len(intervals)} intervals.')


if __name__=='__main__':
    main()

"""Seed-level A/C analysis. This script does not edit the article or select models."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from mechanism_config import MechanismStudy, LearnedCriticStudy
from scripts.analyze_critical_region import write_csv
from scripts.run_critical_students import save_npz
from scripts.run_experiment import write_json
from src.critical_region import Geometry, safe_name, cell_name
from src.extraction import regularized_best
from src.mechanism import AnalyticLandscape, RegressionCritic, critic_numpy

KEYS = ('study', 'scale', 'samples', 'delta', 'alpha', 'method', 'steps', 'state', 'teacher_mode')
METRICS = ('true_return', 'objective', 'objective_gap', 'good_rate', 'bad_rate', 'other_rate',
           'movement_mse', 'teacher_mse', 'projected_gradient_mse', 'basin_disagreement')


def add_rows(rows, study, scale, samples, delta, alpha, method, step, seeds,
             action, teacher, initial, reference, score, gradient=None, basin=None):
    geometry = Geometry(scale)
    shape = (3, len(seeds), -1)
    mode = geometry.modes(action)
    target_mode = geometry.modes(teacher).reshape(shape)
    objective = score(action)-alpha*(action-teacher)**2
    gap = score(reference)-alpha*(reference-teacher)**2-objective
    assert gap.min() >= -1e-8, (study, scale, alpha, method, gap.min())
    arrays = dict(true_return=geometry.truth(action), objective=objective, objective_gap=gap,
        good_rate=mode == 0, bad_rate=mode == 1, other_rate=mode == 2,
        movement_mse=(action-initial)**2, teacher_mse=(action-teacher)**2)
    if gradient is not None:
        grad = gradient(action)-2*alpha*(action-teacher)
        arrays['projected_gradient_mse'] = (np.clip(action+grad, -2, 2)-action)**2
    if basin is not None:
        arrays['basin_disagreement'] = geometry.modes(action) != geometry.modes(basin)
    arrays = {k:v.reshape(shape) for k, v in arrays.items()}
    for j, seed in enumerate(seeds):
        for category, label in [('all', None), ('good', 0), ('bad', 1), ('other', 2)]:
            state_rows = []
            for state in range(3):
                mask = np.ones(target_mode.shape[-1], bool) if label is None else target_mode[state, j] == label
                values = {k:float(arrays[k][state, j, mask].mean()) if k in arrays and mask.any() else None for k in METRICS}
                item = dict(seed=seed, study=study, scale=scale, samples=samples, delta=delta,
                    alpha=alpha, method=method, steps=step, state=str(state), teacher_mode=category,
                    count=int(mask.sum()), **values)
                rows.append(item); state_rows.append(item)
            # Equal state weights, including within each teacher stratum.
            values = {k:float(np.mean([r[k] for r in state_rows])) if all(r[k] is not None for r in state_rows) else None for k in METRICS}
            rows.append(dict(seed=seed, study=study, scale=scale, samples=samples, delta=delta,
                alpha=alpha, method=method, steps=step, state='mean', teacher_mode=category,
                count=sum(r['count'] for r in state_rows), **values))


def analyze_a(root, rows):
    settings = MechanismStudy()
    manifest = json.loads((root/'results/mechanism/config.json').read_text())
    source = Path(manifest['source']); old = Path(manifest['old_budget'])
    references = root/'results/references'; references.mkdir(exist_ok=True)
    max_ref_adjustment = 0.
    for scale in settings.scales:
        folder = root/'results/mechanism'/safe_name(scale)
        with np.load(folder/'inputs.npz') as d: teacher, initial = d['teacher'].copy(), d['initial'].copy()
        candidates = []
        for seed in settings.seeds:
            with np.load(source/'results/critical_region'/safe_name(scale)/f'seed_{seed}'/'inputs.npz') as d:
                candidates.append(d['candidates'][:, :settings.groups])
        candidates = np.stack(candidates, axis=1).reshape(3, -1, 32).astype(np.float64)
        for delta in settings.deltas:
            landscape = AnalyticLandscape(scale, delta)
            with np.load(folder/f'basin_d{delta:g}.npz') as d: basin = d['actions'].copy()
            for alpha in settings.alphas:
                name = cell_name(alpha, delta)
                methods = []
                for method, rates in [('pg', settings.pg_rates), ('adam', settings.adam_rates)]:
                    for rate in rates:
                        with np.load(folder/f'{name}_{method}_{rate:g}.npz') as d:
                            methods.extend((f'{method}_{rate:g}', t, a.copy()) for t, a in zip(settings.checkpoints, d['actions']))
                if scale == 1 and alpha in (0, 1):
                    neural = []
                    for seed in settings.seeds:
                        with np.load(old/'results/actor_budget'/f'seed_{seed}'/f'local_{delta:g}_a{alpha:g}_x1.npz') as d:
                            neural.append(d['actor_actions'][:, :, :settings.groups])
                    neural = np.stack(neural, axis=2).reshape(5, 3, -1)
                    methods.extend(('student', t, a) for t, a in zip(settings.checkpoints, neural))
                else:
                    guided = []
                    for seed in settings.seeds:
                        with np.load(source/'results/critical_region'/safe_name(scale)/f'seed_{seed}'/f'{name}.npz') as d:
                            guided.append(d['actions'][:, :settings.groups])
                    methods.extend([('student', 0, initial), ('student', 1200, np.stack(guided, axis=1).reshape(3, -1))])
                _, selected, _ = regularized_best(candidates, landscape.score(candidates), teacher, alpha)
                phase = source/'results/critical_region'/safe_name(scale)/'phase'
                with np.load(phase/f'{name}.npz') as d:
                    reference = d['reference'].reshape(3, 20, -1)[:, :, :settings.groups].reshape(3, -1).copy()
                original_value = landscape.score(reference)-alpha*(reference-teacher)**2
                value = original_value.copy()
                # Include new feasible points. The original global-grid certificate remains valid.
                for action in [selected, teacher, *(a for _, _, a in methods)]:
                    objective = landscape.score(action)-alpha*(action-teacher)**2
                    better = objective > value
                    reference = np.where(better, action, reference); value = np.maximum(value, objective)
                adjustment = float((value-original_value).max())
                cert = json.loads((phase/f'{name}.json').read_text())['max_certificate']
                assert adjustment <= cert+1e-9
                max_ref_adjustment = max(max_ref_adjustment, adjustment)
                save_npz(references/f'{safe_name(scale)}_{name}.npz', actions=reference)
                methods.extend([('ranking', -1, selected), ('reference', -1, reference), ('teacher', -1, teacher)])
                if alpha == 0: methods.append(('basin', -1, basin))
                for method, t, action in methods:
                    add_rows(rows, 'local', scale, 0, delta, alpha, method, t, settings.seeds,
                        action, teacher, initial, reference, landscape.score,
                        lambda a:landscape.evaluate(a, order=1)[1], basin if alpha == 0 else None)
        print(f'Analyzed A narrow geometry scale={scale:g}', flush=True)
    landscape = AnalyticLandscape(1., .6, True)
    folder = root/'results/mechanism/accessible'
    with np.load(folder/'inputs.npz') as d: teacher, initial = d['teacher'].copy(), d['initial'].copy()
    reference = np.broadcast_to(Geometry().centers[1][:, None], teacher.shape)
    methods = []
    for method, rates in [('pg', settings.pg_rates), ('adam', settings.adam_rates)]:
        for rate in rates:
            with np.load(folder/f'{method}_{rate:g}.npz') as d:
                methods.extend((f'{method}_{rate:g}', t, a.copy()) for t, a in zip(settings.checkpoints, d['actions']))
    neural = []
    for seed in settings.seeds:
        with np.load(folder/f'seed_{seed}'/'trajectory.npz') as d: neural.append(d['actions'].copy())
    neural = np.stack(neural, axis=2).reshape(5, 3, -1)
    methods.extend(('student', t, a) for t, a in zip(settings.checkpoints, neural))
    methods.extend([('reference', -1, reference), ('teacher', -1, teacher), ('basin', -1, reference)])
    for method, t, action in methods:
        add_rows(rows, 'accessible', 1., 0, .6, 0., method, t, settings.seeds, action,
            teacher, initial, reference, landscape.score, lambda a:landscape.evaluate(a, order=1)[1], reference)
    return dict(max_original_reference_adjustment=max_ref_adjustment)


def learned_gradient(critic, actions):
    model = deepcopy(critic).double().requires_grad_(False)
    x = torch.from_numpy(np.asarray(actions, dtype=np.float64).copy()).requires_grad_(True)
    value = model(torch.arange(3)[:, None], x)
    grad, = torch.autograd.grad(value.sum(), x)
    return grad.detach().numpy()


def analyze_c(root, rows):
    settings = LearnedCriticStudy(); geometry = Geometry(); diagnostic = []
    for seed in settings.seeds:
        folder = root/'results/learned_critic'/f'seed_{seed}'
        with np.load(folder/'inputs.npz') as d: inputs = {k:d[k].copy() for k in d.files}
        teacher, initial = inputs['teacher'], inputs['initial']
        for count in settings.counts:
            f = folder/f'n{count}'
            critic = RegressionCritic().eval().requires_grad_(False)
            critic.load_state_dict(torch.load(root/'checkpoints/learned_critic'/f'seed_{seed}'/f'n{count}'/'critic.pt', weights_only=True))
            score = critic_numpy(critic)
            for alpha in settings.alphas:
                with np.load(f/f'a{alpha:g}.npz') as d:
                    reference = d['reference'].copy()
                    methods = [('student', t, a.copy()) for t, a in zip(settings.student_checkpoints, d['actions'])]
                    methods.extend([('ranking', -1, d['selector'].copy()), ('reference', -1, reference), ('teacher', -1, teacher)])
                if alpha == 0:
                    for method, rate in settings.pointwise_methods:
                        with np.load(f/f'point_{method}_{rate:g}.npz') as d:
                            methods.extend((f'{method}_{rate:g}', t, a.copy()) for t, a in zip(settings.student_checkpoints, d['actions']))
                for method, t, action in methods:
                    add_rows(rows, 'learned', 1., count, -1., alpha, method, t, [seed], action,
                        teacher, initial, reference, score, lambda a:learned_gradient(critic, a))
            with np.load(f/'critic_diagnostic.npz') as d:
                grid = d['grid'].copy(); error = d['score']-d['truth']
            grad_error = learned_gradient(critic, grid)-AnalyticLandscape(1., 0.).evaluate(grid, order=1)[1]
            for state in range(3):
                distances = np.min(np.abs(grid[state, :, None]-inputs['behavior'][state, :count]), axis=1)
                parts = [('all', np.ones(grid.shape[1], bool)), ('near_data', distances <= .1), ('far_data', distances > .1)]
                for region, mask in parts:
                    diagnostic.append(dict(seed=seed, samples=count, state=state, region=region, points=int(mask.sum()),
                        value_mse=float(np.mean(error[state, mask]**2)) if mask.any() else None,
                        gradient_mse=float(np.mean(grad_error[state, mask]**2)) if mask.any() else None,
                        positive_error=float(np.maximum(error[state, mask], 0).mean()) if mask.any() else None,
                        max_overestimate=float(error[state, mask].max()) if mask.any() else None))
        print(f'Analyzed C learned critics seed={seed}', flush=True)
    return diagnostic


def summarize(rows):
    groups = defaultdict(list)
    for row in rows: groups[tuple(row[k] for k in KEYS)].append(row)
    means = []
    for key, members in sorted(groups.items()):
        result = dict(zip(KEYS, key)); result['seeds'] = len(members)
        for metric in METRICS:
            values = [r[metric] for r in members if r[metric] is not None]
            result[metric] = float(np.mean(values)) if values else None
            result[metric+'_sd'] = float(np.std(values, ddof=1)) if len(values)>1 else None
        means.append(result)
    return means


def intervals(rows):
    groups = defaultdict(list)
    for r in rows:
        if r['state'] == 'mean' and r['teacher_mode'] in ('all', 'good', 'bad'):
            groups[tuple(r[k] for k in KEYS)].append(r)
    draws = {n:np.random.default_rng(2026).integers(n, size=(10000, n)) for n in (10, 20)}
    result = []
    for key, members in sorted(groups.items()):
        members.sort(key=lambda r:r['seed'])
        assert len(members) == (10 if key[0] == 'learned' else 20)
        for metric in ('true_return', 'objective_gap', 'bad_rate', 'basin_disagreement'):
            if any(r[metric] is None for r in members): continue
            v = np.array([r[metric] for r in members]); low, high = np.quantile(v[draws[len(v)]].mean(1), [.025, .975])
            result.append(dict(zip(KEYS, key), metric=metric, mean=float(v.mean()), lower=float(low), upper=float(high), seeds=len(v)))
    return result


def contrasts(rows):
    # Predefined paired comparisons. No outcomes or true returns choose settings.
    lookup = {(tuple(r[k] for k in KEYS), r['seed']):r for r in rows}
    raw = []
    def contrast(label, left, right):
        seeds = range(1001, 1011 if left[0] == 'learned' else 1021)
        for seed in seeds:
            l, r = lookup[left, seed], lookup[right, seed]
            raw.append(dict(contrast=label, seed=seed, teacher_mode=left[-1],
                **{m:l[m]-r[m] if l[m] is not None and r[m] is not None else None for m in METRICS}))
    def key(study, scale=1., samples=0, delta=.6, alpha=0., method='student', step=1200, mode='all'):
        return study, scale, samples, delta, alpha, method, step, 'mean', mode
    for mode in ('all', 'good', 'bad'):
        for step in (1200, 12000):
            for method in ('student', 'pg_0.001', 'pg_0.005', 'adam_0.001', 'adam_0.01'):
                contrast(f'accessible_minus_narrow_{method}_T{step}', key('accessible', method=method, step=step, mode=mode), key('local', method=method, step=step, mode=mode))
        for scale in MechanismStudy().scales:
            for delta in (0., .6):
                for alpha in (0., .04, 1.):
                    contrast(f'neural_minus_independent_pg_gap{scale:g}_d{delta:g}_a{alpha:g}',
                        key('local', scale=scale, delta=delta, alpha=alpha, mode=mode),
                        key('local', scale=scale, delta=delta, alpha=alpha, method='pg_0.005', mode=mode))
        for count in LearnedCriticStudy().counts:
            for alpha in (0., 1.):
                contrast(f'student_T6000_minus_T1200_n{count}_a{alpha:g}',
                    key('learned', samples=count, delta=-1., alpha=alpha, step=6000, mode=mode),
                    key('learned', samples=count, delta=-1., alpha=alpha, step=1200, mode=mode))
                for step in (1200, 6000):
                    contrast(f'student_minus_ranking_n{count}_a{alpha:g}_T{step}',
                        key('learned', samples=count, delta=-1., alpha=alpha, step=step, mode=mode),
                        key('learned', samples=count, delta=-1., alpha=alpha, method='ranking', step=-1, mode=mode))
            for method, step in [('student', 1200), ('student', 6000), ('ranking', -1), ('reference', -1)]:
                contrast(f'penalty1_minus_0_n{count}_{method}_T{step}',
                    key('learned', samples=count, delta=-1., alpha=1., method=method, step=step, mode=mode),
                    key('learned', samples=count, delta=-1., alpha=0., method=method, step=step, mode=mode))
    grouped = defaultdict(list)
    for r in raw: grouped[r['contrast'], r['teacher_mode']].append(r)
    estimates = []
    for (name, mode), members in sorted(grouped.items()):
        draws = np.random.default_rng(2026).integers(len(members), size=(10000, len(members)))
        for metric in METRICS:
            if any(r[metric] is None for r in members): continue
            v = np.array([r[metric] for r in members]); low, high = np.quantile(v[draws].mean(1), [.025, .975])
            estimates.append(dict(contrast=name, teacher_mode=mode, metric=metric, seeds=len(v), mean=float(v.mean()), lower=float(low), upper=float(high)))
    return raw, estimates


def plot_results(stats, root):
    figures = root/'figures'; figures.mkdir(exist_ok=True)
    lookup = {tuple(r[k] for k in KEYS)+(r['metric'],):r for r in stats}
    colors = {'student':'#075781', 'pg_0.005':'#7B96A6', 'adam_0.001':'#B09253'}
    labels = {'student':'Neural student', 'pg_0.005':'Independent PG (.005)', 'adam_0.001':'Independent Adam (.001)'}
    plt.rcParams.update({'font.size':9, 'axes.titlesize':10, 'legend.fontsize':8, 'pdf.fonttype':42,
        'axes.spines.top':False, 'axes.spines.right':False})
    def series(study, method, metric, mode='all', samples=0, alpha=0.):
        steps = [0, 1200, 6000] if study == 'learned' else [0, 300, 1200, 6000, 12000]
        delta = -1. if study == 'learned' else .6
        items = [lookup[study, 1., samples, delta, alpha, method, t, 'mean', mode, metric] for t in steps]
        return steps, [r['mean'] for r in items], [r['lower'] for r in items], [r['upper'] for r in items]
    def save(fig, name):
        for extension in ('png', 'pdf'): fig.savefig(figures/f'{name}.{extension}', dpi=180, bbox_inches='tight', bbox_extra_artists=fig.legends)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
    grid = np.broadcast_to(np.linspace(-1.5, 1.5, 1001), (3, 1001))
    for col, study in enumerate(('local', 'accessible')):
        landscape = AnalyticLandscape(1., .6, study == 'accessible')
        axes[0, col].plot(grid[0], Geometry().truth(grid)[0], color='#AAB5BE', ls=':', label='True value')
        axes[0, col].plot(grid[0], landscape.score(grid)[0], color='#075781', label='Critic score')
        axes[0, col].scatter([-.9, .9], [1., 1.1], color='#B09253', s=22, zorder=3)
        axes[0, col].set(title='Narrow error: good local maximum' if study == 'local' else 'Broad landscape: same two center scores', xlabel='Action (state 0)', ylabel='Value / critic score')
        axes[0, col].legend(loc='lower left', frameon=False)
        for method in colors:
            x, y, lo, hi = series(study, method, 'true_return')
            axes[1, col].plot(x, y, color=colors[method], label=labels[method], marker='o', ms=3)
            axes[1, col].fill_between(x, lo, hi, color=colors[method], alpha=.12)
        axes[1, col].axhline(.5, color='.5', ls='--', lw=1, label='Bad-center true return')
        axes[1, col].set(xlabel='Guidance / action updates', ylabel='True return (three-state mean)',
            ylim=(.47, .74) if col == 0 else (.08, .74))
        axes[1, col].set_xscale('symlog', linthresh=300, linscale=.6)
        axes[1, col].set_xticks([0, 300, 1200, 6000, 12000], ['0', '.3k', '1.2k', '6k', '12k'])
        axes[1, col].grid(axis='y', alpha=.15)
    h, l = axes[1, 0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncol=2, frameon=False)
    save(fig, 'A_landscape_mechanism')
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.4), layout='constrained')
    for col, count in enumerate((100, 1000)):
        for alpha, color in [(0., '#075781'), (1., '#B09253')]:
            for method, style in [('student', '-'), ('ranking', '--')]:
                for row, metric in enumerate(('true_return', 'objective_gap')):
                    if method == 'student': x, y, lo, hi = series('learned', method, metric, samples=count, alpha=alpha)
                    else:
                        r = lookup['learned', 1., count, -1., alpha, method, -1, 'mean', 'all', metric]
                        x = [0, 1200, 6000]; y = [r['mean']]*3; lo = [r['lower']]*3; hi = [r['upper']]*3
                    axes[row, col].plot(x, y, color=color, ls=style, marker='o' if method == 'student' else None, ms=3,
                        label=f'alpha={alpha:g}: {method}')
                    axes[row, col].fill_between(x, lo, hi, color=color, alpha=.08)
        axes[0, col].set_title(f'C: {count} critic samples per state')
        axes[1, col].set_xlabel('Student guidance updates')
        for row in (0, 1):
            axes[row, col].set_xticks([0, 1200, 6000], ['0', '1.2k', '6k']); axes[row, col].grid(axis='y', alpha=.15)
    axes[0, 0].set_ylabel('True return'); axes[1, 0].set_ylabel('Gap to critic-objective reference')
    h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='outside upper center', ncol=2, frameon=False)
    save(fig, 'C_learned_critic')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, default=Path('outputs/mechanism_learned_v1'))
    args = parser.parse_args(); torch.set_num_threads(1)
    summary = args.output/'results/summary'; summary.mkdir(parents=True, exist_ok=True)
    for part in ('A', 'C'): assert (summary/f'audit_{part}.json').exists(), 'Run full weight audit first'
    assert json.loads((summary/'audit_C.json').read_text())['seeds'] == 10
    rows = []; a_check = analyze_a(args.output, rows); diagnostics = analyze_c(args.output, rows)
    means = summarize(rows); stats = intervals(rows); raw, paired = contrasts(rows)
    write_csv(summary/'per_seed.csv.gz', rows); write_csv(summary/'means.csv', means)
    write_csv(summary/'intervals.csv', stats); write_csv(summary/'contrasts_per_seed.csv', raw); write_csv(summary/'contrasts.csv', paired)
    write_csv(summary/'critic_diagnostics_per_seed.csv', diagnostics)
    write_json(summary/'analysis.json', dict(seed_rows=len(rows), mean_rows=len(means), intervals=len(stats),
        contrast_rows=len(raw), paired_intervals=len(paired), bootstrap_seed=2026, resamples=10000, **a_check))
    plot_results(stats, args.output)
    print(json.dumps(json.loads((summary/'analysis.json').read_text()), indent=2))


if __name__ == '__main__': main()

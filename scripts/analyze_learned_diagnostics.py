"""Post-fit diagnostics on every prespecified learned critic, with no training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.analyze_critical_region import write_csv
from scripts.analyze_mechanism_learned import learned_gradient
from src.critical_region import Geometry
from src.mechanism import RegressionCritic, AnalyticLandscape, critic_numpy


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, default=Path('outputs/mechanism_learned_v1'))
    args = parser.parse_args(); torch.set_num_threads(1)
    root = args.output; geometry = Geometry(); rows = []
    roots = json.loads((root/'results/mechanism/gap_1/roots_d0.json').read_text())
    optimal = np.array([max(r['score'] for r in roots if r['state'] == s and r['type'] == 'maximum') for s in range(3)])
    for seed in range(1001, 1011):
        folder = root/'results/learned_critic'/f'seed_{seed}'
        with np.load(folder/'inputs.npz') as d: inputs = {k:d[k].copy() for k in d.files}
        best = geometry.truth(inputs['candidates']).max(-1)
        for count in (100, 1000):
            critic = RegressionCritic().eval().requires_grad_(False)
            critic.load_state_dict(torch.load(root/'checkpoints/learned_critic'/f'seed_{seed}'/f'n{count}'/'critic.pt', weights_only=True))
            score = critic_numpy(critic)
            good, bad = (c[:, None] for c in geometry.centers)
            margin = (score(good)-score(bad))[:, 0]
            f = folder/f'n{count}'
            with np.load(f/'critic_diagnostic.npz') as d:
                grid = d['grid'].copy(); value_error = d['score']-d['truth']
            gradient_error = learned_gradient(critic, grid)-AnalyticLandscape(1., 0.).evaluate(grid, order=1)[1]
            with np.load(f/'a0.npz') as d:
                selected = d['selector'].copy(); final = d['actions'][-1].copy(); ref = d['reference'].copy()
            coverage = optimal[:, None]-best
            ranking = best-geometry.truth(selected)
            assert coverage.min() >= -1e-10 and ranking.min() >= -1e-10
            for state in range(3):
                behavior = inputs['behavior'][state, :count]
                initial = inputs['initial'][state]
                nearest = lambda a:np.min(np.abs(a[:, None]-behavior), axis=1)
                def distances(a):
                    d = nearest(a)
                    return float(d.mean()), float(np.mean(d > .1))
                selected_distance, selected_far = distances(selected[state])
                final_distance, final_far = distances(final[state])
                ref_distance, ref_far = distances(ref[state])
                row = dict(seed=seed, samples=count, state=str(state),
                    grid_value_mse=float(np.mean(value_error[state]**2)),
                    grid_gradient_mse=float(np.mean(gradient_error[state]**2)),
                    center_value_margin=float(margin[state]),
                    coverage_loss=float(coverage[state].mean()), ranking_loss=float(ranking[state].mean()),
                    total_return_loss=float((optimal[state]-geometry.truth(selected)[state]).mean()),
                    student_movement_mse=float(np.mean((final[state]-initial)**2)),
                    selected_nearest_data_distance=selected_distance, selected_far_fraction=selected_far,
                    student_nearest_data_distance=final_distance, student_far_fraction=final_far,
                    reference_nearest_data_distance=ref_distance, reference_far_fraction=ref_far)
                assert abs(row['coverage_loss']+row['ranking_loss']-row['total_return_loss']) < 1e-12
                rows.append(row)
            members = rows[-3:]
            rows.append(dict(seed=seed, samples=count, state='mean',
                **{k:float(np.mean([r[k] for r in members])) for k in members[0] if k not in ('seed', 'samples', 'state')}))
    summary = root/'results/summary'; write_csv(summary/'learned_diagnostics_per_seed.csv', rows)
    intervals = []; draws = np.random.default_rng(2026).integers(10, size=(10000, 10))
    for count in (100, 1000):
        for state in ('0', '1', '2', 'mean'):
            members = [r for r in rows if r['samples'] == count and r['state'] == state]
            for metric in members[0]:
                if metric in ('seed', 'samples', 'state'): continue
                v = np.array([r[metric] for r in members]); low, high = np.quantile(v[draws].mean(1), [.025, .975])
                intervals.append(dict(samples=count, state=state, metric=metric,
                    mean=float(v.mean()), lower=float(low), upper=float(high), seeds=10))
    write_csv(summary/'learned_diagnostics_intervals.csv', intervals)
    print('PASS: 20 frozen critics; center scores, value/action-gradient error, candidate decomposition and data distances.')
    for row in intervals:
        if row['state'] == 'mean' and row['metric'] in ('grid_value_mse', 'grid_gradient_mse', 'coverage_loss', 'ranking_loss', 'center_value_margin'):
            print(row)


if __name__ == '__main__': main()

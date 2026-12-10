"""Audit saved A/C weights, common inputs, frozen critics and numerical references."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mechanism_config import MechanismStudy, LearnedCriticStudy
from scripts.run_critical_students import digest, tensor_digest
from scripts.run_experiment import write_json
from src.critical_region import Geometry, safe_name, cell_name
from src.evaluation import evaluate_actor
from src.fql import OneStepActor
from src.extraction import regularized_best
from src.mechanism import (AnalyticLandscape, RegressionCritic, critic_numpy,
                           critic_curvature_bound, guidance_inputs_without_targets)


def check_model(path, z, expected, step):
    saved = torch.load(path, weights_only=True)
    assert saved['step'] == step
    model = OneStepActor(64).eval()
    model.load_state_dict(saved['model'])
    action, _ = evaluate_actor(model, torch.arange(3)[:, None], z)
    np.testing.assert_array_equal(action.numpy(), expected)
    if step:
        assert all(int(v['step']) == step for v in saved['optimizer']['state'].values())


def common_manifest(root, part):
    manifest = json.loads((root/'results'/part/'config.json').read_text())
    for path, expected in manifest['code_sha256'].items():
        assert digest(path) == expected, path
    source = Path(manifest['source'])
    key = 'source_manifest_sha256' if part == 'mechanism' else 'source_config_sha256'
    assert digest(source/'results/critical_region/student_config.json') == manifest[key]
    return manifest, source


def audit_a(root):
    manifest, source = common_manifest(root, 'mechanism')
    settings = MechanismStudy()
    independent = snapshots = roots = 0
    max_root_residual = max_pg_decrease = 0.
    for name, scale, accessible in [(safe_name(s), s, False) for s in settings.scales] + [('accessible', 1., True)]:
        folder = root/'results/mechanism'/name
        marker = 'local_complete.json' if accessible else 'complete.json'
        record = json.loads((folder/marker).read_text())
        assert record['shape'] == [3, 20, 256]
        with np.load(folder/'inputs.npz') as d:
            teacher, initial = d['teacher'].copy(), d['initial'].copy()
        for j, seed in enumerate(settings.seeds):
            item = record['inputs'][j]
            assert digest(item['path']) == item['sha256']
            with np.load(item['path']) as d:
                np.testing.assert_array_equal(teacher[:, j*256:(j+1)*256], d['candidates'][:, :256, 0])
                np.testing.assert_array_equal(initial[:, j*256:(j+1)*256], d['dist_action'][:, :256])
        for r in record['records']:
            key = f"{r['method']}_{r['rate']:g}"
            if not accessible: key = cell_name(r['alpha'], r['delta']) + '_' + key
            assert digest(folder/f'{key}.npz') == r['raw_sha256']
            landscape = AnalyticLandscape(scale, .6 if accessible else r['delta'], accessible)
            alpha = 0. if accessible else r['alpha']
            with np.load(folder/f'{key}.npz') as d:
                a = d['actions']
                assert a.shape == (5, 3, 5120) and np.isfinite(a).all() and np.max(np.abs(a)) <= 2
                np.testing.assert_array_equal(a[0], initial)
                for i, diagnostic in enumerate(r['checkpoints'], 1):
                    value = landscape.score(a[i]) - alpha*(a[i]-teacher)**2
                    np.testing.assert_allclose(value.mean(), diagnostic['mean_objective'], atol=1e-14)
                    grad = landscape.evaluate(a[i], order=1)[1] - 2*alpha*(a[i]-teacher)
                    proj = np.clip(a[i]+grad, -2, 2)-a[i]
                    np.testing.assert_allclose(np.sqrt(np.mean(proj**2)), diagnostic['projected_gradient_rms'], atol=1e-14)
                    if r['method'] == 'pg':
                        assert diagnostic['objective_decrease_events'] == 0
                        assert np.min(value-(landscape.score(a[i-1])-alpha*(a[i-1]-teacher)**2)) >= -1e-9
                independent += 1
        for delta in ((.6,) if accessible else settings.deltas):
            landscape = AnalyticLandscape(scale, delta, accessible)
            filename = 'roots.json' if accessible else f'roots_d{delta:g}.json'
            for item in json.loads((folder/filename).read_text()):
                probe = np.zeros((3, 1)); probe[item['state'], 0] = item['action']
                value, grad, curv = landscape.evaluate(probe)
                index = item['state'], 0
                np.testing.assert_allclose([value[index], grad[index], curv[index]],
                    [item['score'], item['gradient'], item['curvature']], atol=1e-12, rtol=1e-12)
                max_root_residual = max(max_root_residual, abs(float(grad[index])))
                assert abs(grad[index]) < 1e-8
                assert (curv[index] < 0) == (item['type'] == 'maximum')
                roots += 1
        if accessible:
            landscape = AnalyticLandscape(1., .6, True)
            narrow = AnalyticLandscape(1., .6)
            for center in Geometry().centers:
                np.testing.assert_allclose(landscape.score(center[:, None]), narrow.score(center[:, None]), atol=1e-14)
            grid = np.broadcast_to(np.linspace(-2, 2, 40001), (3, 40001))
            assert np.all(landscape.score(grid).max(1) <= landscape.high+1e-12)
            for seed in settings.seeds:
                f = folder/f'seed_{seed}'
                info = json.loads((f/'complete.json').read_text())
                assert digest(f/'trajectory.npz') == info['raw_sha256']
                w = source/'checkpoints/critical_region/gap_1'/f'seed_{seed}'/'distilled.pt'
                assert digest(w) == info['initial_sha256']
                original = source/'results/critical_region/gap_1'/f'seed_{seed}'/'inputs.npz'
                assert digest(original) == info['input_sha256']
                with np.load(original) as d: z = torch.from_numpy(d['z'][:, :256].copy())
                with np.load(f/'trajectory.npz') as d:
                    assert d['loss'].shape == (12000,) and np.isfinite(d['loss']).all()
                    for i, step in enumerate(settings.checkpoints):
                        check_model(root/'checkpoints/mechanism/accessible'/f'seed_{seed}'/f'step_{step}.pt', z, d['actions'][i], step)
                        snapshots += 1
                streams = np.random.SeedSequence(seed).generate_state(8)
                batches = guidance_inputs_without_targets(12000, 128, torch.Generator().manual_seed(int(streams[5])))
                assert tensor_digest(batches[:2]) == info['guidance_inputs_sha256']
    return dict(independent_trajectories=independent, actor_snapshots=snapshots,
                stationary_points=roots, max_root_residual=max_root_residual,
                center_scores_matched=True, initial_actions_exact=True)


def audit_c(root, seeds):
    manifest, source = common_manifest(root, 'learned_critic')
    settings = LearnedCriticStudy(); geometry = Geometry()
    snapshots = 0; max_cert = max_improvement = max_gap_diff = 0.; mode_changes = 0
    for seed in seeds:
        folder = root/'results/learned_critic'/f'seed_{seed}'
        seed_info = json.loads((folder/'complete.json').read_text())
        assert digest(folder/'inputs.npz') == seed_info['inputs_sha256']
        with np.load(folder/'inputs.npz') as d: inputs = {k:d[k].copy() for k in d.files}
        np.testing.assert_allclose(inputs['rewards'], geometry.truth(inputs['behavior'])+inputs['noise'], atol=0, rtol=0)
        old = source/'results/critical_region/gap_1'/f'seed_{seed}'/'inputs.npz'
        with np.load(old) as d:
            np.testing.assert_array_equal(inputs['behavior'], d['behavior'])
            np.testing.assert_array_equal(inputs['initial'], d['dist_action'][:, :256])
            np.testing.assert_array_equal(inputs['candidates'], d['candidates'][:, :256])
            np.testing.assert_array_equal(inputs['z'], d['z'][:, :256])
        critic_streams = np.random.SeedSequence([seed, 84517]).generate_state(8)
        np.testing.assert_array_equal(inputs['noise'], np.random.default_rng(int(critic_streams[0])).normal(0, .1, (3, 1000)))
        prefixes = []
        for count in settings.counts:
            f = folder/f'n{count}'; w = root/'checkpoints/learned_critic'/f'seed_{seed}'/f'n{count}'
            info = json.loads((f/'complete.json').read_text())
            assert info['seed'] == seed and info['count'] == count
            assert digest(w/'critic.pt') == info['critic_sha256']
            assert digest(old) == info['source_inputs_sha256']
            for filename, key in [('flow.pt', 'flow_sha256'), ('distilled.pt', 'initial_sha256')]:
                assert digest(source/'checkpoints/critical_region/gap_1'/f'seed_{seed}'/filename) == info[key]
            prefixes.append(info['guidance_prefix_sha256'])
            critic = RegressionCritic().eval().requires_grad_(False)
            critic.load_state_dict(torch.load(w/'critic.pt', weights_only=True)); score = critic_numpy(critic)
            bound = critic_curvature_bound(critic)
            assert bound == info['curvature_bound']
            with np.load(f/'critic_loss.npz') as d:
                assert d['loss'].shape == (6000,) and np.isfinite(d['loss']).all()
            with np.load(f/'critic_diagnostic.npz') as d:
                np.testing.assert_array_equal(score(d['grid']), d['score'])
                np.testing.assert_array_equal(geometry.truth(d['grid']), d['truth'])
                np.testing.assert_array_equal(score(inputs['validation']), d['validation_score'])
                assert float(np.mean((d['score']-d['truth'])**2)) == info['grid_true_mse']
                assert float(np.mean((d['validation_score']-inputs['validation_rewards'])**2)) == info['validation_mse']
            for method, rate in settings.pointwise_methods:
                with np.load(f/f'point_{method}_{rate:g}.npz') as d:
                    assert d['actions'].shape == (3, 3, 256)
                    assert np.isfinite(d['actions']).all() and np.max(np.abs(d['actions'])) <= 2
                    np.testing.assert_array_equal(d['actions'][0], inputs['initial'])
                if method == 'pg':
                    diagnostic = json.loads((f/f'point_{method}_{rate:g}.json').read_text())
                    assert diagnostic['diagnostics'][-1]['objective_decrease_events'] == 0
            for alpha in settings.alphas:
                record = json.loads((f/f'a{alpha:g}.json').read_text())
                assert digest(f/f'a{alpha:g}.npz') == record['raw_sha256']
                with np.load(f/f'a{alpha:g}.npz') as d:
                    teacher = inputs['teacher']
                    assert d['loss'].shape == (6000,) and np.isfinite(d['loss']).all()
                    np.testing.assert_array_equal(d['actions'][0], inputs['initial'])
                    for i, step in enumerate(settings.student_checkpoints):
                        check_model(w/f'a{alpha:g}_step_{step}.pt', torch.from_numpy(inputs['z']), d['actions'][i], step)
                        snapshots += 1
                    indices, selected, _ = regularized_best(inputs['candidates'], score(inputs['candidates']), teacher, alpha)
                    np.testing.assert_array_equal(indices, d['winner']); np.testing.assert_array_equal(selected, d['selector'])
                    ref = score(d['reference'])-alpha*(d['reference']-teacher)**2
                    coarse = score(d['coarse'])-alpha*(d['coarse']-teacher)**2
                    np.testing.assert_array_equal(ref, d['reference_objective'])
                    gaps = np.stack([ref-score(a)+alpha*(a-teacher)**2 for a in d['actions']])
                    max_gap_diff = max(max_gap_diff, float(np.max(np.abs(gaps-d['objective_gap']))))
                    np.testing.assert_array_equal(gaps, d['objective_gap']); assert gaps.min() >= -1e-10
                    cert = (bound+2*alpha)*(4/(2*(record['grid_size']-1)))**2/8
                    np.testing.assert_allclose(d['reference_bound'], cert, rtol=1e-14)
                    improvement = ref-coarse
                    assert improvement.min() >= -1e-11 and improvement.max() <= 4*cert+1e-9
                    assert abs(improvement.max()-record['max_objective_resolution_change']) < 1e-12
                    max_cert = max(max_cert, cert); max_improvement = max(max_improvement, float(improvement.max()))
                    changes = int(np.sum(geometry.modes(d['reference']) != geometry.modes(d['coarse'])))
                    assert changes == record['mode_resolution_changes']; mode_changes += changes
            assert digest(w/'critic.pt') == info['critic_sha256']
        assert len(set(prefixes)) == 1
        print(f'Audited C seed={seed}: frozen weights, paired data, 12 actor snapshots and 4 references', flush=True)
    return dict(seeds=len(seeds), learned_critics=2*len(seeds), actor_snapshots=snapshots,
                max_certificate=max_cert, max_resolution_objective_improvement=max_improvement,
                reference_mode_resolution_changes=mode_changes, max_saved_gap_difference=max_gap_diff,
                frozen_weight_hashes=True, nested_data_and_noise=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, default=Path('outputs/mechanism_learned_v1'))
    parser.add_argument('--part', choices=('A', 'C', 'all'), default='all')
    parser.add_argument('--seeds', type=int, nargs='+')
    args = parser.parse_args(); torch.set_num_threads(1)
    summary = args.output/'results/summary'; summary.mkdir(parents=True, exist_ok=True)
    result = {}
    if args.part in ('A', 'all'): result['A'] = audit_a(args.output)
    if args.part in ('C', 'all'): result['C'] = audit_c(args.output, args.seeds or LearnedCriticStudy().seeds)
    for part, record in result.items(): write_json(summary/f'audit_{part}.json', record)
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()

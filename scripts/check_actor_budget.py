"""Audit actor-budget checkpoints, paired inputs, and evaluated objectives."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import config as cfg
from scripts.run_actor_budget import file_hash, rows_from_arrays
from scripts.run_extraction import condition_name, modes, numpy_function
from src.critic import make_critic
from src.environment import BAD_CENTERS, GOOD_CENTERS, q_star
from src.evaluation import evaluate_actor
from src.extraction import curvature_bound, regularized_best
from src.fql import OneStepActor


def audit_seed(root, seed, manifest):
    source_root = Path(manifest['source_run'])
    source = source_root/'results/formal'/f'seed_{seed}'
    old_extension = source_root/'results/extraction'/f'seed_{seed}'
    folder = root/'results/actor_budget'/f'seed_{seed}'
    weights = root/'checkpoints/actor_budget'/f'seed_{seed}'
    payload = json.loads((folder/'complete.json').read_text())
    for path, expected in payload['source_sha256'].items():
        assert file_hash(source_root/path) == expected
    with np.load(source/'inputs.npz') as data:
        candidates = data['candidates'][..., :cfg.N_MAIN].astype(np.float64)
        coefficients = data['coefficients']
        z = torch.from_numpy(data['z'][..., 0].copy())
    teacher = candidates[..., 0]
    initial = torch.load(source_root/'checkpoints/formal'/f'seed_{seed}'/'distilled.pt', weights_only=True)
    truth = numpy_function(q_star)
    rows, diagnostics, checkpoint_count = [], [], 0
    for family, strength, _, scale in manifest['conditions']:
        score = numpy_function(make_critic(family, strength, coefficients, frequency_scale=scale))
        original_name = condition_name(family, strength, 1, scale)
        for alpha in manifest['study']['alphas']:
            name = condition_name(family, strength, alpha, scale)
            record = json.loads((folder/f'{name}.json').read_text())
            with np.load(folder/f'{name}.npz') as data:
                expected_steps = manifest['study']['checkpoints'] if [family,strength] in manifest['study']['long_conditions'] else [0,1200]
                np.testing.assert_array_equal(data['steps'], expected_steps)
                assert len(data['guided_loss']) == max(expected_steps)
                assert all(np.isfinite(data[k]).all() for k in data.files)
                np.testing.assert_array_equal(teacher, data['teacher'])
                np.testing.assert_array_equal(modes(teacher), data['teacher_modes'])
                actions = data['actor_actions']
                assert actions.shape == (len(expected_steps), *teacher.shape)
                assert np.max(np.abs(actions)) <= 2
                for k, budget in enumerate(expected_steps):
                    saved = torch.load(weights/f'{name}_step_{budget}.pt', weights_only=True)
                    assert saved['step'] == budget
                    if budget:
                        assert all(int(v['step'].item()) == budget for v in saved['optimizer']['state'].values())
                    else:
                        assert not saved['optimizer']['state']
                        for key,value in saved['model'].items():
                            torch.testing.assert_close(value, initial[key], atol=0, rtol=0)
                    actor = OneStepActor(manifest['training']['hidden']).eval()
                    actor.load_state_dict(saved['model'])
                    evaluated,_ = evaluate_actor(actor, torch.arange(3)[:,None], z)
                    np.testing.assert_array_equal(evaluated.numpy(), actions[k])
                    checkpoint_count += 1
                if alpha == 1:
                    at1200 = expected_steps.index(1200)
                    with np.load(source/f'{original_name}.npz') as old:
                        np.testing.assert_array_equal(actions[at1200], old['actor'])
                        np.testing.assert_array_equal(data['guided_loss'][:1200], old['guided_loss'])
                returns = np.stack([truth(a) for a in actions])
                objectives = np.stack([score(a)-alpha*(a-teacher)**2 for a in actions])
                np.testing.assert_allclose(returns, data['true_values'], atol=1e-13, rtol=0)
                np.testing.assert_allclose(objectives, data['objectives'], atol=1e-13, rtol=0)
                np.testing.assert_array_equal(np.stack([modes(a) for a in actions]), data['actor_modes'])
                np.testing.assert_allclose((actions-teacher)**2, data['distance_squared'], atol=0, rtol=0)
                reference = score(data['reference_actions'])-alpha*(data['reference_actions']-teacher)**2
                np.testing.assert_allclose(reference, data['reference_objective'], atol=1e-13, rtol=0)
                np.testing.assert_allclose(truth(data['reference_actions']), data['reference_true'], atol=1e-13, rtol=0)
                np.testing.assert_allclose(reference-objectives, data['objective_gaps'], atol=1e-13, rtol=0)
                assert np.min(data['objective_gaps']) >= -1e-12
                _, selector, _ = regularized_best(candidates, score(candidates), teacher, alpha)
                np.testing.assert_array_equal(selector, data['selector_actions'])
                with np.load(old_extension/f'{original_name}.npz') as old:
                    np.testing.assert_array_equal(selector, old['method_actions'][1 if alpha == 0 else 2])
                selector_objective = score(selector)-alpha*(selector-teacher)**2
                np.testing.assert_allclose(data['selector_true'], truth(selector), atol=1e-13, rtol=0)
                np.testing.assert_allclose(data['selector_gap'], reference-selector_objective, atol=1e-13, rtol=0)
                n = record['diagnostics']['grid_size']
                h = 4/(manifest['numerical']['resolution_factor']*(n-1))
                bound = curvature_bound(family,strength,alpha,coefficients,scale)[:,None]*h**2/8
                np.testing.assert_allclose(data['reference_bound'], np.broadcast_to(bound,teacher.shape), atol=1e-15, rtol=0)
                improvement = reference-data['coarse_objective']
                assert np.min(improvement) >= -1e-12 and np.max(improvement-4*bound) <= 1e-10
                rebuilt = rows_from_arrays(seed,family,strength,alpha,expected_steps,data)
                assert rebuilt == record['rows']
                rows.extend(rebuilt)
            diagnostics.append(record['diagnostics'])
    assert rows == payload['rows']
    assert len(diagnostics) == 26 and checkpoint_count == 70
    return rows, diagnostics, checkpoint_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('outputs/actor_budget_v1'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads((args.output/'results/actor_budget/config.json').read_text())
    count = 0
    for seed in manifest['seeds']:
        _,_,n = audit_seed(args.output,seed,manifest)
        count += n
    print(f'PASS: {len(manifest["seeds"])} seeds, 520 condition/penalty archives, {count} model/optimizer checkpoints.')


if __name__ == '__main__':
    main()

"""Run paired student penalty controls and optimizer-continuous budgets."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

import config as cfg
from actor_budget_config import ActorBudgetStudy
from scripts.run_experiment import write_json
from scripts.run_extraction import condition_name, modes, numpy_function
from src.actor_budget import paired_training_batches, train_trajectory
from src.bc_flow import VelocityField
from src.critic import make_critic
from src.environment import BAD_CENTERS, GOOD_CENTERS, q_star
from src.evaluation import evaluate_actor
from src.extraction import choose_grid, continuous_reference, curvature_bound, regularized_best
from src.fql import OneStepActor


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_from_arrays(seed, family, strength, alpha, steps, arrays):
    teacher_modes = arrays['teacher_modes']
    rows = []
    for k, budget in enumerate(steps):
        for mode in ('all', 'good', 'bad', 'other'):
            mask = np.ones_like(teacher_modes, dtype=bool) if mode == 'all' else (
                teacher_modes == ('good', 'bad', 'other').index(mode))
            values = dict(true_return=arrays['true_values'][k], objective=arrays['objectives'][k],
                objective_gap=arrays['objective_gaps'][k], distance_squared=arrays['distance_squared'][k],
                good_mass=arrays['actor_modes'][k] == 0, bad_mass=arrays['actor_modes'][k] == 1,
                selector_return=arrays['selector_true'], selector_gap=arrays['selector_gap'],
                reference_return=arrays['reference_true'])
            rows.append(dict(seed=seed, family=family, strength=strength, alpha=alpha,
                steps=int(budget), teacher_mode=mode, count=int(mask.sum()),
                **{key:float(np.asarray(value)[mask].mean()) if mask.any() else None
                   for key,value in values.items()}))
    return rows


def run_seed(seed, source_root, output, manifest, study):
    results = output/'results/actor_budget'/f'seed_{seed}'
    checkpoints = output/'checkpoints/actor_budget'/f'seed_{seed}'
    results.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    source = source_root/'results/formal'/f'seed_{seed}'
    source_weights = source_root/'checkpoints/formal'/f'seed_{seed}'
    training = cfg.Training(**manifest['training'])
    flow = VelocityField(training.hidden).eval().requires_grad_(False)
    flow.load_state_dict(torch.load(source_weights/'flow.pt', weights_only=True))
    initial = OneStepActor(training.hidden).eval()
    initial.load_state_dict(torch.load(source_weights/'distilled.pt', weights_only=True))
    with np.load(source/'inputs.npz') as inputs:
        coefficients = inputs['coefficients']
        candidates = inputs['candidates'][..., :cfg.N_MAIN].astype(np.float64)
        evaluation_z = torch.from_numpy(inputs['z'][..., 0].copy())
    teacher = candidates[..., 0]
    states = torch.arange(3)[:, None]
    truth = numpy_function(q_star)
    streams = np.random.SeedSequence(seed).generate_state(8)
    generator = torch.Generator().manual_seed(int(streams[5]))
    batches = paired_training_batches(flow, study.baseline_steps, max(study.checkpoints), training, generator)
    prefix_hash = hashlib.sha256(b''.join(x[:study.baseline_steps].numpy().tobytes() for x in batches)).hexdigest()
    source_hashes = {str(p.relative_to(source_root)):file_hash(p)
                     for p in (source/'inputs.npz', source_weights/'flow.pt', source_weights/'distilled.pt')}
    all_rows, diagnostics = [], []
    started = perf_counter()
    for family, strength, _, scale in manifest['conditions']:
        original_name = condition_name(family, strength, 1, scale)
        original_npz, original_pt = source/f'{original_name}.npz', source_weights/f'{original_name}.pt'
        source_hashes[str(original_npz.relative_to(source_root))] = file_hash(original_npz)
        source_hashes[str(original_pt.relative_to(source_root))] = file_hash(original_pt)
        score = make_critic(family, strength, coefficients, frequency_scale=scale)
        score_np = numpy_function(score)
        scores = score_np(candidates)
        long = (family, strength) in study.long_conditions
        budgets = study.checkpoints if long else (0, study.baseline_steps)
        used_batches = tuple(x[:max(budgets)] for x in batches)
        with np.load(original_npz) as original:
            original_action = original['actor']
            original_history = original['guided_loss']
        expected_weights = torch.load(original_pt, weights_only=True)
        for alpha in study.alphas:
            name = condition_name(family, strength, alpha, scale)
            target, marker = results/f'{name}.npz', results/f'{name}.json'
            required_weights = [checkpoints/f'{name}_step_{step}.pt' for step in budgets]
            if target.exists() and marker.exists() and all(p.exists() for p in required_weights):
                saved = json.loads(marker.read_text())
                if saved['prefix_sha256'] != prefix_hash or saved['source_actor_sha256'] != file_hash(original_pt):
                    raise ValueError('Source inputs changed during resume')
                all_rows.extend(saved['rows'])
                diagnostics.append(saved['diagnostics'])
                continue
            start = perf_counter()
            actions, seen_steps = [], []
            def checkpoint(step, actor, optimizer, history):
                action, _ = evaluate_actor(actor, states, evaluation_z)
                if alpha == 1 and step == study.baseline_steps:
                    for key,value in actor.state_dict().items():
                        torch.testing.assert_close(value, expected_weights[key], atol=0, rtol=0)
                    np.testing.assert_array_equal(action.numpy(), original_action)
                    np.testing.assert_array_equal(np.asarray(history), original_history)
                actions.append(action.numpy().astype(np.float64))
                seen_steps.append(step)
                torch.save(dict(step=step, model=actor.state_dict(), optimizer=optimizer.state_dict()),
                           checkpoints/f'{name}_step_{step}.pt')
            _, losses = train_trajectory(initial, used_batches, training, score, alpha, budgets, checkpoint)
            assert tuple(seen_steps) == tuple(budgets)
            actions = np.stack(actions)
            _, selector, _ = regularized_best(candidates, scores, teacher, alpha)
            bound = curvature_bound(family, strength, alpha, coefficients, scale)
            numerical = cfg.Extraction()
            n = choose_grid(bound, numerical.objective_tolerance, numerical.min_grid, numerical.max_grid)
            good = np.broadcast_to(np.asarray(GOOD_CENTERS)[:, None], teacher.shape)
            bad = np.broadcast_to(np.asarray(BAD_CENTERS)[:, None], teacher.shape)
            feasible = (*actions, selector, good, bad)
            coarse = continuous_reference(score_np, teacher, alpha, bound, n, feasible)
            reference = continuous_reference(score_np, teacher, alpha, bound,
                numerical.resolution_factor*(n-1)+1, (*feasible, coarse['action']))
            change = reference['objective']-coarse['objective']
            if np.min(change) < -1e-12 or np.max(change-coarse['objective_bound']) > 1e-10:
                raise ValueError('Reference resolution check failed')
            returns = np.stack([truth(a) for a in actions])
            objectives = np.stack([score_np(a)-alpha*(a-teacher)**2 for a in actions])
            gaps = reference['objective']-objectives
            if np.min(gaps) < -1e-10:
                raise ValueError('Negative reference gap')
            selector_objective = score_np(selector)-alpha*(selector-teacher)**2
            center_margin = np.abs((score_np(good)-alpha*(good-teacher)**2)-
                                    (score_np(bad)-alpha*(bad-teacher)**2))
            arrays = dict(steps=np.asarray(budgets), actor_actions=actions, true_values=returns,
                objectives=objectives, objective_gaps=gaps, distance_squared=(actions-teacher)**2,
                actor_modes=np.stack([modes(a) for a in actions]), teacher=teacher,
                teacher_modes=modes(teacher), guided_loss=np.asarray(losses),
                selector_actions=selector, selector_true=truth(selector),
                selector_objective=selector_objective,
                selector_gap=reference['objective']-selector_objective,
                reference_actions=reference['action'], reference_objective=reference['objective'],
                reference_true=truth(reference['action']), reference_bound=reference['objective_bound'],
                coarse_objective=coarse['objective'], center_near_tie=center_margin<=study.reference_tie_tolerance)
            rows = rows_from_arrays(seed, family, strength, alpha, budgets, arrays)
            diag = dict(seed=seed, family=family, strength=strength, alpha=alpha,
                max_steps=max(budgets), grid_size=n, replay_exact=alpha==1,
                max_certificate=float(reference['objective_bound'].max()),
                max_objective_resolution_change=float(change.max()),
                max_mean_true_resolution_change=float(np.abs(truth(reference['action'])-truth(coarse['action'])).mean()),
                center_near_tie_fraction=float(arrays['center_near_tie'].mean()), seconds=perf_counter()-start)
            temporary = target.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, **arrays)
            temporary.replace(target)
            write_json(marker, dict(rows=rows, diagnostics=diag, prefix_sha256=prefix_hash,
                                    source_actor_sha256=file_hash(original_pt)))
            all_rows.extend(rows)
            diagnostics.append(diag)
            print(f'{seed} {name}: {max(budgets)} updates in {diag["seconds"]:.1f}s', flush=True)
    for path, expected in source_hashes.items():
        if file_hash(source_root/path) != expected:
            raise ValueError('Existing source artifacts were modified')
    write_json(results/'complete.json', dict(rows=all_rows, diagnostics=diagnostics,
        source_sha256=source_hashes, prefix_sha256=prefix_hash, seconds=perf_counter()-started))
    print(f'Completed actor-budget seed {seed} in {perf_counter()-started:.1f}s', flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--source', type=Path, default=Path('outputs/extraction_v1'))
    cli.add_argument('--output', type=Path, default=Path('outputs/actor_budget_v1'))
    cli.add_argument('--seeds', type=int, nargs='+')
    args = cli.parse_args()
    torch.set_num_threads(1)
    source_manifest = json.loads((args.source/'results/formal/config.json').read_text())
    study = ActorBudgetStudy()
    files = ['actor_budget_config.py', 'config.py', 'src/actor_budget.py', 'src/fql.py',
             'src/bc_flow.py', 'src/critic.py', 'src/extraction.py', 'src/environment.py',
             'scripts/run_actor_budget.py']
    manifest = dict(study=asdict(study), training=source_manifest['training'],
        conditions=source_manifest['conditions'], seeds=source_manifest['seeds'],
        source_run=str(args.source), source_manifest_sha256=file_hash(args.source/'results/formal/config.json'),
        code_sha256={p:file_hash(Path(p)) for p in files}, numerical=asdict(cfg.Extraction()),
        torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
        bootstrap_seed=cfg.BOOTSTRAP_SEED, resamples=cfg.RESAMPLES)
    manifest = json.loads(json.dumps(manifest))
    root = args.output/'results/actor_budget'
    root.mkdir(parents=True, exist_ok=True)
    config_path = root/'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != manifest:
        raise ValueError('Actor-budget run configuration differs from saved manifest')
    write_json(config_path, manifest)
    for seed in args.seeds or manifest['seeds']:
        if seed not in manifest['seeds']:
            raise ValueError('Seed outside frozen formal set')
        if (root/f'seed_{seed}'/'complete.json').exists():
            print(f'Skipping complete actor-budget seed {seed}', flush=True)
            continue
        run_seed(seed, args.source, args.output, manifest, study)


if __name__ == '__main__':
    main()

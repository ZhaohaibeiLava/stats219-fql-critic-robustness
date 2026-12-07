"""Run the objective-matched extension on regenerated baseline archives."""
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
from scripts.run_experiment import write_json
from src.critic import make_critic
from src.environment import BAD_CENTERS, GOOD_CENTERS, q_star
from src.extraction import (choose_grid, continuous_reference, curvature_bound,
                            regularized_best)

METHODS = ('actor', 'ifql', 'regularized', 'reference')
MODES = ('good', 'bad', 'other')


def numpy_function(function):
    def evaluate(actions):
        actions = torch.as_tensor(np.asarray(actions).copy(), dtype=torch.float64)
        states = torch.arange(3).reshape(3, *([1] * (actions.ndim - 1)))
        chunk = 64 if actions.ndim == 3 else 2048
        with torch.no_grad():
            return torch.cat([function(states, block) for block in actions.split(chunk, dim=1)],
                             dim=1).numpy()
    return evaluate


def modes(actions):
    good = np.abs(actions - np.asarray(GOOD_CENTERS)[:, None]) <= cfg.MODE_RADIUS
    bad = np.abs(actions - np.asarray(BAD_CENTERS)[:, None]) <= cfg.MODE_RADIUS
    return np.where(good, 0, np.where(bad, 1, 2))


def condition_name(family, strength, alpha, scale):
    return f'{family}_{strength:g}_a{alpha:g}_x{scale}'


def run_seed(seed, baseline, destination, manifest, settings):
    source = baseline / f'seed_{seed}'
    if not (source / 'complete.json').exists():
        raise ValueError(f'Baseline seed {seed} is incomplete')
    destination.mkdir(parents=True, exist_ok=True)
    with np.load(source / 'inputs.npz') as inputs:
        candidates = inputs['candidates'][..., :manifest['n']].astype(np.float64)
        coefficients = inputs['coefficients']
    teacher = candidates[..., 0]
    teacher_modes = modes(teacher)
    truth = numpy_function(q_star)
    source_hashes = {'inputs.npz': hashlib.sha256((source/'inputs.npz').read_bytes()).hexdigest()}
    all_rows, diagnostics, baseline_modes = [], [], None
    for family, strength, alpha, scale in manifest['conditions']:
        start = perf_counter()
        name = condition_name(family, strength, alpha, scale)
        path = source / f'{name}.npz'
        source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        target, marker = destination/f'{name}.npz', destination/f'{name}.json'
        if target.exists() and marker.exists():
            saved = json.loads(marker.read_text())
            if saved['source_sha256'] != source_hashes[path.name]:
                raise ValueError('Baseline archive changed during resume')
            all_rows.extend(saved['rows'])
            diagnostics.append(saved['diagnostics'])
            if strength == 0:
                with np.load(target) as arrays:
                    baseline_modes = arrays['method_modes']
            continue
        with np.load(path) as archive:
            actor = archive['actor'].astype(np.float64)
            old_winner = archive[f'winner_{manifest["n"]}']
        score = numpy_function(make_critic(family, strength, coefficients, frequency_scale=scale))
        scores = score(candidates)
        plain_index, plain, _ = regularized_best(candidates, scores, teacher, 0)
        _, regularized, _ = regularized_best(candidates, scores, teacher, alpha)
        bound = curvature_bound(family, strength, alpha, coefficients, scale)
        grid_size = choose_grid(bound, settings.objective_tolerance,
                                settings.min_grid, settings.max_grid)
        coarse = continuous_reference(score, teacher, alpha, bound, grid_size,
                                      (actor, regularized, plain))
        fine = continuous_reference(score, teacher, alpha, bound,
                                    settings.resolution_factor * (grid_size - 1) + 1,
                                    (actor, regularized, plain, coarse['action']))
        difference = fine['objective'] - coarse['objective']
        if np.any(difference < -1e-12) or np.any(difference > coarse['objective_bound'] + 1e-10):
            raise ValueError('Grid-resolution check violated the curvature certificate')
        actions = np.stack((actor, plain, regularized, fine['action']))
        returns = np.stack([truth(a) for a in actions])
        objectives = np.stack([score(a) - alpha * (a - teacher) ** 2 for a in actions])
        gaps = objectives[3] - objectives
        if np.min(gaps) < -1e-10:
            raise ValueError('Reference failed to dominate supplied feasible actions')
        method_modes = np.stack([modes(a) for a in actions])
        if strength == 0:
            baseline_modes = method_modes
        if baseline_modes is None:
            raise ValueError('Clean reference must be evaluated first')
        reference_change = np.abs(truth(fine['action']) - truth(coarse['action']))
        diag = dict(seed=seed, family=family, strength=strength, grid_size=grid_size,
                    max_certificate=float(fine['objective_bound'].max()),
                    max_objective_resolution_change=float(difference.max()),
                    mean_true_resolution_change=float(reference_change.mean()),
                    max_true_resolution_change=float(reference_change.max()),
                    precision_selection_changes=int(np.sum(plain_index != old_winner)),
                    groups=int(teacher.size), seconds=perf_counter()-start)
        rows = []
        for m, method in enumerate(METHODS):
            values = dict(true_return=returns[m], objective=objectives[m], objective_gap=gaps[m],
                          penalty=alpha*(actions[m]-teacher)**2,
                          good_mass=(method_modes[m] == 0), bad_mass=(method_modes[m] == 1),
                          mode_switch=(method_modes[m] != baseline_modes[m]))
            for mode in ('all', *MODES):
                mask = np.ones_like(teacher, dtype=bool) if mode == 'all' else teacher_modes == MODES.index(mode)
                rows.append(dict(seed=seed, family=family, strength=strength, alpha=alpha,
                    n=manifest['n'], method=method, teacher_mode=mode, count=int(mask.sum()),
                    **{k:float(np.asarray(v)[mask].mean()) if mask.any() else None
                       for k,v in values.items()}))
        arrays = dict(teacher=teacher, teacher_modes=teacher_modes, method_actions=actions,
                      method_modes=method_modes, true_values=returns, objectives=objectives,
                      objective_gaps=gaps, reference_bound=fine['objective_bound'],
                      coarse_objective=coarse['objective'], fine_objective=fine['objective'])
        if family == 'local':
            good = np.broadcast_to(np.asarray(GOOD_CENTERS)[:, None], teacher.shape)
            bad = np.broadcast_to(np.asarray(BAD_CENTERS)[:, None], teacher.shape)
            unit = numpy_function(make_critic('local', 1))
            hgood, hbad = unit(good)-truth(good), unit(bad)-truth(bad)
            threshold = (truth(good)-truth(bad) + alpha*((bad-teacher)**2-(good-teacher)**2))/(hbad-hgood)
            predicted = strength > threshold
            observed = score(bad)-alpha*(bad-teacher)**2 > score(good)-alpha*(good-teacher)**2
            margin = np.abs(strength-threshold)
            np.testing.assert_array_equal(predicted[margin > 1e-10], observed[margin > 1e-10])
            arrays.update(center_threshold=threshold, center_pair_bad=predicted)
        np.savez_compressed(target, **arrays)
        write_json(marker, dict(rows=rows, diagnostics=diag, source_sha256=source_hashes[path.name]))
        all_rows.extend(rows)
        diagnostics.append(diag)
        print(f'  {seed} {name}: {diag["seconds"]:.2f}s, grid {grid_size}, '
              f'objective check {difference.max():.2g}', flush=True)
    write_json(destination/'complete.json', dict(rows=all_rows, diagnostics=diagnostics,
                                                 source_sha256=source_hashes))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--output', type=Path, default=Path('outputs/extraction_v1'))
    cli.add_argument('--seeds', type=int, nargs='+')
    args = cli.parse_args()
    torch.set_num_threads(1)
    baseline = args.output/'results/formal'
    source_manifest = json.loads((baseline/'config.json').read_text())
    settings = cfg.Extraction()
    source_files = ['config.py', 'src/extraction.py', 'src/critic.py',
                    'src/environment.py', 'scripts/run_extraction.py']
    manifest = dict(baseline_sha256=hashlib.sha256((baseline/'config.json').read_bytes()).hexdigest(),
        settings=asdict(settings), seeds=source_manifest['seeds'], conditions=source_manifest['conditions'],
        n=source_manifest['n_main'], methods=METHODS, torch=torch.__version__, numpy=np.__version__,
        python=platform.python_version(),
        code_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in source_files})
    manifest = json.loads(json.dumps(manifest))
    results = args.output/'results/extraction'
    results.mkdir(parents=True, exist_ok=True)
    config_path = results/'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != manifest:
        raise ValueError('Extension code or configuration differs from saved manifest')
    write_json(config_path, manifest)
    for seed in args.seeds or manifest['seeds']:
        if seed not in manifest['seeds']:
            raise ValueError('Seed outside frozen formal set')
        destination = results/f'seed_{seed}'
        if (destination/'complete.json').exists():
            print(f'Skipping complete extension seed {seed}', flush=True)
            continue
        run_seed(seed, baseline, destination, manifest, settings)
        print(f'Completed extension seed {seed}', flush=True)


if __name__ == '__main__':
    main()

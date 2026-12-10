"""Train the predefined student slices; preserve all published experiment files."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from shutil import copy2
from time import perf_counter

import numpy as np
import torch

import config as cfg
from critical_region_config import CriticalRegionStudy
from scripts.run_experiment import write_json
from src.bc_flow import VelocityField, train_flow
from src.critical_region import Geometry, behavior_data, safe_name, cell_name
from src.evaluation import evaluate_actor
from src.fql import OneStepActor, teacher_batches, train_actor
from src.ifql import build_candidates


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_digest(items):
    return hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes() for x in items)).hexdigest()


def save_npz(path, **arrays):
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def run_seed(seed, scale, source, old_budget, output, manifest):
    start = perf_counter()
    study = CriticalRegionStudy()
    geometry = Geometry(scale)
    folder = output/'results/critical_region'/safe_name(scale)/f'seed_{seed}'
    weights = output/'checkpoints/critical_region'/safe_name(scale)/f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    if (folder/'complete.json').exists():
        print(f'Skipping complete scale={scale} seed={seed}', flush=True)
        return
    training = cfg.Training(**manifest['training'])
    streams = np.random.SeedSequence(seed).generate_state(8)
    source_data = source/'results/formal'/f'seed_{seed}'/'inputs.npz'
    source_weights = source/'checkpoints/formal'/f'seed_{seed}'
    with np.load(source_data) as old:
        full_z = torch.from_numpy(old['z'][..., :study.candidate_count].copy())
    inputs = folder/'inputs.npz'
    if not inputs.exists():
        if scale == 1:
            copy2(source_weights/'flow.pt', weights/'flow.pt')
            copy2(source_weights/'distilled.pt', weights/'distilled.pt')
            with np.load(source_data) as old:
                arrays = {k:old[k].copy() for k in ['behavior','dist_action','flow_loss','distill_loss']}
                arrays['candidates'] = old['candidates'][..., :study.candidate_count].copy()
            arrays['z'] = full_z[..., 0].numpy()
        else:
            data = behavior_data(int(streams[0]), geometry)
            torch.manual_seed(int(streams[1]))
            flow, flow_loss = train_flow(data, training, torch.Generator().manual_seed(int(streams[2])))
            torch.save(flow.state_dict(), weights/'flow.pt')
            torch.manual_seed(int(streams[3]))
            initial = OneStepActor(training.hidden)
            initial, distill_loss = train_actor(initial,
                teacher_batches(flow, training.distill_steps, training,
                                torch.Generator().manual_seed(int(streams[4]))), training)
            torch.save(initial.state_dict(), weights/'distilled.pt')
            candidates, _ = build_candidates(flow, full_z, training.euler)
            action, _ = evaluate_actor(initial, torch.arange(3)[:,None], full_z[...,0])
            arrays = dict(behavior=data[1].reshape(3,-1), z=full_z[...,0].numpy(),
                          candidates=candidates.numpy(), dist_action=action.numpy(),
                          flow_loss=np.asarray(flow_loss), distill_loss=np.asarray(distill_loss))
        save_npz(inputs, **arrays)
    with np.load(inputs) as saved:
        candidates = saved['candidates'].copy()
        z = torch.from_numpy(saved['z'].copy())
        behavior = saved['behavior'].copy()
        dist_action = saved['dist_action'].copy()
    assert candidates.shape == (3, training.groups, study.candidate_count)
    np.testing.assert_array_equal(z.numpy(), full_z[...,0].numpy())
    flow = VelocityField(training.hidden).eval().requires_grad_(False)
    initial = OneStepActor(training.hidden).eval()
    flow.load_state_dict(torch.load(weights/'flow.pt', weights_only=True))
    initial.load_state_dict(torch.load(weights/'distilled.pt', weights_only=True))
    initial_hash = tensor_digest(initial.state_dict().values())
    flow_hash = tensor_digest(flow.state_dict().values())
    batches = teacher_batches(flow, study.student_steps, training,
                              torch.Generator().manual_seed(int(streams[5])))
    full_prefix = tensor_digest(batches)
    if scale == 1:
        old_marker = json.loads((old_budget/'results/actor_budget'/f'seed_{seed}'/'complete.json').read_text())
        assert old_marker['prefix_sha256'] == full_prefix
    records = []
    for alpha in study.student_alphas:
        for delta in study.student_deltas:
            name = cell_name(alpha, delta)
            path, marker = folder/f'{name}.npz', folder/f'{name}.json'
            target_weights = weights/f'{name}.pt'
            if path.exists() and marker.exists() and target_weights.exists():
                records.append(json.loads(marker.read_text()))
                continue
            reuse = scale == 1 and alpha in (0.,1.) and delta in (0.,.6)
            model = OneStepActor(training.hidden).eval()
            if reuse:
                old_name = f'local_{delta:g}_a{alpha:g}_x1'
                source_pt = old_budget/'checkpoints/actor_budget'/f'seed_{seed}'/f'{old_name}_step_1200.pt'
                model.load_state_dict(torch.load(source_pt, weights_only=True)['model'])
                with np.load(old_budget/'results/actor_budget'/f'seed_{seed}'/f'{old_name}.npz') as old:
                    actions = old['actor_actions'][list(old['steps']).index(1200)].copy()
                    losses = old['guided_loss'][:1200].copy()
                actual, _ = evaluate_actor(model, torch.arange(3)[:,None], z)
                np.testing.assert_array_equal(actual.numpy(), actions)
            else:
                model, losses = train_actor(initial, batches, training, geometry.torch_score(delta), alpha)
                actual, _ = evaluate_actor(model, torch.arange(3)[:,None], z)
                actions = actual.numpy()
            truth = geometry.truth(actions)
            objective = geometry.score(delta)(actions)-alpha*(actions-candidates[...,0])**2
            assert np.isfinite(objective).all() and np.max(np.abs(actions)) <= 2
            torch.save(model.state_dict(), target_weights)
            save_npz(path, actions=actions, truth=truth, objective=objective,
                     losses=np.asarray(losses), modes=geometry.modes(actions))
            record = dict(seed=seed, scale=scale, alpha=alpha, delta=delta, steps=1200,
                          reused=reuse, true_return=float(truth.mean()),
                          objective=float(objective.mean()), weights_sha256=digest(target_weights))
            write_json(marker, record)
            records.append(record)
    assert tensor_digest(initial.state_dict().values()) == initial_hash
    assert tensor_digest(flow.state_dict().values()) == flow_hash
    assert all(p.grad is None for p in flow.parameters())
    teacher = candidates[...,0]
    masses = lambda a: np.stack([(geometry.modes(a)==m).mean(1) for m in (0,1)], axis=1)
    quality = dict(flow_mode_error=float(np.max(np.abs(masses(teacher)-masses(behavior)))),
                   distill_mode_error=float(np.max(np.abs(masses(dist_action)-masses(teacher)))),
                   distill_mse=float(np.mean((dist_action-teacher)**2)))
    write_json(folder/'complete.json',dict(seed=seed,scale=scale,records=records,quality=quality,
        inputs_sha256=digest(inputs), source_inputs_sha256=digest(source_data),
        flow_sha256=digest(weights/'flow.pt'), distilled_sha256=digest(weights/'distilled.pt'),
        batch_inputs_sha256=tensor_digest(batches[:2]), batch_prefix_sha256=full_prefix,
        seconds=perf_counter()-start))
    print(f'Completed scale={scale:g} seed={seed}: {len(records)} students '
          f'({sum(r["reused"] for r in records)} reused), {perf_counter()-start:.1f}s; quality={quality}',flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,default=Path('outputs/extraction_v1'))
    cli.add_argument('--old-budget',type=Path,default=Path('outputs/actor_budget_v1'))
    cli.add_argument('--output',type=Path,default=Path('outputs/critical_region_v1'))
    cli.add_argument('--seeds',type=int,nargs='+')
    cli.add_argument('--scales',type=float,nargs='+')
    args = cli.parse_args()
    torch.set_num_threads(1)
    study = CriticalRegionStudy()
    original = json.loads((args.source/'results/formal/config.json').read_text())
    files = ['critical_region_config.py','src/critical_region.py','scripts/run_critical_students.py',
             'config.py','src/bc_flow.py','src/fql.py','src/ifql.py','src/environment.py','src/dataset.py']
    manifest = dict(study=asdict(study), training=original['training'], seeds=original['seeds'],
        source=str(args.source),old_budget=str(args.old_budget),
        source_manifest_sha256=digest(args.source/'results/formal/config.json'),
        code_sha256={p:digest(p) for p in files},numerical=asdict(cfg.Extraction()),
        torch=torch.__version__,numpy=np.__version__,python=platform.python_version())
    manifest = json.loads(json.dumps(manifest))
    root = args.output/'results/critical_region'
    root.mkdir(parents=True,exist_ok=True)
    path = root/'student_config.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Code or frozen design differs from the saved run')
    write_json(path,manifest)
    for scale in args.scales or study.gap_scales:
        assert scale in study.gap_scales
        for seed in args.seeds or manifest['seeds']:
            assert seed in manifest['seeds']
            run_seed(seed, scale, args.source, args.old_budget, args.output, manifest)


if __name__ == '__main__':
    main()

"""Dense ranking/reference scan with pooled, paired seeds and certified objectives."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import config as cfg
from critical_region_config import CriticalRegionStudy
from scripts.run_critical_students import digest, save_npz
from scripts.run_experiment import write_json
from src.critical_region import Geometry, safe_name, cell_name
from src.extraction import choose_grid, continuous_reference, curvature_bound, regularized_best


def pooled_inputs(output, manifest, scale):
    arrays,hashes = [],[]
    for seed in manifest['seeds']:
        if scale == 1:
            path = Path(manifest['source'])/'results/formal'/f'seed_{seed}'/'inputs.npz'
        else:
            folder = output/'results/critical_region'/safe_name(scale)/f'seed_{seed}'
            assert (folder/'complete.json').is_file(),f'Incomplete geometry input: {folder}'
            path = folder/'inputs.npz'
        with np.load(path) as data:
            arrays.append(data['candidates'][...,:manifest['study']['candidate_count']].copy())
        hashes.append(dict(seed=seed,path=str(path),sha256=digest(path)))
    pooled = np.stack(arrays,axis=1)
    return pooled.reshape(3,-1,pooled.shape[-1]).astype(np.float64),hashes


def run_geometry(output,manifest,scale):
    geometry = Geometry(scale)
    folder = output/'results/critical_region'/safe_name(scale)/'phase'
    folder.mkdir(parents=True,exist_ok=True)
    candidates,inputs = pooled_inputs(output,manifest,scale)
    teacher = candidates[...,0]
    truth = geometry.truth(candidates)
    bump = geometry.bump(candidates)
    good,bad = (np.broadcast_to(a[:,None],teacher.shape) for a in geometry.centers)
    numerical = cfg.Extraction()
    records=[]
    started=perf_counter()
    for alpha in manifest['study']['alphas']:
        for delta in manifest['study']['deltas']:
            name = cell_name(alpha,delta)
            path,marker = folder/f'{name}.npz',folder/f'{name}.json'
            if path.is_file() and marker.is_file():
                record=json.loads(marker.read_text())
                assert digest(path)==record['raw_sha256']
                records.append(record)
                continue
            tick=perf_counter()
            score=geometry.score(delta)
            indices,chosen,_=regularized_best(candidates,truth+delta*bump,teacher,alpha)
            bound=curvature_bound('local',delta,alpha)
            n=choose_grid(bound,numerical.objective_tolerance,numerical.min_grid,numerical.max_grid)
            coarse=continuous_reference(score,teacher,alpha,bound,n,(chosen,good,bad))
            fine=continuous_reference(score,teacher,alpha,bound,2*(n-1)+1,
                                      (chosen,good,bad,coarse['action']))
            increase=fine['objective']-coarse['objective']
            assert increase.min()>=-1e-12
            assert np.max(increase-coarse['objective_bound'])<=1e-10
            selected_obj=score(chosen)-alpha*(chosen-teacher)**2
            assert np.min(fine['objective']-selected_obj)>=-1e-12
            save_npz(path,winner=indices.astype(np.uint8),reference=fine['action'],coarse=coarse['action'])
            record=dict(scale=scale,alpha=alpha,delta=delta,grid_size=n,
                max_certificate=float(fine['objective_bound'].max()),
                max_objective_resolution_change=float(increase.max()),
                mean_true_resolution_change=float(np.abs(geometry.truth(fine['action'])-geometry.truth(coarse['action'])).mean()),
                mode_resolution_changes=int(np.sum(geometry.modes(fine['action'])!=geometry.modes(coarse['action']))),
                raw_sha256=digest(path),seconds=perf_counter()-tick)
            write_json(marker,record);records.append(record)
        print(f'Phase scale={scale:g}, alpha={alpha:g} complete; {perf_counter()-started:.1f}s',flush=True)
    write_json(folder/'complete.json',dict(inputs=inputs,records=records,seconds=perf_counter()-started))
    print(f'Completed dense phase scale={scale:g}, {len(records)} cells',flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,default=Path('outputs/critical_region_v1'))
    cli.add_argument('--scales',type=float,nargs='+')
    args=cli.parse_args()
    root=args.output/'results/critical_region'
    student=json.loads((root/'student_config.json').read_text())
    files=['scripts/run_critical_phase.py','src/critical_region.py','critical_region_config.py',
           'src/extraction.py','config.py']
    manifest=dict(student_config_sha256=digest(root/'student_config.json'),
        code_sha256={p:digest(p) for p in files},
        prediction='center pair with actual paired teacher; no fitted parameters',
        primary_accuracy_subset=dict(alpha_max=.15,delta_min=.45,delta_max=.8))
    config_path=root/'phase_config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text())==manifest
    else:
        write_json(config_path,manifest)
    for scale in args.scales or student['study']['gap_scales']:
        assert scale in student['study']['gap_scales']
        run_geometry(args.output,student,scale)


if __name__=='__main__':
    main()

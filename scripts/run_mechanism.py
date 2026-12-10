"""A: independent local optimization and a fixed-preference landscape intervention."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import config as cfg
from mechanism_config import MechanismStudy
from scripts.run_critical_students import digest,save_npz,tensor_digest
from scripts.run_experiment import write_json
from src.actor_budget import train_trajectory
from src.critical_region import safe_name,cell_name
from src.evaluation import evaluate_actor
from src.fql import OneStepActor
from src.mechanism import AnalyticLandscape,independent_numpy,basin_reference,guidance_inputs_without_targets


def pool_inputs(source,scale,seeds,groups):
    teachers,initial=[],[];paths=[]
    for seed in seeds:
        path=source/'results/critical_region'/safe_name(scale)/f'seed_{seed}'/'inputs.npz'
        with np.load(path) as data:
            teachers.append(data['candidates'][:,:groups,0].copy())
            initial.append(data['dist_action'][:,:groups].copy())
        paths.append(dict(path=str(path),sha256=digest(path)))
    shape=(3,len(seeds),groups)
    teacher=np.stack(teachers,axis=1).reshape(3,-1).astype(np.float64)
    initial=np.stack(initial,axis=1).reshape(3,-1).astype(np.float64)
    return teacher,initial,paths,shape


def run_local(args,manifest):
    study=MechanismStudy()
    for scale in study.scales:
        folder=args.output/'results/mechanism'/safe_name(scale);folder.mkdir(parents=True,exist_ok=True)
        teacher,initial,inputs,shape=pool_inputs(args.source,scale,study.seeds,study.groups)
        save_npz(folder/'inputs.npz',teacher=teacher,initial=initial)
        records=[]
        for delta in study.deltas:
            landscape=AnalyticLandscape(scale,delta)
            basin,roots=basin_reference(landscape,initial)
            save_npz(folder/f'basin_d{delta:g}.npz',actions=basin)
            write_json(folder/f'roots_d{delta:g}.json',roots)
            for alpha in study.alphas:
                name=cell_name(alpha,delta)
                for method,rates in (('pg',study.pg_rates),('adam',study.adam_rates)):
                    for rate in rates:
                        key=f'{name}_{method}_{rate:g}'
                        path=folder/f'{key}.npz';marker=folder/f'{key}.json'
                        if path.exists() and marker.exists():
                            record=json.loads(marker.read_text())
                            assert digest(path)==record['raw_sha256']
                        else:
                            start=perf_counter()
                            actions,diagnostics=independent_numpy(landscape,initial,teacher,alpha,method,rate,study.checkpoints)
                            if method=='pg':
                                assert max(landscape.curvature(alpha))*rate<=1
                                assert diagnostics['checkpoints'][-1]['objective_decrease_events']==0
                            save_npz(path,actions=actions)
                            record=dict(scale=scale,delta=delta,alpha=alpha,method=method,rate=rate,
                                raw_sha256=digest(path),seconds=perf_counter()-start,**diagnostics)
                            write_json(marker,record)
                        records.append(record)
                print(f'A local scale={scale:g}, delta={delta:g}, alpha={alpha:g} complete',flush=True)
        write_json(folder/'complete.json',dict(shape=shape,inputs=inputs,records=records))


def run_accessible(args,manifest):
    study=MechanismStudy();landscape=AnalyticLandscape(1.,.6,True)
    root=args.output/'results/mechanism/accessible';root.mkdir(parents=True,exist_ok=True)
    teacher,initial,inputs,shape=pool_inputs(args.source,1.,study.seeds,study.groups)
    save_npz(root/'inputs.npz',teacher=teacher,initial=initial)
    records=[]
    for method,rates in (('pg',study.pg_rates),('adam',study.adam_rates)):
        for rate in rates:
            key=f'{method}_{rate:g}';path=root/f'{key}.npz';marker=root/f'{key}.json'
            if path.exists() and marker.exists():
                record=json.loads(marker.read_text());assert digest(path)==record['raw_sha256']
            else:
                start=perf_counter()
                actions,diagnostics=independent_numpy(landscape,initial,teacher,0.,method,rate,study.checkpoints)
                if method=='pg':assert diagnostics['checkpoints'][-1]['objective_decrease_events']==0
                save_npz(path,actions=actions)
                record=dict(method=method,rate=rate,raw_sha256=digest(path),seconds=perf_counter()-start,**diagnostics)
                write_json(marker,record)
            records.append(record)
            print(f'A accessible independent {key} complete',flush=True)
    basin,roots=basin_reference(landscape,initial)
    save_npz(root/'basin.npz',actions=basin)
    write_json(root/'roots.json',roots)
    training=cfg.Training(**manifest['training'])
    for seed in args.seeds or study.seeds:
        folder=root/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
        weights=args.output/'checkpoints/mechanism/accessible'/f'seed_{seed}'
        weights.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():continue
        source=args.source/'results/critical_region/gap_1'/f'seed_{seed}'
        initial_path=args.source/'checkpoints/critical_region/gap_1'/f'seed_{seed}'/'distilled.pt'
        actor=OneStepActor(training.hidden).eval()
        actor.load_state_dict(torch.load(initial_path,weights_only=True))
        before=tensor_digest(actor.state_dict().values())
        with np.load(source/'inputs.npz') as data:
            z=torch.from_numpy(data['z'][:,:study.groups].copy())
            expected=data['dist_action'][:,:study.groups].copy()
        streams=np.random.SeedSequence(seed).generate_state(8)
        batches=guidance_inputs_without_targets(max(study.checkpoints),training.batch,
            torch.Generator().manual_seed(int(streams[5])))
        actions=[]
        def callback(step,model,optimizer,history):
            value,_=evaluate_actor(model,torch.arange(3)[:,None],z)
            if step==0:np.testing.assert_array_equal(value.numpy(),expected)
            actions.append(value.numpy().copy())
            torch.save(dict(step=step,model=model.state_dict(),optimizer=optimizer.state_dict()),weights/f'step_{step}.pt')
        start=perf_counter()
        _,loss=train_trajectory(actor,batches,training,landscape.torch_score,0.,study.checkpoints,callback)
        assert before==tensor_digest(actor.state_dict().values())
        save_npz(folder/'trajectory.npz',actions=np.stack(actions),loss=np.asarray(loss))
        write_json(folder/'complete.json',dict(seed=seed,initial_sha256=digest(initial_path),
            input_sha256=digest(source/'inputs.npz'),raw_sha256=digest(folder/'trajectory.npz'),
            guidance_inputs_sha256=tensor_digest(batches[:2]),seconds=perf_counter()-start))
        print(f'A accessible student seed={seed} complete in {perf_counter()-start:.1f}s',flush=True)
    write_json(root/'local_complete.json',dict(shape=shape,inputs=inputs,records=records))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,default=Path('outputs/critical_region_v1'))
    cli.add_argument('--old-budget',type=Path,default=Path('outputs/actor_budget_v1'))
    cli.add_argument('--output',type=Path,default=Path('outputs/mechanism_learned_v1'))
    cli.add_argument('--part',choices=('local','accessible','all'),default='all')
    cli.add_argument('--seeds',type=int,nargs='+')
    args=cli.parse_args();torch.set_num_threads(1)
    original=json.loads((args.source/'results/critical_region/student_config.json').read_text())
    files=['mechanism_config.py','src/mechanism.py','scripts/run_mechanism.py','src/critical_region.py',
           'src/actor_budget.py','src/fql.py','src/bc_flow.py','config.py']
    manifest=dict(study=asdict(MechanismStudy()),source=str(args.source),old_budget=str(args.old_budget),
        training=original['training'],source_manifest_sha256=digest(args.source/'results/critical_region/student_config.json'),
        code_sha256={p:digest(p) for p in files})
    manifest=json.loads(json.dumps(manifest))
    root=args.output/'results/mechanism';root.mkdir(parents=True,exist_ok=True)
    path=root/'config.json'
    if path.exists():assert json.loads(path.read_text())==manifest
    else:write_json(path,manifest)
    if args.part in ('local','all'):run_local(args,manifest)
    if args.part in ('accessible','all'):run_accessible(args,manifest)


if __name__=='__main__':main()

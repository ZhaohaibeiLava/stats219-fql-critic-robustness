"""C: reward-regression critics frozen before every policy-extraction comparison."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

import config as cfg
from mechanism_config import LearnedCriticStudy
from scripts.run_critical_students import digest,save_npz,tensor_digest
from scripts.run_experiment import write_json
from src.actor_budget import paired_training_batches,train_trajectory
from src.bc_flow import VelocityField
from src.critical_region import Geometry
from src.evaluation import evaluate_actor
from src.fql import OneStepActor
from src.mechanism import RegressionCritic,critic_numpy,critic_curvature_bound,independent_torch
from src.extraction import continuous_reference,regularized_best


def train_critic(states,actions,rewards,settings,initial_seed,batch_seed):
    torch.manual_seed(int(initial_seed))
    model=RegressionCritic(settings.hidden)
    optimizer=torch.optim.Adam(model.parameters(),lr=settings.critic_lr)
    rng=torch.Generator().manual_seed(int(batch_seed))
    states=torch.as_tensor(states,dtype=torch.long)
    actions=torch.as_tensor(actions,dtype=torch.float32)
    rewards=torch.as_tensor(rewards,dtype=torch.float32)
    losses=[]
    for _ in range(settings.critic_steps):
        indices=torch.randint(len(states),(settings.critic_batch,),generator=rng)
        loss=(model(states[indices],actions[indices])-rewards[indices]).square().mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
        losses.append(float(loss.detach()))
    model.eval().requires_grad_(False)
    for parameter in model.parameters():parameter.grad=None
    return model,np.asarray(losses)


def reference_grid(bound,settings):
    needed=4*np.sqrt(max(bound)/(8*settings.numerical_tolerance))
    intervals=1<<int(np.ceil(np.log2(max(needed,4096))))
    return min(intervals+1,settings.max_coarse_grid)


def run_seed(seed,args,manifest):
    settings=LearnedCriticStudy();geometry=Geometry()
    root=args.output/'results/learned_critic'/f'seed_{seed}';root.mkdir(parents=True,exist_ok=True)
    weights=args.output/'checkpoints/learned_critic'/f'seed_{seed}';weights.mkdir(parents=True,exist_ok=True)
    if (root/'complete.json').exists():
        print(f'Skipping complete learned-critic seed {seed}',flush=True);return
    source=args.source/'results/critical_region/gap_1'/f'seed_{seed}'
    source_weights=args.source/'checkpoints/critical_region/gap_1'/f'seed_{seed}'
    with np.load(source/'inputs.npz') as old:
        behavior=old['behavior'].copy()
        z=torch.from_numpy(old['z'][:,:settings.groups].copy())
        candidates=old['candidates'][:,:settings.groups,:32].astype(np.float64)
        initial_actions=old['dist_action'][:,:settings.groups].copy()
    teacher=candidates[...,0]
    training=cfg.Training(**manifest['training'])
    flow=VelocityField(training.hidden).eval().requires_grad_(False)
    flow.load_state_dict(torch.load(source_weights/'flow.pt',weights_only=True))
    initial=OneStepActor(training.hidden).eval()
    initial.load_state_dict(torch.load(source_weights/'distilled.pt',weights_only=True))
    original_hash=tensor_digest(initial.state_dict().values())
    flow_hash=tensor_digest(flow.state_dict().values())
    streams=np.random.SeedSequence(seed).generate_state(8)
    batches=paired_training_batches(flow,1200,max(settings.student_checkpoints),training,
                                    torch.Generator().manual_seed(int(streams[5])))
    critic_streams=np.random.SeedSequence([seed,84517]).generate_state(8)
    noise=np.random.default_rng(int(critic_streams[0])).normal(0,settings.reward_noise,behavior.shape)
    rewards=geometry.truth(behavior)+noise
    validation_rng=np.random.default_rng(int(critic_streams[3]))
    validation=validation_rng.uniform(-2,2,(3,1001))
    # Validation is recorded only, never used for checkpoint or seed selection.
    validation_rewards=geometry.truth(validation)+np.random.default_rng(int(critic_streams[4])).normal(0,settings.reward_noise,validation.shape)
    save_npz(root/'inputs.npz',behavior=behavior,rewards=rewards,noise=noise,z=z.numpy(),
             candidates=candidates,teacher=teacher,initial=initial_actions,
             validation=validation,validation_rewards=validation_rewards)
    records=[]
    for count in settings.counts:
        folder=root/f'n{count}';folder.mkdir(exist_ok=True)
        wfolder=weights/f'n{count}';wfolder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():
            records.append(json.loads((folder/'complete.json').read_text()));continue
        start=perf_counter()
        states=np.repeat(np.arange(3),count)
        x=behavior[:,:count].ravel();y=rewards[:,:count].ravel()
        if (wfolder/'critic.pt').exists() and (folder/'critic_loss.npz').exists():
            critic=RegressionCritic(settings.hidden).eval().requires_grad_(False)
            critic.load_state_dict(torch.load(wfolder/'critic.pt',weights_only=True))
            with np.load(folder/'critic_loss.npz') as data:losses=data['loss'].copy()
        else:
            critic,losses=train_critic(states,x,y,settings,critic_streams[1],critic_streams[2])
            torch.save(critic.state_dict(),wfolder/'critic.pt')
            save_npz(folder/'critic_loss.npz',loss=losses)
        frozen_hash=tensor_digest(critic.state_dict().values())
        score=critic_numpy(critic)
        bound=critic_curvature_bound(critic)
        value_validation=score(validation)
        val_mse=float(np.mean((value_validation-validation_rewards)**2))
        grid=np.broadcast_to(np.linspace(-2,2,2001),(3,2001))
        grid_value=score(grid)
        grid_mse=float(np.mean((grid_value-geometry.truth(grid))**2))
        save_npz(folder/'critic_diagnostic.npz',grid=grid,score=grid_value,
                 truth=geometry.truth(grid),validation_score=value_validation)
        pointwise=[]
        for method,rate in settings.pointwise_methods:
            name=f'point_{method}_{rate:g}'
            if (folder/f'{name}.npz').exists():
                with np.load(folder/f'{name}.npz') as data:actions=data['actions'].copy()
            else:
                actions,diagnostics=independent_torch(critic,initial_actions,teacher,0.,method,rate,settings.student_checkpoints)
                save_npz(folder/f'{name}.npz',actions=actions)
                write_json(folder/f'{name}.json',dict(method=method,rate=rate,diagnostics=diagnostics))
            pointwise.extend(actions)
        conditions=[]
        for alpha in settings.alphas:
            name=f'a{alpha:g}'
            path=folder/f'{name}.npz'
            if path.exists():
                conditions.append(json.loads((folder/f'{name}.json').read_text()));continue
            actions=[]
            def callback(step,actor,optimizer,history):
                action,_=evaluate_actor(actor,torch.arange(3)[:,None],z)
                if step==0:np.testing.assert_array_equal(action.numpy(),initial_actions)
                actions.append(action.numpy().astype(np.float64))
                torch.save(dict(step=step,model=actor.state_dict(),optimizer=optimizer.state_dict()),wfolder/f'{name}_step_{step}.pt')
            _,history=train_trajectory(initial,batches,training,critic,alpha,
                                        settings.student_checkpoints,callback)
            actions=np.stack(actions)
            indices,selected,_=regularized_best(candidates,score(candidates),teacher,alpha)
            objective_bound=np.full(3,bound+2*alpha)
            n=reference_grid(objective_bound,settings)
            good,bad=(np.broadcast_to(c[:,None],teacher.shape) for c in geometry.centers)
            feasible=(*actions,selected,good,bad,*(pointwise if alpha==0 else ()))
            coarse=continuous_reference(score,teacher,alpha,objective_bound,n,feasible)
            fine=continuous_reference(score,teacher,alpha,objective_bound,2*(n-1)+1,
                                      (*feasible,coarse['action']))
            improvement=fine['objective']-coarse['objective']
            assert improvement.min()>=-1e-11 and np.max(improvement-coarse['objective_bound'])<=1e-9
            gap=np.stack([fine['objective']-score(a)+alpha*(a-teacher)**2 for a in actions])
            assert gap.min()>=-1e-10
            save_npz(path,actions=actions,loss=np.asarray(history),selector=selected,winner=indices,
                reference=fine['action'],coarse=coarse['action'],reference_objective=fine['objective'],
                objective_gap=gap,reference_bound=fine['objective_bound'])
            condition=dict(alpha=alpha,grid_size=n,max_certificate=float(fine['objective_bound'].max()),
                max_objective_resolution_change=float(improvement.max()),
                mean_true_resolution_change=float(np.abs(geometry.truth(fine['action'])-geometry.truth(coarse['action'])).mean()),
                mode_resolution_changes=int(np.sum(geometry.modes(fine['action'])!=geometry.modes(coarse['action']))),
                raw_sha256=digest(path))
            write_json(folder/f'{name}.json',condition);conditions.append(condition)
        assert tensor_digest(critic.state_dict().values())==frozen_hash
        assert all(p.grad is None for p in critic.parameters())
        assert tensor_digest(initial.state_dict().values())==original_hash
        assert tensor_digest(flow.state_dict().values())==flow_hash
        record=dict(seed=seed,count=count,validation_mse=val_mse,grid_true_mse=grid_mse,
            curvature_bound=bound,critic_sha256=digest(wfolder/'critic.pt'),conditions=conditions,
            source_inputs_sha256=digest(source/'inputs.npz'),flow_sha256=digest(source_weights/'flow.pt'),
            initial_sha256=digest(source_weights/'distilled.pt'),guidance_prefix_sha256=tensor_digest(tuple(a[:1200] for a in batches)),
            seconds=perf_counter()-start)
        write_json(folder/'complete.json',record);records.append(record)
        print(f'C seed={seed} n={count}: val MSE={val_mse:.4g}, grid MSE={grid_mse:.4g}, '
              f'curvature bound={bound:.3g}, {perf_counter()-start:.1f}s',flush=True)
    write_json(root/'complete.json',dict(seed=seed,inputs_sha256=digest(root/'inputs.npz'),records=records))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,default=Path('outputs/critical_region_v1'))
    cli.add_argument('--output',type=Path,default=Path('outputs/mechanism_learned_v1'))
    cli.add_argument('--seeds',type=int,nargs='+')
    args=cli.parse_args();torch.set_num_threads(1)
    original=json.loads((args.source/'results/critical_region/student_config.json').read_text())
    files=['mechanism_config.py','src/mechanism.py','scripts/run_learned_critic.py',
           'src/actor_budget.py','src/fql.py','src/bc_flow.py','src/extraction.py','config.py']
    manifest=dict(study=asdict(LearnedCriticStudy()),training=original['training'],source=str(args.source),
        source_config_sha256=digest(args.source/'results/critical_region/student_config.json'),
        code_sha256={p:digest(p) for p in files},torch=torch.__version__,numpy=np.__version__,python=platform.python_version())
    manifest=json.loads(json.dumps(manifest))
    root=args.output/'results/learned_critic';root.mkdir(parents=True,exist_ok=True)
    path=root/'config.json'
    if path.exists():assert json.loads(path.read_text())==manifest
    else:write_json(path,manifest)
    for seed in args.seeds or manifest['study']['seeds']:
        assert seed in manifest['study']['seeds']
        run_seed(seed,args,manifest)


if __name__=='__main__':main()

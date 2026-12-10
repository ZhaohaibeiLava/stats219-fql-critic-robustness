"""Recompute student outputs and check geometry/input pairing and frozen sources."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_critical_students import digest
from src.bc_flow import VelocityField
from src.critical_region import Geometry, safe_name, cell_name
from src.evaluation import evaluate_actor
from src.fql import OneStepActor
from src.ifql import build_candidates


def audit_seed(output,manifest,scale,seed):
    folder = output/'results/critical_region'/safe_name(scale)/f'seed_{seed}'
    weights = output/'checkpoints/critical_region'/safe_name(scale)/f'seed_{seed}'
    payload = json.loads((folder/'complete.json').read_text())
    assert digest(folder/'inputs.npz') == payload['inputs_sha256']
    assert digest(weights/'flow.pt') == payload['flow_sha256']
    assert digest(weights/'distilled.pt') == payload['distilled_sha256']
    source = Path(manifest['source'])/'results/formal'/f'seed_{seed}'/'inputs.npz'
    assert digest(source) == payload['source_inputs_sha256']
    with np.load(source) as old:
        original_z = old['z'][...,:32].copy()
        original_candidates = old['candidates'][...,:32].copy()
    with np.load(folder/'inputs.npz') as saved:
        candidates = saved['candidates'].copy()
        z = torch.from_numpy(saved['z'].copy())
        dist_action = saved['dist_action'].copy()
    np.testing.assert_array_equal(z.numpy(),original_z[...,0])
    if scale == 1:
        np.testing.assert_array_equal(candidates,original_candidates)
    else:
        flow = VelocityField(manifest['training']['hidden']).eval().requires_grad_(False)
        flow.load_state_dict(torch.load(weights/'flow.pt',weights_only=True))
        actual,_ = build_candidates(flow,torch.from_numpy(original_z),manifest['training']['euler'])
        np.testing.assert_array_equal(actual.numpy(),candidates)
    model = OneStepActor(manifest['training']['hidden']).eval()
    model.load_state_dict(torch.load(weights/'distilled.pt',weights_only=True))
    actual,_ = evaluate_actor(model,torch.arange(3)[:,None],z)
    np.testing.assert_array_equal(actual.numpy(),dist_action)
    geometry = Geometry(scale)
    count,reused = 0,0
    for alpha in manifest['study']['student_alphas']:
        for delta in manifest['study']['student_deltas']:
            name = cell_name(alpha,delta)
            record = json.loads((folder/f'{name}.json').read_text())
            assert record['weights_sha256'] == digest(weights/f'{name}.pt')
            assert record['steps']==1200
            assert record['reused'] == (scale == 1 and alpha in (0,1) and delta in (0,.6))
            model.load_state_dict(torch.load(weights/f'{name}.pt',weights_only=True))
            actual,_ = evaluate_actor(model,torch.arange(3)[:,None],z)
            with np.load(folder/f'{name}.npz') as saved:
                np.testing.assert_array_equal(actual.numpy(),saved['actions'])
                assert saved['losses'].shape==(1200,) and np.isfinite(saved['losses']).all()
                truth = geometry.truth(saved['actions'])
                objective = geometry.score(delta)(saved['actions'])-alpha*(saved['actions']-candidates[...,0])**2
                np.testing.assert_allclose(truth,saved['truth'],atol=0,rtol=0)
                np.testing.assert_allclose(objective,saved['objective'],atol=0,rtol=0)
                np.testing.assert_array_equal(geometry.modes(saved['actions']),saved['modes'])
                assert float(truth.mean()) == record['true_return']
            reused += record['reused']; count += 1
    assert len(payload['records']) == count
    return count,reused,payload


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,default=Path('outputs/critical_region_v1'))
    cli.add_argument('--seeds',type=int,nargs='+')
    args = cli.parse_args()
    torch.set_num_threads(1)
    manifest=json.loads((args.output/'results/critical_region/student_config.json').read_text())
    for path,expected in manifest['code_sha256'].items():
        assert digest(path) == expected,path
    total=reused=0
    for seed in args.seeds or manifest['seeds']:
        prefixes=[]
        for scale in manifest['study']['gap_scales']:
            count,replay,payload = audit_seed(args.output,manifest,scale,seed)
            total+=count; reused+=replay
            prefixes.append(payload['batch_inputs_sha256'])
        assert len(set(prefixes))==1
    print(f'PASS: {total} students audited against saved weights; {reused} exact reused conditions; '
          'evaluation latents and guidance state/noise paired across geometries.')


if __name__=='__main__':
    main()

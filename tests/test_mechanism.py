from dataclasses import replace
import unittest

import numpy as np
import torch

import config as cfg
from src.actor_budget import paired_training_batches
from src.bc_flow import VelocityField
from src.fql import OneStepActor,train_actor
from src.mechanism import (AnalyticLandscape,independent_numpy,basin_reference,
    RegressionCritic,critic_curvature_bound,critic_numpy,independent_torch,
    guidance_inputs_without_targets)


class MechanismTests(unittest.TestCase):
    def test_analytic_values_first_second_derivatives_match_autograd(self):
        for accessible in (False,True):
            model=AnalyticLandscape(accessible=accessible)
            a=torch.linspace(-1.9,1.9,121,dtype=torch.float64).repeat(3,1).requires_grad_(True)
            v=model.torch_score(torch.arange(3)[:,None],a)
            d,=torch.autograd.grad(v.sum(),a,create_graph=True)
            dd,=torch.autograd.grad(d.sum(),a)
            actual=model.evaluate(a.detach().numpy())
            for expected,got in zip((v,d,dd),actual):
                np.testing.assert_allclose(expected.detach().numpy(),got,atol=2e-13,rtol=1e-13)

    def test_landscape_intervention_matches_center_values_and_bad_global_mode(self):
        narrow=AnalyticLandscape();accessible=AnalyticLandscape(accessible=True)
        for centers in narrow.geometry.centers:
            np.testing.assert_allclose(narrow.score(centers[:,None]),accessible.score(centers[:,None]),atol=2e-15,rtol=0)
        grid=np.linspace(-2,2,100001)
        action=grid[accessible.score(np.broadcast_to(grid,(3,len(grid)))).argmax(1)]
        np.testing.assert_allclose(action,accessible.geometry.centers[1],atol=4e-5,rtol=0)
        initial=accessible.geometry.centers[0][:,None]+.02
        self.assertTrue(np.all(accessible.evaluate(initial)[1]*(accessible.geometry.centers[1][:,None]-initial)>0))

    def test_numpy_adam_matches_torch_coordinate_updates(self):
        landscape=AnalyticLandscape()
        initial=np.array([[-1.,-.7],[1.,.7],[-.7,.6]])
        snapshots,_=independent_numpy(landscape,initial,initial,0.,'adam',.001,(0,17))
        a=torch.nn.Parameter(torch.tensor(initial,dtype=torch.float64))
        opt=torch.optim.Adam([a],lr=.001)
        for _ in range(17):
            loss=-landscape.torch_score(torch.arange(3)[:,None],a).sum()
            opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():a.clamp_(-2,2)
        np.testing.assert_allclose(snapshots[-1],a.detach().numpy(),atol=3e-15,rtol=0)

    def test_local_basin_reference_distinguishes_global_bad_peak(self):
        model=AnalyticLandscape()
        good,bad=model.geometry.centers
        initial=np.stack((good+.01,bad-.01),axis=1)
        destination,roots=basin_reference(model,initial)
        np.testing.assert_allclose(destination[:,0],good,atol=2e-6,rtol=0)
        np.testing.assert_allclose(destination[:,1],bad,atol=2e-6,rtol=0)
        self.assertTrue(all(abs(r['gradient'])<1e-9 for r in roots))
        alternative=AnalyticLandscape(accessible=True)
        destination,_=basin_reference(alternative,initial)
        np.testing.assert_allclose(destination,np.broadcast_to(bad[:,None],initial.shape),atol=1e-8,rtol=0)

    def test_projected_gradient_ascent_is_monotone_at_frozen_step_size(self):
        model=AnalyticLandscape()
        initial=np.random.default_rng(7).uniform(-2,2,(3,31))
        snapshots,diag=independent_numpy(model,initial,initial,.04,'pg',.005,(0,30,100))
        self.assertEqual(diag['checkpoints'][-1]['objective_decrease_events'],0)
        self.assertTrue(np.max(np.abs(snapshots))<=2)

    def test_critic_bound_covers_action_second_derivative_and_frozen_gradients(self):
        torch.manual_seed(7)
        model=RegressionCritic(8).double().eval().requires_grad_(False)
        a=torch.linspace(-2,2,47,dtype=torch.float64).repeat(3,1).requires_grad_(True)
        v=model(torch.arange(3)[:,None],a)
        d,=torch.autograd.grad(v.sum(),a,create_graph=True)
        dd,=torch.autograd.grad(d.sum(),a)
        self.assertLessEqual(dd.abs().max().item(),critic_curvature_bound(model))
        np.testing.assert_allclose(critic_numpy(model)(a.detach().numpy()),v.detach().numpy(),atol=0,rtol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_learned_pointwise_optimizer_does_not_update_critic(self):
        torch.manual_seed(9)
        model=RegressionCritic(8).eval().requires_grad_(False)
        before={k:v.clone() for k,v in model.state_dict().items()}
        initial=np.zeros((3,7))
        snapshots,diag=independent_torch(model,initial,initial,0,'pg',.005,(0,20))
        self.assertEqual(diag[-1]['objective_decrease_events'],0)
        for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],atol=0,rtol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_zero_penalty_inputs_preserve_random_prefix_and_actor_updates(self):
        torch.manual_seed(5)
        settings=replace(cfg.Training(),batch=8,hidden=8)
        flow=VelocityField(8).eval().requires_grad_(False)
        original=paired_training_batches(flow,5,13,settings,torch.Generator().manual_seed(9))
        cheap=guidance_inputs_without_targets(13,8,torch.Generator().manual_seed(9),5)
        for a,b in zip(original[:2],cheap[:2]):torch.testing.assert_close(a,b,atol=0,rtol=0)
        actor=OneStepActor(8)
        score=AnalyticLandscape(accessible=True).torch_score
        first,loss1=train_actor(actor,original,settings,score,0)
        second,loss2=train_actor(actor,cheap,settings,score,0)
        self.assertEqual(loss1,loss2)
        for k,v in first.state_dict().items():torch.testing.assert_close(v,second.state_dict()[k],atol=0,rtol=0)


if __name__=='__main__':unittest.main()

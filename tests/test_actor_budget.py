from dataclasses import replace
import unittest

import torch

import config as cfg
from src.actor_budget import paired_training_batches, train_trajectory
from src.bc_flow import VelocityField
from src.environment import q_star
from src.fql import OneStepActor, teacher_batches, train_actor


class ActorBudgetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.settings = replace(cfg.Training(), batch=8, hidden=8)
        self.teacher = VelocityField(8).eval().requires_grad_(False)
        self.initial = OneStepActor(8)

    def test_extended_batches_preserve_original_prefix(self):
        prefix = teacher_batches(self.teacher, 5, self.settings,
                                 torch.Generator().manual_seed(32))
        extended = paired_training_batches(self.teacher, 5, 13, self.settings,
                                            torch.Generator().manual_seed(32))
        for original, larger in zip(prefix, extended):
            torch.testing.assert_close(original, larger[:5], atol=0, rtol=0)

    def test_checkpoints_do_not_change_optimizer_trajectory(self):
        batches = teacher_batches(self.teacher, 13, self.settings,
                                  torch.Generator().manual_seed(32))
        snapshots, optimizer_steps = {}, {}
        def save(step, actor, optimizer, history):
            snapshots[step] = {k:v.clone() for k,v in actor.state_dict().items()}
            if step:
                optimizer_steps[step] = [int(state['step'].item()) for state in optimizer.state.values()]
            actor.eval()
            with torch.no_grad():
                actor(batches[0][0], batches[1][0])
        _, history = train_trajectory(self.initial, batches, self.settings, q_star, 1,
                                       (0, 5, 13), save)
        for step in (5, 13):
            expected, expected_history = train_actor(self.initial, tuple(v[:step] for v in batches),
                                                       self.settings, q_star, 1)
            for k,v in expected.state_dict().items():
                torch.testing.assert_close(v, snapshots[step][k], atol=0, rtol=0)
            self.assertEqual(expected_history, history[:step])
            self.assertTrue(all(x == step for x in optimizer_steps[step]))

    def test_unpenalized_loss_matches_original_and_inputs_stay_fixed(self):
        batches = teacher_batches(self.teacher, 7, self.settings,
                                  torch.Generator().manual_seed(32))
        initial_weights = {k:v.clone() for k,v in self.initial.state_dict().items()}
        teacher_weights = {k:v.clone() for k,v in self.teacher.state_dict().items()}
        trained, losses = train_trajectory(self.initial, batches, self.settings, q_star, 0,
                                           (0,7), lambda *args:None)
        expected, history = train_actor(self.initial, batches, self.settings, q_star, 0)
        self.assertEqual(losses, history)
        for k,v in expected.state_dict().items():
            torch.testing.assert_close(v, trained.state_dict()[k], atol=0, rtol=0)
        for k,v in initial_weights.items():
            torch.testing.assert_close(v, self.initial.state_dict()[k], atol=0, rtol=0)
        for k,v in teacher_weights.items():
            torch.testing.assert_close(v, self.teacher.state_dict()[k], atol=0, rtol=0)
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))

    def test_same_budget_baseline_and_paired_contrasts(self):
        from scripts.analyze_actor_budget import summarize
        rows = []
        seeds = list(range(1001,1021))
        for seed in seeds:
            for family,strength in [('local',0),('local',.6),('smooth',.3)]:
                for alpha in (0,1):
                    for step in (0,300,1200,6000,12000):
                        clean = .4+.3*step/12000+seed/100000
                        size = 0 if strength==0 else (.1 if family=='local' else .05)
                        drop = size*step/12000*(1 if alpha==0 else .5)
                        gap = .3/(1+step/1200)+alpha*.01+seed/1000000
                        rows.append(dict(seed=seed,family=family,strength=strength,alpha=alpha,
                            steps=step,teacher_mode='all',count=6000,true_return=clean-drop,
                            objective=1-gap,objective_gap=gap,distance_squared=.1,
                            good_mass=.4,bad_mass=.5,selector_return=.99-size,
                            selector_gap=.1,reference_return=.7-size))
        completed,intervals,_,contrasts,_ = summarize(rows,seeds,resamples=1000)
        selected = next(r for r in completed if r['seed']==1001 and r['family']=='local'
                        and r['strength']==.6 and r['alpha']==0 and r['steps']==6000)
        self.assertAlmostEqual(selected['drop'],.05)
        self.assertAlmostEqual(selected['return_change_1200'],.08)
        self.assertAlmostEqual(selected['clean_return_change_1200'],.12)
        self.assertAlmostEqual(selected['drop_change_1200'],.04)
        contrast = next(r for r in contrasts if r['family']=='local' and r['strength']==.6
                        and r['steps']==6000 and r['metric']=='penalty_drop_benefit')
        for key in ('mean','lower','upper'):
            self.assertAlmostEqual(contrast[key],.025)

    def test_unpenalized_capacity_witness_ignores_noise(self):
        from scripts.analyze_actor_budget import constant_state_actor
        targets = torch.tensor([-.9,.7,-.6])
        actor = constant_state_actor(targets,8)
        states = torch.arange(3).repeat_interleave(11)
        z = torch.linspace(-3,3,len(states))
        torch.testing.assert_close(actor(states,z),targets[states],atol=2e-7,rtol=0)


if __name__ == '__main__':
    unittest.main()

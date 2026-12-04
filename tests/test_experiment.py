from dataclasses import replace
import unittest

import numpy as np
import torch

import config as cfg
from src.bc_flow import VelocityField, flow_matching_loss, sample_flow
from src.critic import draw_fourier_coefficients, make_critic
from src.dataset import generate_behavior_data
from src.environment import BAD_CENTERS, q_star
from src.fql import OneStepActor, teacher_batches, train_actor
from src.ifql import build_candidates, select_best
from src.evaluation import bootstrap


class ExperimentTests(unittest.TestCase):
    def test_environment(self):
        s, a = generate_behavior_data(0)
        np.testing.assert_array_equal(np.bincount(s), [1000]*3)
        np.testing.assert_array_equal(a, generate_behavior_data(0)[1])
        self.assertTrue(np.all(np.abs(a) <= 2))
        x = torch.tensor(-.9, dtype=torch.float64, requires_grad=True)
        y = q_star(torch.arange(2), x)
        torch.testing.assert_close(y, torch.tensor([1., .5], dtype=x.dtype))
        self.assertTrue(torch.autograd.grad(y.sum(), x)[0].isfinite())

    def test_flow_targets_and_euler(self):
        s = torch.tensor([0])
        def velocity(states, t, x):
            torch.testing.assert_close(x, torch.tensor([.05]))
            return torch.full_like(x, -1.2)
        torch.testing.assert_close(flow_matching_loss(velocity, s, torch.tensor([-.85]),
                                                       torch.tensor([.65]), torch.tensor([.4])),
                                   torch.tensor(.09))
        calls = []
        def constant(states, t, x):
            calls.append(t.item())
            return torch.ones_like(x)
        torch.testing.assert_close(sample_flow(constant, s, torch.tensor([1.8])), torch.tensor([2.]))
        np.testing.assert_allclose(calls, np.arange(20)/20)

    def test_critic_gradients_and_fixed_draws(self):
        coeff = draw_fourier_coefficients(np.random.default_rng(19))
        np.testing.assert_array_equal(coeff, draw_fourier_coefficients(np.random.default_rng(19)))
        x = torch.tensor(BAD_CENTERS, dtype=torch.float64, requires_grad=True)
        s = torch.arange(3)
        y = q_star(s, x)
        for family in ("local", "smooth"):
            torch.testing.assert_close(make_critic(family, 0, coeff)(s, x), y)
            score = make_critic(family, .6, coeff)
            grad, = torch.autograd.grad(score(s, x).sum(), x)
            fd = (score(s, x + 1e-6) - score(s, x - 1e-6)) / 2e-6
            torch.testing.assert_close(grad, fd, atol=1e-7, rtol=1e-7)
        bump = make_critic("local", .6)
        torch.testing.assert_close(bump(s, x) - y, torch.full_like(x, .6))
        torch.testing.assert_close(bump(s, x + cfg.WIDTH)-q_star(s, x+cfg.WIDTH),
                                  torch.full_like(x, .6*np.exp(-.5)))
        rng = np.random.default_rng(3)
        phases = rng.normal(size=(6000, cfg.FEATURES)) * (.41/cfg.LENGTH)
        noise = (rng.normal(size=phases.shape)*np.cos(phases)
                 +rng.normal(size=phases.shape)*np.sin(phases)).sum(1)/np.sqrt(cfg.FEATURES)
        self.assertLess(abs(noise.mean()), .04)
        self.assertLess(abs(noise.std()-1), .04)

    def test_best_and_gradient_chain(self):
        values = torch.tensor([[[1., .5, .2]]])
        idx, chosen, oracle = select_best(values, values)
        self.assertEqual(idx.item(), 0)
        torch.testing.assert_close(chosen, oracle)
        idx, chosen, oracle = select_best(torch.tensor([[[0., 1., 1.]]]), values)
        self.assertEqual(idx.item(), 1)
        self.assertEqual((oracle-chosen).item(), .5)
        torch.manual_seed(9)
        actor = OneStepActor(8)
        states = torch.arange(3)
        actions = actor(states, torch.zeros(3))
        coeff = draw_fourier_coefficients(np.random.default_rng(9))
        (-make_critic("smooth", .6, coeff)(states, actions).mean()).backward()
        self.assertTrue(all(p.grad is not None for p in actor.parameters()))
        self.assertGreater(actor.model[-1].bias.grad.abs().item(), 0)
        self.assertTrue((actions.abs() <= 2).all())

    def test_shared_training_inputs(self):
        torch.manual_seed(11)
        settings = replace(cfg.Training(), batch=8, hidden=8)
        teacher = VelocityField(settings.hidden).eval().requires_grad_(False)
        starting_teacher = {k: v.clone() for k, v in teacher.state_dict().items()}
        actor = OneStepActor(settings.hidden)
        starting_actor = {k: v.clone() for k, v in actor.state_dict().items()}
        batches = teacher_batches(teacher, 3, settings, torch.Generator().manual_seed(32))
        left, _ = train_actor(actor, batches, settings, q_star)
        right, _ = train_actor(actor, batches, settings, q_star)
        for k, v in starting_teacher.items():
            torch.testing.assert_close(v, teacher.state_dict()[k], atol=0, rtol=0)
        for k, v in starting_actor.items():
            torch.testing.assert_close(v, actor.state_dict()[k], atol=0, rtol=0)
            torch.testing.assert_close(left.state_dict()[k], right.state_dict()[k], atol=0, rtol=0)
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))
        z = torch.randn(3, 8, cfg.N_MAX)
        a128, q128 = build_candidates(teacher, z, settings.euler)
        a32, q32 = build_candidates(teacher, z[..., :cfg.N_MAIN], settings.euler)
        torch.testing.assert_close(a32, a128[..., :cfg.N_MAIN], atol=1e-6, rtol=0)
        torch.testing.assert_close(q32, q128[..., :cfg.N_MAIN], atol=1e-6, rtol=0)

    def test_bootstrap(self):
        mean, interval = bootstrap([1., 3.], np.array([[0, 0], [1, 1], [0, 1]]))
        self.assertEqual(mean, 2)
        np.testing.assert_allclose(interval, [1.05, 2.95])


if __name__ == "__main__":
    unittest.main()

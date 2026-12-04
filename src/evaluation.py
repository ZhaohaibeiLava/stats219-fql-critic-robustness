"""True return, mode fidelity and actor mechanism measurements."""
import numpy as np
import torch

from config import GRAD_EPS, MODE_RADIUS
from src.environment import BAD_CENTERS, GOOD_CENTERS, q_star


@torch.no_grad()
def evaluate_actor(actor, states, z):
    actions = actor(states.expand_as(z).flatten(), z.flatten()).reshape_as(z)
    return actions, q_star(states, actions)


def mode_mass(actions):
    actions = np.asarray(actions)
    return np.stack([(np.abs(actions - np.asarray(centers)[:, None]) <= MODE_RADIUS).mean(1)
                     for centers in (GOOD_CENTERS, BAD_CENTERS)], axis=1)


def actor_diagnostics(states, teacher, a_zero, a_current, score):
    anchor = a_zero.detach().requires_grad_(True)
    grad, = torch.autograd.grad(score(states, anchor).sum(), anchor)
    truth, = torch.autograd.grad(q_star(states, anchor).sum(), anchor)
    valid = (grad.abs() > GRAD_EPS) & (truth.abs() > GRAD_EPS)
    return dict(displacement=a_current-a_zero, teacher_offset=a_current-teacher,
                grad_true=truth, grad_score=grad, grad_error=(grad-truth).abs(),
                grad_valid=valid, grad_agree=(grad.sign()==truth.sign()) & valid)


def bootstrap(values, draws):
    values = np.asarray(values, dtype=np.float64)
    return values.mean(axis=0), np.quantile(values[draws].mean(axis=1), [.025, .975], axis=0)

"""Fixed differentiable critics."""
import numpy as np
import torch

from config import FEATURES, LENGTH, WIDTH
from src.environment import BAD_CENTERS, NUM_STATES, q_star


def draw_fourier_coefficients(rng, *, length_scale=LENGTH, n_features=FEATURES):
    u, v, omega = rng.normal(size=(3, NUM_STATES, n_features))
    return np.stack((u, v, omega / length_scale))


def make_critic(family, strength, coefficients=None, *, frequency_scale=1):
    if strength == 0:
        return q_star
    if family == "local":
        def score(states, actions):
            ids = torch.as_tensor(states, device=actions.device)
            center = actions.new_tensor(BAD_CENTERS)[ids]
            return q_star(ids, actions) + strength * torch.exp(-.5 * ((actions-center)/WIDTH).square())
        return score
    if family != "smooth" or coefficients is None:
        raise ValueError("Smooth critic requires fixed coefficients")
    def score(states, actions):
        ids, actions = torch.broadcast_tensors(torch.as_tensor(states, device=actions.device), actions)
        u, v, omega = actions.new_tensor(coefficients)[:, ids]
        phase = actions[..., None] * omega * frequency_scale
        noise = (u * phase.cos() + v * phase.sin()).sum(-1) / u.shape[-1] ** .5
        return q_star(ids, actions) + strength * noise
    return score

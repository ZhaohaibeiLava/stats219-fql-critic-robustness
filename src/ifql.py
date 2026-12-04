"""Fixed candidate generation and selection."""
import torch

from src.bc_flow import sample_flow
from src.environment import q_star


def build_candidates(flow, z, steps):
    states = torch.arange(z.shape[0])[:, None, None]
    actions = torch.cat([sample_flow(flow, states, block, steps=steps)
                         for block in z.split(64, dim=1)], dim=1)
    return actions, q_star(states, actions)


def select_best(scores, true_values):
    winner = scores.argmax(dim=-1)
    chosen = true_values.gather(-1, winner[..., None]).squeeze(-1)
    return winner, chosen, true_values.max(dim=-1).values

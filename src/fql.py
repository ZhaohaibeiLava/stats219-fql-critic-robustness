"""One-step distillation and differentiable Q guidance."""
from copy import deepcopy

import torch
from torch import nn

from src.bc_flow import network, sample_flow
from src.environment import ACTION_HIGH, NUM_STATES, encode_states


class OneStepActor(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.model = network(4, hidden)

    def forward(self, states, z):
        return ACTION_HIGH * self.model(torch.cat((encode_states(states, dtype=z.dtype),
                                                  z[:, None]), dim=1)).squeeze(-1).tanh()


def teacher_batches(flow, steps, config, rng):
    shape = (steps, config.batch)
    states = torch.randint(NUM_STATES, shape, generator=rng)
    z = torch.randn(shape, generator=rng)
    targets = torch.cat([sample_flow(flow, s, n, steps=config.euler)
                         for s, n in zip(states.split(64), z.split(64))])
    return states, z, targets


def train_actor(actor, batches, config, score=None, alpha=1.):
    actor = deepcopy(actor).train()
    optimizer = torch.optim.Adam(actor.parameters(), lr=config.lr)
    history = []
    for states, z, teacher in zip(*batches):
        a = actor(states, z)
        loss = alpha * (a - teacher).square()
        if score is not None:
            loss = loss - score(states, a)
        loss = loss.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    if not torch.tensor(history).isfinite().all():
        raise ValueError("Nonfinite actor loss")
    return actor.eval(), history

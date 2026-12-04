"""Conditional flow matching and deterministic Euler sampling."""
import torch
from torch import nn

from config import Training
from src.environment import ACTION_HIGH, ACTION_LOW, encode_states


def network(inputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))


class VelocityField(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.model = network(5, hidden)

    def forward(self, states, t, x):
        return self.model(torch.cat((encode_states(states, dtype=x.dtype),
                                     t[:, None], x[:, None]), dim=1)).squeeze(-1)


def flow_matching_loss(flow, states, actions, z, t):
    x = (1 - t) * z + t * actions
    return (flow(states, t, x) - (actions - z)).square().mean()


def train_flow(data, config, rng):
    states, actions = map(torch.as_tensor, data)
    actions = actions.float()
    flow = VelocityField(config.hidden)
    optimizer = torch.optim.Adam(flow.parameters(), lr=config.lr)
    history = []
    for _ in range(config.flow_steps):
        idx = torch.randint(len(states), (config.batch,), generator=rng)
        z = torch.randn(config.batch, generator=rng)
        t = torch.rand(config.batch, generator=rng)
        loss = flow_matching_loss(flow, states[idx], actions[idx], z, t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    if not torch.tensor(history).isfinite().all():
        raise ValueError("Nonfinite flow loss")
    return flow.eval().requires_grad_(False), history


@torch.no_grad()
def sample_flow(flow, states, z, *, steps=Training.euler):
    states = states.expand_as(z).reshape(-1)
    x = z.flatten()
    for k in range(steps):
        x = x + flow(states, torch.full_like(x, k / steps), x) / steps
    return x.clamp(ACTION_LOW, ACTION_HIGH).reshape(z.shape)

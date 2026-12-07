"""Paired actor trajectories with a single optimizer across checkpoints."""
from copy import deepcopy

import torch

from src.fql import teacher_batches


def paired_training_batches(flow, original_steps, total_steps, training, generator):
    """Preserve the original states-then-noise RNG call layout before extending.

    Generating one larger batch tensor would move the noise RNG offset and
    silently alter the original prefix. Two calls preserve it exactly.
    """
    if total_steps < original_steps:
        raise ValueError("Total budget must include the original prefix")
    prefix = teacher_batches(flow, original_steps, training, generator)
    if total_steps == original_steps:
        return prefix
    tail = teacher_batches(flow, total_steps-original_steps, training, generator)
    return tuple(torch.cat((first, later)) for first, later in zip(prefix, tail))


def train_trajectory(initial, batches, training, score, alpha, checkpoints, callback):
    """Use the original actor loss and Adam defaults, without checkpoint resets.

    callback(step, actor, optimizer, history) may evaluate/save a checkpoint but
    must not update the actor or consume the paired batch generator.
    """
    checkpoints = tuple(sorted(set(checkpoints)))
    total_steps = len(batches[0])
    if not checkpoints or checkpoints[0] < 0 or checkpoints[-1] != total_steps:
        raise ValueError("The final checkpoint must equal the prepared trajectory length")
    actor = deepcopy(initial).train()
    optimizer = torch.optim.Adam(actor.parameters(), lr=training.lr)
    history = []
    if 0 in checkpoints:
        callback(0, actor, optimizer, history)
    for step, (states, z, teacher) in enumerate(zip(*batches), 1):
        actor.train()
        action = actor(states, z)
        loss = alpha*(action-teacher).square()
        loss = loss-score(states, action)
        loss = loss.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if step in checkpoints:
            callback(step, actor, optimizer, history)
    if not torch.tensor(history).isfinite().all():
        raise ValueError("Nonfinite training loss")
    return actor.eval(), history

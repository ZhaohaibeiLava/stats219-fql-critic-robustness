"""One-step continuous-action environment for the STATS 219 experiment."""

import numpy as np
import torch


ACTION_LOW, ACTION_HIGH = -2.0, 2.0
GOOD_CENTERS = (-0.9, 0.9, -0.6)
BAD_CENTERS = (0.9, -0.9, 0.7)
NUM_STATES = len(GOOD_CENTERS)


def q_star(state: int | torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Return the deterministic reward, after which the episode ends.

    States are integer IDs 0, 1, 2. State and action shapes must broadcast.
    For action batches shaped (3, groups, candidates), use state IDs shaped
    (3, 1, 1). Actions are floating-point tensors in [-2, 2].
    """
    state = torch.as_tensor(state, device=action.device)
    indices = state.reshape(-1)
    good = action.new_tensor(GOOD_CENTERS).index_select(0, indices).reshape(state.shape)
    bad = action.new_tensor(BAD_CENTERS).index_select(0, indices).reshape(state.shape)
    good_peak = torch.exp(-0.5 * ((action - good) / 0.20).square())
    bad_peak = torch.exp(-0.5 * ((action - bad) / 0.25).square())
    return 0.10 + 0.90 * good_peak + 0.40 * bad_peak


def sample_state(rng: np.random.Generator) -> int:
    """Draw the initial state of a new episode uniformly."""
    return int(rng.integers(NUM_STATES))


def encode_states(ids, *, dtype):
    return torch.nn.functional.one_hot(ids, NUM_STATES).to(dtype)

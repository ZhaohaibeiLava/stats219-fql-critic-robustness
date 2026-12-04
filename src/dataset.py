import numpy as np

from src.environment import ACTION_LOW, ACTION_HIGH, GOOD_CENTERS, BAD_CENTERS, NUM_STATES

SAMPLES_PER_STATE = 1_000
BEHAVIOR_WEIGHTS = (0.40, 0.56, 0.04)
BEHAVIOR_STD = 0.20


def _truncated_normal(
    rng: np.random.Generator, center: float, count: int
) -> np.ndarray:
    actions = rng.normal(center, BEHAVIOR_STD, size=count)
    outside = (actions < ACTION_LOW) | (actions > ACTION_HIGH)
    while outside.any():
        actions[outside] = rng.normal(center, BEHAVIOR_STD, size=outside.sum())
        outside = (actions < ACTION_LOW) | (actions > ACTION_HIGH)
    return actions


def generate_behavior_data(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return parallel (state, action) arrays in state order for BC training.

    Each state has 1,000 actions. Mixture membership is drawn independently
    for each action, so the realized component counts vary by seed.
    """
    rng = np.random.default_rng(seed)
    states = np.repeat(np.arange(NUM_STATES, dtype=np.int64), SAMPLES_PER_STATE)
    actions = np.empty((NUM_STATES, SAMPLES_PER_STATE), dtype=np.float64)
    for state, (good, bad) in enumerate(zip(GOOD_CENTERS, BAD_CENTERS)):
        components = rng.choice(3, size=SAMPLES_PER_STATE, p=BEHAVIOR_WEIGHTS)
        for component, center in enumerate((good, bad)):
            selected = components == component
            actions[state, selected] = _truncated_normal(rng, center, selected.sum())
        uniform = components == 2
        actions[state, uniform] = rng.uniform(ACTION_LOW, ACTION_HIGH, size=uniform.sum())
    return states, actions.ravel()

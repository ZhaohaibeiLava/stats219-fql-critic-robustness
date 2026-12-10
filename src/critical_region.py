"""Geometry-controlled bandits and a center-pair prediction, not a student law."""
from dataclasses import dataclass

import numpy as np
import torch

from src.environment import ACTION_HIGH, ACTION_LOW, GOOD_CENTERS, BAD_CENTERS
from src.dataset import BEHAVIOR_STD, BEHAVIOR_WEIGHTS, SAMPLES_PER_STATE


@dataclass(frozen=True)
class Geometry:
    scale: float = 1.

    @property
    def centers(self):
        good, bad = np.asarray(GOOD_CENTERS), np.asarray(BAD_CENTERS)
        if self.scale == 1:
            return good, bad
        midpoint = (good + bad) / 2
        return midpoint + self.scale * (good-midpoint), midpoint + self.scale * (bad-midpoint)

    def truth(self, actions):
        actions = np.asarray(actions, dtype=np.float64)
        shape = (3,) + (1,) * (actions.ndim-1)
        good, bad = (v.reshape(shape) for v in self.centers)
        return .1 + .9*np.exp(-.5*((actions-good)/.20)**2) + .4*np.exp(-.5*((actions-bad)/.25)**2)

    def bump(self, actions):
        actions = np.asarray(actions, dtype=np.float64)
        bad = self.centers[1].reshape((3,) + (1,) * (actions.ndim-1))
        return np.exp(-.5*((actions-bad)/.06)**2)

    def score(self, delta):
        return lambda actions: self.truth(actions) + delta*self.bump(actions)

    def torch_score(self, delta):
        def evaluate(states, actions):
            states = torch.as_tensor(states, device=actions.device)
            good, bad = (actions.new_tensor(v)[states] for v in self.centers)
            return (.1 + .9*torch.exp(-.5*((actions-good)/.20).square())
                    + .4*torch.exp(-.5*((actions-bad)/.25).square())
                    + delta*torch.exp(-.5*((actions-bad)/.06).square()))
        return evaluate

    def modes(self, actions):
        actions = np.asarray(actions)
        shape = (3,) + (1,) * (actions.ndim-1)
        good, bad = (v.reshape(shape) for v in self.centers)
        return np.where(np.abs(actions-good) <= .3, 0,
                        np.where(np.abs(actions-bad) <= .3, 1, 2))

    def center_threshold(self, teacher, alpha):
        """Exact threshold for the TWO CENTER scores, approximate for extraction."""
        teacher = np.asarray(teacher, dtype=np.float64)
        shape = (3,) + (1,) * (teacher.ndim-1)
        good, bad = (np.broadcast_to(v.reshape(shape), teacher.shape) for v in self.centers)
        numerator = self.truth(good)-self.truth(bad) + alpha*((bad-teacher)**2-(good-teacher)**2)
        return numerator / (self.bump(bad)-self.bump(good))


def behavior_data(seed, geometry):
    """Keep mixture weights/widths fixed while changing centers, including truncation."""
    rng = np.random.default_rng(seed)
    states = np.repeat(np.arange(3, dtype=np.int64), SAMPLES_PER_STATE)
    actions = np.empty((3, SAMPLES_PER_STATE), dtype=np.float64)
    for state, (good, bad) in enumerate(zip(*geometry.centers)):
        labels = rng.choice(3, size=SAMPLES_PER_STATE, p=BEHAVIOR_WEIGHTS)
        for label, center in enumerate((good, bad)):
            selected = labels == label
            samples = rng.normal(center, BEHAVIOR_STD, size=selected.sum())
            outside = (samples < ACTION_LOW) | (samples > ACTION_HIGH)
            while outside.any():
                samples[outside] = rng.normal(center, BEHAVIOR_STD, size=outside.sum())
                outside = (samples < ACTION_LOW) | (samples > ACTION_HIGH)
            actions[state, selected] = samples
        selected = labels == 2
        actions[state, selected] = rng.uniform(ACTION_LOW, ACTION_HIGH, size=selected.sum())
    return states, actions.ravel()


def safe_name(scale):
    return f'gap_{scale:g}'


def cell_name(alpha, delta):
    return f'a{alpha:g}_d{delta:g}'


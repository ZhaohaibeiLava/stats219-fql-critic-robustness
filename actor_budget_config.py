"""Frozen settings for the approved actor penalty/budget follow-up.

Separate from config.py to preserve the published v1 run's source fingerprint.
Shared environment, architecture, seed and numerical settings still use config.py.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ActorBudgetStudy:
    alphas: tuple = (0., 1.)
    checkpoints: tuple = (0, 300, 1200, 6000, 12000)
    long_conditions: tuple = (("local", 0.), ("local", .6), ("smooth", .3))
    baseline_steps: int = 1200
    reference_tie_tolerance: float = 1e-8

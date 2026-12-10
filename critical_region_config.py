"""Frozen critical-region design, separate from published configuration hashes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CriticalRegionStudy:
    gap_scales: tuple = (.75, 1., 1.25)
    alphas: tuple = (0., .01, .02, .03, .04, .06, .08, .10, .15, .30, 1.)
    deltas: tuple = (0., .4, .45, .5, .525, .55, .575, .6, .625, .65, .7, .8, 1.)
    student_alphas: tuple = (0., .02, .04, .08, 1.)
    student_deltas: tuple = (0., .55, .6, .7)
    student_steps: int = 1200
    candidate_count: int = 32
    prediction_margin: float = .02
    tie_tolerance: float = 1e-8


"""Frozen A/C mechanism follow-up; no monotonic critic-transform experiment B."""
from dataclasses import dataclass


@dataclass(frozen=True)
class MechanismStudy:
    scales: tuple = (.75,1.,1.25)
    seeds: tuple = tuple(range(1001,1021))
    groups: int = 256
    alphas: tuple = (0.,.04,1.)
    deltas: tuple = (0.,.6)
    checkpoints: tuple = (0,300,1200,6000,12000)
    pg_rates: tuple = (.001,.005)
    adam_rates: tuple = (.001,.01)
    access_scale: float = 1.
    access_delta: float = .6
    access_alpha: float = 0.


@dataclass(frozen=True)
class LearnedCriticStudy:
    seeds: tuple = tuple(range(1001,1011))
    counts: tuple = (100,1000)
    reward_noise: float = .1
    critic_steps: int = 6000
    critic_batch: int = 128
    critic_lr: float = .001
    hidden: int = 64
    alphas: tuple = (0.,1.)
    student_checkpoints: tuple = (0,1200,6000)
    pointwise_alpha: float = 0.
    pointwise_methods: tuple = (('pg',.005),('adam',.001))
    groups: int = 256
    numerical_tolerance: float = 1e-5
    max_coarse_grid: int = 262145


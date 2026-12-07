"""Experiment constants and training budgets."""
from dataclasses import dataclass

LOCAL = (0, .2, .4, .5, .6, .8, 1.)
SMOOTH = (0, .05, .10, .20, .30, .45, .60)
WIDTH = .06
LENGTH = .20
FEATURES = 64
N_MAIN = 32
N_MAX = 128
ALPHA = 1.
PILOT = tuple(range(101, 104))
FORMAL = tuple(range(1001, 1021))
REPRESENTATIVE = {"local": .6, "smooth": .30}
BOOTSTRAP_SEED = 2026
RESAMPLES = 10000
MODE_RADIUS = .30
GRAD_EPS = 1e-5
PILOT_MODE_TOL = .08

@dataclass(frozen=True)
class Training:
    flow_steps: int = 6000
    distill_steps: int = 2500
    guided_steps: int = 1200
    groups: int = 2000
    batch: int = 128
    hidden: int = 64
    lr: float = .001
    euler: int = 20


@dataclass(frozen=True)
class Extraction:
    """Numerical settings for the approved objective-matched extension."""
    objective_tolerance: float = 1e-6
    min_grid: int = 4097
    max_grid: int = 131073
    resolution_factor: int = 2

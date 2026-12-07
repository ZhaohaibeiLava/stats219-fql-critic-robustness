"""Objective-matched selection and a certified one-dimensional grid reference.

No neural training occurs here. All array operations use float64; score_fn
maps arrays of shape (state, action/group) to the same shape.
"""
import numpy as np

from config import FEATURES, WIDTH
from src.environment import ACTION_HIGH, ACTION_LOW


def regularized_best(actions, scores, teacher, alpha):
    actions, scores, teacher = map(lambda x: np.asarray(x, dtype=np.float64),
                                   (actions, scores, teacher))
    if alpha < 0 or actions.shape != scores.shape or actions.shape[:-1] != teacher.shape:
        raise ValueError("Invalid candidate shapes or negative penalty")
    objectives = scores - alpha * (actions - teacher[..., None]) ** 2
    winner = objectives.argmax(axis=-1)
    take = lambda x: np.take_along_axis(x, winner[..., None], axis=-1)[..., 0]
    return winner, take(actions), take(objectives)


def grid_winners(grid, scores, teacher, alpha):
    """Exact grid argmax for many paired targets, using an upper line hull.

    Sorted slopes are 2*alpha*grid; ties prefer the smaller grid index.
    """
    grid, scores, teacher = map(lambda x: np.asarray(x, dtype=np.float64),
                                (grid, scores, teacher))
    if grid.ndim != 1 or scores.shape != grid.shape or alpha < 0:
        raise ValueError("Expected one sorted grid and score vector")
    if not np.all(np.diff(grid) > 0):
        raise ValueError("Grid must be strictly increasing")
    if alpha == 0:
        return np.full(teacher.shape, int(scores.argmax()), dtype=np.int64)
    slopes = 2 * alpha * grid
    intercepts = scores - alpha * grid ** 2
    indices = np.empty(len(grid), dtype=np.int64)
    starts = np.empty(len(grid), dtype=np.float64)
    size = 0
    for j in range(len(grid)):
        crossing = -np.inf
        while size:
            previous = indices[size - 1]
            crossing = (intercepts[previous] - intercepts[j]) / (slopes[j] - slopes[previous])
            if crossing > starts[size - 1]:
                break
            size -= 1
        indices[size] = j
        starts[size] = crossing if size else -np.inf
        size += 1
    positions = np.searchsorted(starts[:size], teacher, side="left") - 1
    return indices[np.maximum(positions, 0)]


def curvature_bound(family, strength, alpha, coefficients=None, frequency_scale=1):
    """Uniform absolute second-derivative bound for each state's objective."""
    base = .9 / .20 ** 2 + .4 / .25 ** 2 + 2 * alpha
    if family == "local":
        return np.full(3, base + strength / WIDTH ** 2)
    if family != "smooth" or coefficients is None:
        raise ValueError("Missing smooth coefficients or unknown error family")
    u, v, frequencies = np.asarray(coefficients, dtype=np.float64)
    error = strength / np.sqrt(FEATURES) * (
        (np.abs(u) + np.abs(v)) * (frequencies * frequency_scale) ** 2).sum(axis=-1)
    return base + error


def choose_grid(bound, tolerance, min_grid=4097, max_grid=131073):
    if tolerance <= 0:
        raise ValueError("Objective tolerance must be positive")
    needed = (ACTION_HIGH - ACTION_LOW) * np.sqrt(np.max(bound) / (8 * tolerance))
    intervals = 1 << int(np.ceil(np.log2(max(needed, min_grid - 1))))
    if intervals + 1 > max_grid:
        raise ValueError("Required grid exceeds the configured numerical budget")
    return intervals + 1


def continuous_reference(score_fn, teacher, alpha, bound, grid_size, feasible=()):
    """Feasible maximizer with a uniform objective certificate M*h^2/8.

    The hull gives the exact grid winner. A parabolic refinement and explicitly
    supplied actions can only improve it. The certificate bounds the difference
    from the continuous optimum, not the true return at a near-tied optimum.
    """
    teacher = np.asarray(teacher, dtype=np.float64)
    grid = np.linspace(ACTION_LOW, ACTION_HIGH, grid_size)
    score_grid = np.asarray(score_fn(np.broadcast_to(grid, (teacher.shape[0], grid_size))))
    winner = np.stack([grid_winners(grid, score_grid[s], teacher[s], alpha)
                       for s in range(teacher.shape[0])])
    action = grid[winner]
    row = np.arange(teacher.shape[0])[:, None]
    objective = score_grid[row, winner] - alpha * (action - teacher) ** 2
    h = grid[1] - grid[0]
    left, right = np.maximum(winner - 1, 0), np.minimum(winner + 1, grid_size - 1)
    fleft = score_grid[row, left] - alpha * (grid[left] - teacher) ** 2
    fright = score_grid[row, right] - alpha * (grid[right] - teacher) ** 2
    denominator = fleft - 2 * objective + fright
    offset = np.divide(.5 * h * (fleft - fright), denominator,
                       out=np.zeros_like(objective), where=denominator < -1e-15)
    interior = (winner > 0) & (winner < grid_size - 1)
    refined = np.clip(action + np.where(interior, np.clip(offset, -h, h), 0),
                      ACTION_LOW, ACTION_HIGH)
    for proposed in (refined, teacher, *feasible):
        proposed = np.asarray(proposed, dtype=np.float64)
        if proposed.shape != teacher.shape or np.any(np.abs(proposed) > ACTION_HIGH + 1e-12):
            raise ValueError("Feasible action shape or bounds invalid")
        value = np.asarray(score_fn(proposed)) - alpha * (proposed - teacher) ** 2
        better = value > objective
        action = np.where(better, proposed, action)
        objective = np.maximum(objective, value)
    return dict(action=action, objective=objective,
                objective_bound=np.broadcast_to(np.asarray(bound)[:, None] * h ** 2 / 8,
                                                 teacher.shape).copy(), grid_size=grid_size)

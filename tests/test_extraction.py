import unittest

import numpy as np

from src.extraction import (choose_grid, continuous_reference, curvature_bound,
                            grid_winners, regularized_best)


class ExtractionTests(unittest.TestCase):
    def test_penalty_intervention_and_zero_penalty(self):
        actions = np.array([[[-.9, .9, .9], [.9, -.9, -.9]]])
        scores = np.array([[[1., 1.1, 1.1], [1.1, 1., 1.]]])
        teacher = actions[..., 0]
        winner, _, _ = regularized_best(actions, scores, teacher, 0)
        np.testing.assert_array_equal(winner, [[1, 0]])
        winner, chosen, objective = regularized_best(actions, scores, teacher, 1)
        np.testing.assert_array_equal(winner, [[0, 0]])
        np.testing.assert_array_equal(chosen, teacher)
        np.testing.assert_array_equal(objective, [[1., 1.1]])

    def test_hull_equals_exhaustive_search(self):
        rng = np.random.default_rng(7)
        grid = np.linspace(-2, 2, 201)
        teacher = rng.uniform(-2, 2, 113)
        for alpha in (0, .1, 1, 3):
            for _ in range(5):
                scores = rng.normal(size=len(grid))
                actual = grid_winners(grid, scores, teacher, alpha)
                brute = (scores[None] - alpha * (grid[None] - teacher[:, None]) ** 2).argmax(1)
                np.testing.assert_array_equal(actual, brute)
        np.testing.assert_array_equal(grid_winners(np.array([-1., 0., 1.]),
            np.zeros(3), np.array([-.5, .5]), 1), [0, 1])

    def test_reference_recovers_quadratic_optimum_and_dominates_actor(self):
        rng = np.random.default_rng(5)
        teacher = rng.uniform(-2, 2, (3, 19))
        beta = np.array([-.8, .4, 1.7])[:, None]
        gamma = np.array([.2, .7, .1])[:, None]
        score = lambda a: beta * a - gamma * a ** 2
        alpha = .3
        bound = 2 * (gamma[:, 0] + alpha)
        actor = rng.uniform(-2, 2, teacher.shape)
        result = continuous_reference(score, teacher, alpha, bound, 4097, [actor])
        optimum = np.clip((beta + 2 * alpha * teacher) / (2 * (gamma + alpha)), -2, 2)
        optimum_value = score(optimum) - alpha * (optimum - teacher) ** 2
        np.testing.assert_allclose(result['objective'], optimum_value, atol=5e-7, rtol=0)
        self.assertTrue(np.all(result['objective'] >= score(actor) - alpha * (actor - teacher) ** 2))
        self.assertTrue(np.all(optimum_value - result['objective'] <= result['objective_bound'] + 1e-12))

    def test_multimodal_reference_certificate_and_resolution(self):
        teacher = np.array([[-1.1, -.9, -.1, .6, .9, 1.2]] * 3)
        score = lambda a: np.exp(-((a + .9) / .2) ** 2 / 2) + 1.1 * np.exp(-((a - .9) / .06) ** 2 / 2)
        bound = np.full(3, 1 / .2 ** 2 + 1.1 / .06 ** 2 + 2)
        n = choose_grid(bound, 1e-6)
        coarse = continuous_reference(score, teacher, 1, bound, n)
        fine = continuous_reference(score, teacher, 1, bound, 2 * (n - 1) + 1)
        self.assertTrue(np.all(fine['objective'] - coarse['objective'] <= coarse['objective_bound'] + 1e-11))
        dense = np.linspace(-2, 2, 200001)
        truth = np.max(score(dense)[None] - (dense[None] - teacher[0, :, None]) ** 2, axis=1)
        self.assertTrue(np.all(truth - coarse['objective'][0] <= coarse['objective_bound'][0] + 1e-11))
        self.assertTrue(np.all(coarse['objective_bound'] <= 1e-6))

    def test_curvature_bounds_cover_analytic_second_derivatives(self):
        rng = np.random.default_rng(9)
        coefficients = rng.normal(size=(3, 3, 64))
        coefficients[2] /= .2
        a = np.linspace(-1.99, 1.99, 4001)
        for family in ('local', 'smooth'):
            bound = curvature_bound(family, .6, 1, coefficients)
            if family == 'local':
                x = (a - .9) / .06
                second = .6 / .06 ** 2 * (x ** 2 - 1) * np.exp(-x ** 2 / 2)
                self.assertLessEqual(np.max(np.abs(second)) + 2, bound.min())
            else:
                u, v, w = coefficients
                second = -.6 / 8 * ((u[:, None] * np.cos(w[:, None] * a[None, :, None]) +
                          v[:, None] * np.sin(w[:, None] * a[None, :, None])) * w[:, None] ** 2).sum(-1)
                self.assertTrue(np.all(np.max(np.abs(second), axis=1) + 2 <= bound))

    def test_paired_inference_preserves_shared_seed_variation(self):
        from scripts.analyze_extraction import summarize
        rows = []
        for seed in range(1001, 1021):
            for strength in (0, .6):
                for method, initial, extra in [('actor', .5, 0), ('ifql', .9, .2),
                                                ('regularized', .7, .1), ('reference', .75, .05)]:
                    for mode in ('all', 'good', 'bad', 'other'):
                        drop = (seed/10000 + extra) if strength else 0
                        rows.append(dict(seed=seed, family='local', strength=strength,
                            method=method, teacher_mode=mode, count=10,
                            true_return=initial-drop, objective=0, objective_gap=0,
                            penalty=0, good_mass=0, bad_mass=0, mode_switch=0))
        _, _, _, intervals = summarize(rows)
        result = next(r for r in intervals if r['family']=='local' and r['strength']==.6
                      and r['metric']=='ifql_minus_actor')
        np.testing.assert_allclose([result[k] for k in ('mean','lower','upper')], .2, atol=1e-15)


if __name__ == '__main__':
    unittest.main()

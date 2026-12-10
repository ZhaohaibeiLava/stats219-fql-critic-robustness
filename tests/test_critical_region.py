import unittest

import numpy as np
import torch

from src.critical_region import Geometry, behavior_data
from src.dataset import generate_behavior_data
from src.environment import q_star
from src.critic import make_critic
from src.extraction import choose_grid, continuous_reference, curvature_bound


class CriticalRegionTests(unittest.TestCase):
    def test_base_geometry_preserves_data_reward_and_gradients(self):
        geometry = Geometry()
        for seed in (7,1001):
            expected = generate_behavior_data(seed)
            actual = behavior_data(seed,geometry)
            for first,second in zip(expected,actual):
                np.testing.assert_array_equal(first,second)
        actions = torch.linspace(-2,2,57,dtype=torch.float64).repeat(3,1).requires_grad_(True)
        states = torch.arange(3)[:,None]
        for delta in (0.,.6):
            expected = make_critic('local',delta)(states,actions)
            actual = geometry.torch_score(delta)(states,actions)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            grad1, = torch.autograd.grad(actual.sum(),actions,retain_graph=True)
            grad2, = torch.autograd.grad(expected.sum(),actions)
            torch.testing.assert_close(grad1,grad2,rtol=0,atol=0)
            np.testing.assert_allclose(geometry.score(delta)(actions.detach().numpy()),
                                       actual.detach().numpy(),rtol=0,atol=3e-16)

    def test_center_threshold_is_exact_only_for_center_pair(self):
        rng = np.random.default_rng(5)
        for scale in (.75,1.,1.25):
            geometry = Geometry(scale)
            teacher = rng.uniform(-2,2,(3,29))
            good,bad = (np.broadcast_to(a[:,None],teacher.shape) for a in geometry.centers)
            for alpha in (0,.02,.04,.08,1):
                threshold = geometry.center_threshold(teacher,alpha)
                for delta in (.4,.6,1):
                    score = geometry.score(delta)
                    margin = score(bad)-alpha*(bad-teacher)**2-score(good)+alpha*(good-teacher)**2
                    identity = (delta-threshold)*(geometry.bump(bad)-geometry.bump(good))
                    np.testing.assert_allclose(margin,identity,atol=3e-15,rtol=0)

    def test_new_geometry_changes_distance_without_rescaling_widths(self):
        original = Geometry().centers
        for scale in (.75,1.25):
            geometry = Geometry(scale)
            good,bad = geometry.centers
            np.testing.assert_allclose(bad-good,scale*(original[1]-original[0]))
            np.testing.assert_allclose((good+bad)/2,(original[0]+original[1])/2)
            atcenter = geometry.bump(bad[:,None])
            atwidth = geometry.bump(bad[:,None]+.06)
            np.testing.assert_allclose(atwidth/atcenter,np.exp(-.5))
            thresholds = geometry.center_threshold(good[:,None],.04)
            np.testing.assert_allclose(thresholds[:,0],.5+.04*(bad-good)**2,atol=2e-4)

    def test_numeric_reference_dominates_proposals_in_new_geometries(self):
        teacher = np.array([[-1.,-.6,0.,.6,1.]]*3)
        for scale in (.75,1.25):
            geometry = Geometry(scale)
            bound = curvature_bound('local',.6,.04)
            n = choose_grid(bound,1e-6)
            result = continuous_reference(geometry.score(.6),teacher,.04,bound,n)
            grid = np.linspace(-2,2,100001)
            brute = (geometry.score(.6)(np.broadcast_to(grid,(3,len(grid))))[:,None,:]
                     -.04*(grid[None,None,:]-teacher[:,:,None])**2).max(-1)
            self.assertTrue(np.all(brute-result['objective'] <= result['objective_bound']+1e-12))

    def test_empirical_prediction_error_is_not_center_identity_check(self):
        from scripts.analyze_critical_region import action_rows
        geometry=Geometry()
        actions=np.broadcast_to(geometry.centers[0][:,None],(3,40))
        objective=geometry.score(.6)(actions)
        manifest={'seeds':list(range(1001,1021)),'training':{'groups':2},
                  'study':{'prediction_margin':.02}}
        rows=action_rows(geometry,manifest,.04,.6,'student',actions,actions,objective)
        first=next(r for r in rows if r['state']==0 and r['seed']==1001 and r['teacher_mode']=='good')
        third=next(r for r in rows if r['state']==2 and r['seed']==1001 and r['teacher_mode']=='good')
        self.assertEqual(first['disagreement'],0.)
        self.assertEqual(third['disagreement'],1.)
        self.assertEqual(third['bad_rate'],0.)
        self.assertEqual(third['center_pred_bad'],1.)

    def test_penalty_contrasts_pair_seeds_and_average_states_equally(self):
        from scripts.analyze_critical_region import make_contrasts
        rows=[]
        seeds=list(range(1001,1021))
        for seed in seeds:
            for method in ('ranking','reference','student'):
                for mode in ('all','good','bad'):
                    for alpha in (0.,.02,.04,.08,1.):
                        for delta in (0.,.6):
                            for state in range(3):
                                value=seed/10000+state/100+alpha*.1-(.2-alpha*.05 if delta else 0)
                                rows.append(dict(seed=seed,scale=1.,alpha=alpha,delta=delta,
                                    method=method,state=state,teacher_mode=mode,true_return=value,
                                    bad_rate=(.4-alpha*.1 if delta else .3)))
        _,intervals=make_contrasts(rows,{'seeds':seeds,'study':{'gap_scales':[1.]}})
        for row in intervals:
            expected=row['alpha']*{'return_effect':.15,'bad_rate_effect':-.1,'drop_benefit':.05}[row['metric']]
            np.testing.assert_allclose([row[k] for k in ('mean','lower','upper')],expected,atol=3e-16,rtol=0)


if __name__ == '__main__':
    unittest.main()

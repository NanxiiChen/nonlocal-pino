"""Independent-cohort identity and reference/metric acceptance regressions."""

import unittest
import numpy as np

from docs.tasks.spinodal_unseen64_fem import identity,norm,reference_checks,statistics


class UnseenFEMTests(unittest.TestCase):
    def test_geometry_identity_includes_permuted_holes(self):
        holes=np.array([[.2,.3,.04],[.7,.6,.08]])
        self.assertEqual(identity(holes),identity(holes[::-1]))
        changed=holes.copy();changed[0,2]+=.001
        self.assertNotEqual(identity(holes),identity(changed))

    def test_pooled_norm_is_not_average_of_time_norms(self):
        candidate=np.array([[1.,2.],[3.,4.]])
        reference=np.array([[2.,1.],[3.,5.]])
        score=norm(candidate,reference,np.array([.2,.8]))
        self.assertAlmostEqual(score['pooled'],np.sqrt(1.8/23.4),places=14)
        self.assertGreater(abs(score['pooled']-np.mean(score['by_time'])),.01)

    def test_initial_chemical_potential_does_not_enter_positive_time_gate(self):
        fine=dict(phi=np.ones((5,2)),mu=np.ones((5,2)),mass=np.ones(5),energy=np.arange(5.,0.,-1.))
        coarse={key:value.copy() for key,value in fine.items()}
        coarse['mu'][0]=1e9
        checks=reference_checks(coarse,fine,fine,np.array([.2,.8]))
        self.assertEqual(checks['space_chemical_positive'],0.)
        self.assertEqual(checks['mass_drift'],0.)
        self.assertEqual(checks['energy_increase'],0.)

    def test_all64_geometry_statistics_and_no_partial_cohort(self):
        settings=dict(bootstrap_seed=20261129,bootstrap_replicates=20000,quantile_method='linear')
        values=np.array([.04]*20+[.06]*44)
        score=statistics(values,settings)
        self.assertEqual(score['below_five'],20)
        self.assertAlmostEqual(score['mean'],.05375)
        self.assertEqual(score['p95'],.06)
        self.assertEqual(score['median'],.06)
        with self.assertRaisesRegex(ValueError,'All64'):
            statistics(values[:-1],settings)


if __name__=='__main__':
    unittest.main()

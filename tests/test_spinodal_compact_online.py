"""Compact rolling inputs must replace every geometry-dependent metric."""

import unittest

import numpy as np
from ml_collections import ConfigDict

from docs.tasks.spinodal_compact_online import compact_input
from docs.tasks.spinodal_jvp_train import MetricPool


class CompactOnlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from examples.confined_ch2d.configs.train_operator_compare_nonlocal import get_config
        cls.config=get_config()
        cls.config.train.seed=42
        cls.config.operator.compact_graph=ConfigDict(dict(kind="cartesian",spacing=.024,delta=.032,order=32))
        cls.config.operator.online.max_points=1536
        cls.config.operator.online.max_neighbors=16
        cls.first,cls.record=compact_input(cls.config.to_dict(),9000)

    def test_stateless_graph_and_physics(self):
        second,record=compact_input(self.config.to_dict(),9000)
        self.assertEqual(record["holes"],self.record["holes"])
        for key in self.first:
            np.testing.assert_array_equal(self.first[key],second[key])
        self.assertEqual(record["pde_solves"],0)
        self.assertEqual(record["fem_solves"],0)
        self.assertLess(max(record["graph_checks"].values()),1e-8)

    def test_replacement_invalidates_only_changed_factor(self):
        pool=MetricPool([{},{}],self.config.physical.to_dict(),1)
        pool.factors={0:object(),1:object()}
        kept=pool.factors[1]
        updates={key:value[None] for key,value in self.first.items()}
        try:
            pool.install(np.array([0]),updates)
            self.assertNotIn(0,pool.factors)
            self.assertIs(pool.factors[1],kept)
            n=self.record["nodes"]
            self.assertEqual(len(pool.cases[0]["volumes"]),n)
            metric=pool.metric(0)
            probes=np.column_stack((np.ones(n),np.sin(np.arange(n)*.7)))
            self.assertTrue(np.isfinite(metric.apply(probes)).all())
            np.testing.assert_allclose(metric.apply(probes[:,0:1]),probes[:,0:1],rtol=0,atol=1e-9)
        finally:
            pool.close()

    def test_graph_switch_keeps_geometry_and_physical_area(self):
        config=ConfigDict(self.config.to_dict())
        config.operator.compact_graph.spacing=.012
        config.operator.compact_graph.delta=.016
        config.operator.online.max_points=4608
        fine,record=compact_input(config.to_dict(),9000)
        self.assertEqual(record["holes"],self.record["holes"])
        self.assertGreater(record["nodes"],self.record["nodes"])
        np.testing.assert_allclose(fine["volumes"].sum(),self.first["volumes"].sum(),rtol=0,atol=1e-8)
        np.testing.assert_array_equal(fine["condition"],self.first["condition"])


if __name__=="__main__":
    unittest.main()

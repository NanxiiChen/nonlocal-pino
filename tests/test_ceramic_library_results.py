"""Guard the common recipe and full64case final-field metric."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.ceramic_library_results import check_execution, check_metric_reduction, collect, endpoint, library_counts, recipe


def write(path, value):
    path.write_text(json.dumps(value))


class CeramicResultTests(unittest.TestCase):
    def test_device_change_does_not_allow_precision_or_version_changes(self):
        expected = dict(devices=[dict(id=0, platform='gpu', kind='4080')],
                        versions=dict(jax='same'), effective_jax=dict(enable_x64=False))
        actual = copy.deepcopy(expected); actual['devices'][0]['kind'] = '4090'
        with self.assertRaisesRegex(ValueError, 'Execution settings'):
            check_execution(actual, expected)
        self.assertTrue(check_execution(actual, expected, allow_device_change=True)['device_changed'])
        actual['effective_jax']['enable_x64'] = True
        with self.assertRaisesRegex(ValueError, 'Execution settings'):
            check_execution(actual, expected, allow_device_change=True)
    def test_reduction_roundoff_is_distinct_from_changed_metrics(self):
        original = np.array([[.03392948691417719, .041383]])
        recomputed = original.copy(); recomputed[0, 0] = .0339294869141772
        check_metric_reduction(recomputed, original)
        with self.assertRaises(AssertionError):
            check_metric_reduction(original*1.000001, original)
        with self.assertRaises(ValueError):
            check_metric_reduction(original.ravel(), original)
        with self.assertRaises(AssertionError):
            check_metric_reduction([[float('nan'), .041383]], original)

    def test_only_declared_nested_counts_are_allowed(self):
        def configs(counts):
            return [dict(operator=dict(geometry_count=n)) for n in counts]
        for counts in ((64, 128, 256, 512), (32, 64, 128, 256, 512)):
            self.assertEqual(library_counts(configs(counts)), counts)
        for counts in ((32, 128, 256, 512), (64, 128, 512, 256), (32, 64, 128, 256, 1024)):
            with self.assertRaisesRegex(ValueError, 'Fixed-library counts'):
                library_counts(configs(counts))
        for counts in ((64, 128, 256), (32, 64, 128, 256)):
            with self.assertRaisesRegex(ValueError, 'Fixed-library counts'):
                library_counts(configs(counts))
            self.assertEqual(library_counts(configs(counts), omit512=True), counts)
        with self.assertRaisesRegex(ValueError, 'Fixed-library counts'):
            library_counts(configs((64, 128, 256, 512)), omit512=True)

    def test_recipe_removes_only_library_parameters(self):
        base = dict(operator=dict(geometry_count=64, geometry_sampling='fixed_library', condition_batch=4),
                    loss=dict(ac_scale=1.), train=dict(iterations=20000))
        other = copy.deepcopy(base); other['operator']['geometry_count'] = 512
        self.assertEqual(recipe(base), recipe(other))
        other['operator'].pop('geometry_sampling')
        self.assertEqual(recipe(base), recipe(other))
        other['loss']['ac_scale'] = 2.
        self.assertNotEqual(recipe(base), recipe(other))
        other['loss']['ac_scale'] = 1.; other['train']['iterations'] = 15000
        self.assertNotEqual(recipe(base), recipe(other))
        self.assertEqual(base['operator']['geometry_count'], 64)
        with self.assertRaisesRegex(ValueError, 'Exactly64'):
            collect([], Path('/does-not-exist'))

    def test_endpoint_uses_complete_space_time_fields_and_rejects_partial_monitor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); run = root/'run'; ref = root/'ref'
            run.mkdir(); ref.mkdir()
            config = dict(train=dict(iterations=2), log=dict(eval_every=1),
                monitor=dict(expected_conditions=64, metric='equal_point_space_time'),
                operator=dict(geometry_count=64, geometry_sampling='fixed_library'))
            write(run/'config.json', config)
            write(run/'runtime.json', dict(cold_initialization=True, training_uses_reference_targets=False,
                                          seed=42, reference=str(ref)))
            write(run/'summary.json', dict(steps=2, heldout_count=64))
            write(run/'online_validation.json', dict(status='passed', updates=2, evaluation_overlap=0,
                future_training_fields=0, installed_spatial_refreshes=4, installed_new_geometries=0,
                distinct_sampled_geometries=64))
            for name in ('model_final.eqx', 'model_000002.eqx'):
                (run/name).write_bytes(b'final weight fixture')
            write(ref/'manifest.json', dict(cases=[dict(file=f'{i}.npz') for i in range(64)]))
            points = np.array([[0., 0.], [1., 1.]])
            target = np.array([[[1., 2.], [1., 2.]], [[3., 4.], [3., 4.]]])
            pred = target.copy(); pred[0, :, 0] += 1.; pred[1, :, 1] += .5
            expected = np.array([np.sqrt(2/20), np.sqrt(.5/40)])
            record = dict(equal_phi=expected[0], equal_c=expected[1])
            for i in range(64):
                np.savez(ref/f'{i}.npz', fields=target, points=points, times=[0., 1.])
                np.savez(run/f'prediction_{i:03d}.npz', prediction=pred, points=points, times=[0., 1.])
            rows = [dict(step=i, conditions=[record]*64) for i in range(3)]
            (run/'metrics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            result = endpoint(run)
            np.testing.assert_allclose(result['channel_means'], expected, rtol=1e-14)
            self.assertAlmostEqual(result['mean'], expected.mean())
            rows[1]['conditions'] = rows[1]['conditions'][:4]
            (run/'metrics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            with self.assertRaisesRegex(ValueError, 'full-cohort'):
                endpoint(run)


if __name__ == '__main__':
    unittest.main()

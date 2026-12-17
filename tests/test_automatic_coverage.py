"""The pruned metric must equal exhaustive SINGLE-path distance evaluation."""
import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('automatic_coverage', ROOT / 'analyze_automatic_coverage.py')
coverage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coverage)


def proposal(points, name='one', status='review'):
    return dict(segment_id=name, status=status, full_points=np.asarray(points, float).tolist())


class AutomaticCoverageTests(unittest.TestCase):
    def brute(self, reference, prepared, tol=5.):
        samples, weights = coverage._sample(coverage._polyline(reference), 1.)
        return max((float(np.dot(coverage._project(samples, p['xy'])[0] <= tol, weights) / weights.sum())
                    for p in prepared), default=0.)

    def test_pruned_equals_exhaustive_random_curves(self):
        rng = np.random.default_rng(706)
        for _ in range(12):
            x = np.linspace(0, 60, 13)
            reference = np.c_[x, 4*np.sin(x/8)]
            proposals = [proposal(np.c_[x, 4*np.sin(x/8) + rng.normal(0, 5, len(x))], f'p{i}') for i in range(9)]
            proposals += [proposal([[300, 300], [400, 400]], 'distant')]
            prepared, _ = coverage.prepare_proposals(proposals)
            result = coverage.maximum_single_path_coverage(reference, prepared)
            self.assertAlmostEqual(result['maximum_single_path_coverage'], self.brute(reference, prepared), places=14)

    def test_fragments_are_never_unioned(self):
        reference = [[0., 0.], [100., 0.]]
        prepared, _ = coverage.prepare_proposals([proposal([[0., 0.], [50., 0.]], 'left'),
                                                   proposal([[50., 0.], [100., 0.]], 'right')])
        result = coverage.maximum_single_path_coverage(reference, prepared)
        self.assertLess(result['maximum_single_path_coverage'], .65)
        self.assertGreater(result['maximum_single_path_coverage'], .5)
        self.assertTrue(result['no_union_of_fragments'])

    def test_safe_pruning_and_source_immutability(self):
        predictions = [proposal([[0, 0], [100, 0]], 'good')]
        predictions += [proposal([[0, 30+i], [100, 30+i]], f'far{i}') for i in range(40)]
        original = copy.deepcopy(predictions)
        prepared, _ = coverage.prepare_proposals(predictions)
        result = coverage.maximum_single_path_coverage([[0, 0], [100, 0]], prepared)
        self.assertEqual(result['maximum_single_path_coverage'], 1.)
        self.assertEqual(result['n_exact_path_evaluations'], 1)
        self.assertEqual(predictions, original)

    def test_rejected_and_evaluation_crop_layers_are_not_used(self):
        prepared, excluded = coverage.prepare_proposals([proposal([[0, 0], [100, 0]], status='rejected')])
        self.assertEqual(coverage.maximum_single_path_coverage([[0, 0], [100, 0]], prepared)['maximum_single_path_coverage'], 0.)
        self.assertEqual(excluded['rejected'], 1)
        cropped = dict(proposal([[0, 0], [100, 0]]), flags=['evaluation_only_crop'])
        with self.assertRaisesRegex(ValueError, 'evaluation-only'):
            coverage.prepare_proposals([cropped])

    def test_paired_median_is_of_paired_differences_not_difference_of_medians(self):
        rows = []
        for ref, a, b in [(1, .1, .8), (2, .2, .3), (3, .9, .4)]:
            for method, value in [('automatic_extent_baseline', a), ('automatic_streamlines', b)]:
                rows.append(dict(image_id='field', reference_id=ref, study_split='held_out_field',
                                 method=method, maximum_single_path_coverage=value))
        paired, summaries = coverage.paired_summaries(rows)
        self.assertEqual(len(paired), 3)
        self.assertAlmostEqual(summaries[0]['median_paired_difference'], .1)
        self.assertNotAlmostEqual(summaries[0]['median_paired_difference'],
                                  summaries[0]['streamline_median'] - summaries[0]['baseline_median'])


if __name__ == '__main__':
    unittest.main()

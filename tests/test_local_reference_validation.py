"""Local-span validation must not be confused with full-fiber reconstruction."""
import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from local_reference_validation import compare_local_segments
from reference_matching import compare_references


def segment(points, segment_id='auto', status='review', full=True):
    return dict(segment_id=segment_id, status=status,
                **({'full_points': np.asarray(points, float).tolist()} if full else {'points': points}))


class LocalReferenceValidationTests(unittest.TestCase):
    def test_long_expert_short_auto_is_valid_local_but_not_whole(self):
        expert = [[0., 0.], [200., 0.]]
        auto = segment([[50., 0.], [150., 0.]])
        self.assertNotEqual(compare_references([expert], [auto])[0]['status'], 'matched')
        rows, summary = compare_local_segments([dict(reference_id=42, points=expert)], [auto])
        row = rows[0]
        self.assertEqual(row['status'], 'matched')
        self.assertEqual(row['reference_id'], 42)
        np.testing.assert_allclose(row['reference_span_points'], [[50., 0.], [150., 0.]])
        self.assertAlmostEqual(row['relative_waviness_error'], 0.)
        self.assertFalse(summary['whole_fiber_recovery_inferred'])

    def test_wrong_crossing_detour_cannot_be_trimmed_out_of_prediction(self):
        expert = [dict(reference_id=1, points=[[0., 0.], [200., 0.]])]
        prediction = segment([[30., 0.], [80., 0.], [80., 40.], [150., 40.]])
        rows, _ = compare_local_segments(expert, [prediction])
        self.assertEqual(rows[0]['status'], 'unmatched')
        self.assertIsNone(rows[0]['relative_waviness_error'])

    def test_duplicate_reference_identities_are_ambiguous_without_metric_selection(self):
        expert = [dict(reference_id=7, points=[[0., 0.], [200., 0.]]),
                  dict(reference_id=99, points=[[0., 0.], [200., 0.]])]
        rows, summary = compare_local_segments(expert, [segment([[50., 0.], [150., 0.]])])
        self.assertEqual(rows[0]['status'], 'ambiguous')
        self.assertIsNone(rows[0]['reference_id'])
        self.assertIsNone(rows[0]['relative_waviness_error'])
        self.assertEqual(summary['n_waviness_comparisons'], 0)

    def test_reverse_curved_span_is_oriented_to_the_automatic_path(self):
        theta = np.linspace(0., 1.5, 151)
        curve = np.column_stack([120*np.cos(theta), 120*np.sin(theta)])
        auto = curve[20:121][::-1].tolist()
        rows, _ = compare_local_segments([dict(reference_id=12, points=curve.tolist())], [segment(auto)])
        row = rows[0]
        self.assertEqual(row['status'], 'matched')
        self.assertTrue(row['reference_span_reversed'])
        self.assertGreater(row['reference_span_s0_px'], row['reference_span_s1_px'])
        np.testing.assert_allclose(row['reference_span_points'][0], auto[0], atol=1e-8)
        self.assertAlmostEqual(row['relative_waviness_error'], 0., places=10)

    def test_short_shared_span_and_short_endpoint_distance_are_not_measured(self):
        expert = [dict(reference_id=1, points=[[0., 0.], [200., 0.]])]
        rows, _ = compare_local_segments(expert, [segment([[30., 0.], [59., 0.]])])
        self.assertEqual(rows[0]['status'], 'unmatched')
        self.assertIsNone(rows[0]['relative_waviness_error'])
        loop = [[0., 0.], [50., 50.], [1., 0.]]
        rows, _ = compare_local_segments([dict(reference_id=1, points=loop)], [segment(loop)])
        self.assertEqual(rows[0]['status'], 'unmatched')

    def test_display_only_geometry_never_produces_exact_w_error(self):
        expert = [dict(reference_id=1, points=[[0., 0.], [200., 0.]])]
        rows, summary = compare_local_segments(expert, [segment([[50., 0.], [150., 0.]], full=False)])
        self.assertEqual(rows[0]['status'], 'matched')
        self.assertFalse(rows[0]['comparison_eligible'])
        self.assertIsNone(rows[0]['auto_waviness'])
        self.assertIsNone(rows[0]['relative_waviness_error'])
        self.assertEqual(summary['n_geometry_only_matches'], 1)

    def test_sparse_unknowns_are_not_false_positives_and_sources_are_immutable(self):
        expert = [dict(reference_id=3, points=[[0., 0.], [200., 0.]])]
        predictions = [segment([[20., 0.], [70., 0.]], 'one'),
                       segment([[110., 0.], [170., 0.]], 'two'),
                       segment([[0., 50.], [100., 50.]], 'unannotated'),
                       segment([[0., 0.], [200., 0.]], 'excluded', status='rejected')]
        original = copy.deepcopy((expert, predictions))
        rows, summary = compare_local_segments(expert, predictions)
        self.assertEqual(summary['n_matched_candidate_segments'], 2)
        self.assertEqual(summary['n_unique_reference_traces_with_matches'], 1)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[-1]['status'], 'unmatched')
        self.assertNotIn('precision', summary)
        self.assertEqual((expert, predictions), original)
        json.dumps(dict(rows=rows, summary=summary), allow_nan=False)

    def test_invalid_geometry_and_parameters_fail_explicitly(self):
        refs = [dict(reference_id=1, points=[[0., 0.], [200., 0.]])]
        rows, _ = compare_local_segments(refs, [segment([[float('nan'), 0.], [80., 0.]])])
        self.assertEqual(rows[0]['status'], 'invalid')
        for value in [0., -1., float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                compare_local_segments(refs, [], min_span_length_px=value)
        with self.assertRaisesRegex(ValueError, 'unique'):
            compare_local_segments(refs, [segment([[0., 0.], [100., 0.]]), segment([[0., 0.], [100., 0.]])])


if __name__ == '__main__':
    unittest.main()

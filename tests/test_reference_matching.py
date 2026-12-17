"""Synthetic checks for sparse-reference matching and exact path retention."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from analyze_fibers import analyze_array, trace_mask
from reference_matching import compare_references
import reference_matching


def line(start=0, end=100, y=0):
    return np.array([[start, y], [end, y]], dtype=float)


def segment(points, segment_id='auto_1', status='accepted', raw_points=None):
    xy = np.asarray(points, dtype=float)
    return dict(segment_id=segment_id, status=status, full_points=xy.tolist(),
                raw_points=(xy if raw_points is None else np.asarray(raw_points)).tolist())


class ReferenceMatchingTests(unittest.TestCase):
    def test_exact_straight_and_reversed_paths_match_once(self):
        reference = line()
        for points, reversed_path in [(reference, False), (reference[::-1], True)]:
            with self.subTest(reversed=reversed_path):
                row = compare_references([reference], [segment(points)])[0]
                self.assertEqual(row['status'], 'matched')
                self.assertEqual(row['matched_segment_id'], 'auto_1')
                self.assertEqual(row['coverage_fraction'], 1)
                self.assertEqual(row['auto_raw_contour_length_px'], 100)
                self.assertEqual(row['waviness_error'], 0)
                self.assertEqual(row['matched_diagnostics']['reversed'], reversed_path)

    def test_curved_reference_is_measured_without_secondary_smoothing(self):
        points = np.array([[0, 0], [20, 20], [40, 0], [60, 20], [80, 0]], dtype=float)
        row = compare_references([points], [segment(points)])[0]
        expected = np.linalg.norm(np.diff(points, axis=0), axis=1).sum() / 80
        self.assertEqual(row['status'], 'matched')
        self.assertAlmostEqual(row['reference_waviness'], expected, places=12)
        self.assertAlmostEqual(row['auto_waviness'], expected, places=12)
        self.assertEqual(row['waviness_error'], 0)

    def test_short_fragment_has_coverage_but_no_whole_waviness_error(self):
        row = compare_references([line()], [segment(line(0, 40))])[0]
        self.assertEqual(row['status'], 'partial')
        self.assertIsNone(row['matched_segment_id'])
        self.assertIsNone(row['waviness_error'])
        self.assertIsNone(row['auto_waviness'])
        self.assertAlmostEqual(row['coverage_fraction'], 0.455)
        self.assertEqual(row['nearest_segment_id'], 'auto_1')
        self.assertFalse(row['nearest_candidate_diagnostics']['whole_match_candidate'])

    def test_union_of_fragments_is_candidate_coverage_not_whole_match(self):
        row = compare_references([line()], [segment(line(0, 45), 'left'),
                                                  segment(line(55, 100), 'right')])[0]
        self.assertEqual(row['status'], 'fragmented')
        self.assertTrue(row['split_candidate'])
        self.assertEqual(row['coverage_fraction'], 1)
        self.assertLess(row['best_individual_coverage_fraction'], 0.6)
        self.assertEqual(set(row['coverage_contributing_segment_ids']), {'left', 'right'})
        self.assertIsNone(row['waviness_error'])

    def test_correct_parallel_path_wins_over_nearby_path(self):
        row = compare_references([line()], [segment(line(y=3), 'neighbor'),
                                           segment(line(), 'correct')])[0]
        self.assertEqual(row['status'], 'matched')
        self.assertEqual(row['matched_segment_id'], 'correct')
        self.assertEqual(row['nearest_segment_id'], 'correct')

    def test_two_nearby_equal_candidates_are_ambiguous(self):
        row = compare_references([line()], [segment(line(y=-1), 'lower'),
                                           segment(line(y=1), 'upper')])[0]
        self.assertEqual(row['status'], 'ambiguous')
        self.assertIn('near_tied_auto_paths', row['ambiguity_reasons'])
        self.assertIsNone(row['matched_segment_id'])
        self.assertIsNone(row['waviness_error'])

    def test_wrong_crossing_is_not_a_whole_match(self):
        crossing = np.array([[50, -50], [50, 50]])
        row = compare_references([line()], [segment(crossing)])[0]
        self.assertEqual(row['status'], 'partial')
        self.assertLess(row['coverage_fraction'], 0.2)
        self.assertIsNone(row['matched_segment_id'])
        self.assertIsNone(row['waviness_error'])
        self.assertIn('geometry_outside_tolerance', row['nearest_candidate_diagnostics']['failure_reasons'])

    def test_backtracking_along_same_pixels_fails_order_check(self):
        wrong = np.array([[0, 0], [70, 0], [30, 0], [100, 0]])
        row = compare_references([line()], [segment(wrong)])[0]
        self.assertEqual(row['coverage_fraction'], 1)
        self.assertIsNone(row['waviness_error'])
        self.assertIn('nonmonotonic_or_incomplete_path_overlap',
                      row['nearest_candidate_diagnostics']['failure_reasons'])

    def test_auto_path_is_not_reused_for_two_references(self):
        rows = compare_references([line(), line(y=2)], [segment(line())])
        self.assertEqual([row['reference_id'] for row in rows], [1, 2])
        self.assertEqual(rows[0]['status'], 'matched')
        self.assertEqual(rows[1]['status'], 'ambiguous')
        self.assertIsNone(rows[1]['waviness_error'])
        self.assertEqual(sum(row['matched_segment_id'] is not None for row in rows), 1)

    def test_equal_references_competing_for_one_auto_remain_ambiguous(self):
        rows = compare_references([line(y=-1), line(y=1)], [segment(line())])
        self.assertTrue(all(row['status'] == 'ambiguous' for row in rows))
        self.assertTrue(all(row['waviness_error'] is None for row in rows))

    def test_equal_global_assignments_are_ambiguous_without_local_ties(self):
        rows = compare_references([line(y=0), line(y=1)],
                                  [segment(line(y=2), 'a'), segment(line(y=3), 'b')])
        self.assertTrue(all(row['status'] == 'ambiguous' for row in rows))
        self.assertTrue(all('near_tied_global_assignments' in row['ambiguity_reasons'] for row in rows))
        self.assertTrue(all(row['waviness_error'] is None for row in rows))

    def test_merge_candidate_does_not_compare_whole_waviness(self):
        row = compare_references([line(20, 80)], [segment(line())])[0]
        self.assertEqual(row['status'], 'partial')
        self.assertEqual(row['merge_candidate_segment_ids'], ['auto_1'])
        self.assertEqual(row['coverage_fraction'], 1)
        self.assertIsNone(row['waviness_error'])

    def test_no_predictions_and_rejected_predictions_have_separate_coverage(self):
        empty = compare_references([line()], [])[0]
        self.assertEqual(empty['status'], 'unmatched')
        self.assertEqual(empty['coverage_fraction'], 0)
        self.assertIsNone(empty['nearest_segment_id'])
        rejected = compare_references([line()], [segment(line(), status='rejected')])[0]
        self.assertEqual(rejected['status'], 'unmatched')
        self.assertEqual(rejected['coverage_fraction'], 0)
        self.assertEqual(rejected['rejected_coverage_fraction'], 1)
        self.assertEqual(rejected['nearest_rejected_segment_id'], 'auto_1')
        self.assertIsNone(rejected['waviness_error'])

    def test_consecutive_duplicates_are_safe_and_degenerate_paths_invalid(self):
        duplicate = np.array([[0, 0], [0, 0], [50, 0], [50, 0], [100, 0]])
        row = compare_references([duplicate], [segment(duplicate)])[0]
        self.assertEqual(row['status'], 'matched')
        self.assertEqual(row['reference_contour_length_px'], 100)
        self.assertEqual(row['auto_raw_contour_length_px'], 100)
        for invalid in [[[0, 0], [0, 0]], [[0, 0], [np.nan, 0]], [[0, 0]]]:
            row = compare_references([invalid], [segment(line())])[0]
            self.assertEqual(row['status'], 'invalid_reference')
            self.assertIsNone(row['waviness_error'])
            json.dumps(row, allow_nan=False)

    def test_legacy_display_points_cannot_produce_waviness_error(self):
        row = compare_references([line()], [dict(segment_id='legacy', points=line().tolist())])[0]
        self.assertEqual(row['status'], 'matched')
        self.assertFalse(row['comparison_eligible'])
        self.assertIsNone(row['auto_waviness'])
        self.assertIsNone(row['waviness_error'])

    def test_output_is_json_safe_and_tolerances_are_validated(self):
        rows = compare_references([line(), line(y=20)], [segment(line())])
        json.dumps(rows, allow_nan=False)
        for tolerance in [0, -1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                compare_references([line()], [], distance_tolerance_px=tolerance)
        with self.assertRaisesRegex(ValueError, 'unique'):
            compare_references([line()], [segment(line()), segment(line(y=2))])

    def test_distance_bounds_prune_distant_paths_without_changing_nearest_or_coverage(self):
        predictions = [segment(line(y=1000 + index * 20), f'distant_{index}') for index in range(100)]
        # A long path's box overlaps the reference box although its geometry is
        # distant; this tests that nearest diagnostics are not chosen by boxes.
        around = np.array([[-100, -100], [-100, 100], [200, 100], [200, -100]])
        predictions += [segment(around, 'overlapping_box'), segment(line(y=20), 'nearest')]
        with patch.object(reference_matching, '_pair', wraps=reference_matching._pair) as project:
            row = compare_references([line()], predictions)[0]
        self.assertEqual(row['nearest_segment_id'], 'nearest')
        self.assertEqual(row['coverage_fraction'], 0)
        self.assertEqual(row['status'], 'unmatched')
        self.assertGreaterEqual(row['n_bbox_pruned_auto_paths'], 100)
        self.assertLess(project.call_count, 5)

    def test_pruned_and_unpruned_results_agree_on_random_paths(self):
        rng = np.random.default_rng(41)
        references = [np.cumsum(rng.normal(size=(8, 2)), axis=0) * 8 for _ in range(3)]
        predictions = [segment(np.cumsum(rng.normal(size=(10, 2)), axis=0) * 8 + [index * 30, 0], str(index))
                       for index in range(12)]
        pruned = compare_references(references, predictions)
        original = reference_matching._candidate_pairs

        def unpruned(reference, autos, distance_tolerance, endpoint_tolerance):
            pairs = [reference_matching._pair(reference, auto, distance_tolerance, endpoint_tolerance)
                     for auto in autos]
            nearest = min(pairs, key=lambda pair: pair['diagnostic']['reference_to_auto_mean_px']) if pairs else None
            return pairs, nearest, 0

        with patch.object(reference_matching, '_candidate_pairs', side_effect=unpruned):
            exhaustive = compare_references(references, predictions)
        self.assertIsNotNone(original)
        for bounded, full in zip(pruned, exhaustive):
            for key in ['status', 'matched_segment_id', 'nearest_segment_id', 'coverage_fraction',
                        'best_individual_coverage_fraction', 'waviness_error', 'split_candidate',
                        'merge_candidate_segment_ids', 'nearest_candidate_diagnostics']:
                self.assertEqual(bounded[key], full[key], key)


class FullCoordinateRetentionTests(unittest.TestCase):
    def test_optional_coordinates_preserve_default_output_and_raw_polyline(self):
        mask = np.zeros((200, 220), dtype=bool)
        mask[100, 20:201] = True
        default, default_stats = trace_mask(mask)
        full, full_stats = trace_mask(mask, retain_full_points=True)
        self.assertEqual(len(default), 1)
        self.assertEqual(default_stats, full_stats)
        self.assertEqual(default[0], {k: v for k, v in full[0].items()
                                      if k not in {'full_points', 'raw_points'}})
        self.assertNotIn('full_points', default[0])
        self.assertEqual(len(full[0]['raw_points']), 181)
        self.assertGreater(len(full[0]['full_points']), len(full[0]['points']))
        row = compare_references([full[0]['full_points']], full)[0]
        self.assertEqual(row['status'], 'matched')
        self.assertAlmostEqual(row['auto_raw_contour_length_px'], full[0]['raw_contour_length_px'])
        self.assertAlmostEqual(row['auto_contour_length_px'], full[0]['contour_length_px'])

    def test_analyze_array_passes_retention_through_on_an_image(self):
        raw = np.zeros((160, 220), dtype=np.float32)
        raw[78:83, 20:201] = 1000
        segments, _, _, _ = analyze_array(raw, retain_full_points=True)
        self.assertTrue(segments)
        self.assertTrue(all('full_points' in item and 'raw_points' in item for item in segments))


if __name__ == '__main__':
    unittest.main()

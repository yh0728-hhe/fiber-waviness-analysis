"""Synthetic geometry/image controls for the fully automatic linker."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from analyze_fibers import measure_path
from link_segments import link_segments


def segment(identifier, points, status='review', flags=None):
    points = np.asarray(points, dtype=float)
    metrics = measure_path(points)
    full = metrics.pop('points')
    return dict(segment_id=identifier, status=status, flags=flags or [], raw_points=points.tolist(),
                full_points=full, points=full[::3] + full[-1:], **metrics)


def line(x0, x1, y=50):
    return np.column_stack((np.arange(x0, x1 + (1 if x1 >= x0 else -1), 1 if x1 >= x0 else -1),
                            np.full(abs(x1-x0)+1, y)))


def image_from_paths(paths, shape=(120, 120)):
    raw = np.zeros(shape, dtype=float)
    for path in paths:
        points = np.asarray(path)
        for a, b in zip(points[:-1], points[1:]):
            xy = np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b-a)*2))+1))
            x, y = np.round(xy).astype(int).T
            good = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
            raw[y[good], x[good]] = 255.
    return ndi.gaussian_filter(raw, 1.3)


class LinkSegmentsTests(unittest.TestCase):
    def test_supported_short_gap_joins_and_preserves_source_identity_without_mutation(self):
        raw = image_from_paths([line(10, 105)])
        source = [segment('a', line(10, 44)), segment('b', line(50, 105))]
        before = copy.deepcopy(source)
        result, info = link_segments(raw, source)
        self.assertEqual(info['n_links'], 1)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['status'], 'review')
        self.assertEqual(result[0]['mode'], 'auto_reconnected')
        self.assertEqual(result[0]['source_segment_ids'], ['a', 'b'])
        self.assertAlmostEqual(result[0]['waviness'], 1.)
        self.assertEqual(result[0]['raw_points'][0], [10., 50.])
        self.assertEqual(result[0]['raw_points'][-1], [105., 50.])
        self.assertEqual(source, before)
        self.assertEqual(raw.shape, (120, 120))

    def test_dark_gap_is_not_filled_merely_because_endpoints_align(self):
        paths = [line(10, 42), line(54, 105)]
        raw = image_from_paths(paths)
        result, info = link_segments(raw, [segment('a', paths[0]), segment('b', paths[1])])
        self.assertEqual(info['n_tangent_compatible_pairs'], 1)
        self.assertEqual(info['n_links'], 0)
        self.assertEqual(len(result), 2)

    def test_reverse_source_orientation_is_resolved_from_endpoints(self):
        raw = image_from_paths([line(10, 105)])
        result, info = link_segments(raw, [segment('a', line(44, 10)), segment('b', line(105, 50))])
        self.assertEqual(info['n_links'], 1)
        self.assertEqual(result[0]['raw_points'][0], [10., 50.])
        self.assertEqual(result[0]['raw_points'][-1], [105., 50.])
        self.assertAlmostEqual(result[0]['waviness'], 1.)

    def test_competing_nearly_collinear_branches_remain_unlinked(self):
        a, b, c = line(10, 44), line(50, 105, y=49), line(50, 105, y=51)
        raw = image_from_paths([line(10, 105, y=49), line(10, 105, y=50), line(10, 105, y=51)])
        result, info = link_segments(raw, [segment('a', a), segment('b', b), segment('c', c)])
        self.assertGreater(info['n_ambiguous_endpoints'], 0)
        self.assertEqual(info['n_links'], 0)
        self.assertEqual(len(result), 3)

    def test_perpendicular_branch_does_not_pass_tangent_test(self):
        a = line(10, 44)
        b = np.column_stack((np.full(40, 50), np.arange(50, 90)))
        raw = image_from_paths([line(10, 50), b])
        _, info = link_segments(raw, [segment('a', a), segment('b', b)])
        self.assertEqual(info['n_tangent_compatible_pairs'], 0)
        self.assertEqual(info['n_links'], 0)

    def test_eligibility_only_control_admits_same_short_junction_fragments(self):
        raw = image_from_paths([line(10, 105)])
        source = [segment('a', line(10, 44), 'rejected', ['junction_truncated', 'short_contour']),
                  segment('b', line(50, 105))]
        control, info = link_segments(raw, source, enable_linking=False)
        self.assertEqual(info['n_links'], 0)
        self.assertEqual(info['n_experimentally_admitted_short_fragments'], 1)
        self.assertEqual(control[0]['status'], 'review')
        self.assertIn('short_contour', control[0]['flags'])
        self.assertIn('experimentally_admitted_short_fragment', control[0]['flags'])
        linked, other = link_segments(raw, source)
        self.assertEqual(other['n_experimentally_admitted_short_fragments'], 1)
        self.assertEqual(other['n_links'], 1)
        self.assertEqual(linked[0]['source_statuses']['a'], 'rejected')
        self.assertIn('contains_experimentally_admitted_fragment', linked[0]['flags'])

    def test_fatal_flags_and_tiny_deadends_are_excluded_from_linking(self):
        raw = image_from_paths([line(10, 105)])
        for fatal in ('image_edge', 'closed_or_non_path', 'incomplete_graph_path', 'undefined_ratio'):
            source = [segment('a', line(10, 44), 'rejected', ['junction_truncated', fatal]),
                      segment('b', line(50, 105))]
            result, info = link_segments(raw, source)
            self.assertEqual(info['n_links'], 0)
            self.assertEqual(result[0]['status'], 'rejected')
            self.assertEqual(info['excluded_counts']['fatal_source_flags'], 1)
        _, info = link_segments(raw, [segment('a', line(40, 44)), segment('b', line(50, 105))])
        self.assertEqual(info['n_links'], 0)
        self.assertEqual(info['excluded_counts']['component_too_short'], 1)

    def test_chain_is_joined_once_and_measured_from_raw_coordinates(self):
        raw = image_from_paths([line(10, 105)])
        paths = [line(10, 34), line(40, 64), line(70, 105)]
        result, info = link_segments(raw, [segment(str(i), path) for i, path in enumerate(paths)])
        self.assertEqual(info['n_links'], 2)
        self.assertEqual(info['n_joined_paths'], 1)
        self.assertEqual(result[0]['source_segment_ids'], ['0', '1', '2'])
        self.assertAlmostEqual(result[0]['raw_contour_length_px'], 95.)
        self.assertAlmostEqual(result[0]['contour_length_px'], 95.)

    def test_cycle_candidates_are_not_cut_at_an_arbitrary_edge(self):
        # Circle pieces with short missing arcs; relaxed angle in this test only
        # exercises the cycle guard, not a real-data setting.
        source, paths = [], []
        for i in range(4):
            theta = np.linspace(i*np.pi/2+.06, (i+1)*np.pi/2-.06, 45)
            xy = np.column_stack((60+30*np.cos(theta), 60+30*np.sin(theta)))
            paths.append(xy)
            source.append(segment(str(i), xy))
        theta = np.linspace(0, 2*np.pi, 500)
        raw = image_from_paths([np.column_stack((60+30*np.cos(theta), 60+30*np.sin(theta)))])
        result, info = link_segments(raw, source, max_angle_degrees=35.)
        self.assertEqual(info['n_cycle_links_rejected'], 4)
        self.assertEqual(info['n_links'], 0)
        self.assertEqual(len(result), 4)

    def test_contract_validation_is_explicit(self):
        raw = np.zeros((120,120))
        source = [segment('a', line(10,44)), segment('a', line(50,105))]
        with self.assertRaisesRegex(ValueError, 'unique'):
            link_segments(raw, source)
        with self.assertRaisesRegex(ValueError, 'Retain'):
            link_segments(raw, [dict(segment_id='a', points=[[1,2],[3,4]])])
        with self.assertRaisesRegex(ValueError, 'finite positive'):
            link_segments(raw, [], max_gap_px=float('nan'))
        result, info = link_segments(raw, [])
        self.assertEqual(result, [])
        self.assertEqual(info['n_links'], 0)


if __name__ == '__main__':
    unittest.main()

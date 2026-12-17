"""Image-only automatic-fragment gap tests; no expert pilot curves."""
from pathlib import Path
import copy
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from analyze_fibers import measure_path
from automatic_gap_paths import connect_automatic_gaps, AUTOMATIC_GAP_PARAMETERS


def render(points, shape=(220, 220), sigma=1.5):
    image = np.zeros(shape)
    pixels = np.rint(points).astype(int)
    image[pixels[:, 1], pixels[:, 0]] = 200
    return gaussian_filter(image, sigma)


def segment(points, identifier, status='review', flags=None):
    xy = np.asarray(points, dtype=float)
    metrics = measure_path(xy)
    full = metrics.pop('points')
    return dict(segment_id=identifier, status=status, flags=flags or ['junction_truncated'],
                raw_points=xy.tolist(), full_points=full, points=full, **metrics)


def arc(theta, radius=60, center=(100, 80)):
    return np.c_[center[0]+radius*np.sin(theta), center[1]+radius*(1-np.cos(theta))]


class AutomaticGapTests(unittest.TestCase):
    def fixture(self):
        theta = np.linspace(-.65, .65, 500)
        image = render(arc(theta))
        a = segment(arc(np.linspace(-.65, -.25, 80)), 'a')
        b = segment(arc(np.linspace(.25, .65, 80)), 'b')
        return image, [a, b]

    def test_curved_supported_gap_joins_with_image_route(self):
        image, sources = self.fixture()
        original = copy.deepcopy(sources)
        paths, diag = connect_automatic_gaps(image, sources)
        self.assertEqual(diag['n_links'], 1)
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0]['status'], 'review')
        self.assertEqual(set(paths[0]['source_segment_ids']), {'a', 'b'})
        route = np.asarray(paths[0]['bridges'][0]['raw_points'])
        self.assertGreater(np.ptp(route[:, 1]), .5)
        self.assertLessEqual(paths[0]['bridges'][0]['maximum_unsupported_gap_px'], 6.)
        self.assertFalse(diag['uses_manual_reference'])
        self.assertFalse(diag['uses_manual_endpoints'])
        self.assertEqual(sources, original)
        json.dumps((paths, diag), allow_nan=False)

    def test_dark_gap_does_not_become_a_fabricated_bridge(self):
        a = np.c_[np.arange(20, 61), np.full(41, 90)]
        b = np.c_[np.arange(90, 131), np.full(41, 90)]
        paths, diag = connect_automatic_gaps(render(np.r_[a, b]), [segment(a, 'a'), segment(b, 'b')])
        self.assertEqual(diag['n_links'], 0)
        self.assertEqual(len(paths), 2)
        self.assertGreater(sum(diag['rejection_counts'].values()), 0)

    def test_symmetric_parallel_choices_are_ambiguous(self):
        a = np.c_[np.linspace(20, 55, 80), np.full(80, 100.)]
        b = np.c_[np.linspace(77, 112, 80), np.full(80, 96.)]
        c = np.c_[np.linspace(77, 112, 80), np.full(80, 104.)]
        connectors = np.r_[np.linspace(a[-1], b[0], 80), np.linspace(a[-1], c[0], 80)]
        image = render(np.r_[a, b, c, connectors])
        paths, diag = connect_automatic_gaps(image, [segment(a, 'a'), segment(b, 'b'), segment(c, 'c')])
        self.assertEqual(diag['n_links'], 0)
        self.assertGreaterEqual(diag['n_ambiguous_endpoints'], 1)
        self.assertEqual(len(paths), 3)

    def test_reversed_source_orientation_preserves_joined_geometry(self):
        image, sources = self.fixture()
        first, _ = connect_automatic_gaps(image, sources)
        reverse = segment(np.asarray(sources[1]['raw_points'])[::-1], 'b')
        second, _ = connect_automatic_gaps(image, [sources[0], reverse])
        np.testing.assert_allclose(first[0]['raw_points'], second[0]['raw_points'])
        self.assertAlmostEqual(first[0]['waviness'], second[0]['waviness'])

    def test_closed_cycle_is_left_unjoined(self):
        radius = 45
        theta = np.linspace(0, 2*np.pi, 1500)
        points = np.c_[100+radius*np.cos(theta), 100+radius*np.sin(theta)]
        pieces = []
        for i in range(4):
            t = np.linspace(i*np.pi/2+.1, (i+1)*np.pi/2-.1, 120)
            pieces.append(segment(np.c_[100+radius*np.cos(t), 100+radius*np.sin(t)], str(i)))
        paths, diag = connect_automatic_gaps(render(points), pieces)
        self.assertEqual(diag['n_links'], 0)
        self.assertEqual(diag['n_cycle_links_rejected'], 4)
        self.assertEqual(len(paths), 4)

    def test_budget_abstains_from_all_joins(self):
        image, sources = self.fixture()
        with patch.dict(AUTOMATIC_GAP_PARAMETERS, maximum_routed_pairs=0):
            paths, diag = connect_automatic_gaps(image, sources)
        self.assertEqual(diag['status'], 'routing_budget_exceeded')
        self.assertEqual(diag['n_links'], 0)
        self.assertEqual(diag['n_routed_pairs'], 0)
        self.assertEqual(len(paths), 2)

    def test_short_junction_admission_and_fatal_exclusions_are_explicit(self):
        image, sources = self.fixture()
        sources[0]['status'] = 'rejected'
        sources[0]['flags'] = ['junction_truncated', 'short_contour']
        sources[1]['flags'] = ['image_edge']
        paths, diag = connect_automatic_gaps(image, sources)
        self.assertEqual(diag['n_experimentally_admitted_short_fragments'], 1)
        self.assertEqual(diag['n_links'], 0)
        self.assertEqual(paths[0]['status'], 'review')
        self.assertEqual(paths[1]['status'], 'rejected')
        self.assertEqual(paths[1]['source_flags'], {'b':['image_edge']})

    def test_duplicate_ids_and_missing_raw_geometry_are_rejected(self):
        image, sources = self.fixture()
        with self.assertRaisesRegex(ValueError, 'unique'):
            connect_automatic_gaps(image, [sources[0], sources[0]])
        del sources[0]['raw_points']
        with self.assertRaisesRegex(ValueError, 'Retain'):
            connect_automatic_gaps(image, sources)


if __name__ == '__main__':
    unittest.main()

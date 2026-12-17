"""Endpoint-only routing geometry and public image preparation checks."""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from endpoint_tracing import (DEFAULT_PARAMETERS, _build_model, _tangents,
                              prepare_endpoint_graph, trace_endpoints)


def model(mask, **overrides):
    parameters = dict(DEFAULT_PARAMETERS, **overrides)
    return _build_model(mask, np.ones(mask.shape), parameters)


class EndpointTracingTests(unittest.TestCase):
    def test_short_closed_junction_loop_has_finite_unit_tangents(self):
        loop = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
        start, end = _tangents(loop, 8)
        self.assertTrue(np.isfinite([start, end]).all())
        self.assertAlmostEqual(np.linalg.norm(start), 1.)
        self.assertAlmostEqual(np.linalg.norm(end), 1.)

    def test_straight_interior_endpoints_split_branch_without_changing_model(self):
        mask = np.zeros((60, 100), dtype=bool)
        mask[30, 5:95] = True
        graph = model(mask)
        before = (len(graph.edges), len(graph.branches), len(graph.outgoing))
        result = trace_endpoints(graph, [12.25, 30.1], [80.5, 30.2])
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['mode'], 'endpoint_assisted')
        self.assertEqual(result['full_points'][0], [12.25, 30.1])
        self.assertEqual(result['full_points'][-1], [80.5, 30.2])
        self.assertAlmostEqual(result['waviness'], 1.0, places=3)
        self.assertEqual(before, (len(graph.edges), len(graph.branches), len(graph.outgoing)))
        reverse = trace_endpoints(graph, [80.5, 30.2], [12.25, 30.1])
        self.assertEqual(reverse['status'], 'ok')
        self.assertAlmostEqual(result['waviness'], reverse['waviness'], places=12)

    def test_curved_image_supported_path_is_not_replaced_by_straight_chord(self):
        image = Image.new('L', (130, 110))
        points = [(x, round(55 + 25 * np.sin((x - 10) * np.pi / 100))) for x in range(10, 111)]
        ImageDraw.Draw(image).line(points, fill=255, width=1)
        result = trace_endpoints(model(np.asarray(image) > 0), points[0], points[-1])
        self.assertEqual(result['status'], 'ok')
        self.assertGreater(result['waviness'], 1.1)
        self.assertGreater(max(p[1] for p in result['raw_points']), 78)

    def test_crossing_stays_connected_and_continues_along_horizontal_branch(self):
        mask = np.zeros((101, 101), dtype=bool)
        mask[50, 10:91] = True
        mask[10:91, 50] = True
        result = trace_endpoints(model(mask), [10, 50], [90, 50])
        self.assertEqual(result['status'], 'ok')
        self.assertTrue(result['ambiguity']['junction_identity_requires_review'])
        self.assertGreater(result['junctions_traversed'], 0)
        self.assertTrue(all(abs(p[1] - 50) < 1e-9 for p in result['raw_points']))
        self.assertAlmostEqual(result['waviness'], 1.0)

    def test_large_gap_is_not_fabricated_into_a_route(self):
        mask = np.zeros((50, 110), dtype=bool)
        mask[25, 5:40] = True
        mask[25, 60:105] = True
        result = trace_endpoints(model(mask), [10, 25], [100, 25])
        self.assertEqual(result['status'], 'disconnected')
        self.assertEqual(result['full_points'], [])
        self.assertIsNone(result['waviness'])
        self.assertFalse(result['diagnostics']['gap_bridging'])

    def test_endpoint_support_radius_is_strict(self):
        mask = np.zeros((60, 100), dtype=bool)
        mask[20, 5:95] = True
        result = trace_endpoints(model(mask), [10, 35], [90, 20])
        self.assertEqual(result['status'], 'endpoint_too_far')
        self.assertGreater(result['snap_distances_px'][0], 8)

    def test_coincident_and_same_snap_endpoints_are_explicit_failures(self):
        mask = np.zeros((40, 100), dtype=bool)
        mask[20, 5:95] = True
        graph = model(mask)
        self.assertEqual(trace_endpoints(graph, [10, 20], [10, 20])['status'], 'coincident_endpoints')
        self.assertEqual(trace_endpoints(graph, [10, 20], [10.1, 20])['status'], 'same_snapped_endpoint')

    def test_closed_cycle_can_be_split_at_two_supplied_endpoints(self):
        image = Image.new('L', (80, 80))
        ImageDraw.Draw(image).ellipse((15, 15, 65, 65), outline=255, width=1)
        result = trace_endpoints(model(np.asarray(image) > 0), [15, 40], [65, 40])
        self.assertEqual(result['status'], 'ok')
        self.assertGreater(result['waviness'], 1.4)
        self.assertLess(result['waviness'], 1.7)

    def test_blank_image_and_invalid_inputs_fail_without_fake_measurements(self):
        graph = prepare_endpoint_graph(np.zeros((50, 60)))
        self.assertEqual(trace_endpoints(graph, [10, 10], [40, 10])['status'], 'empty_graph')
        self.assertEqual(trace_endpoints(graph, [float('nan'), 10], [40, 10])['status'], 'invalid_endpoints')
        self.assertEqual(trace_endpoints(graph, [-10, 10], [40, 10])['status'], 'endpoints_outside_image')
        for bad in (np.zeros((3, 3, 3)), np.full((8, 8), np.nan)):
            with self.assertRaisesRegex(ValueError, 'finite 2D'):
                prepare_endpoint_graph(bad)
        with self.assertRaisesRegex(ValueError, 'turn_penalty_px'):
            prepare_endpoint_graph(np.zeros((20, 20)), turn_penalty_px=-1)

    def test_public_image_preparation_preserves_image_and_finds_bright_fiber(self):
        yy, xx = np.indices((80, 150))
        raw = 200 * np.exp(-((yy - 40) / 2.0) ** 2) * ((xx >= 10) & (xx <= 140))
        before = raw.copy()
        graph = prepare_endpoint_graph(raw)
        result = trace_endpoints(graph, [20, 40], [130, 40])
        self.assertEqual(result['status'], 'ok')
        self.assertAlmostEqual(result['waviness'], 1.0, places=3)
        np.testing.assert_array_equal(raw, before)


if __name__ == '__main__':
    unittest.main()

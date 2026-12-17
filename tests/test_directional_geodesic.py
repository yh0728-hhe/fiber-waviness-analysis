"""Known image geometry checks for fixed directional-geodesic settings."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from directional_geodesic import (prepare_directional_geodesic, trace_directional_endpoints,
                                  DIRECTIONAL_GEODESIC_PARAMETERS)
from image_geodesic import ImageGeodesicModel, IMAGE_GEODESIC_PARAMETERS


def render(points, shape=(192, 192)):
    image = np.zeros(shape)
    p = np.rint(points).astype(int)
    image[p[:, 1], p[:, 0]] = 200
    return gaussian_filter(image, 2)


class DirectionalGeodesicTests(unittest.TestCase):
    def test_straight_path_keeps_supplied_subpixel_endpoints(self):
        xy = np.c_[np.arange(20, 161), np.full(141, 90)]
        model = prepare_directional_geodesic(render(xy))
        result = trace_directional_endpoints(model, [20.2, 90.1], [159.8, 90.2])
        self.assertEqual(result['status'], 'ok')
        np.testing.assert_allclose(result['full_points'][0], [20.2, 90.1])
        np.testing.assert_allclose(result['full_points'][-1], [159.8, 90.2])
        self.assertLess(abs(result['waviness']-1), .01)
        self.assertFalse(result['diagnostics']['uses_reference_interior'])
        json.dumps(result, allow_nan=False)

    def test_default_parameters_unchanged_and_pixel_grid_preserves_clicks(self):
        xy = np.c_[np.arange(20, 161), np.full(141, 90)]
        raw = render(xy)
        default = prepare_directional_geodesic(raw)
        for name, value in DIRECTIONAL_GEODESIC_PARAMETERS.items():
            self.assertEqual(default.parameters[name], value)
        model = prepare_directional_geodesic(raw, grid_spacing_px=1, max_states=5_000_000)
        self.assertEqual(model.parameters['grid_spacing_px'], 1)
        self.assertEqual(model.parameters['max_states'], 5_000_000)
        for name in default.parameters:
            if name not in ('grid_spacing_px', 'max_states'):
                self.assertEqual(model.parameters[name], default.parameters[name])
        np.testing.assert_array_equal(model['costs'], default['costs'])
        np.testing.assert_array_equal(model['tangent_angle'], default['tangent_angle'])
        result = trace_directional_endpoints(model, [20.2, 90.1], [159.8, 90.2])
        self.assertEqual(result['status'], 'ok')
        np.testing.assert_allclose(result['full_points'][0], [20.2, 90.1])
        np.testing.assert_allclose(result['full_points'][-1], [159.8, 90.2])
        self.assertLess(abs(result['waviness']-1), .01)
        self.assertEqual(result['diagnostics']['roi_margin_px'], 128)
        json.dumps(result, allow_nan=False)

    def test_grid_and_budget_overrides_reject_noninteger_or_invalid_values(self):
        for grid, budget in [(0, 2_000_000), (3, 2_000_000), (1.0, 2_000_000),
                             (True, 2_000_000), (1, 0), (1, -1), (1, 2.5), (1, True)]:
            with self.subTest(grid=grid, budget=budget):
                with self.assertRaises(ValueError):
                    prepare_directional_geodesic(np.zeros((20, 20)),
                                                grid_spacing_px=grid, max_states=budget)

    def test_curved_image_path_not_the_blank_chord(self):
        t = np.linspace(0, np.pi/2, 400)
        xy = np.c_[30+90*np.cos(t), 30+90*np.sin(t)]
        model = prepare_directional_geodesic(render(xy))
        result = trace_directional_endpoints(model, xy[0], xy[-1])
        self.assertEqual(result['status'], 'ok')
        radial = np.linalg.norm(np.array(result['full_points'])-[30, 30], axis=1)
        self.assertLess(float(np.quantile(abs(radial-90), .95)), 5)
        self.assertGreater(result['waviness'], 1.05)

    def test_bright_crossing_retains_heading_but_reports_identity_uncertainty(self):
        xy = np.r_[np.c_[np.arange(20, 171), np.full(151, 96)],
                   np.c_[np.full(151, 96), np.arange(20, 171)]]
        model = prepare_directional_geodesic(render(xy))
        result = trace_directional_endpoints(model, [20, 96], [170, 96])
        self.assertEqual(result['status'], 'ok')
        self.assertLess(np.max(abs(np.array(result['full_points'])[:, 1]-96)), 3)
        self.assertTrue(result['diagnostics']['crossing_identity_unresolved'])

    def test_blank_and_unsupported_gap_fail(self):
        blank = prepare_directional_geodesic(np.zeros((100, 100)))
        self.assertEqual(trace_directional_endpoints(blank, [10, 10], [80, 80])['status'], 'weak_signal')
        xy = np.r_[np.c_[np.arange(20, 70), np.full(50, 96)],
                   np.c_[np.arange(120, 171), np.full(51, 96)]]
        model = prepare_directional_geodesic(render(xy))
        result = trace_directional_endpoints(model, [20, 96], [170, 96])
        self.assertEqual(result['status'], 'unsupported_gap')

    def test_state_budget_prevents_large_graph_allocation(self):
        parameters = dict(IMAGE_GEODESIC_PARAMETERS, **DIRECTIONAL_GEODESIC_PARAMETERS)
        model = ImageGeodesicModel(shape=(2000, 2000), has_signal=True, parameters=parameters)
        result = trace_directional_endpoints(model, [0, 0], [1999, 1999])
        self.assertEqual(result['status'], 'state_budget_exceeded')
        self.assertGreater(result['diagnostics']['state_count'], 2_000_000)
        json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()

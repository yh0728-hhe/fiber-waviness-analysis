"""Fixed image-only beam settings on known geometry, not real-reference tuning."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beam_tracing import prepare_beam_model, trace_beam_endpoints, BEAM_PARAMETERS, _axes


def render(points, shape=(192, 192)):
    image = np.zeros(shape)
    pixels = np.rint(points).astype(int)
    image[pixels[:, 1], pixels[:, 0]] = 200
    return gaussian_filter(image, 2)


class BeamTracingTests(unittest.TestCase):
    def test_straight_subpixel_endpoints_and_metrics_are_preserved(self):
        xy = np.c_[np.arange(20, 161), np.full(141, 90)]
        model = prepare_beam_model(render(xy))
        result = trace_beam_endpoints(model, [20.2, 90.1], [159.8, 90.2])
        self.assertEqual(result['status'], 'ok')
        np.testing.assert_allclose(result['full_points'][0], [20.2, 90.1])
        np.testing.assert_allclose(result['full_points'][-1], [159.8, 90.2])
        self.assertLess(abs(result['waviness']-1), .01)
        self.assertTrue(result['requires_review'])
        self.assertFalse(result['diagnostics']['uses_reference_interior'])
        self.assertTrue(result['diagnostics']['endpoint_agreement_is_input_condition'])
        self.assertTrue(result['diagnostics']['ambiguity_search_is_incomplete'])
        json.dumps(result, allow_nan=False)

    def test_quarter_arc_follows_supported_curve_instead_of_blank_chord(self):
        t = np.linspace(0, np.pi/2, 400)
        xy = np.c_[30+90*np.cos(t), 30+90*np.sin(t)]
        model = prepare_beam_model(render(xy))
        result = trace_beam_endpoints(model, xy[0], xy[-1])
        self.assertEqual(result['status'], 'ok')
        radii = np.linalg.norm(np.asarray(result['full_points'])-[30, 30], axis=1)
        self.assertLess(float(np.quantile(abs(radii-90), .95)), 5)
        self.assertGreater(result['waviness'], 1.05)
        self.assertLess(abs(result['waviness']-np.pi/(2*np.sqrt(2))), .02)

    def test_crossing_keeps_straight_route_but_does_not_claim_identity(self):
        xy = np.r_[np.c_[np.arange(20, 171), np.full(151, 96)],
                   np.c_[np.full(151, 96), np.arange(20, 171)]]
        result = trace_beam_endpoints(prepare_beam_model(render(xy)), [20, 96], [170, 96])
        self.assertEqual(result['status'], 'ok')
        self.assertLess(float(np.max(abs(np.asarray(result['full_points'])[:, 1]-96))), 3)
        self.assertTrue(result['diagnostics']['crossing_identity_unresolved'])

    def test_blank_and_long_unsupported_gap_cannot_succeed(self):
        blank = prepare_beam_model(np.zeros((100, 100)))
        self.assertEqual(trace_beam_endpoints(blank, [10, 10], [80, 80])['status'], 'weak_signal')
        xy = np.r_[np.c_[np.arange(20, 70), np.full(50, 96)],
                   np.c_[np.arange(120, 171), np.full(51, 96)]]
        result = trace_beam_endpoints(prepare_beam_model(render(xy)), [20, 96], [170, 96])
        self.assertNotEqual(result['status'], 'ok')
        json.dumps(result, allow_nan=False)

    def test_finite_budget_and_endpoint_only_roi_are_recorded(self):
        xy = np.c_[np.arange(20, 161), np.full(141, 90)]
        model = prepare_beam_model(render(xy))
        for key, value in BEAM_PARAMETERS.items():
            self.assertEqual(model.parameters[key], value)
        model.parameters['maximum_selected_states'] = 100
        result = trace_beam_endpoints(model, [20, 90], [160, 90])
        self.assertEqual(result['status'], 'search_budget_exceeded')
        self.assertEqual(result['diagnostics']['roi_margin_px'], 128)
        self.assertEqual(result['diagnostics']['maximum_route_length_px'], 4*140+128)
        self.assertTrue(result['diagnostics']['budget_exhausted'])
        json.dumps(result, allow_nan=False)

    def test_axis_interpolation_respects_pi_periodicity(self):
        model = dict(beam_tangent_cos2=np.ones((2, 2)), beam_tangent_sin2=np.zeros((2, 2)))
        self.assertAlmostEqual(float(_axes(model, np.array([[.5, .5]]))[0]), 0)

    def test_invalid_endpoints_and_degenerate_clicks_fail_explicitly(self):
        xy = np.c_[np.arange(20, 161), np.full(141, 90)]
        model = prepare_beam_model(render(xy))
        for start, end in [([-1, 20], [160, 90]), ([20, float('nan')], [160, 90]), ([20], [160, 90])]:
            self.assertEqual(trace_beam_endpoints(model, start, end)['status'], 'invalid_endpoint')
        self.assertEqual(trace_beam_endpoints(model, [20, 90], [20, 90])['status'], 'coincident_endpoints')

    def test_repeat_search_is_deterministic(self):
        xy = np.c_[np.arange(20, 161), np.full(141, 90)]
        model = prepare_beam_model(render(xy))
        first = trace_beam_endpoints(model, [20, 90], [160, 90])
        second = trace_beam_endpoints(model, [20, 90], [160, 90])
        self.assertEqual(first['full_points'], second['full_points'])
        self.assertEqual(first['diagnostics']['path_cost'], second['diagnostics']['path_cost'])


if __name__ == '__main__':
    unittest.main()

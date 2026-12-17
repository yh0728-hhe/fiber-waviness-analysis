"""Synthetic checks independent of the expert curves used for pilot evaluation."""
from pathlib import Path
import sys
import unittest
import json

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from image_geodesic import prepare_image_geodesic, trace_image_endpoints


def render(points, shape=(256, 256), sigma=2):
    image = np.zeros(shape, dtype=float)
    p = np.rint(points).astype(int)
    image[p[:, 1], p[:, 0]] = 200
    return gaussian_filter(image, sigma=sigma)


class ImageGeodesicTests(unittest.TestCase):
    def test_curved_intensity_path_is_followed_without_reference_interior_input(self):
        theta = np.linspace(0, np.pi/2, 500)
        curve = np.c_[40+80*np.cos(theta), 40+80*np.sin(theta)]
        model = prepare_image_geodesic(render(curve))
        result = trace_image_endpoints(model, curve[0], curve[-1])
        self.assertEqual(result['status'], 'ok')
        points = np.array(result['full_points'])
        radius = np.linalg.norm(points-[40, 40], axis=1)
        self.assertLess(float(np.quantile(abs(radius-80), .95)), 5.)
        self.assertGreater(result['waviness'], 1.05)
        self.assertGreaterEqual(result['diagnostics']['supported_arc_fraction'], .65)
        self.assertFalse(result['diagnostics']['uses_reference_interior'])
        self.assertIsInstance(model.parameters, dict)
        json.dumps(result, allow_nan=False)

    def test_blank_image_does_not_fabricate_a_comparison(self):
        model = prepare_image_geodesic(np.zeros((100, 100)))
        result = trace_image_endpoints(model, [10, 10], [80, 80])
        self.assertEqual(result['status'], 'weak_signal')
        self.assertEqual(result['full_points'], [])
        self.assertIsNone(result['metrics'])
        json.dumps(result, allow_nan=False)

    def test_large_unsupported_gap_rejects_candidate(self):
        points = np.r_[np.c_[np.arange(20, 100), np.full(80, 128)],
                       np.c_[np.arange(160, 221), np.full(61, 128)]]
        model = prepare_image_geodesic(render(points))
        result = trace_image_endpoints(model, [20, 128], [220, 128])
        self.assertEqual(result['status'], 'unsupported_gap')
        self.assertGreater(result['diagnostics']['maximum_unsupported_gap_px'], 12)

    def test_crossing_has_explicit_identity_ambiguity_and_pixel_only_snap(self):
        points = np.r_[np.c_[np.arange(20, 221), np.full(201, 128)],
                       np.c_[np.full(201, 128), np.arange(20, 221)]]
        model = prepare_image_geodesic(render(points))
        result = trace_image_endpoints(model, [20.2, 128.3], [219.8, 127.9])
        self.assertEqual(result['status'], 'ok')
        self.assertTrue(result['diagnostics']['crossing_identity_unresolved'])
        self.assertTrue(result['requires_review'])
        self.assertLessEqual(max(result['diagnostics']['endpoint_pixel_snap_distances_px']), np.sqrt(.5))

    def test_endpoint_only_roi_and_invalid_endpoints(self):
        points = np.c_[np.arange(100, 401), np.full(301, 300)]
        model = prepare_image_geodesic(render(points, shape=(700, 700)))
        result = trace_image_endpoints(model, [100, 300], [400, 300])
        self.assertEqual(result['diagnostics']['roi_margin_px'], 128)
        self.assertEqual(result['diagnostics']['roi_xyxy'], [0, 172, 529, 429])
        self.assertEqual(trace_image_endpoints(model, [-1, 20], [30, 20])['status'], 'invalid_endpoint')
        self.assertEqual(trace_image_endpoints(model, [1, 2], [1, 2])['status'], 'coincident_endpoints')

    def test_invalid_image_is_rejected(self):
        for image in (np.zeros((3, 3, 3)), np.full((3, 3), np.nan), np.zeros((1, 3))):
            with self.assertRaises(ValueError):
                prepare_image_geodesic(image)


if __name__ == '__main__':
    unittest.main()

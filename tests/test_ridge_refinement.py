"""Synthetic local-refinement checks with no expert pilot curves."""
from pathlib import Path
import json
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ridge_refinement import prepare_refinement_model, refine_path


def ridge_image(shape=(160, 200), shift=(0, 0)):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    x = xx-shift[0]
    center = 70+10*np.sin((x-30)/130*np.pi)
    image = 200*np.exp(-((yy-shift[1]-center)/2.)**2/2)
    return image


def initializer(shift=(0, 0)):
    x = np.linspace(30, 160, 180)
    curve = np.c_[x, 70+10*np.sin((x-30)/130*np.pi)]
    # The initial image path is slightly off-center; supplied endpoints stay on
    # the ridge and are not part of the displacement error assessment.
    curve[:, 1] += 3*np.sin(np.linspace(0, np.pi, len(curve)))
    return curve + np.asarray(shift)


class RidgeRefinementTests(unittest.TestCase):
    def test_offcenter_curve_moves_toward_image_ridge_and_keeps_endpoints(self):
        model = prepare_refinement_model(ridge_image())
        initial = initializer()
        result = refine_path(model, initial)
        self.assertEqual(result['status'], 'ok')
        points = np.asarray(result['raw_points'])
        expected_y = 70+10*np.sin((points[:, 0]-30)/130*np.pi)
        before = np.mean(np.abs(initial[10:-10, 1]-(70+10*np.sin((initial[10:-10, 0]-30)/130*np.pi))))
        after = np.mean(np.abs(points[5:-5, 1]-expected_y[5:-5]))
        self.assertLess(after, before*.35)
        np.testing.assert_array_equal(points[[0, -1]], initial[[0, -1]])
        np.testing.assert_array_equal(np.asarray(result['full_points'])[[0, -1]], initial[[0, -1]])
        self.assertLessEqual(result['diagnostics']['raw_displacement_max_px'], 6.)
        self.assertLessEqual(result['diagnostics']['smoothed_distance_to_initial_max_px'], 6.+1e-8)
        self.assertLessEqual(result['diagnostics']['objective_after'], result['diagnostics']['objective_before']+1e-8)
        self.assertFalse(result['diagnostics']['uses_reference_interior'])
        json.dumps(result, allow_nan=False)

    def test_blank_image_fails_without_fabricating_refined_measurement(self):
        result = refine_path(np.zeros((160, 200)), initializer())
        self.assertEqual(result['status'], 'weak_signal')
        self.assertEqual(result['full_points'], [])
        self.assertIsNone(result['metrics'])

    def test_displacement_is_bounded_when_bright_neighbor_is_outside_corridor(self):
        yy, _ = np.mgrid[:120, :180]
        image = 200*np.exp(-((yy-70)/2.)**2/2)
        initial = np.c_[np.linspace(20, 160, 150), np.full(150, 60.)]
        result = refine_path(image, initial)
        self.assertIn(result['status'], ('weak_signal', 'unsupported_gap'))
        points = np.asarray(result['raw_points'])
        self.assertLessEqual(np.max(np.abs(points[:, 1]-60)), 6.+1e-8)
        np.testing.assert_array_equal(points[[0, -1]], initial[[0, -1]])

    def test_translation_reflection_and_reversal_are_consistent(self):
        initial = initializer()
        original = refine_path(ridge_image(), initial)
        moved = refine_path(ridge_image(shift=(5, 4)), initializer((5, 4)))
        np.testing.assert_allclose(np.asarray(moved['raw_points'])-[5, 4], original['raw_points'], atol=.55)
        image = ridge_image()
        mirrored_initial = initial.copy()
        mirrored_initial[:, 0] = image.shape[1]-1-mirrored_initial[:, 0]
        mirrored = refine_path(image[:, ::-1], mirrored_initial)
        points = np.asarray(mirrored['raw_points'])
        points[:, 0] = image.shape[1]-1-points[:, 0]
        np.testing.assert_allclose(points, original['raw_points'], atol=.55)
        reversed_result = refine_path(image, initial[::-1])
        np.testing.assert_allclose(np.asarray(reversed_result['raw_points'])[::-1], original['raw_points'], atol=.55)

    def test_repeated_runs_and_prepared_model_match_raw_image_api(self):
        image, initial = ridge_image(), initializer()
        first = refine_path(image, initial)
        model = prepare_refinement_model(image)
        second = refine_path(model, initial)
        third = refine_path(model, initial)
        self.assertEqual(first, second)
        self.assertEqual(second, third)

    def test_invalid_or_outside_initializers_fail_explicitly(self):
        model = prepare_refinement_model(ridge_image())
        for path in ([], [[1, 2]], [[1, 2], [1, 2]], [[np.nan, 3], [4, 5]], [[1, 2, 3], [4, 5, 6]]):
            self.assertEqual(refine_path(model, path)['status'], 'invalid_initial_path')
        self.assertEqual(refine_path(model, [[-1, 4], [20, 5]])['status'], 'initial_path_outside_image')
        self.assertEqual(refine_path(model, [[20, 30], [40, 30], [20, 30]])['status'], 'coincident_endpoints')


if __name__ == '__main__':
    unittest.main()

"""Check experiment-specific measurement and failure handling."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('tracing_experiments', ROOT / 'run_tracing_experiments.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
direction_spec = importlib.util.spec_from_file_location('directional_experiment', ROOT / 'run_directional_experiment.py')
direction_runner = importlib.util.module_from_spec(direction_spec)
direction_spec.loader.exec_module(direction_runner)


class TracingExperimentTests(unittest.TestCase):
    def test_failed_route_is_not_promoted_to_a_candidate(self):
        for status in ('disconnected', 'weak_signal', 'endpoint_too_far'):
            result = dict(status=status, full_points=[[0, 0], [10, 0]])
            self.assertIsNone(runner.endpoint_segment(result, 'one'))

    def test_endpoint_adapter_preserves_already_smoothed_geometry(self):
        points = [[0.125, 0.25], [5.125, 5.25], [10.125, 0.25]]
        result = dict(status='ok', full_points=points, raw_points=points)
        segment = runner.endpoint_segment(result, 'one')
        self.assertEqual(segment['full_points'], points)
        self.assertAlmostEqual(segment['waviness'], 2**0.5)
        self.assertEqual(segment['status'], 'review')

    def test_missing_full_path_error_remains_undefined(self):
        summary = runner.summarize('field', 'image_endpoint_assisted',
                                   [dict(status='partial', coverage_fraction=.8, comparison_eligible=False)], [])
        self.assertEqual(summary['matched_candidate_count'], 0)
        self.assertIsNone(summary['median_absolute_relative_waviness_error'])
        self.assertEqual(summary['human_confirmed_matches'], 0)

    def test_incompatible_previous_runs_cannot_be_combined(self):
        valid = dict(status='completed', baseline_geometry_sha256='same',
                     evaluation_parameters=runner.EVALUATION_PARAMETERS)
        direction_runner.validate_previous(valid, 'same')
        for changed in [dict(valid, status='failed'), dict(valid, baseline_geometry_sha256='other'),
                        dict(valid, evaluation_parameters=dict(distance_tolerance_px=10, endpoint_tolerance_px=10))]:
            with self.assertRaises(ValueError):
                direction_runner.validate_previous(changed, 'same')


if __name__ == '__main__':
    unittest.main()

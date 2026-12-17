"""Scope and integrity tests for local-span follow-up reporting."""
import copy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('followup_validation', ROOT / 'run_followup_validation.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class FollowupValidationTests(unittest.TestCase):
    def row(self, segment_id, status='review'):
        return dict(image_id='field', status='matched', comparison_eligible=True,
                    reference_id=14, segment_id=segment_id, auto_status=status,
                    reference_span_points=[[2., 0.], [42., 0.]],
                    reference_waviness=1., auto_waviness=1.02,
                    waviness_error=.02, relative_waviness_error=.02,
                    geometry_diagnostics=dict(reference_coverage_fraction=.96))

    def test_fragments_of_one_reference_are_not_counted_as_two_references(self):
        rows = [self.row('one', 'accepted'), self.row('two')]
        summary = runner.local_summary(rows)
        self.assertEqual(summary['n_local_comparisons'], 2)
        self.assertEqual(summary['n_unique_reference_traces'], 1)
        self.assertEqual(summary['source_auto_status_counts'], dict(accepted=1, review=1))
        self.assertEqual(summary['human_confirmed_pairs'], 0)

    def test_local_review_preserves_prediction_and_actual_coverage(self):
        original = dict(image_id='field', reference_traces=[dict(reference_id=14, points=[[0, 0], [100, 0]])],
                        segments=[dict(segment_id='one', full_points=[[2, 0], [42, 0]], status='review')])
        before = copy.deepcopy(original)
        record, display = runner.local_review_record(original, [self.row('one')])
        self.assertEqual(original, before)
        self.assertEqual(record['segments'][0]['full_points'], before['segments'][0]['full_points'])
        self.assertEqual(display[0]['coverage_fraction'], .96)
        self.assertEqual(display[0]['source_reference_id'], 14)
        self.assertEqual(record['reference_traces'][0]['points'], [[2., 0.], [42., 0.]])

    def test_wrong_dataset_or_initializer_mode_is_rejected(self):
        manifest = dict(status='completed', baseline_geometry_sha256='same', evaluation_parameters=runner.EVALUATION_PARAMETERS)
        valid = dict(field=dict(tracing_mode='image_endpoint_assisted'))
        runner.validate_initializer(manifest, 'same', valid)
        with self.assertRaises(ValueError):
            runner.validate_initializer(manifest, 'other', valid)
        with self.assertRaises(ValueError):
            runner.validate_initializer(manifest, 'same', dict(field=dict(tracing_mode='manual_waypoints')))

    def test_initializer_selection_uses_query_identity_only(self):
        path = dict(raw_points=[[0, 0], [40, 0]])
        segments = {'field_image_endpoint_assisted_r0014': path, 'other_oracle_match': {}}
        self.assertIs(runner.initializer_for_query(segments, 'field', 14), path)
        self.assertIsNone(runner.initializer_for_query(segments, 'field', 15))


if __name__ == '__main__':
    unittest.main()

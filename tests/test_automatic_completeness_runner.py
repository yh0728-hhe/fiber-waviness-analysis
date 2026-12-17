import copy
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('automatic_runner',ROOT/'run_automatic_completeness.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


class AutomaticRunnerTests(unittest.TestCase):
    def test_evaluation_span_layer_does_not_change_or_inflate_generated_proposals(self):
        original=dict(image_id='field',reference_traces=[dict(reference_id=1,points=[[20,0],[80,0]])],segments=[])
        proposals=[dict(segment_id='path',status='review',full_points=[[0,0],[100,0]],waviness=1.)]
        before=copy.deepcopy(proposals)
        rows=[dict(reference_id=1,status='matched',matched_segment_id='path',nearest_segment_id='path',
                   predicted_span_points=[[20,0],[80,0]],comparison_eligible=True,waviness_error=0.)]
        record,display=runner.extent_review_record(original,proposals,rows)
        self.assertEqual(proposals,before)
        self.assertEqual(record['n_original_nonrejected_proposals'],1)
        self.assertEqual(record['n_evaluation_only_span_layers'],1)
        self.assertEqual(record['segments'][0]['full_points'],[[0,0],[100,0]])
        self.assertEqual(display[0]['source_full_path_id'],'path')
        self.assertIn('evaluation_only_crop',record['segments'][1]['flags'])

    def test_ambiguous_span_is_displayed_without_promoting_it_to_a_unique_match(self):
        original=dict(image_id='field',reference_traces=[],segments=[])
        proposals=[dict(segment_id='path',status='review',full_points=[[0,0],[100,0]],waviness=1.)]
        rows=[dict(reference_id=1,status='ambiguous',matched_segment_id=None,nearest_segment_id='path',
                   predicted_span_points=[[20,0],[80,0]],comparison_eligible=False,waviness_error=None)]
        _,display=runner.extent_review_record(original,proposals,rows)
        self.assertIsNone(display[0]['matched_segment_id'])
        self.assertFalse(display[0]['comparison_eligible'])
        self.assertIsNone(display[0]['waviness_error'])


if __name__=='__main__':unittest.main()

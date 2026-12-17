"""Study scope, frozen settings, and source-preserving preflight checks."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('local_reference_study', ROOT / 'run_local_reference_study.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class LocalReferenceStudyTests(unittest.TestCase):
    def valid_manifest(self):
        return dict(status='completed', parameters=copy.deepcopy(study.PARAMETERS),
                    source_sha256={'src/analyze_fibers.py': study.sha256(ROOT / 'src/analyze_fibers.py')})

    def test_unfinished_changed_parameter_or_changed_generator_is_rejected(self):
        valid = self.valid_manifest()
        study.validate_baseline_manifest(valid)
        bad_params = copy.deepcopy(valid)
        bad_params['parameters']['smoothing_sigma_px'] = 3.
        for value in [dict(valid, status='failed'), bad_params,
                      dict(valid, source_sha256={'src/analyze_fibers.py': 'changed'})]:
            with self.assertRaises(ValueError):
                study.validate_baseline_manifest(value)

    def test_frozen_strata_have_explicit_boundaries_and_zero_bins(self):
        self.assertEqual(study.w_stratum(1.05), study.W_STRATA[0])
        self.assertEqual(study.w_stratum(1.20), study.W_STRATA[1])
        self.assertEqual(study.w_stratum(1.21), study.W_STRATA[2])
        self.assertIsNone(study.w_stratum(None))
        result = study.stratified_summary([])
        self.assertEqual([r['n_local_comparisons'] for r in result], [0, 0, 0])
        self.assertTrue(all(r['median_absolute_relative_waviness_error'] is None for r in result))

    def test_summary_does_not_infer_specimen_holdout_or_precision_from_fields(self):
        row = dict(image_id='one', reference_id=9, status='matched', comparison_eligible=True,
                   auto_status='review', reference_waviness=1.01, auto_waviness=1.02,
                   relative_waviness_error=.01, waviness_error=.01)
        unknown = dict(image_id='one', reference_id=None, status='unmatched', comparison_eligible=False)
        summary = study.study_summary([row, unknown], [dict(reference_traces=[dict(reference_id=9)])], 'new fields')
        self.assertEqual(summary['n_local_comparisons'], 1)
        self.assertEqual(summary['n_tested_auto_segments'], 2)
        self.assertEqual(summary['holdout_level'], 'field')
        self.assertFalse(summary['specimen_level_holdout_confirmed'])
        self.assertFalse(summary['image_wide_precision_inferred'])
        self.assertIsNone(summary['n_independent_biological_samples'])
        self.assertEqual(summary['nonmatched_status_counts'], {'unmatched': 1})
        json.dumps(summary, allow_nan=False)

    def test_failed_preflight_does_not_create_output_or_modify_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / 'baseline'
            baseline.mkdir()
            source = baseline / 'run_manifest.json'
            original = json.dumps(dict(self.valid_manifest(), status='running'))
            source.write_text(original)
            output = root / 'study'
            args = argparse.Namespace(baseline_dir=baseline, output_dir=output, study_label='held-out fields')
            with self.assertRaises(ValueError):
                study.execute(args)
            self.assertFalse(output.exists())
            self.assertEqual(source.read_text(), original)


if __name__ == '__main__':
    unittest.main()

"""Preflight integrity checks for the independent-reference entry point."""
import argparse
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('reference_runner', ROOT / 'run_reference_validation.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class ReferenceRunnerTests(unittest.TestCase):
    def fixture(self, root, **changes):
        data = root / 'data'
        data.mkdir(exist_ok=True)
        for name in ('image.tif', 'smooth.mat'):
            (data / name).write_bytes(b'preflight does not decode inputs')
        row = dict(image_id='field_one', image_path='data/image.tif',
                   smooth_trace_path='data/smooth.mat', coordinate_order='xy',
                   coordinate_origin='1', raw_trace_path='')
        row.update(changes)
        path = root / 'manifest.csv'
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return path

    def test_root_manifest_allows_sibling_output_and_dry_run_is_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            output = root / 'runs' / 'pilot'
            args = argparse.Namespace(manifest=manifest, output_dir=output,
                                      distance_tolerance_px=5., endpoint_tolerance_px=10., dry_run=True)
            self.assertEqual(runner.execute(args), 0)
            self.assertFalse(output.exists())
            self.assertEqual((root / 'data/image.tif').read_bytes(), b'preflight does not decode inputs')

    def test_missing_coordinate_convention_fails_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root, coordinate_origin='')
            with self.assertRaisesRegex(ValueError, 'coordinate_origin'):
                runner.read_manifest(manifest)
            self.assertFalse((root / 'runs').exists())

    def test_source_and_existing_result_directories_are_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            rows = runner.read_manifest(manifest)
            with self.assertRaisesRegex(ValueError, 'outside'):
                runner.check_output(root / 'data' / 'output', manifest, rows)
            output = root / 'results'
            output.mkdir()
            sentinel = output / 'keep.txt'
            sentinel.write_text('original')
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                runner.check_output(output, manifest, rows)
            self.assertEqual(sentinel.read_text(), 'original')

    def test_nonfinite_tolerances_fail_even_in_dry_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            for value in (float('nan'), float('inf')):
                args = argparse.Namespace(manifest=manifest, output_dir=root / 'runs',
                                          distance_tolerance_px=value, endpoint_tolerance_px=10., dry_run=True)
                with self.assertRaisesRegex(ValueError, 'finite'):
                    runner.execute(args)
            self.assertFalse((root / 'runs').exists())


if __name__ == '__main__':
    unittest.main()

"""Offline report integrity; browser interaction is checked separately."""
import copy
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('reference_review_builder', ROOT / 'src/build_reference_review.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class ReferenceReviewTests(unittest.TestCase):
    def fixture(self, output):
        Image.new('L', (13, 9), color=120).save(output / 'preview.jpg')
        return [dict(image_id='field_one', width=26, height=18, preview='preview.jpg',
                     reference_traces=[dict(reference_id=7, points=[[1.125, 2.25], [8.75, 3.125]])],
                     segments=[dict(segment_id='auto_one', status='review',
                                    full_points=[[1.23456789, 2.3456789], [8.7654321, 3.1234567]],
                                    points=[[1.23, 2.35], [8.77, 3.12]], waviness=1.001)])]

    def embedded(self, path):
        match = re.search(r'<script id="referenceData" type="application/json">(.*?)</script>',
                          path.read_text(), re.S)
        return json.loads(match.group(1))

    def test_all_review_modes_use_english_content_and_language_metadata(self):
        modes = ('full_auto', 'eligibility_only', 'auto_reconnected', 'endpoint_assisted',
                 'image_endpoint_assisted', 'directional_image_endpoint_assisted',
                 'beam_endpoint_assisted', 'refined_endpoint_assisted',
                 'local_segment_validation', 'automatic_extent_baseline',
                 'automatic_curved_gaps', 'automatic_streamlines')
        for source in (ROOT / 'src/build_reference_review.py', Path(__file__)):
            self.assertIsNone(re.search(r'[\u4e00-\u9fff]', source.read_text()), source.name)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            records = self.fixture(output)
            rows = [dict(image_id='field_one', reference_id=7, status='partial')]
            for mode in modes:
                with self.subTest(mode=mode):
                    html = builder.build_reference_review(output, records, rows, tracing_mode=mode).read_text()
                    self.assertIn('<html lang="en">', html)
                    self.assertIn('<title>Manual fiber reference review</title>', html)
                    self.assertIsNone(re.search(r'[\u4e00-\u9fff]', html))
                    self.assertNotIn('zh-Hant', html)

    def test_self_contained_report_preserves_full_precision_and_original_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            records = self.fixture(output)
            original = copy.deepcopy(records)
            rows = [dict(image_id='field_one', reference_id=7, status='partial',
                         waviness_error=None, note='</script><script>not markup</script>')]
            path = builder.build_reference_review(output, records, rows)
            data = self.embedded(path)
            image = data['images'][0]
            self.assertEqual((image['width'], image['height']), (26, 18))
            self.assertEqual(image['segments'][0]['points'], records[0]['segments'][0]['full_points'])
            self.assertTrue(image['preview'].startswith('data:image/jpeg;base64,'))
            self.assertIsNone(data['rows'][0]['waviness_error'])
            self.assertEqual(data['rows'][0]['note'], rows[0]['note'])
            self.assertNotIn('<script src=', path.read_text())
            self.assertNotIn('</script><script>not markup', path.read_text())
            self.assertEqual(records, original)

    def test_decision_storage_is_tied_to_full_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            records = self.fixture(output)
            rows = [dict(image_id='field_one', reference_id=7, status='partial')]
            first = self.embedded(builder.build_reference_review(output, records, rows))['storage_key']
            records[0]['segments'][0]['full_points'][0][0] += 0.01
            second = self.embedded(builder.build_reference_review(output, records, rows))['storage_key']
            self.assertNotEqual(first, second)

    def test_orphaned_comparison_is_not_silently_rendered(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            records = self.fixture(output)
            with self.assertRaisesRegex(ValueError, 'no reference trace'):
                builder.build_reference_review(output, records,
                                               [dict(image_id='field_one', reference_id=99)])

    def test_assisted_mode_is_visible_and_does_not_rewrite_embedded_data(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            records = self.fixture(output)
            rows = [dict(image_id='field_one', reference_id=7, status='partial', note='Original automatic curve note')]
            path = builder.build_reference_review(output, records, rows, tracing_mode='image_endpoint_assisted')
            data = self.embedded(path)
            self.assertEqual(data['tracing_mode'], 'image_endpoint_assisted')
            self.assertEqual(data['rows'][0]['note'], 'Original automatic curve note')
            self.assertIn('do not measure fully automatic detection accuracy', path.read_text())
            self.assertIn('Selected endpoint-assisted curve waviness', path.read_text())
            assisted_key = data['storage_key']
            full_key = self.embedded(builder.build_reference_review(output, records, rows))['storage_key']
            self.assertNotEqual(assisted_key, full_key)

    def test_local_mode_distinguishes_span_from_whole_fiber_and_exports_source_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            records = self.fixture(output)
            rows = [dict(image_id='field_one', reference_id=7, source_reference_id=14, status='matched')]
            html = builder.build_reference_review(output, records, rows, tracing_mode='local_segment_validation').read_text()
            self.assertIn('Local-span candidate', html)
            self.assertNotIn('Whole-span candidate', html)
            self.assertIn("'source_reference_id'", html)
            self.assertIn('not whole-fiber reconstructions', html)

    def automatic_fixture(self, output):
        records = self.fixture(output)
        records[0]['segments'].append(dict(segment_id='auto_one_eval_ref7', status='review',
                                           flags=['evaluation_only_crop', 'not_an_additional_generated_path'],
                                           full_points=[[2., 2.5], [7., 3.]], waviness=1.002))
        rows = [dict(image_id='field_one', reference_id=7, source_reference_id=14,
                     status='matched', source_full_path_id='auto_one',
                     matched_segment_id='auto_one_eval_ref7', nearest_segment_id='auto_one_eval_ref7',
                     waviness_error=.001)]
        return records, rows

    def test_auto_extent_ui_distinguishes_evaluation_crop_without_changing_data_or_decision_key(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            records, rows = self.automatic_fixture(output)
            original = copy.deepcopy((records, rows))
            path = builder.build_reference_review(output, records, rows, tracing_mode='automatic_streamlines')
            html, data = path.read_text(), self.embedded(path)
            # Frozen before this presentation-only change. Existing decisions
            # about exactly these geometries must keep their storage namespace.
            self.assertEqual(data['storage_key'], 'fiber-reference-review-v1-feddad2f3c9ad23b6c43')
            self.assertEqual((records, rows), original)
            self.assertEqual(data['rows'], rows)
            self.assertEqual(data['images'][0]['segments'][0]['points'], records[0]['segments'][0]['full_points'])
            self.assertIn('Evaluation-only crop waviness', html)
            self.assertIn('Matched-extent W difference (evaluation crop − manual)', html)
            self.assertIn('Full source proposal: ', html)
            self.assertIn('View full source proposal', html)
            self.assertIn('Gray dashes: full source proposal', html)
            self.assertIn('Confirm path identity within the annotated extent', html)
            self.assertIn('does not confirm a complete biological fiber instance', html)
            self.assertNotIn('Confirm the same fiber span', html)

    @unittest.skipUnless(shutil.which('node'), 'Node is used only for optional offline JS logic checks')
    def test_crop_source_lookup_and_csv_export_keep_original_reference_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            records, rows = self.automatic_fixture(output)
            path = builder.build_reference_review(output, records, rows, tracing_mode='automatic_streamlines')
            html, data = path.read_text(), self.embedded(path)
            script = re.findall(r'<script(?:\s[^>]*)?>(.*?)</script>', html, re.S)[-1]
            syntax_path = output / 'review_script.js'
            syntax_path.write_text(script)
            subprocess.run(['node', '--check', str(syntax_path)], check=True, capture_output=True)
            functions = '\n'.join(re.search(r'function '+name+r'\([^\n]*\n', script).group(0)
                                  for name in ['key', 'isEvaluationCrop', 'sourceIdForSegment', 'csvCell', 'exportCsv'])
            # Exercise the serialization and lookup logic without opening or
            # controlling a browser. The fake sink only captures CSV bytes.
            harness = "const DATA="+json.dumps(data)+";const decisions={};const rowMap=new Map(DATA.rows.map(r=>[key(r.image_id,r.reference_id),r]));\n"+functions+"""
let captured='';
global.Blob=class {constructor(parts){captured=parts.join('')}};
global.URL={createObjectURL:()=>'',revokeObjectURL:()=>{}};
global.document={createElement:()=>({click(){},remove(){}}),body:{appendChild(){}}};
global.setTimeout=()=>{};
if(sourceIdForSegment(DATA.images[0],'auto_one_eval_ref7')!=='auto_one')throw Error('crop source lost');
if(sourceIdForSegment(DATA.images[0],'auto_one')!==null)throw Error('full source mislabeled as crop');
exportCsv();process.stdout.write(JSON.stringify(captured));
"""
            result = subprocess.run(['node', '-e', harness], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            import csv
            import io
            exported = list(csv.DictReader(io.StringIO(json.loads(result.stdout).lstrip('\ufeff'))))
            self.assertEqual(exported[0]['reference_id'], '7')
            self.assertEqual(exported[0]['source_reference_id'], '14')
            self.assertEqual(exported[0]['chosen_segment_id'], 'auto_one_eval_ref7')
            self.assertEqual(exported[0]['source_full_path_id'], 'auto_one')
            self.assertEqual(exported[0]['selection_is_evaluation_crop'], 'true')


if __name__ == '__main__':
    unittest.main()

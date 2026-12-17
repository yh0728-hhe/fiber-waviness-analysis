#!/usr/bin/env python3
"""Explore image-only reconnection and endpoint-assisted tracing separately.

The intermediate expert curves are used only for evaluation. Endpoint-assisted
results are conditional on supplied endpoints and are not automatic detection.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
import gzip
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from run_reference_validation import sha256, write_json, write_csv, save_static_images, check_output

LINK_PARAMETERS = dict(max_gap_px=12.0, max_angle_degrees=25.0, min_component_length_px=10.0)
EVALUATION_PARAMETERS = dict(distance_tolerance_px=5.0, endpoint_tolerance_px=10.0)
METHOD_NAMES = dict(baseline='Original fully automatic baseline', eligibility_only='Fragment eligibility only',
                    auto_reconnected='Fully automatic fragment reconnection', endpoint_assisted='Skeleton endpoint assistance',
                    image_endpoint_assisted='Continuous-image endpoint assistance')


def load_baseline(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'run_manifest.json').read_text())
    if manifest['status'] != 'completed':
        raise ValueError('Baseline run must have completed successfully.')
    for group in manifest['inputs']:
        for item in group.values():
            if sha256(item['path']) != item['sha256']:
                raise ValueError(f'Baseline source changed: {item["path"]}')
    with gzip.open(directory / 'full_trace_geometry.json.gz', 'rt') as handle:
        records = json.load(handle)
    rows = json.loads((directory / 'match_diagnostics.json').read_text())
    with (directory / 'reference_manifest_resolved.csv').open(encoding='utf-8-sig', newline='') as handle:
        inputs = {row['image_id']: row for row in csv.DictReader(handle)}
    return records, rows, inputs


def evaluate(record, segments, mode):
    from reference_matching import compare_references
    references = record['reference_traces']
    rows = compare_references([r['points'] for r in references], segments, **EVALUATION_PARAMETERS)
    for row, ref in zip(rows, references):
        row.update(image_id=record['image_id'], reference_id=ref['reference_id'],
                   mode=mode, human_review='pending',
                   endpoints_from_reference=mode in ('endpoint_assisted', 'image_endpoint_assisted'),
                   intermediate_reference_points_used_for_tracing=False)
    return rows


def summarize(image_id, mode, rows, segments):
    errors = [r['relative_waviness_error'] for r in rows if r.get('comparison_eligible')]
    return dict(image_id=image_id, mode=mode, n_reference_traces=len(rows),
                n_segments=len(segments), n_nonrejected_segments=sum(s['status'] != 'rejected' for s in segments),
                status_counts=dict(Counter(r['status'] for r in rows)),
                matched_candidate_count=sum(r['status'] == 'matched' for r in rows),
                median_reference_coverage=float(np.median([r['coverage_fraction'] for r in rows])),
                n_waviness_comparisons=len(errors),
                median_absolute_relative_waviness_error=float(np.median(np.abs(errors))) if errors else None,
                maximum_absolute_relative_waviness_error=float(np.max(np.abs(errors))) if errors else None,
                human_confirmed_matches=0)


def save_method(record, rows, mode, raw, output):
    from analyze_fibers import preview_array
    method_dir = output / mode
    (method_dir / 'images').mkdir(parents=True, exist_ok=True)
    record['baseline_stats'] = record.pop('stats', {})
    record['stats'] = dict(n_segments=len(record['segments']),
                           status_counts=dict(Counter(s['status'] for s in record['segments'])))
    record['tracing_mode'] = mode
    record['_raw'], record['_preview'] = raw, preview_array(raw)
    save_static_images(record, method_dir)
    panel_path = method_dir / 'images' / f'{record["image_id"]}_comparison.png'
    panel = Image.open(panel_path).convert('RGB')
    drawing = ImageDraw.Draw(panel)
    drawing.rectangle((panel.width // 2, 0, panel.width, 33), fill='#111923')
    label = 'Endpoint-assisted paths; human review required' if mode.endswith('endpoint_assisted') else 'Image-only experiment; human review required'
    drawing.text((panel.width // 2 + 12, 10), label, fill='white')
    panel.save(panel_path)
    return record


def endpoint_segment(result, segment_id):
    """Adapt a successful image-only query without replacing its geometry."""
    points = result.get('full_points')
    if result.get('status') != 'ok' or points is None or len(points) < 2:
        return None
    points = np.asarray(points, dtype=float)
    if not np.isfinite(points).all():
        raise ValueError('Tracer returned nonfinite points.')
    # The path is already smoothed by the tracer; measure its supplied polyline.
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    distance = float(np.linalg.norm(points[-1] - points[0]))
    return dict(segment_id=segment_id, status='review', flags=['endpoint_assisted', 'requires_human_review'],
                full_points=points.tolist(), raw_points=result.get('raw_points', points.tolist()),
                points=points[::3].tolist() + [points[-1].tolist()], contour_length_px=length,
                end_to_end_px=distance, waviness=length / distance if distance > 1e-8 else None,
                tracing_diagnostics=result.get('diagnostics', {}))


def execute(args):
    output = args.output_dir.resolve()
    baseline = args.baseline_dir.resolve()
    if output == baseline or baseline in output.parents or output in baseline.parents:
        raise ValueError('Use a separate output directory outside the baseline run.')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Refusing to overwrite an existing experiment.')
    records, baseline_rows, inputs = load_baseline(baseline)
    output = check_output(output, baseline / 'reference_manifest_resolved.csv', list(inputs.values()))
    output.mkdir(parents=True, exist_ok=True)
    # Written before tracing. The same settings are used for both conditions.
    plan = dict(status='running', started_at=datetime.now(timezone.utc).isoformat(),
                baseline_dir=str(baseline), baseline_geometry_sha256=sha256(baseline / 'full_trace_geometry.json.gz'),
                study_split='development; these two images are not a held-out test',
                link_parameters=LINK_PARAMETERS, evaluation_parameters=EVALUATION_PARAMETERS,
                endpoint_graph_parameters='fixed module defaults; reported per image',
                intermediate_reference_points_used_for_tracing=False,
                python=sys.version,
                versions={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-image', 'Pillow')},
                source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in
                               [Path(__file__).resolve(), ROOT / 'run_reference_validation.py', *sorted((ROOT / 'src').glob('*.py'))]})
    write_json(output / 'experiment_manifest.json', plan)
    method_records = {mode: [] for mode in ('eligibility_only', 'auto_reconnected', 'endpoint_assisted', 'image_endpoint_assisted')}
    method_rows = {mode: [] for mode in method_records}
    summaries, diagnostics = [], []
    try:
        from link_segments import link_segments
        from endpoint_tracing import prepare_endpoint_graph, trace_endpoints
        from image_geodesic import prepare_image_geodesic, trace_image_endpoints
        from reference_matching import compare_references
        from build_reference_review import build_reference_review
        for original in records:
            image_id = original['image_id']
            with Image.open(inputs[image_id]['image_path']) as image:
                raw = np.asarray(image)
            if raw.shape != (original['height'], original['width']):
                raise ValueError('Baseline geometry and image dimensions differ.')
            base_rows = [r for r in baseline_rows if r['image_id'] == image_id]
            summaries.append(summarize(image_id, 'baseline', base_rows, original['segments']))
            for mode, enabled in [('eligibility_only', False), ('auto_reconnected', True)]:
                print(f'{image_id}: {mode}', flush=True)
                segments, diag = link_segments(raw, original['segments'], enable_linking=enabled, **LINK_PARAMETERS)
                record = copy.deepcopy(original)
                record['segments'] = segments
                rows = evaluate(record, segments, mode)
                summaries.append(summarize(image_id, mode, rows, segments))
                diagnostics.append({**diag, 'image_id': image_id, 'mode': mode})
                method_records[mode].append(save_method(record, rows, mode, raw, output))
                method_rows[mode].extend(rows)

            for mode, prepare, trace in [
                ('endpoint_assisted', prepare_endpoint_graph, trace_endpoints),
                ('image_endpoint_assisted', prepare_image_geodesic, trace_image_endpoints),
            ]:
                print(f'{image_id}: preparing {mode}', flush=True)
                model = prepare(raw)
                result_segments, assisted_rows, query_results = [], [], []
                start_time = time.monotonic()
                for index, reference in enumerate(original['reference_traces']):
                    # Only the two clicked endpoints cross the tracing API boundary.
                    reference_points = np.asarray(reference['points'], dtype=float)
                    result = trace(model, reference_points[0].copy(), reference_points[-1].copy())
                    segment = endpoint_segment(result, f'{image_id}_{mode}_r{reference["reference_id"]:04d}')
                    if segment:
                        segment['flags'] = [mode, 'requires_human_review']
                    current = compare_references([reference_points], [segment] if segment else [], **EVALUATION_PARAMETERS)[0]
                    current.update(image_id=image_id, reference_id=reference['reference_id'],
                                   mode=mode, human_review='pending', endpoints_from_reference=True,
                                   intermediate_reference_points_used_for_tracing=False,
                                   tracing_status=result.get('status'), tracing_diagnostics=result.get('diagnostics', {}))
                    assisted_rows.append(current)
                    query_results.append(dict(reference_id=reference['reference_id'], **result))
                    if segment:
                        result_segments.append(segment)
                    if (index + 1) % 10 == 0:
                        print(f'  {mode} {index + 1}/{len(original["reference_traces"])}; {time.monotonic()-start_time:.1f}s', flush=True)
                record = copy.deepcopy(original)
                record['segments'] = result_segments
                summaries.append(summarize(image_id, mode, assisted_rows, result_segments))
                diagnostics.append(dict(image_id=image_id, mode=mode,
                                        tracing_status_counts=dict(Counter(r['status'] for r in query_results)),
                                        parameters=getattr(model, 'parameters', None)))
                method_records[mode].append(save_method(record, assisted_rows, mode, raw, output))
                method_rows[mode].extend(assisted_rows)
                write_json(output / f'{image_id}_{mode}_queries.json', query_results)

        for mode, current_records in method_records.items():
            current_dir = output / mode
            write_csv(current_dir / 'comparison.csv', method_rows[mode])
            write_json(current_dir / 'match_diagnostics.json', method_rows[mode])
            with gzip.open(current_dir / 'full_trace_geometry.json.gz', 'wt') as handle:
                json.dump(current_records, handle, allow_nan=False)
            build_reference_review(current_dir, current_records, method_rows[mode], tracing_mode=mode)
        write_json(output / 'summary.json', summaries)
        write_json(output / 'tracing_diagnostics.json', diagnostics)
        write_csv(output / 'method_summary.csv', summaries)
        lines = ['# Tracing development experiments', '',
                 'This round compares fixed-parameter methods on the same two development images. Whole-path associations remain geometric candidates without independent human confirmation.', '',
                 '| Image | Method | Whole-path candidates / references | Median reference-path coverage | Matched-subset median absolute relative W difference |',
                 '|---|---|---:|---:|---:|']
        for s in summaries:
            error = s['median_absolute_relative_waviness_error']
            lines.append(f'| {s["image_id"]} | {METHOD_NAMES[s["mode"]]} | {s["matched_candidate_count"]}/{s["n_reference_traces"]} | {s["median_reference_coverage"]:.1%} | {error:.2%} |' if error is not None else
                         f'| {s["image_id"]} | {METHOD_NAMES[s["mode"]]} | {s["matched_candidate_count"]}/{s["n_reference_traces"]} | {s["median_reference_coverage"]:.1%} | — |')
        lines += ['', '## Methods and limits', '',
                  '- Original fully automatic baseline: the first pilot results are preserved unchanged.',
                  '- Fragment eligibility only: uses the same fragment-admission rules as reconnection but makes no joins, separating admission effects from reconnection effects.',
                  '- Fully automatic fragment reconnection: uses image pixels, endpoint distance, tangent direction, and gap signal; it does not use John\'s endpoints or intermediate curve.',
                  '- Skeleton endpoint assistance: receives only John\'s start and end points and searches a skeleton that retains crossings; it does not bridge disconnected mask components.',
                  '- Continuous-image endpoint assistance: receives only John\'s start and end points. The intermediate route follows continuous image costs and is screened for image support and unsupported gaps. Neither endpoint-assisted result is fully automatic detection accuracy.',
                  '- All methods retain the first pilot\'s 5 px path and 10 px endpoint criteria; scoring was not relaxed to increase match counts.',
                  '- Differences describe only the geometrically eligible subset, not measurement accuracy for every fiber. These two images are development data; new held-out fields/specimens are needed to assess generalization.', '',
                  '## Per-reference review', '',
                  '- [Fully automatic reconnection review](auto_reconnected/review.html)',
                  '- [Continuous-image endpoint-assisted review](image_endpoint_assisted/review.html)',
                  '- [Skeleton endpoint-assisted control](endpoint_assisted/review.html)',
                  '- [Fragment-eligibility control](eligibility_only/review.html)', '',
                  'Results, human decisions, and complete coordinates are kept separately for each method. Annotations are sparse; unannotated regions are not treated as negative examples.', '']
        (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
        plan.update(status='completed', completed_at=datetime.now(timezone.utc).isoformat())
        write_json(output / 'experiment_manifest.json', plan)
    except Exception as exc:
        plan.update(status='failed', error=str(exc))
        write_json(output / 'experiment_manifest.json', plan)
        raise
    print(output / 'REPORT.md')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    raise SystemExit(execute(parser.parse_args()))

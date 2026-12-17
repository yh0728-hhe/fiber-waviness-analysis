#!/usr/bin/env python3
"""Evaluate a fixed, image-direction-aware, endpoint-assisted path method."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from run_reference_validation import check_output, sha256, write_csv, write_json
from run_tracing_experiments import load_baseline, endpoint_segment, summarize, save_method, EVALUATION_PARAMETERS

MODE = 'directional_image_endpoint_assisted'


def validate_previous(manifest, geometry_hash):
    if manifest['status'] != 'completed':
        raise ValueError('The previous experiment must have completed successfully.')
    if manifest.get('baseline_geometry_sha256') != geometry_hash:
        raise ValueError('Previous experiment uses different baseline geometry.')
    if manifest.get('evaluation_parameters') != EVALUATION_PARAMETERS:
        raise ValueError('Previous experiment uses different evaluation parameters.')


def execute(args):
    baseline, previous = args.baseline_dir.resolve(), args.previous_experiment_dir.resolve()
    output = args.output_dir.resolve()
    for source in (baseline, previous):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Output must be separate from previous experiments.')
    records, _, inputs = load_baseline(baseline)
    output = check_output(output, baseline / 'reference_manifest_resolved.csv', list(inputs.values()))
    output.mkdir(parents=True, exist_ok=True)
    summary_path = previous / 'summary.json'
    validate_previous(json.loads((previous / 'experiment_manifest.json').read_text()),
                      sha256(baseline / 'full_trace_geometry.json.gz'))
    previous_summary = json.loads(summary_path.read_text())
    sources = [Path(__file__).resolve(), ROOT / 'run_reference_validation.py', ROOT / 'run_tracing_experiments.py', *sorted((ROOT / 'src').glob('*.py'))]
    plan = dict(status='running', started_at=datetime.now(timezone.utc).isoformat(), mode=MODE,
                study_split='development; no independent test accuracy claimed',
                endpoints_from_reference=True, intermediate_reference_points_used_for_tracing=False,
                grid_spacing_px=args.grid_spacing_px, max_states=args.max_states,
                evaluation_parameters=EVALUATION_PARAMETERS,
                baseline_geometry_sha256=sha256(baseline / 'full_trace_geometry.json.gz'),
                previous_summary_sha256=sha256(summary_path), python=sys.version,
                versions={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-image', 'Pillow')},
                source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources})
    write_json(output / 'experiment_manifest.json', plan)
    for source in sources:
        target = output / 'source_snapshot' / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    result_records, all_rows, summaries, diagnostics = [], [], [], []
    try:
        from directional_geodesic import prepare_directional_geodesic, trace_directional_endpoints
        from reference_matching import compare_references
        from build_reference_review import build_reference_review
        for record in records:
            image_id = record['image_id']
            with Image.open(inputs[image_id]['image_path']) as im:
                raw = np.asarray(im)
            print(f'{image_id}: preparing direction-aware image graph', flush=True)
            model = prepare_directional_geodesic(raw, grid_spacing_px=args.grid_spacing_px, max_states=args.max_states)
            plan.setdefault('directional_parameters_by_image', {})[image_id] = dict(model.parameters)
            write_json(output / 'experiment_manifest.json', plan)
            current_rows, queries, segments = [], [], []
            started = time.monotonic()
            for index, reference in enumerate(record['reference_traces']):
                points = np.asarray(reference['points'], dtype=float)
                result = trace_directional_endpoints(model, points[0].copy(), points[-1].copy())
                segment = endpoint_segment(result, f'{image_id}_directional_r{reference["reference_id"]:04d}')
                if segment:
                    segment['flags'] = [MODE, 'requires_human_review']
                    segments.append(segment)
                row = compare_references([points], [segment] if segment else [], **EVALUATION_PARAMETERS)[0]
                row.update(image_id=image_id, reference_id=reference['reference_id'], mode=MODE,
                           human_review='pending', endpoints_from_reference=True,
                           intermediate_reference_points_used_for_tracing=False,
                           tracing_status=result['status'], tracing_diagnostics=result.get('diagnostics', {}))
                current_rows.append(row)
                queries.append(dict(reference_id=reference['reference_id'], **result))
                if (index + 1) % 10 == 0:
                    print(f'  {index + 1}/{len(record["reference_traces"])} queries; {time.monotonic()-started:.1f}s', flush=True)
            record['segments'] = segments
            # Reuse the export helper while keeping the directional run self-contained.
            staging = output / 'exports'
            result_records.append(save_method(record, current_rows, MODE, raw, staging))
            summaries.append(summarize(image_id, MODE, current_rows, segments))
            diagnostics.append(dict(image_id=image_id, status_counts=dict(Counter(q['status'] for q in queries)),
                                    parameters=model.parameters, elapsed_seconds=time.monotonic()-started))
            all_rows.extend(current_rows)
            write_json(output / f'{image_id}_queries.json', queries)
        image_source = output / 'exports' / MODE / 'images'
        image_source.rename(output / 'images')
        (output / 'exports' / MODE).rmdir()
        (output / 'exports').rmdir()
        write_csv(output / 'comparison.csv', all_rows)
        write_json(output / 'match_diagnostics.json', all_rows)
        write_json(output / 'summary.json', summaries)
        write_json(output / 'tracing_diagnostics.json', diagnostics)
        with gzip.open(output / 'full_trace_geometry.json.gz', 'wt') as handle:
            json.dump(result_records, handle, allow_nan=False)
        build_reference_review(output, result_records, all_rows, tracing_mode=MODE)
        combined = previous_summary + summaries
        write_csv(output / 'combined_method_summary.csv', combined)
        lines = ['# Direction-aware tracing: development experiment', '',
                 f'This run uses a {args.grid_spacing_px} px grid, image-direction and turning costs, and preserves the supplied subpixel endpoints. Endpoints come from manual annotations; reference interior points, length, and extent are unavailable to the tracer. This is not a direction-only ablation.', '',
                 'Association retains the original 5 px path / 10 px endpoint and bidirectional-coverage criteria. Results are geometric candidates without expert confirmation; both images are previously used development data.', '',
                 '| Image | Method | Whole-path candidates | Matched-subset median absolute relative W difference |', '|---|---|---:|---:|']
        for image_id in [r['image_id'] for r in records]:
            for s in combined:
                if s['image_id'] != image_id or s['mode'] not in ('baseline', 'auto_reconnected', 'image_endpoint_assisted', MODE):
                    continue
                name = {'baseline':'Original fully automatic baseline', 'auto_reconnected':'Fully automatic reconnection', 'image_endpoint_assisted':'Continuous-image endpoint assistance', MODE:f'Direction-aware endpoint assistance ({args.grid_spacing_px} px)'}[s['mode']]
                value = s['median_absolute_relative_waviness_error']
                error = f'{value:.2%}' if value is not None else '—'
                lines.append(f'| {image_id} | {name} | {s["matched_candidate_count"]}/{s["n_reference_traces"]} | {error} |')
        lines += ['', '## Review', '', '- [Interactive reviewer](review.html)', '- [Per-reference comparison CSV](comparison.csv)',
                  '- [All-method summary](combined_method_summary.csv)', '',
                  'Endpoint agreement is an input condition, not independent evidence of success. Inspect whether the intermediate route follows the same fiber, especially at crossings, shortcuts, and bright-network detours.',
                  'Differences describe only the subset that passes geometric criteria; excluded candidates do not enter the error summary. This is not fully automatic detection accuracy and does not support CD/DMSO biological differences.',
                  'Fixed costs and resource limits are recorded in tracing_diagnostics.json; source snapshots and hashes are retained in source_snapshot/ and experiment_manifest.json.', '']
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
    parser.add_argument('--previous-experiment-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--grid-spacing-px', type=int, choices=(1, 2), default=2)
    parser.add_argument('--max-states', type=int, default=2_000_000)
    raise SystemExit(execute(parser.parse_args()))

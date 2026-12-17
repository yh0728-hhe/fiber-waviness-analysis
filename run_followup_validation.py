#!/usr/bin/env python3
"""Separate local segment measurement validation from full-curve recovery."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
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


def validate_initializer(manifest, baseline_hash, records):
    if manifest.get('status') != 'completed' or manifest.get('baseline_geometry_sha256') != baseline_hash:
        raise ValueError('Initializer must come from a completed experiment on the same baseline.')
    if manifest.get('evaluation_parameters') != EVALUATION_PARAMETERS:
        raise ValueError('Initializer experiment used different evaluation settings.')
    if any(r.get('tracing_mode') != 'image_endpoint_assisted' for r in records.values()):
        raise ValueError('Use the frozen continuous-image endpoint-assisted initializer.')


def initializer_for_query(segments, image_id, reference_id):
    """Query identity selects the initializer; GT-scored associations never do."""
    return segments.get(f'{image_id}_image_endpoint_assisted_r{reference_id:04d}')


def local_summary(rows):
    matched = [r for r in rows if r['status'] == 'matched' and r.get('comparison_eligible')]
    return dict(n_tested_auto_segments=len(rows), n_local_comparisons=len(matched),
                n_unique_reference_traces=len({(r['image_id'], r['reference_id']) for r in matched}),
                source_auto_status_counts=dict(Counter(r['auto_status'] for r in matched)),
                median_absolute_relative_waviness_error=float(np.median([abs(r['relative_waviness_error']) for r in matched])) if matched else None,
                p90_absolute_relative_waviness_error=float(np.quantile([abs(r['relative_waviness_error']) for r in matched], .9)) if matched else None,
                median_absolute_waviness_error=float(np.median([abs(r['waviness_error']) for r in matched])) if matched else None,
                maximum_absolute_relative_waviness_error=max((abs(r['relative_waviness_error']) for r in matched), default=None),
                mean_signed_waviness_error=float(np.mean([r['waviness_error'] for r in matched])) if matched else None,
                human_confirmed_pairs=0,
                scope='conditional geometry-matched LOCAL auto segments; not full fibers, accuracy, or precision')


def local_review_record(original, rows):
    """Each display reference is the expert's evaluated span, never a new trace."""
    record = copy.deepcopy(original)
    selected = [r for r in rows if r['status'] == 'matched' and r.get('comparison_eligible')]
    references, review_rows, selected_ids, sequence = [], [], set(), defaultdict(int)
    for row in selected:
        source_id = row['reference_id']
        sequence[source_id] += 1
        display_id = f'{source_id}–{sequence[source_id]}'
        references.append(dict(reference_id=display_id, points=row['reference_span_points'], source_reference_id=source_id))
        display = dict(row)
        display.update(reference_id=display_id, source_reference_id=source_id,
                       matched_segment_id=row['segment_id'], nearest_segment_id=row['segment_id'],
                       source_auto_segment_id=row['segment_id'], coverage_fraction=None,
                       best_individual_coverage_fraction=None)
        # The actual bidirectional geometry values remain in the exported row.
        # The review coverage is taken from the evaluated common-span candidate.
        diag = row.get('matched_diagnostics') or row.get('geometry_diagnostics') or {}
        coverage = diag.get('reference_coverage_fraction')
        if coverage is not None:
            display['coverage_fraction'] = coverage
            display['best_individual_coverage_fraction'] = coverage
        review_rows.append(display)
        selected_ids.add(row['segment_id'])
    record['reference_traces'] = references
    record['segments'] = [s for s in record['segments'] if s['segment_id'] in selected_ids]
    return record, review_rows


def plot_local(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected = [r for r in rows if r.get('comparison_eligible') and r['status'] == 'matched']
    if not selected:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for status, color in [('accepted', '#109c8a'), ('review', '#d39531')]:
        subset = [r for r in selected if r['auto_status'] == status]
        x = [r['reference_waviness'] for r in subset]
        y = [r['auto_waviness'] for r in subset]
        axes[0].scatter(x, y, s=25, color=color, alpha=.75, label=f'Auto QC {status} (n={len(subset)})')
        axes[1].scatter(x, np.subtract(y, x), s=25, color=color, alpha=.75)
    all_values = [r[k] for r in selected for k in ('reference_waviness', 'auto_waviness')]
    lo, hi = min(all_values), max(all_values)
    axes[0].plot([lo, hi], [lo, hi], '--', color='#555555', lw=1)
    axes[1].axhline(0, color='#555555', lw=1)
    axes[0].set(xlabel='Expert W on corresponding local span', ylabel='Automatic segment W', title='Local measurement agreement')
    axes[1].set(xlabel='Expert W on corresponding local span', ylabel='Automatic W − expert W', title='Signed differences, including outliers')
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle('Geometry-matched candidates only; correlated fragments; no independent accuracy claim', fontsize=10)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def execute(args):
    baseline, initializer, output = args.baseline_dir.resolve(), args.initializer_dir.resolve(), args.output_dir.resolve()
    for source in (baseline, initializer):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Use a fresh output directory separate from previous runs.')
    records, _, inputs = load_baseline(baseline)
    output = check_output(output, baseline / 'reference_manifest_resolved.csv', list(inputs.values()))
    with gzip.open(initializer / 'full_trace_geometry.json.gz', 'rt') as handle:
        initializer_records = {r['image_id']: r for r in json.load(handle)}
    validate_initializer(json.loads((initializer.parent / 'experiment_manifest.json').read_text()),
                         sha256(baseline / 'full_trace_geometry.json.gz'), initializer_records)
    output.mkdir(parents=True)
    sources = [Path(__file__).resolve(), ROOT / 'run_reference_validation.py', ROOT / 'run_tracing_experiments.py', *sorted((ROOT / 'src').glob('*.py'))]
    plan = dict(status='running', started_at=datetime.now(timezone.utc).isoformat(),
                study_split='development', baseline_geometry_sha256=sha256(baseline / 'full_trace_geometry.json.gz'),
                initializer_geometry_sha256=sha256(initializer / 'full_trace_geometry.json.gz'),
                evaluation_parameters=EVALUATION_PARAMETERS,
                local_minimum_reference_span_px=40.0, local_minimum_endpoint_distance_px=10.0,
                local_reference_trim_is_evaluation_only=True,
                python=sys.version, versions={n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'scikit-image', 'Pillow', 'matplotlib')},
                source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources})
    write_json(output / 'experiment_manifest.json', plan)
    for source in sources:
        target = output / 'source_snapshot' / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    methods = ('beam_endpoint_assisted', 'refined_endpoint_assisted')
    method_records = {m: [] for m in methods}
    method_rows = {m: [] for m in methods}
    local_rows, local_records, local_display_rows, method_summary, diagnostics = [], [], [], [], []
    try:
        from local_reference_validation import compare_local_segments
        from beam_tracing import prepare_beam_model, trace_beam_endpoints
        from ridge_refinement import prepare_refinement_model, refine_path
        from reference_matching import compare_references
        from build_reference_review import build_reference_review
        for original in records:
            image_id = original['image_id']
            with Image.open(inputs[image_id]['image_path']) as im:
                raw = np.asarray(im)
            print(f'{image_id}: local segment measurement validation', flush=True)
            current_local, audit = compare_local_segments(original['reference_traces'], original['segments'], **EVALUATION_PARAMETERS)
            for row in current_local:
                row.update(image_id=image_id, human_review='pending', reference_used_for_tracing=False,
                           target='local_auto_segment', expert_trim_is_evaluation_only=True)
            local_rows.extend(current_local)
            local_record, display_rows = local_review_record(original, current_local)
            local_records.append(save_method(local_record, display_rows, 'local_segment_validation', raw, output))
            local_display_rows.extend(display_rows)
            diagnostics.append(dict(image_id=image_id, mode='local_segment_validation', summary=audit))
            print(f'  local geometric comparisons: {sum(r["status"] == "matched" and r.get("comparison_eligible", False) for r in current_local)}', flush=True)

            beam_model, refinement_model = prepare_beam_model(raw), prepare_refinement_model(raw)
            plan.setdefault('parameters_by_image', {})[image_id] = dict(beam=beam_model.parameters, refinement=refinement_model.parameters)
            write_json(output / 'experiment_manifest.json', plan)
            initial_segments = {s['segment_id']: s for s in initializer_records[image_id]['segments']}
            for mode in methods:
                segments, rows, queries = [], [], []
                started = time.monotonic()
                for index, reference in enumerate(original['reference_traces']):
                    points = np.asarray(reference['points'], dtype=float)
                    if mode == 'beam_endpoint_assisted':
                        result = trace_beam_endpoints(beam_model, points[0].copy(), points[-1].copy())
                    else:
                        init = initializer_for_query(initial_segments, image_id, reference['reference_id'])
                        result = refine_path(refinement_model, init['raw_points']) if init else dict(status='no_initial_path', full_points=[], raw_points=[], diagnostics={})
                    segment = endpoint_segment(result, f'{image_id}_{mode}_r{reference["reference_id"]:04d}')
                    if segment:
                        segment['flags'] = [mode, 'requires_human_review']
                        segments.append(segment)
                    comparison = compare_references([points], [segment] if segment else [], **EVALUATION_PARAMETERS)[0]
                    comparison.update(image_id=image_id, reference_id=reference['reference_id'], human_review='pending',
                                      mode=mode, endpoints_from_reference=True, intermediate_reference_points_used_for_tracing=False,
                                      tracing_status=result['status'], tracing_diagnostics=result.get('diagnostics', {}))
                    rows.append(comparison)
                    queries.append(dict(reference_id=reference['reference_id'], **result))
                    if (index + 1) % 10 == 0:
                        print(f'  {mode} {index+1}/{len(original["reference_traces"])}; {time.monotonic()-started:.1f}s', flush=True)
                record = copy.deepcopy(original)
                record['segments'] = segments
                method_records[mode].append(save_method(record, rows, mode, raw, output))
                method_rows[mode].extend(rows)
                method_summary.append(summarize(image_id, mode, rows, segments))
                diagnostics.append(dict(image_id=image_id, mode=mode, status_counts=dict(Counter(q['status'] for q in queries))))
                write_json(output / f'{image_id}_{mode}_queries.json', queries)
        local_dir = output / 'local_segment_validation'
        write_csv(local_dir / 'comparison.csv', local_rows)
        write_json(local_dir / 'match_diagnostics.json', local_rows)
        write_json(local_dir / 'summary.json', local_summary(local_rows))
        write_json(local_dir / 'review_pair_map.json', local_display_rows)
        build_reference_review(local_dir, local_records, local_display_rows, tracing_mode='local_segment_validation')
        with gzip.open(local_dir / 'full_trace_geometry.json.gz', 'wt') as handle:
            json.dump(local_records, handle, allow_nan=False)
        plot_local(local_rows, local_dir / 'measurement_agreement.png')
        for mode in methods:
            current_dir = output / mode
            write_csv(current_dir / 'comparison.csv', method_rows[mode])
            write_json(current_dir / 'match_diagnostics.json', method_rows[mode])
            with gzip.open(current_dir / 'full_trace_geometry.json.gz', 'wt') as handle:
                json.dump(method_records[mode], handle, allow_nan=False)
            build_reference_review(current_dir, method_records[mode], method_rows[mode], tracing_mode=mode)
        write_json(output / 'full_curve_summary.json', method_summary)
        write_json(output / 'tracing_diagnostics.json', diagnostics)
        plan.update(status='completed', completed_at=datetime.now(timezone.utc).isoformat())
        write_json(output / 'experiment_manifest.json', plan)
    except Exception as exc:
        plan.update(status='failed', error=str(exc))
        write_json(output / 'experiment_manifest.json', plan)
        raise
    print(output)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--initializer-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    raise SystemExit(execute(parser.parse_args()))

#!/usr/bin/env python3
"""Apply the frozen local-segment evaluation to a completed image-only baseline.

The caller may designate new fields as held out. This entry point cannot infer
biological specimen independence or prior tuning history from file names.
"""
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

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from analyze_fibers import PARAMETERS
from run_reference_validation import check_output, sha256, write_csv, write_json
from run_tracing_experiments import load_baseline, save_method
from run_followup_validation import local_summary, local_review_record, plot_local

FROZEN_LOCAL_PARAMETERS = dict(distance_tolerance_px=5.0, endpoint_tolerance_px=10.0,
                               min_span_length_px=40.0, min_endpoint_distance_px=10.0)
W_STRATA = ('W <= 1.05', '1.05 < W <= 1.20', 'W > 1.20')


def validate_baseline_manifest(manifest):
    """The local study must not quietly change the automatic generator."""
    if manifest.get('status') != 'completed':
        raise ValueError('The baseline must have completed successfully.')
    if manifest.get('parameters') != PARAMETERS:
        raise ValueError('Baseline automatic-analysis parameters differ from the frozen generator.')
    recorded = manifest.get('source_sha256', {}).get('src/analyze_fibers.py')
    if recorded != sha256(ROOT / 'src' / 'analyze_fibers.py'):
        raise ValueError('Baseline automatic-analysis source differs or is not recorded.')


def w_stratum(value):
    if value is None or not np.isfinite(value):
        return None
    return W_STRATA[0] if value <= 1.05 else W_STRATA[1] if value <= 1.20 else W_STRATA[2]


def stratified_summary(rows):
    """Bins are fixed in advance and have only matched-local-span denominators."""
    selected = [r for r in rows if r['status'] == 'matched' and r.get('comparison_eligible')]
    result = []
    for label in W_STRATA:
        subset = [r for r in selected if w_stratum(r['reference_waviness']) == label]
        result.append(dict(reference_W_stratum=label, denominator_scope='matched local expert spans only',
                           **local_summary(subset)))
    return result


def study_summary(rows, records, study_label):
    value = local_summary(rows)
    value.update(study_label=study_label, holdout_level='field',
                 specimen_level_holdout_confirmed=False, specimen_identity_confirmed=False,
                 n_independent_biological_samples=None,
                 n_fields=len(records),
                 n_original_expert_traces=sum(len(r['reference_traces']) for r in records),
                 nonmatched_status_counts=dict(Counter(r['status'] for r in rows if r['status'] != 'matched')),
                 frozen_local_parameters=dict(FROZEN_LOCAL_PARAMETERS),
                 image_wide_precision_inferred=False, whole_fiber_recovery_inferred=False,
                 expert_information_used_for_automatic_generation=False,
                 human_expert_validation_completed=False)
    return value


def execute(args):
    baseline, output = Path(args.baseline_dir).resolve(), Path(args.output_dir).resolve()
    if output == baseline or baseline in output.parents or output in baseline.parents:
        raise ValueError('Use a fresh output directory separate from the baseline.')
    baseline_manifest_path = baseline / 'run_manifest.json'
    baseline_manifest = json.loads(baseline_manifest_path.read_text())
    validate_baseline_manifest(baseline_manifest)
    records, _, inputs = load_baseline(baseline)  # Also checks every original input SHA-256.
    if not records or len({r['image_id'] for r in records}) != len(records):
        raise ValueError('Baseline needs at least one field with unique image IDs.')
    if {r['image_id'] for r in records} != set(inputs):
        raise ValueError('Baseline geometry and input manifest field IDs differ.')
    output = check_output(output, baseline / 'reference_manifest_resolved.csv', list(inputs.values()))
    study_label = str(args.study_label).strip() or 'held-out fields'
    sources = [Path(__file__).resolve(), ROOT / 'run_reference_validation.py',
               ROOT / 'run_tracing_experiments.py', ROOT / 'run_followup_validation.py',
               *sorted((ROOT / 'src').glob('*.py')), ROOT / 'requirements.txt']
    plan = dict(status='running', started_at=datetime.now(timezone.utc).isoformat(),
                study_label=study_label, holdout_level='field',
                holdout_design='caller-designated fields not used for tuning; history is not inferred from filenames',
                specimen_level_holdout_confirmed=False, specimen_identity_confirmed=False,
                n_independent_biological_samples=None,
                no_adaptive_parameter_selection=True,
                local_parameters=dict(FROZEN_LOCAL_PARAMETERS), W_strata=list(W_STRATA),
                expert_trim_is_evaluation_only=True, expert_used_for_automatic_generation=False,
                baseline_dir=str(baseline),
                baseline_run_manifest_sha256=sha256(baseline_manifest_path),
                baseline_geometry_sha256=sha256(baseline / 'full_trace_geometry.json.gz'),
                automatic_analysis_parameters=baseline_manifest['parameters'],
                python=sys.version,
                versions={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-image', 'Pillow', 'matplotlib')},
                source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'study_manifest.json', plan)
    rows, display_rows, review_records, per_field, full_expert_strata = [], [], [], [], []
    try:
        for source in sources:
            target = output / 'source_snapshot' / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        from local_reference_validation import compare_local_segments
        from build_reference_review import build_reference_review
        for original in records:
            image_id = original['image_id']
            metadata = inputs[image_id]
            print(f'{image_id}: frozen local-segment evaluation', flush=True)
            with Image.open(metadata['image_path']) as im:
                if getattr(im, 'n_frames', 1) != 1:
                    raise ValueError('Use the single annotated 2D image plane.')
                raw = np.asarray(im)
            if raw.ndim != 2 or raw.shape != (original['height'], original['width']):
                raise ValueError('Image dimensions do not match baseline geometry.')
            current, audit = compare_local_segments(original['reference_traces'], original['segments'], **FROZEN_LOCAL_PARAMETERS)
            for row in current:
                row.update(image_id=image_id, treatment=metadata.get('treatment', ''),
                           coverslip=metadata.get('coverslip', ''), filename_sample_id=metadata.get('filename_sample_id', ''),
                           specimen_id=metadata.get('specimen_id', ''), specimen_identity_confirmed=False,
                           study_label=study_label, holdout_level='field', target='local_auto_segment',
                           reference_W_stratum=w_stratum(row['reference_waviness']),
                           expert_trim_is_evaluation_only=True, reference_used_for_tracing=False,
                           human_review='pending')
            rows.extend(current)
            field_summary = dict(image_id=image_id, treatment=metadata.get('treatment', ''),
                                 coverslip=metadata.get('coverslip', ''), filename_sample_id=metadata.get('filename_sample_id', ''),
                                 specimen_id=metadata.get('specimen_id', ''), specimen_identity_confirmed=False,
                                 local_summary=local_summary(current), local_audit=audit,
                                 matched_local_W_strata=stratified_summary(current))
            per_field.append(field_summary)
            original_counts = Counter(w_stratum(r.get('waviness')) for r in original['reference_traces'])
            full_expert_strata.append(dict(image_id=image_id, scope='original full expert curves, not local evaluation spans',
                                           counts={label: original_counts[label] for label in W_STRATA},
                                           n_undefined=original_counts[None]))
            review, displayed = local_review_record(original, current)
            review_records.append(save_method(review, displayed, 'local_segment_validation', raw, output))
            display_rows.extend(displayed)
            print(f'  {audit["n_matched_candidate_segments"]} local candidates; {audit["n_unique_reference_traces_with_matches"]} expert curves', flush=True)
        summary = study_summary(rows, records, study_label)
        strata = stratified_summary(rows)
        local_dir = output / 'local_segment_validation'
        write_csv(local_dir / 'comparison.csv', rows)
        write_json(local_dir / 'match_diagnostics.json', rows)
        write_json(local_dir / 'review_pair_map.json', display_rows)
        write_json(output / 'summary.json', summary)
        write_json(output / 'per_field_summary.json', per_field)
        write_json(output / 'matched_local_W_strata.json', strata)
        write_json(output / 'full_expert_W_strata.json', full_expert_strata)
        write_csv(output / 'matched_local_W_strata.csv', strata)
        with gzip.open(local_dir / 'full_trace_geometry.json.gz', 'wt') as handle:
            json.dump(review_records, handle, allow_nan=False)
        build_reference_review(local_dir, review_records, display_rows, tracing_mode='local_segment_validation')
        plot_local(rows, local_dir / 'measurement_agreement.png')
        pct = lambda value: '—' if value is None else f'{100*value:.2f}%'
        lines = ['# Fixed-method local-segment measurement study', '', f'Study label: {study_label}. The evaluation unit is an image field. Biological specimen identity is unconfirmed, so this is not specimen-level holdout.', '',
                 'All parameters are fixed before scoring: 5 px path tolerance, 10 px endpoint tolerance, at least 95% bidirectional coverage, at least 40 px common span, and at least 10 px endpoint distance. Automatic paths are generated from images first; the corresponding reference span is extracted only during evaluation.', '',
                 '| Field | Treatment | Local candidates | Reference traces involved | Automatic QC accepted / review | Conditional median absolute relative W difference |',
                 '|---|---|---:|---:|---:|---:|']
        for field in per_field:
            s = field['local_summary']; counts = s['source_auto_status_counts']
            lines.append(f'| {field["image_id"]} | {field["treatment"]} | {s["n_local_comparisons"]} | {s["n_unique_reference_traces"]} | {counts.get("accepted", 0)} / {counts.get("review", 0)} | {pct(s["median_absolute_relative_waviness_error"])} |')
        lines += ['', f'{summary["n_fields"]} fields and {summary["n_original_expert_traces"]} original reference curves produced {summary["n_local_comparisons"]} geometrically eligible local candidates involving {summary["n_unique_reference_traces"]} reference curves.',
                  f'The matched subset has a median absolute relative W difference of {pct(summary["median_absolute_relative_waviness_error"]) }, a 90th percentile of {pct(summary["p90_absolute_relative_waviness_error"])}, and a maximum of {pct(summary["maximum_absolute_relative_waviness_error"])}. These are not accuracy estimates for entire images or all fibers.', '',
                  '## Fixed reference-local W strata', '',
                  '| Reference-local W | Candidates | Conditional median absolute relative W difference |', '|---|---:|---:|']
        for s in strata:
            lines.append(f'| {s["reference_W_stratum"]} | {s["n_local_comparisons"]} | {pct(s["median_absolute_relative_waviness_error"])} |')
        lines += ['', 'These strata apply only to matched local reference spans. Unmatched automatic paths lack corresponding ground truth, so they cannot be assigned a reference W or counted as false positives. The original whole-reference W distribution is saved separately in full_expert_W_strata.json.', '',
                  '## Review and limitations', '', '- [Interactive local reviewer](local_segment_validation/review.html)',
                  '- [Per-candidate comparisons](local_segment_validation/comparison.csv)', '- [Per-field summaries](per_field_summary.json)',
                  '- [Reference-local W strata](matched_local_W_strata.csv)', '',
                  'Only some fibers are annotated. Unknown or unmatched paths remain unknown; image-wide precision and complete-fiber recall are not calculated. Multiple segments may come from one fiber, and fields may come from one specimen, so they are not treated as independent biological replicates and no CD/DMSO difference is tested.',
                  'This study evaluates conditional measurement agreement for local candidate segments, not complete-fiber reconstruction. All geometric candidates require expert confirmation; automatic QC accepted is not human confirmation.',
                  'The new-field label describes the caller\'s study design. This tool cannot determine from filenames whether fields were previously used for tuning. This round makes no adaptive parameter selection.',
                  'Original TIFF/MAT input hashes are checked. Parameters, package versions, and source snapshots are retained in study_manifest.json and source_snapshot/. Browser interaction requires a separate test.', '']
        if (local_dir / 'measurement_agreement.png').exists():
            lines.insert(lines.index('## Review and limitations') + 2, '- [Local measurement-difference plot](local_segment_validation/measurement_agreement.png)')
        (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
        plan.update(status='completed', completed_at=datetime.now(timezone.utc).isoformat(),
                    n_fields=summary['n_fields'], n_local_comparisons=summary['n_local_comparisons'])
        write_json(output / 'study_manifest.json', plan)
    except Exception as exc:
        plan.update(status='failed', error=str(exc))
        write_json(output / 'study_manifest.json', plan)
        raise
    print(output / 'REPORT.md')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--study-label', default='held-out fields')
    try:
        return execute(parser.parse_args())
    except (ValueError, FileNotFoundError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

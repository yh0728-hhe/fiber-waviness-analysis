#!/usr/bin/env python3
"""Import sparse expert MATLAB traces and review them on the same 2D TIFFs.

This is a pilot association workflow, not a completed expert accuracy study.
Original files are read-only; every run requires a fresh output directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row
                                if key != 'candidate_diagnostics'))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row.get(key), ensure_ascii=False)
                             if isinstance(row.get(key), (list, dict)) else row.get(key)
                             for key in columns})


def read_manifest(path):
    """Require explicit coordinates and file pairings, not filename inference."""
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('The reference manifest is empty.')
    seen = set()
    for line, row in enumerate(rows, 2):
        if None in row:
            raise ValueError(f'Manifest line {line}: too many CSV cells.')
        for key, value in row.items():
            row[key] = (value or '').strip()
        required = ('image_id', 'image_path', 'smooth_trace_path',
                    'coordinate_order', 'coordinate_origin')
        for key in required:
            if not str(row.get(key, '')).strip():
                raise ValueError(f'Manifest line {line}: missing {key}.')
        image_id = row['image_id']
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', image_id):
            raise ValueError(f'Unsafe image_id: {image_id!r}')
        if image_id in seen:
            raise ValueError(f'Duplicate image_id: {image_id}')
        seen.add(image_id)
        if row['coordinate_order'] not in ('xy', 'yx'):
            raise ValueError('coordinate_order must explicitly be xy or yx.')
        if row['coordinate_origin'] not in ('0', '1'):
            raise ValueError('coordinate_origin must explicitly be 0 or 1.')
        for key in ('image_path', 'smooth_trace_path', 'raw_trace_path',
                    'straightness_path'):
            value = row.get(key, '').strip()
            if value:
                source = Path(value)
                if not source.is_absolute():
                    source = path.parent / source
                source = source.resolve(strict=True)
                if not source.is_file():
                    raise ValueError(f'Not a file: {source}')
                row[key] = str(source)
    return rows


def check_output(output, manifest, rows):
    output = Path(output).resolve()
    sources = [Path(row[key]) for row in rows
                for key in ('image_path', 'smooth_trace_path', 'raw_trace_path',
                            'straightness_path') if row.get(key)]
    for source in sources:
        if output == source.parent or source.parent in output.parents:
            raise ValueError('Output must be outside the source data directories.')
        if output == source or output in source.parents:
            raise ValueError('Output must not contain original source data.')
    manifest_path = Path(manifest).resolve()
    if output == manifest_path or output in manifest_path.parents:
        raise ValueError('Output must not contain the input manifest.')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f'Refusing to overwrite nonempty output: {output}')
    return output


def transform(points, row):
    result = np.asarray(points, dtype=float).copy()
    if row['coordinate_order'] == 'yx':
        result = result[:, ::-1]
    return result - int(row['coordinate_origin'])


def polyline_metrics(points):
    p = np.asarray(points, dtype=float)
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    distance = float(np.linalg.norm(p[-1] - p[0]))
    return dict(contour_length_px=length, end_to_end_px=distance,
                waviness=length / distance if distance > 1e-8 else None,
                straightness=distance / length if length > 0 and distance > 1e-8 else None)


def load_reference(row):
    from reference_io import load_trace_file, load_numeric_vector
    from reference_matching import compare_references
    from analyze_fibers import analyze_array, preview_array

    with Image.open(row['image_path']) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError(f'{row["image_id"]}: supply the annotated single-plane projection TIFF.')
        raw = np.asarray(image)
    if raw.ndim != 2:
        raise ValueError('Reference validation requires a 2D grayscale image.')
    height, width = raw.shape
    curves, metadata = load_trace_file(row['smooth_trace_path'], row.get('smooth_variable') or None)
    if not curves:
        raise ValueError(f'{row["image_id"]}: no active reference traces in the smooth file.')
    trace_ids = metadata.get('trace_ids', list(range(1, len(curves) + 1)))
    curves = [transform(curve, row) for curve in curves]
    for trace_id, curve in zip(trace_ids, curves):
        if ((curve[:, 0] < -0.5) | (curve[:, 0] > width - 0.5) |
            (curve[:, 1] < -0.5) | (curve[:, 1] > height - 0.5)).any():
            raise ValueError(f'{row["image_id"]} trace {trace_id}: coordinates outside image; check pairing/order/origin.')
    raw_curves, raw_meta = [], None
    if row.get('raw_trace_path'):
        raw_curves, raw_meta = load_trace_file(row['raw_trace_path'], row.get('raw_variable') or None)
        if raw_meta.get('trace_ids', list(range(1, len(raw_curves) + 1))) != trace_ids:
            raise ValueError('Raw and smooth trace IDs differ; inspect the file pairing.')
        raw_curves = [transform(curve, row) for curve in raw_curves]
    saved, scalar_meta = None, None
    if row.get('straightness_path'):
        saved, scalar_meta = load_numeric_vector(row['straightness_path'], row.get('straightness_variable') or None)
        if len(saved) < max(trace_ids):
            raise ValueError('The straightness vector does not contain all original trace IDs.')

    segments, stats, mask, _ = analyze_array(raw, row['image_id'], retain_full_points=True)
    comparisons = compare_references(curves, segments,
                                    row['_distance_tolerance_px'], row['_endpoint_tolerance_px'])
    reference_records, differences = [], []
    for index, (curve, trace_id, comparison) in enumerate(zip(curves, trace_ids, comparisons)):
        metrics = polyline_metrics(curve)
        comparison.update(image_id=row['image_id'], reference_id=int(trace_id),
                          treatment=row.get('treatment', ''), coverslip=row.get('coverslip', ''),
                          filename_sample_id=row.get('filename_sample_id', ''),
                          specimen_id=row.get('specimen_id', ''), split=row.get('split', 'pilot'),
                          human_review='pending',
                          reference_contour_length_px=metrics['contour_length_px'],
                          reference_end_to_end_px=metrics['end_to_end_px'],
                          reference_n_points=len(curve))
        item = dict(reference_id=int(trace_id), points=curve.tolist(), **metrics)
        if raw_curves:
            item['raw_points'] = raw_curves[index].tolist()
            comparison['raw_n_points'] = len(raw_curves[index])
            comparison['raw_smooth_endpoint_error_px'] = float(max(
                np.linalg.norm(raw_curves[index][0] - curve[0]),
                np.linalg.norm(raw_curves[index][-1] - curve[-1])))
        if saved is not None:
            value = float(saved[trace_id - 1])
            if not np.isfinite(value):
                raise ValueError(f'Nonfinite saved straightness for trace {trace_id}.')
            delta = value - metrics['straightness'] if metrics['straightness'] is not None else None
            comparison.update(saved_straightness=value,
                              recomputed_reference_straightness=metrics['straightness'],
                              saved_minus_recomputed_straightness=delta)
            if delta is not None:
                differences.append(abs(delta))
        reference_records.append(item)
    formula_verified = bool(differences and len(differences) == len(curves) and max(differences) < 1e-6)
    return dict(image_id=row['image_id'], width=width, height=height,
                treatment=row.get('treatment', ''), coverslip=row.get('coverslip', ''),
                reference_traces=reference_records, segments=segments,
                stats=stats, coordinate_order=row['coordinate_order'],
                coordinate_origin=int(row['coordinate_origin']),
                coordinate_mapping_status=row.get('coordinate_mapping_status', 'requires_visual_review'),
                import_metadata=dict(smooth=metadata, raw=raw_meta, straightness=scalar_meta),
                straightness_consistent_with_D_over_L=formula_verified,
                straightness_max_abs_difference=max(differences) if differences else None,
                _raw=raw, _preview=preview_array(raw)), comparisons


def save_static_images(record, output):
    image_id = record['image_id']
    image = Image.fromarray(record.pop('_preview')).convert('RGB')
    image.thumbnail((1500, 1500))
    relative = Path('images') / f'{image_id}.jpg'
    image.save(output / relative, quality=92)
    record['preview'] = relative.as_posix()
    sx, sy = image.width / record['width'], image.height / record['height']
    reference, automatic = image.copy(), image.copy()
    draw_ref, draw_auto = ImageDraw.Draw(reference), ImageDraw.Draw(automatic)
    for trace in record['reference_traces']:
        points = [(x * sx, y * sy) for x, y in trace['points']]
        draw_ref.line(points, fill='#ff756f', width=2)
        x, y = points[0]
        draw_ref.ellipse((x-2, y-2, x+2, y+2), fill='#ffdd68')
        draw_ref.text((x+3, y+3), str(trace['reference_id']), fill='#ffdd68')
    for segment in record['segments']:
        if segment['status'] == 'rejected':
            continue
        points = [(x * sx, y * sy) for x, y in segment['full_points']]
        color = '#49dfc0' if segment['status'] == 'accepted' else '#f7bf59'
        draw_auto.line(points, fill=color, width=2)
    reference.save(output / 'images' / f'{image_id}_reference.png')
    automatic.save(output / 'images' / f'{image_id}_automatic.png')
    panel = Image.new('RGB', (image.width * 2, image.height + 34), '#111923')
    panel.paste(reference, (0, 34))
    panel.paste(automatic, (image.width, 34))
    heading = ImageDraw.Draw(panel)
    heading.text((12, 10), 'John reference traces + endpoints', fill='white')
    heading.text((image.width + 12, 10), 'Automatic segments: green=accepted, amber=review', fill='white')
    panel.save(output / 'images' / f'{image_id}_comparison.png')
    record.pop('_raw')


def execute(args):
    rows = read_manifest(args.manifest)
    output = check_output(args.output_dir, args.manifest, rows)
    if (not np.isfinite([args.distance_tolerance_px, args.endpoint_tolerance_px]).all()
            or args.distance_tolerance_px <= 0 or args.endpoint_tolerance_px <= 0):
        raise ValueError('Distance and endpoint tolerances must be finite and positive.')
    if args.dry_run:
        print(f'Dry run only: {len(rows)} paired 2D images; output: {output}')
        return 0
    output.mkdir(parents=True, exist_ok=True)
    (output / 'images').mkdir()
    inputs = []
    for row in rows:
        inputs.append({key: dict(path=row[key], sha256=sha256(row[key]))
                       for key in ('image_path', 'smooth_trace_path', 'raw_trace_path', 'straightness_path')
                       if row.get(key)})
    try:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        head = None
    from analyze_fibers import PARAMETERS
    provenance = dict(status='running', started_at=datetime.now(timezone.utc).isoformat(),
                      workflow='sparse expert reference pilot', git_head=head,
                      python=sys.version, input_manifest_sha256=sha256(args.manifest), inputs=inputs,
                      parameters=PARAMETERS,
                      distance_tolerance_px=args.distance_tolerance_px,
                      endpoint_tolerance_px=args.endpoint_tolerance_px,
                      source_sha256={str(p.relative_to(ROOT)): sha256(p)
                                     for p in [Path(__file__).resolve(), *sorted((ROOT / 'src').glob('*.py'))]},
                      versions={name: importlib.metadata.version(name)
                                for name in ('numpy', 'scipy', 'scikit-image', 'Pillow')})
    write_json(output / 'run_manifest.json', provenance)
    write_csv(output / 'reference_manifest_resolved.csv', rows)
    records, comparisons = [], []
    try:
        for row in rows:
            row['_distance_tolerance_px'] = args.distance_tolerance_px
            row['_endpoint_tolerance_px'] = args.endpoint_tolerance_px
            print(f'Analyzing {row["image_id"]} ...', flush=True)
            record, current = load_reference(row)
            save_static_images(record, output)
            records.append(record)
            comparisons.extend(current)
            print(f'  {len(current)} reference traces; {len(record["segments"])} automatic segments', flush=True)
        write_csv(output / 'comparison.csv', comparisons)
        write_json(output / 'match_diagnostics.json', comparisons)
        with gzip.open(output / 'full_trace_geometry.json.gz', 'wt', encoding='utf-8') as handle:
            json.dump(records, handle, ensure_ascii=False, allow_nan=False)
        summaries = []
        for record in records:
            selected = [row for row in comparisons if row['image_id'] == record['image_id']]
            summaries.append(dict(image_id=record['image_id'], treatment=record['treatment'],
                                  n_reference_traces=len(selected), automatic=record['stats'],
                                  candidate_status_counts=dict(Counter(row['status'] for row in selected)),
                                  median_reference_coverage=float(np.median([row['coverage_fraction'] for row in selected])),
                                  straightness_consistent_with_D_over_L=record['straightness_consistent_with_D_over_L'],
                                  straightness_max_abs_difference=record['straightness_max_abs_difference'],
                                  coordinate_mapping_status=record['coordinate_mapping_status']))
        summary = dict(images=summaries, n_reference_traces=len(comparisons),
                       candidate_status_counts=dict(Counter(row['status'] for row in comparisons)),
                       human_confirmed_matches=0, scope='pilot; two-dimensional sparse reference annotations',
                       limitations=['All geometric associations require human review.',
                                    'Unannotated automatic paths are not false positives.',
                                    'No biological treatment comparison or independent specimen count is inferred.',
                                    'Distance thresholds are pilot settings, not validated acceptance criteria.',
                                    'John Bezier curves are measured as supplied without additional smoothing.'])
        write_json(output / 'summary.json', summary)
        from build_reference_review import build_reference_review
        build_reference_review(output, records, comparisons)
        lines = ['# Manual-reference validation: initial pilot', '',
                 f'{len(records)} images and {len(comparisons)} manual reference traces from John.', '',
                 'Open `review.html`, inspect each reference curve, its endpoints, and the candidate automatic path, then export the human-review CSV.', '',
                 '## Completed workflow', '', 'Explicit image/annotation pairing, MATLAB import, coordinate conversion, original-image overlays, same-image automatic tracing, and candidate geometric association.', '',
                 'John\'s supplied Bezier-smoothed curves are measured directly; automatic paths retain the prototype\'s default smoothing convention.', '',
                 '## Pilot results', '']
        for item in summaries:
            lines += [f'- {item["image_id"]}: {item["n_reference_traces"]} reference traces; candidate statuses {item["candidate_status_counts"]}.',
                      f'  Median reference-path coverage by nonrejected automatic paths within {args.distance_tolerance_px:g} px: {item["median_reference_coverage"]:.1%}.']
        lines += ['', '## Interpretation limits', '',
                  'All associations require human confirmation. Partial traces do not receive a waviness error against the entire reference fiber.',
                  'Annotations are sparse: unannotated automatic paths are not counted as false positives, and this coverage is not recall for all fibers in the tissue.',
                  'Filename sample IDs are not confirmed biological specimen identities. This pilot does not test CD/DMSO differences.',
                  'Coordinate origin and order are explicit in the manifest; a person familiar with the images should still verify the overlays.', '',
                  '## Files', '', '`comparison.csv`: per-reference comparisons and candidate associations.',
                  '`full_trace_geometry.json.gz`: complete reference and automatic coordinates, converted to zero-based original-image XY using the manifest.',
                  '`run_manifest.json`: input hashes, source hashes, environment, and parameters.',
                  '`images/`: reference and automatic tracing overlays.', '']
        (output / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
        provenance.update(status='completed', completed_at=datetime.now(timezone.utc).isoformat(),
                          n_images=len(records), n_reference_traces=len(comparisons))
        write_json(output / 'run_manifest.json', provenance)
    except Exception as exc:
        provenance.update(status='failed', error=str(exc))
        write_json(output / 'run_manifest.json', provenance)
        raise
    print(f'Review: {output / "review.html"}')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--distance-tolerance-px', type=float, default=5.0)
    parser.add_argument('--endpoint-tolerance-px', type=float, default=10.0)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        return execute(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

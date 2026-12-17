#!/usr/bin/env python3
"""Post-hoc maximum SINGLE-path proximity coverage of annotated extents.

This descriptive metric uses the unchanged 5 px tolerance. It is not the
bidirectional/ordered extent-success criterion and cannot establish identity.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from reference_matching import _metrics, _polyline, _project, _sample
from run_reference_validation import sha256, write_csv, write_json

TOLERANCE_PX = 5.0
SAMPLING_SPACING_PX = 1.0


def prepare_proposals(proposals, spacing=SAMPLING_SPACING_PX):
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('Sampling spacing must be finite and positive.')
    prepared, seen, excluded = [], set(), dict(rejected=0, invalid=0)
    for index, proposal in enumerate(proposals):
        if 'evaluation_only_crop' in proposal.get('flags', []):
            raise ValueError('Use independently generated proposals, never evaluation-only crop layers.')
        identifier = str(proposal.get('segment_id', f'proposal_{index + 1}'))
        if identifier in seen:
            raise ValueError('Proposal IDs must be unique.')
        seen.add(identifier)
        if proposal.get('status') == 'rejected':
            excluded['rejected'] += 1
            continue
        xy = _polyline(proposal.get('full_points'))
        if xy is None:
            excluded['invalid'] += 1
            continue
        samples, _ = _sample(xy, spacing)
        prepared.append(dict(id=identifier, xy=xy, tree=cKDTree(samples),
                             status=proposal.get('status', 'unspecified'),
                             bbox_min=xy.min(axis=0), bbox_max=xy.max(axis=0)))
    return prepared, excluded


def maximum_single_path_coverage(reference_points, prepared, tolerance=TOLERANCE_PX,
                                 spacing=SAMPLING_SPACING_PX):
    """Exact maximum under fixed reference arc samples and exact distances.

    Nearest sampled-proposal distance is at most exact point-to-polyline distance
    plus spacing/2. Thus its tolerance+spacing/2 mask provides an upper coverage
    bound. Remaining paths are skipped only when they cannot improve the exact
    best value. This is exact selection under a quadrature rule, not an analytic
    continuous-arc integral. It never unions the masks of different paths.
    """
    if (not np.isfinite([tolerance, spacing]).all() or tolerance <= 0 or spacing <= 0):
        raise ValueError('Tolerance and spacing must be finite and positive.')
    xy = _polyline(reference_points)
    if xy is None:
        return dict(status='invalid_reference', maximum_single_path_coverage=None,
                    best_source_path_id=None, n_exact_path_evaluations=0,
                    n_pruned_proposals=len(prepared))
    samples, weights = _sample(xy, spacing)
    total = float(weights.sum())
    ref_min, ref_max = xy.min(axis=0), xy.max(axis=0)
    uppers = []
    for proposal in prepared:
        bound = np.linalg.norm(np.maximum(np.maximum(proposal['bbox_min'] - ref_max,
                                                     ref_min - proposal['bbox_max']), 0.0))
        if bound > tolerance:
            upper = 0.0
        else:
            approximate = proposal['tree'].query(samples)[0]
            upper = float(np.dot(approximate <= tolerance + spacing / 2 + 1e-9, weights) / total)
        uppers.append((upper, proposal))
    uppers.sort(key=lambda item: (-item[0], item[1]['id']))
    best, witness, source_status, evaluated = 0.0, None, None, 0
    for upper, proposal in uppers:
        if upper <= best:
            break
        distances, _ = _project(samples, proposal['xy'])
        coverage = float(np.dot(distances <= tolerance, weights) / total)
        evaluated += 1
        if coverage > best:
            best, witness, source_status = coverage, proposal['id'], proposal['status']
    return dict(status='evaluated', maximum_single_path_coverage=best,
                best_source_path_id=witness, best_source_status=source_status,
                best_source_is_a_witness_not_unique_identity=True,
                n_reference_arc_samples=len(samples), reference_contour_length_px=_metrics(xy)['contour_length_px'],
                n_nonrejected_valid_proposals=len(prepared), n_exact_path_evaluations=evaluated,
                n_pruned_proposals=len(prepared) - evaluated,
                no_union_of_fragments=True, establishes_fiber_identity=False)


def _reference_hash(records):
    value = [dict(reference_id=r['reference_id'], points=r['points']) for r in records]
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def descriptive_summary(rows, group_keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_keys)].append(row)
    output = []
    for key, group in sorted(groups.items()):
        values = [r['maximum_single_path_coverage'] for r in group if r['maximum_single_path_coverage'] is not None]
        output.append(dict(zip(group_keys, key), n_annotated_extents=len(group), n_valid_extents=len(values),
                           median_maximum_single_path_coverage=float(np.median(values)) if values else None,
                           mean_maximum_single_path_coverage=float(np.mean(values)) if values else None,
                           q25_maximum_single_path_coverage=float(np.quantile(values, .25)) if values else None,
                           q75_maximum_single_path_coverage=float(np.quantile(values, .75)) if values else None,
                           n_exact_path_evaluations=sum(r['n_exact_path_evaluations'] for r in group)))
    return output


def paired_summaries(rows):
    by_extent = defaultdict(dict)
    for row in rows:
        if row['maximum_single_path_coverage'] is not None:
            by_extent[row['image_id'], str(row['reference_id'])][row['method']] = row
    paired = []
    for key, methods in sorted(by_extent.items()):
        if 'automatic_extent_baseline' not in methods or 'automatic_streamlines' not in methods:
            continue
        a, b = methods['automatic_extent_baseline'], methods['automatic_streamlines']
        paired.append(dict(image_id=key[0], reference_id=a['reference_id'], study_split=a['study_split'],
                           baseline_coverage=a['maximum_single_path_coverage'],
                           streamline_coverage=b['maximum_single_path_coverage'],
                           paired_difference=b['maximum_single_path_coverage'] - a['maximum_single_path_coverage']))
    summaries = []
    for field in sorted({r['image_id'] for r in paired}):
        selected = [r for r in paired if r['image_id'] == field]
        summaries.append(_paired_summary(selected, 'field', field))
    for split in sorted({r['study_split'] for r in paired}):
        summaries.append(_paired_summary([r for r in paired if r['study_split'] == split], 'study_split', split))
    if paired:
        summaries.append(_paired_summary(paired, 'all_fields', 'all'))
    return paired, summaries


def _paired_summary(rows, level, label):
    differences = [r['paired_difference'] for r in rows]
    return dict(group_level=level, group=label, n_paired_annotated_extents=len(rows),
                baseline_median=float(np.median([r['baseline_coverage'] for r in rows])),
                streamline_median=float(np.median([r['streamline_coverage'] for r in rows])),
                median_paired_difference=float(np.median(differences)),
                n_higher=sum(d > 0 for d in differences), n_equal=sum(d == 0 for d in differences),
                n_lower=sum(d < 0 for d in differences), inferential_test_performed=False)


def plot_cdf(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    splits = sorted({r['study_split'] for r in rows})
    fig, axes = plt.subplots(1, len(splits), figsize=(5.4 * len(splits), 4.5), squeeze=False)
    labels = dict(automatic_extent_baseline='Original automatic fragments',
                  automatic_curved_gaps='Automatic curved-gap proposals', automatic_streamlines='Automatic streamlines')
    for axis, split in zip(axes[0], splits):
        for method in sorted({r['method'] for r in rows}):
            values = sorted(r['maximum_single_path_coverage'] for r in rows
                            if r['study_split'] == split and r['method'] == method and r['maximum_single_path_coverage'] is not None)
            if values:
                axis.step(values, np.arange(1, len(values) + 1) / len(values), where='post', label=f'{labels.get(method, method)} (n={len(values)})')
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel='Maximum single-path proximity coverage (5 px)',
                 ylabel='Fraction of annotated extents at or below coverage', title=split)
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    fig.suptitle('Descriptive proximity only; correlated annotated extents; no identity or precision claim', fontsize=10)
    fig.tight_layout()
    fig.savefig(output, dpi=170)
    plt.close(fig)


def execute(args):
    experiment, output = Path(args.experiment_dir).resolve(), Path(args.output_dir).resolve()
    if output == experiment or experiment in output.parents or output in experiment.parents:
        raise ValueError('Use a separate fresh descriptive-analysis directory.')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('Refusing to overwrite a nonempty output.')
    source_manifest = json.loads((experiment / 'experiment_manifest.json').read_text())
    if source_manifest.get('status') != 'completed':
        raise ValueError('The automatic experiment must have completed.')
    entries = json.loads((experiment / 'summary.json').read_text())
    if not entries:
        raise ValueError('No automatic experiment fields found.')
    inputs, seen, ref_hashes, geometry_cache = [], set(), {}, {}
    for entry in entries:
        method, image_id = entry['method'], entry['image_id']
        if not all(re.fullmatch(r'[A-Za-z0-9_.-]+', str(value)) for value in (method, image_id)):
            raise ValueError('Unsafe method or image ID.')
        if (method, image_id) in seen:
            raise ValueError('Duplicate field/method in experiment summary.')
        seen.add((method, image_id))
        geometry_path = experiment / method / 'review_geometry.json.gz'
        if method not in geometry_cache:
            with gzip.open(geometry_path, 'rt') as handle:
                geometry_cache[method] = {r['image_id']: r['reference_traces'] for r in json.load(handle)}
        references = geometry_cache[method][image_id]  # Never read evaluation-crop segments.
        if len({str(r['reference_id']) for r in references}) != len(references):
            raise ValueError('Reference IDs must be unique within a field.')
        digest = _reference_hash(references)
        if image_id in ref_hashes and ref_hashes[image_id] != digest:
            raise ValueError('Methods do not share the same full expert reference curves.')
        ref_hashes[image_id] = digest
        path = experiment / method / f'{image_id}_generated_proposals.json.gz'
        digest = sha256(path)
        if digest != entry['proposal_geometry_sha256']:
            raise ValueError(f'Generated proposal hash differs from the completed experiment: {path.name}')
        inputs.append(dict(entry=entry, references=references, generated_path=path, generated_sha256=digest,
                           review_geometry_path=geometry_path, review_geometry_sha256=sha256(geometry_path)))
    sources = [Path(__file__).resolve(), ROOT / 'src/reference_matching.py', ROOT / 'run_reference_validation.py', ROOT / 'requirements.txt']
    plan = dict(status='running', started_at=datetime.now(timezone.utc).isoformat(),
                descriptive_post_hoc_analysis=True, generation_rerun=False, generation_retuned=False,
                new_success_criterion=False, tolerance_px=TOLERANCE_PX, arc_sampling_spacing_px=SAMPLING_SPACING_PX,
                exactness='exact maximum under fixed arc quadrature; exact point-to-polyline distances',
                no_union_of_fragments=True, fiber_identity_inferred=False, confidence_intervals=False,
                experiment_manifest_sha256=sha256(experiment / 'experiment_manifest.json'),
                source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources},
                generation_files=[dict(method=x['entry']['method'], image_id=x['entry']['image_id'],
                                       path=str(x['generated_path']), sha256=x['generated_sha256'],
                                       review_geometry_path=str(x['review_geometry_path']),
                                       review_geometry_sha256=x['review_geometry_sha256']) for x in inputs],
                python=sys.version, versions={n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'matplotlib')})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'analysis_manifest.json', plan)
    rows = []
    try:
        for source in sources:
            target = output / 'source_snapshot' / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        for source in inputs:
            entry = source['entry']
            print(f'{entry["image_id"]}: exact maximum single-path coverage, {entry["method"]}', flush=True)
            with gzip.open(source['generated_path'], 'rt') as handle:
                prepared, excluded = prepare_proposals(json.load(handle))
            for reference in source['references']:
                result = maximum_single_path_coverage(reference['points'], prepared)
                result.update(image_id=entry['image_id'], method=entry['method'], study_split=entry['study_split'],
                              reference_id=reference['reference_id'], n_excluded_rejected_proposals=excluded['rejected'],
                              n_excluded_invalid_proposals=excluded['invalid'])
                rows.append(result)
            if sha256(source['generated_path']) != source['generated_sha256']:
                raise ValueError('Generated proposals changed during descriptive analysis.')
        fields = descriptive_summary(rows, ['study_split', 'image_id', 'method'])
        split_summary = descriptive_summary(rows, ['study_split', 'method'])
        paired, paired_summary = paired_summaries(rows)
        write_csv(output / 'coverage_per_reference.csv', rows)
        write_json(output / 'coverage_per_reference.json', rows)
        write_csv(output / 'per_field_summary.csv', fields)
        write_json(output / 'per_field_summary.json', fields)
        write_json(output / 'per_split_summary.json', split_summary)
        write_csv(output / 'paired_baseline_streamline.csv', paired)
        write_json(output / 'paired_summary.json', paired_summary)
        plot_cdf(rows, output / 'single_path_coverage_cdf.png')
        lines = ['# Supplementary proximity-coverage analysis of fully automatic paths', '',
                 'This is a post hoc descriptive analysis. No generator is rerun or adjusted, and the original success criteria for complete annotated extents remain unchanged.',
                 'For each annotation, retain the maximum 5 px proximity coverage supplied by one generated path, without combining fragments. The values are exact maxima under the fixed 1 px arc-length sampling and weighting convention, not analytic integrals of continuous curves.', '',
                 '| Field | Data split | Method | Annotations | Median maximum single-path proximity coverage |', '|---|---|---|---:|---:|']
        for field in fields:
            value = field['median_maximum_single_path_coverage']
            text = '—' if value is None else f'{value:.1%}'
            lines.append(f'| {field["image_id"]} | {field["study_split"]} | {field["method"]} | {field["n_valid_extents"]} | {text} |')
        lines += ['', '## Paired differences on the same annotations', '',
                  '| Scope | Annotations | Original-fragment median | Streamline median | Median paired difference (percentage points) |', '|---|---:|---:|---:|---:|']
        for pair in paired_summary:
            lines.append(f'| {pair["group_level"]}: {pair["group"]} | {pair["n_paired_annotated_extents"]} | {pair["baseline_median"]:.1%} | {pair["streamline_median"]:.1%} | {100*pair["median_paired_difference"]:+.1f} |')
        lines += ['', '- [Exact single-path maximum for each annotation](coverage_per_reference.csv)',
                  '- [Descriptive cumulative-distribution plot](single_path_coverage_cdf.png)', '',
                  'Proximity coverage does not check bidirectional extent, order, or fiber identity. High coverage may still arise from incorrect joins, detours, or neighboring fibers; it is not complete-fiber tracing success, precision, or biological recall. Formal success counts must use the original strict complete-extent evaluation.',
                  'Annotations within one field are correlated, and biological independence across fields is unconfirmed. This analysis provides no confidence intervals, significance tests, or inference about CD/DMSO biological differences.',
                  'Generated-file hashes are unchanged before and after analysis. generation_files and source snapshots are retained in analysis_manifest.json and source_snapshot/.', '']
        (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
        plan.update(status='completed', completed_at=datetime.now(timezone.utc).isoformat(), n_rows=len(rows))
        write_json(output / 'analysis_manifest.json', plan)
    except Exception as exc:
        plan.update(status='failed', error=str(exc))
        write_json(output / 'analysis_manifest.json', plan)
        raise
    print(output / 'REPORT.md')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    raise SystemExit(execute(parser.parse_args()))

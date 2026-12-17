"""Compare already-generated automatic segments with the same expert span.

Only the expert reference is cropped, using the automatic path's projected
endpoints. This is evaluation, never a way to generate or repair a prediction.
Full-fiber recovery, image-wide precision, and biological independence are not
inferred from these conditional local comparisons.
"""
from __future__ import annotations

from collections import Counter
import math

import numpy as np

from reference_matching import _metrics, _pair, _polyline, _project, _sample


_AMBIGUITY_COST_MARGIN = 0.05


def _trim_reference(points, start_arc, end_arc):
    """Keep expert vertices and interpolate only the two projected endpoints."""
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    low, high = sorted((float(start_arc), float(end_arc)))
    grid = np.r_[low, arc[(arc > low + 1e-9) & (arc < high - 1e-9)], high]
    cropped = np.column_stack([np.interp(grid, arc, points[:, axis]) for axis in (0, 1)])
    return cropped[::-1].copy() if end_arc < start_arc else cropped


def _candidate(reference, auto, distance_tolerance, endpoint_tolerance,
               min_span_length, min_endpoint_distance):
    distances, positions = _project(auto['samples'], reference['xy'])
    if float(np.quantile(distances, 0.95)) > distance_tolerance:
        return None
    coverage = float(np.dot(distances <= distance_tolerance, auto['weights']) / auto['weights'].sum())
    if coverage < 0.95 - 1e-10 or float(max(distances[0], distances[-1])) > endpoint_tolerance:
        return None
    start, end = float(positions[0]), float(positions[-1])
    span = abs(end - start)
    if span < min_span_length - 1e-10:
        return None
    oriented_positions = -positions if end < start else positions
    backward = float(np.maximum(-np.diff(oriented_positions), 0.0).sum() / span)
    if backward > 0.05:
        return None
    cropped = _trim_reference(reference['xy'], start, end)
    metrics = _metrics(cropped)
    if (metrics['contour_length_px'] < min_span_length - 1e-10
            or metrics['end_to_end_px'] < min_endpoint_distance - 1e-10):
        return None
    samples, weights = _sample(cropped, min(1.0, distance_tolerance / 4.0))
    local = dict(xy=cropped, metrics=metrics, samples=samples, weights=weights)
    pair = _pair(local, auto, distance_tolerance, endpoint_tolerance)
    if not pair['diagnostic']['whole_match_candidate']:
        return None
    return dict(reference_id=reference['id'], reference_span_points=cropped.tolist(),
                reference_span_s0_px=start, reference_span_s1_px=end,
                reference_span_reversed=bool(end < start),
                reference_span_fraction=metrics['contour_length_px'] / reference['metrics']['contour_length_px'],
                reference_metrics=metrics, geometry_diagnostics=pair['diagnostic'],
                full_reference_projection_backtracking_fraction=backward,
                geometry_cost=float(pair['cost']))


def compare_local_segments(references, segments, distance_tolerance_px=5.0,
                           endpoint_tolerance_px=10.0, min_span_length_px=40.0,
                           min_endpoint_distance_px=10.0):
    """Return one row per nonrejected automatic path, plus local-only accounting.

    ``references`` contains {reference_id, points} records in original zero-based
    XY pixels. Predictions must already exist independently of these references.
    A prediction is never shortened. Expert endpoints are projected/cropped to
    the complete automatic segment's extent, then the original bidirectional
    geometry/coverage/order checks are applied at the declared tolerances.

    Every auto segment is assigned to at most one expert identity, solely by
    geometric cost. Near-tied expert identities remain ambiguous. Several auto
    fragments may refer to one expert fiber, so fragment rows are not independent
    biological samples. Display-only coordinates support geometry diagnostics
    but cannot yield an exact automatic waviness comparison.
    """
    values = [distance_tolerance_px, endpoint_tolerance_px,
              min_span_length_px, min_endpoint_distance_px]
    if any(not math.isfinite(float(v)) or float(v) <= 0 for v in values):
        raise ValueError('All geometric tolerances and span limits must be finite and positive.')
    distance_tolerance, endpoint_tolerance, min_span_length, min_endpoint_distance = map(float, values)
    prepared, ref_ids = [], set()
    for index, record in enumerate(references):
        reference_id = record.get('reference_id', index + 1)
        if isinstance(reference_id, np.generic):
            reference_id = reference_id.item()
        if not isinstance(reference_id, (str, int)) or isinstance(reference_id, bool):
            raise ValueError('reference_id must be an integer or string.')
        if str(reference_id) in ref_ids:
            raise ValueError('Reference IDs must be unique.')
        ref_ids.add(str(reference_id))
        xy = _polyline(record.get('points'))
        if xy is None:
            raise ValueError(f'Invalid reference polyline: {reference_id}')
        prepared.append(dict(id=reference_id, xy=xy, metrics=_metrics(xy),
                             bbox_min=xy.min(axis=0), bbox_max=xy.max(axis=0)))
    ids = [str(s.get('segment_id', f'auto_{i + 1}')) for i, s in enumerate(segments)]
    if len(ids) != len(set(ids)):
        raise ValueError('Automatic segment IDs must be unique.')
    rows, rejected_count = [], 0
    spacing = min(1.0, distance_tolerance / 4.0)
    for index, segment in enumerate(segments):
        status = str(segment.get('status', 'unspecified'))
        if status == 'rejected':
            rejected_count += 1
            continue
        segment_id = ids[index]
        has_full = segment.get('full_points') is not None
        xy = _polyline(segment.get('full_points') if has_full else segment.get('points'))
        row = dict(segment_id=segment_id, auto_status=status, status='unmatched',
                   reference_id=None, reference_span_points=[],
                   reference_span_s0_px=None, reference_span_s1_px=None,
                   reference_span_reversed=None, reference_span_fraction=None,
                   reference_contour_length_px=None, reference_end_to_end_px=None,
                   auto_contour_length_px=None, auto_end_to_end_px=None,
                   reference_waviness=None, auto_waviness=None, waviness_error=None,
                   absolute_waviness_error=None, relative_waviness_error=None,
                   comparison_eligible=False,
                   auto_points_source='full_points' if has_full else 'points',
                   geometry_diagnostics=None, candidate_diagnostics=[],
                   candidate_reference_ids=[], ambiguity_reasons=[], failure_reasons=[],
                   reference_used_for_path_generation=False, expert_only_trimmed=True,
                   whole_fiber_recovery_inferred=False, human_review='pending',
                   notes=['Conditional local segment comparison; expert path is cropped only during evaluation.',
                          'Unmatched automatic paths are unknown under sparse annotations, not false positives.',
                          'Multiple fragments of one reference fiber are not independent samples.'])
        rows.append(row)
        if xy is None:
            row['status'] = 'invalid'
            row['failure_reasons'].append('invalid_automatic_polyline')
            continue
        metrics = _metrics(xy)
        row.update(auto_contour_length_px=metrics['contour_length_px'],
                   auto_end_to_end_px=metrics['end_to_end_px'])
        if metrics['contour_length_px'] < min_span_length - 1e-10:
            row['failure_reasons'].append('automatic_path_shorter_than_minimum_span')
            continue
        if metrics['end_to_end_px'] < min_endpoint_distance - 1e-10:
            row['failure_reasons'].append('automatic_endpoint_distance_below_minimum')
            continue
        samples, weights = _sample(xy, spacing)
        auto = dict(id=segment_id, status=status, xy=xy, metrics=metrics,
                    samples=samples, weights=weights,
                    points_source=row['auto_points_source'])
        bbox_min, bbox_max = xy.min(axis=0), xy.max(axis=0)
        candidates = []
        for ref in prepared:
            bound = np.linalg.norm(np.maximum(np.maximum(bbox_min - ref['bbox_max'], ref['bbox_min'] - bbox_max), 0.0))
            if bound > distance_tolerance + 1e-10:
                continue
            candidate = _candidate(ref, auto, distance_tolerance, endpoint_tolerance,
                                   min_span_length, min_endpoint_distance)
            if candidate is not None:
                candidates.append(candidate)
        candidates.sort(key=lambda result: result['geometry_cost'])
        row['candidate_reference_ids'] = [c['reference_id'] for c in candidates]
        row['candidate_diagnostics'] = [dict(reference_id=c['reference_id'], geometry_cost=c['geometry_cost'],
                                              reference_span_s0_px=c['reference_span_s0_px'],
                                              reference_span_s1_px=c['reference_span_s1_px'],
                                              geometry_diagnostics=c['geometry_diagnostics']) for c in candidates]
        if not candidates:
            row['failure_reasons'].append('no_eligible_expert_common_span')
            continue
        if len(candidates) > 1 and candidates[1]['geometry_cost'] - candidates[0]['geometry_cost'] <= _AMBIGUITY_COST_MARGIN:
            row['status'] = 'ambiguous'
            row['ambiguity_reasons'].append('near_tied_expert_reference_identities')
            continue
        chosen = candidates[0]
        row.update(status='matched', reference_id=chosen['reference_id'],
                   reference_span_points=chosen['reference_span_points'],
                   reference_span_s0_px=chosen['reference_span_s0_px'],
                   reference_span_s1_px=chosen['reference_span_s1_px'],
                   reference_span_reversed=chosen['reference_span_reversed'],
                   reference_span_fraction=chosen['reference_span_fraction'],
                   geometry_diagnostics=chosen['geometry_diagnostics'],
                   full_reference_projection_backtracking_fraction=chosen['full_reference_projection_backtracking_fraction'],
                   geometry_cost=chosen['geometry_cost'],
                   reference_contour_length_px=chosen['reference_metrics']['contour_length_px'],
                   reference_end_to_end_px=chosen['reference_metrics']['end_to_end_px'])
        if not has_full:
            row['notes'].append('Only display coordinates available; exact automatic W and W error are undefined.')
            continue
        reference_w = chosen['reference_metrics']['waviness']
        auto_w = metrics['waviness']
        error = auto_w - reference_w
        row.update(reference_waviness=reference_w, auto_waviness=auto_w,
                   waviness_error=error, absolute_waviness_error=abs(error),
                   relative_waviness_error=error / reference_w, comparison_eligible=True)
    matched = [row for row in rows if row['status'] == 'matched']
    measured = [row for row in matched if row['comparison_eligible']]
    errors = [row['relative_waviness_error'] for row in measured]
    summary = dict(scope='conditional local segments; no whole-fiber recovery or image-wide precision inferred',
                   n_reference_traces=len(prepared), n_nonrejected_auto_paths=len(rows),
                   n_rejected_auto_paths_excluded=rejected_count,
                   status_counts=dict(Counter(row['status'] for row in rows)),
                   n_matched_candidate_segments=len(matched),
                   n_unique_reference_traces_with_matches=len({str(row['reference_id']) for row in matched}),
                   matched_source_status_counts=dict(Counter(row['auto_status'] for row in matched)),
                   n_waviness_comparisons=len(measured),
                   n_geometry_only_matches=len(matched) - len(measured),
                   median_absolute_relative_waviness_error=float(np.median(np.abs(errors))) if errors else None,
                   p90_absolute_relative_waviness_error=float(np.quantile(np.abs(errors), 0.9)) if errors else None,
                   maximum_absolute_relative_waviness_error=float(np.max(np.abs(errors))) if errors else None,
                   median_signed_relative_waviness_error=float(np.median(errors)) if errors else None,
                   parameters=dict(distance_tolerance_px=distance_tolerance,
                                   endpoint_tolerance_px=endpoint_tolerance,
                                   min_span_length_px=min_span_length,
                                   min_endpoint_distance_px=min_endpoint_distance,
                                   ambiguity_geometry_cost_margin=_AMBIGUITY_COST_MARGIN),
                   human_confirmed_matches=0, whole_fiber_recovery_inferred=False,
                   expert_used_for_path_generation=False)
    return rows, summary

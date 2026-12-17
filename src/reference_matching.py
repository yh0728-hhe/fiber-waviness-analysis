"""Conservative, sparse-reference comparisons of ordered 2D polylines.

Coordinates are original-image XY pixels. References are used exactly as supplied:
no smoothing is applied. Coverage is arc-length-weighted proximity, not a claim
of fiber identity. Unmatched predictions are never counted as false positives.
Only an unambiguous, one-to-one whole-path match can yield a waviness error.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def _polyline(points):
    """Reject malformed/nonfinite paths; remove only consecutive duplicates."""
    try:
        xy = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return None
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        return None
    if len(xy) < 2:
        return None
    xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-10]]
    if len(xy) < 2:
        return None
    return xy


def _metrics(xy):
    length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    distance = float(np.linalg.norm(xy[-1] - xy[0]))
    return dict(contour_length_px=length, end_to_end_px=distance,
                waviness=length / distance if distance > 1e-8 else None)


def _sample(xy, spacing):
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    count = max(2, int(math.ceil(arc[-1] / spacing)) + 1)
    if count > 100_000:
        raise ValueError('Path/tolerance requires over 100000 geometry samples; check pixel units and tolerances.')
    grid = np.linspace(0.0, arc[-1], count)
    sampled = np.column_stack([np.interp(grid, arc, xy[:, axis]) for axis in (0, 1)])
    weights = np.r_[np.diff(grid)[0] / 2,
                    (grid[2:] - grid[:-2]) / 2, np.diff(grid)[-1] / 2]
    return sampled, weights


def _project(points, target):
    """Exact point-to-polyline distances and nearest projected arc positions."""
    starts, vectors = target[:-1], np.diff(target, axis=0)
    lengths2 = np.einsum('ij,ij->i', vectors, vectors)
    lengths = np.sqrt(lengths2)
    arc = np.r_[0.0, np.cumsum(lengths)]
    distances, positions = [], []
    block_size = max(1, min(256, 250_000 // len(vectors)))
    for first in range(0, len(points), block_size):
        offset = points[first:first + block_size, None, :] - starts[None, :, :]
        t = np.clip(np.einsum('ijk,jk->ij', offset, vectors) / lengths2, 0.0, 1.0)
        residual = offset - t[:, :, None] * vectors[None, :, :]
        distance2 = np.einsum('ijk,ijk->ij', residual, residual)
        nearest = np.argmin(distance2, axis=1)
        rows = np.arange(len(nearest))
        distances.extend(np.sqrt(distance2[rows, nearest]).tolist())
        positions.extend((arc[nearest] + t[rows, nearest] * lengths[nearest]).tolist())
    return np.asarray(distances), np.asarray(positions)


def _order(positions, target_length, tolerance):
    increments = np.diff(positions)
    backward = np.maximum(-increments, 0.0)
    backtrack_ratio = float(backward.sum() / target_length)
    max_backward = float(backward.max(initial=0.0))
    progress = float((positions[-1] - positions[0]) / target_length)
    span = float(np.ptp(positions) / target_length)
    passed = (backtrack_ratio <= 0.05 and max_backward <= max(1.0, tolerance)
              and progress >= 0.9 - 1e-10)
    return dict(passed=bool(passed), backtrack_fraction=backtrack_ratio,
                maximum_backward_px=max_backward, projected_span_fraction=span,
                endpoint_progress_fraction=progress)


def _fraction(mask, weights):
    return float(np.dot(np.asarray(mask, dtype=float), weights) / weights.sum())


def _pair(reference, auto, distance_tolerance, endpoint_tolerance):
    ref_xy, auto_xy = reference['xy'], auto['xy']
    ref_samples, ref_weights = reference['samples'], reference['weights']
    auto_samples, auto_weights = auto['samples'], auto['weights']
    ref_distance, ref_position = _project(ref_samples, auto_xy)
    auto_distance, auto_position = _project(auto_samples, ref_xy)
    forward = np.linalg.norm(ref_xy[[0, -1]] - auto_xy[[0, -1]], axis=1)
    reverse = np.linalg.norm(ref_xy[[0, -1]] - auto_xy[[-1, 0]], axis=1)
    reversed_path = bool(reverse.sum() < forward.sum())
    endpoints = reverse if reversed_path else forward
    if reversed_path:
        ref_position = auto['metrics']['contour_length_px'] - ref_position
        auto_position = auto_position[::-1]
    ref_order = _order(ref_position, auto['metrics']['contour_length_px'], distance_tolerance)
    auto_order = _order(auto_position, reference['metrics']['contour_length_px'], distance_tolerance)
    ref_q95 = float(np.quantile(ref_distance, 0.95))
    auto_q95 = float(np.quantile(auto_distance, 0.95))
    ref_covered, auto_covered = ref_distance <= distance_tolerance, auto_distance <= distance_tolerance
    coverage = _fraction(ref_covered, ref_weights)
    auto_coverage = _fraction(auto_covered, auto_weights)
    failures = []
    if max(ref_q95, auto_q95) > distance_tolerance:
        failures.append('geometry_outside_tolerance')
    if float(endpoints.max()) > endpoint_tolerance:
        failures.append('endpoints_outside_tolerance')
    if min(coverage, auto_coverage) < 0.95 - 1e-10:
        failures.append('insufficient_bidirectional_coverage')
    if not ref_order['passed'] or not auto_order['passed']:
        failures.append('nonmonotonic_or_incomplete_path_overlap')
    if reference['metrics']['waviness'] is None or auto['metrics']['waviness'] is None:
        failures.append('coincident_endpoints')
    diagnostic = dict(segment_id=auto['id'], status=auto['status'],
                      auto_points_source=auto['points_source'], reversed=reversed_path,
                      reference_to_auto_q95_px=ref_q95, auto_to_reference_q95_px=auto_q95,
                      symmetric_q95_px=max(ref_q95, auto_q95),
                      reference_to_auto_mean_px=float(np.dot(ref_distance, ref_weights) / ref_weights.sum()),
                      endpoint_errors_px=endpoints.tolist(),
                      reference_coverage_fraction=coverage, auto_coverage_fraction=auto_coverage,
                      reference_to_auto_order=ref_order, auto_to_reference_order=auto_order,
                      whole_match_candidate=not failures, failure_reasons=failures,
                      merge_candidate=bool(coverage >= 0.9 and auto_coverage < 0.8))
    # Every eligible cost is at most 2; dummy assignments cost 10.
    cost = max(ref_q95, auto_q95) / distance_tolerance + float(endpoints.mean()) / endpoint_tolerance
    return dict(diagnostic=diagnostic, covered=ref_covered, cost=cost)


def _coverage_summary(pairs, weights):
    pairs = [pair for pair in pairs if pair is not None]
    if not pairs:
        return 0.0, 0.0, []
    masks = np.asarray([pair['covered'] for pair in pairs])
    union = masks.any(axis=0)
    individual = [pair['diagnostic']['reference_coverage_fraction'] for pair in pairs]
    covered = np.zeros(len(weights), dtype=bool)
    contributors = []
    remaining = list(range(len(pairs)))
    while remaining:
        gains = [_fraction(masks[index] & ~covered, weights) for index in remaining]
        best = int(np.argmax(gains))
        if gains[best] < 0.02:
            break
        index = remaining.pop(best)
        contributors.append(pairs[index]['diagnostic']['segment_id'])
        covered |= masks[index]
    return _fraction(union, weights), max(individual), contributors


def _candidate_pairs(reference, autos, distance_tolerance, endpoint_tolerance):
    """Prune only pairs with zero coverage and no chance of being nearest.

    Box separation is a lower bound on every point-to-path distance and hence
    also on the mean reference-to-auto distance. All potentially covering paths
    are evaluated; additional paths are evaluated until the exact nearest mean
    is known. Missing entries cannot be whole matches or add coverage.
    """
    if not autos:
        return [], None, 0
    ref_min, ref_max = reference['xy'].min(axis=0), reference['xy'].max(axis=0)
    bounds = np.asarray([np.linalg.norm(np.maximum(np.maximum(auto['bbox_min'] - ref_max,
                                                              ref_min - auto['bbox_max']), 0.0))
                         for auto in autos])
    pairs = [None] * len(autos)
    best_mean, nearest_index = math.inf, None

    def evaluate(index):
        nonlocal best_mean, nearest_index
        pairs[index] = _pair(reference, autos[index], distance_tolerance, endpoint_tolerance)
        mean = pairs[index]['diagnostic']['reference_to_auto_mean_px']
        if mean < best_mean or (mean == best_mean and (nearest_index is None or index < nearest_index)):
            best_mean, nearest_index = mean, index

    for index in np.flatnonzero(bounds <= distance_tolerance + 1e-10).tolist():
        evaluate(index)
    for index in np.argsort(bounds, kind='stable').tolist():
        if bounds[index] > best_mean + 1e-10:
            break
        if pairs[index] is None:
            evaluate(index)
    return pairs, pairs[nearest_index], sum(pair is None for pair in pairs)


def compare_references(references, segments, distance_tolerance_px=5.0,
                       endpoint_tolerance_px=10.0):
    """Return one JSON-safe diagnostic row per supplied reference polyline.

    ``references`` is a sequence of Nx2 XY arrays. ``segments`` are analyzer
    dictionaries. Use ``analyze_array(..., retain_full_points=True)`` to preserve
    full-precision smoothed and raw paths. Legacy display-only ``points`` can
    support geometric diagnostics but never a waviness comparison.

    Whole matches require bidirectional q95 proximity, both endpoints, >=95%
    bidirectional coverage, and monotonic >=90% progress along both paths. A
    minimum-cost assignment prevents reusing an auto path. Near-tied eligible
    alternatives (local or total assignment cost difference <=0.05) are
    conservatively marked ambiguous.
    Partial/fragmented/merge indications are proximity candidates, not resolved
    biological identities. Rejected predictions have separate coverage and do
    not enter matching or the primary reference coverage. Bounding-box lower
    bounds skip only paths that cannot add coverage, match, or beat the exact
    nearest mean-distance candidate; skipped distant diagnostics are omitted.
    """
    distance_tolerance_px, endpoint_tolerance_px = float(distance_tolerance_px), float(endpoint_tolerance_px)
    if (not math.isfinite(distance_tolerance_px) or distance_tolerance_px <= 0
            or not math.isfinite(endpoint_tolerance_px) or endpoint_tolerance_px <= 0):
        raise ValueError('Distance and endpoint tolerances must be finite and positive.')
    spacing = min(1.0, distance_tolerance_px / 4)
    autos, rejected, invalid_auto_count = [], [], 0
    for index, segment in enumerate(segments):
        full_xy = _polyline(segment.get('full_points'))
        xy = full_xy if full_xy is not None else _polyline(segment.get('points'))
        if xy is None:
            invalid_auto_count += 1
            continue
        samples, weights = _sample(xy, spacing)
        raw_xy = _polyline(segment.get('raw_points'))
        item = dict(id=str(segment.get('segment_id', f'auto_{index + 1}')),
                    status=str(segment.get('status', 'unspecified')), xy=xy,
                    bbox_min=xy.min(axis=0), bbox_max=xy.max(axis=0),
                    samples=samples, weights=weights, metrics=_metrics(xy),
                    raw_length=_metrics(raw_xy)['contour_length_px'] if raw_xy is not None else None,
                    points_source='full_points' if full_xy is not None else 'points',
                    full_precision=full_xy is not None)
        (rejected if item['status'] == 'rejected' else autos).append(item)
    # Repeated segment IDs cannot identify a unique prediction in reports.
    ids = [item['id'] for item in autos + rejected]
    if len(ids) != len(set(ids)):
        raise ValueError('Auto segment_id values must be unique.')
    rows, pair_rows, valid_references = [], [], []
    for index, points in enumerate(references):
        row = dict(reference_id=index + 1, status='unmatched', matched_segment_id=None,
                   assigned_candidate_segment_id=None, nearest_segment_id=None,
                   reference_contour_length_px=None, reference_end_to_end_px=None,
                   reference_waviness=None, auto_contour_length_px=None,
                   auto_raw_contour_length_px=None, auto_end_to_end_px=None, auto_waviness=None,
                   waviness_error=None, absolute_waviness_error=None,
                   relative_waviness_error=None, comparison_eligible=False,
                   coverage_fraction=0.0, best_individual_coverage_fraction=0.0,
                   rejected_coverage_fraction=0.0, nearest_rejected_segment_id=None,
                   coverage_contributing_segment_ids=[], split_candidate=False,
                   merge_candidate_segment_ids=[], ambiguity_reasons=[],
                   matched_diagnostics=None, nearest_candidate_diagnostics=None,
                   candidate_diagnostics=[], rejected_candidate_diagnostics=[],
                   n_nonrejected_auto_paths=len(autos), n_rejected_auto_paths=len(rejected),
                   n_invalid_auto_paths=invalid_auto_count, n_bbox_pruned_auto_paths=0,
                   n_bbox_pruned_rejected_paths=0,
                   notes=['Sparse reference labels: unmatched predictions are not false positives.',
                          'Coverage and split/merge flags describe proximity candidates only.',
                          'Manual curves receive no additional smoothing; automatic paths retain the analyzer smoothing convention.'])
        rows.append(row)
        xy = _polyline(points)
        if xy is None:
            row['status'] = 'invalid_reference'
            row['notes'].append('Reference needs at least two distinct finite XY points.')
            pair_rows.append([])
            continue
        samples, weights = _sample(xy, spacing)
        reference = dict(xy=xy, samples=samples, weights=weights, metrics=_metrics(xy))
        row.update({f'reference_{key}': value for key, value in reference['metrics'].items()})
        pairs, nearest_pair, pruned = _candidate_pairs(reference, autos, distance_tolerance_px, endpoint_tolerance_px)
        rejected_pairs, nearest_rejected, rejected_pruned = _candidate_pairs(reference, rejected, distance_tolerance_px, endpoint_tolerance_px)
        pair_rows.append(pairs)
        valid_references.append(index)
        coverage, best, contributors = _coverage_summary(pairs, weights)
        rejected_coverage, _, _ = _coverage_summary(rejected_pairs, weights)
        row.update(coverage_fraction=coverage, best_individual_coverage_fraction=best,
                   rejected_coverage_fraction=rejected_coverage,
                   n_bbox_pruned_auto_paths=pruned, n_bbox_pruned_rejected_paths=rejected_pruned,
                   coverage_contributing_segment_ids=contributors,
                   split_candidate=bool(len(contributors) > 1 and coverage - best >= 0.1),
                   merge_candidate_segment_ids=[pair['diagnostic']['segment_id'] for pair in pairs
                                                if pair is not None and pair['diagnostic']['merge_candidate']])
        if nearest_pair is not None:
            nearest = nearest_pair['diagnostic']
            row['nearest_segment_id'] = nearest['segment_id']
            row['nearest_candidate_diagnostics'] = nearest
            row['candidate_diagnostics'] = sorted((pair['diagnostic'] for pair in pairs if pair is not None),
                                                  key=lambda d: (-d['reference_coverage_fraction'], d['symmetric_q95_px']))[:10]
        if nearest_rejected is not None:
            nearest = nearest_rejected['diagnostic']
            row['nearest_rejected_segment_id'] = nearest['segment_id']
            row['rejected_candidate_diagnostics'] = sorted((pair['diagnostic'] for pair in rejected_pairs if pair is not None),
                                                           key=lambda d: d['reference_to_auto_mean_px'])[:3]
        if reference['metrics']['waviness'] is None:
            row['status'] = 'invalid_reference'
            row['notes'].append('Coincident endpoints make whole-path waviness undefined.')
        elif row['split_candidate']:
            row['status'] = 'fragmented'
        elif coverage > 0:
            row['status'] = 'partial'
    if not valid_references or not autos:
        return rows
    costs = np.full((len(valid_references), len(autos) + len(valid_references)), 10.0)
    costs[:, :len(autos)] = 1e6
    for position, index in enumerate(valid_references):
        for auto_index, pair in enumerate(pair_rows[index]):
            if pair is not None and pair['diagnostic']['whole_match_candidate']:
                costs[position, auto_index] = pair['cost']
    ref_assignment, auto_assignment = linear_sum_assignment(costs)
    assignments = dict(zip(ref_assignment.tolist(), auto_assignment.tolist()))
    best_total = float(costs[ref_assignment, auto_assignment].sum())
    globally_ambiguous = set()
    # An equally good alternative may involve a cycle of several assignments,
    # with no near tie in any individual row or column.
    for position, assigned in assignments.items():
        if assigned >= len(autos) or costs[position, assigned] >= 10:
            continue
        alternative = costs.copy()
        alternative[position, assigned] = 1e6
        other_refs, other_autos = linear_sum_assignment(alternative)
        if float(alternative[other_refs, other_autos].sum()) <= best_total + 0.05:
            alternative_assignments = dict(zip(other_refs.tolist(), other_autos.tolist()))
            globally_ambiguous.update(other for other in assignments
                                      if assignments[other] != alternative_assignments[other])
    for position, index in enumerate(valid_references):
        row, pairs = rows[index], pair_rows[index]
        eligible = [j for j, pair in enumerate(pairs)
                    if pair is not None and pair['diagnostic']['whole_match_candidate']]
        assigned = assignments[position]
        if assigned >= len(autos) or costs[position, assigned] >= 10:
            if eligible:
                row['status'] = 'ambiguous'
                row['ambiguity_reasons'].append('whole_candidate_assigned_to_other_reference')
            continue
        pair, auto = pairs[assigned], autos[assigned]
        row['assigned_candidate_segment_id'] = auto['id']
        if position in globally_ambiguous:
            row['ambiguity_reasons'].append('near_tied_global_assignments')
        if any(j != assigned and abs(pairs[j]['cost'] - pair['cost']) <= 0.05 for j in eligible):
            row['ambiguity_reasons'].append('near_tied_auto_paths')
        if any(other != position and costs[other, assigned] < 10
               and abs(costs[other, assigned] - pair['cost']) <= 0.05
               for other in range(len(valid_references))):
            row['ambiguity_reasons'].append('near_tied_references_for_auto_path')
        if row['ambiguity_reasons']:
            row['status'] = 'ambiguous'
            continue
        row.update(status='matched', matched_segment_id=auto['id'],
                   matched_diagnostics=pair['diagnostic'])
        if not auto['full_precision']:
            row['notes'].append('Full smoothed coordinates unavailable; display points cannot produce a waviness error.')
            continue
        auto_metrics = auto['metrics']
        row.update({f'auto_{key}': value for key, value in auto_metrics.items()})
        row['auto_raw_contour_length_px'] = auto['raw_length']
        error = auto_metrics['waviness'] - row['reference_waviness']
        row.update(comparison_eligible=True, waviness_error=error,
                   absolute_waviness_error=abs(error), relative_waviness_error=error / row['reference_waviness'])
    return rows

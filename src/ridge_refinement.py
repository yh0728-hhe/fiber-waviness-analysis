"""Bounded, image-only refinement of an existing image-generated centerline.

The initializer is required input. It must be an image-generated raw polyline,
not the expert reference. This local method cannot repair a wrong fiber identity
or establish tracing accuracy. It accepts no expert interior points or lengths.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from analyze_fibers import measure_path
from image_geodesic import ImageGeodesicModel, prepare_image_geodesic, _longest_gap


REFINEMENT_PARAMETERS = {
    'sample_spacing_px': 2.0,
    'normal_smoothing_sigma_px': 3.0,
    'maximum_offset_px': 6.0,
    'offset_step_px': 0.5,
    'data_weight': 2.0,
    'offset_penalty': 0.015,
    'neighbor_offset_penalty': 0.15,
    'profile_contrast_floor': 0.05,
    'refinement_residual_weight': 0.7,
    'refinement_ridge_support_weight': 0.3,
    'denoise_sigma_px': 1.2,
    'background_sigma_px': 8.0,
    'normalization_percentile': 99.8,
    'maximum_resampled_points': 20_000,
    'smoothing_sigma_px': 2.0,
}


def prepare_refinement_model(raw):
    """Prepare image evidence once, without a reference or initial path."""
    model = prepare_image_geodesic(raw)
    model['mode'] = 'local_image_ridge_refinement'
    model.parameters.update(REFINEMENT_PARAMETERS)
    p = model.parameters
    image = np.asarray(raw, dtype=np.float32)
    residual = np.maximum(ndi.gaussian_filter(image, p['denoise_sigma_px'])
                          - ndi.gaussian_filter(image, p['background_sigma_px']), 0.0)
    scale = float(np.percentile(residual, p['normalization_percentile']))
    # Keep the residual unclipped: a saturated display/support field cannot
    # distinguish the center of a bright fiber from its near-center shoulder.
    signal = (p['refinement_residual_weight'] * residual / max(scale, 1e-12)
              + p['refinement_ridge_support_weight'] * model['support'])
    model['refinement_signal'] = np.asarray(signal, dtype=np.float32)
    return model


def _failure(status, diagnostics=None):
    return dict(mode='local_image_ridge_refinement', status=status,
                full_points=[], raw_points=[], raw_refined_points=[], metrics=None,
                requires_review=True, diagnostics=diagnostics or {})


def _clean_path(points):
    try:
        xy = np.asarray(points, dtype=float)
    except (ValueError, TypeError):
        return None
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
        return None
    xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-10]]
    return xy if len(xy) >= 2 else None


def _resample(xy, spacing, maximum):
    lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(lengths)]
    count = max(2, int(math.ceil(arc[-1] / spacing)) + 1)
    if count > maximum:
        return None
    grid = np.linspace(0.0, arc[-1], count)
    sampled = np.c_[np.interp(grid, arc, xy[:, 0]), np.interp(grid, arc, xy[:, 1])]
    sampled[0], sampled[-1] = xy[0], xy[-1]
    return sampled, grid


def _distances_to_polyline(points, target):
    """Exact distance to INITIAL geometry, used only to enforce its corridor."""
    starts = target[:-1]
    vectors = np.diff(target, axis=0)
    lengths2 = np.einsum('ij,ij->i', vectors, vectors)
    block = max(1, min(256, 250_000 // len(vectors)))
    distances = []
    for first in range(0, len(points), block):
        offsets = points[first:first+block, None, :] - starts[None, :, :]
        t = np.clip(np.einsum('ijk,jk->ij', offsets, vectors)/lengths2, 0, 1)
        residual = offsets - t[:, :, None]*vectors[None, :, :]
        distances.extend(np.sqrt(np.min(np.einsum('ijk,ijk->ij', residual, residual), axis=1)).tolist())
    return np.asarray(distances)


def refine_path(raw_or_prepared_model, initial_points):
    """Refine a caller-supplied IMAGE-generated raw path in a fixed 6 px tube.

    Scalar normal offsets are chosen by a deterministic dynamic program using
    image evidence, displacement and neighbor-offset smoothness costs. The
    original endpoints stay fixed. The final measurement calls sigma-2
    ``measure_path`` exactly once; callers should therefore provide raw_points,
    not a path that has already undergone the final measurement smoothing.
    """
    model = (raw_or_prepared_model if isinstance(raw_or_prepared_model, dict)
             and 'refinement_signal' in raw_or_prepared_model
             else prepare_refinement_model(raw_or_prepared_model))
    p = model.parameters if isinstance(model, ImageGeodesicModel) else model['parameters']
    diagnostics = dict(parameters=dict(p), uses_reference_interior=False,
                       initializer_required=True,
                       initializer_provenance='caller-supplied; must be an image-generated raw path',
                       local_refinement_cannot_resolve_fiber_identity=True,
                       endpoints_preserved=True, measurement_smoothing_applied_once=True)
    xy = _clean_path(initial_points)
    if xy is None:
        return _failure('invalid_initial_path', diagnostics)
    height, width = model['shape']
    if ((xy[:, 0] < 0) | (xy[:, 0] > width-1) |
        (xy[:, 1] < 0) | (xy[:, 1] > height-1)).any():
        return _failure('initial_path_outside_image', diagnostics)
    if np.linalg.norm(xy[-1]-xy[0]) < 1e-8:
        return _failure('coincident_endpoints', diagnostics)
    if not model['has_signal']:
        return _failure('weak_signal', diagnostics)
    sampled_result = _resample(xy, p['sample_spacing_px'], p['maximum_resampled_points'])
    if sampled_result is None:
        return _failure('sample_budget_exceeded', diagnostics)
    base, arc = sampled_result
    actual_spacing = float(arc[-1] / (len(arc)-1))
    guide = ndi.gaussian_filter1d(base, p['normal_smoothing_sigma_px']/max(actual_spacing, 1e-12),
                                  axis=0, mode='nearest')
    tangent = np.gradient(guide, axis=0)
    norms = np.linalg.norm(tangent, axis=1)
    fallback = np.gradient(base, axis=0)
    bad = norms < 1e-10
    tangent[bad] = fallback[bad]
    norms = np.linalg.norm(tangent, axis=1)
    if (norms < 1e-10).any():
        return _failure('undefined_initial_normal', diagnostics)
    tangent /= norms[:, None]
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    count = int(round(2*p['maximum_offset_px']/p['offset_step_px'])) + 1
    offsets = np.linspace(-p['maximum_offset_px'], p['maximum_offset_px'], count)
    zero = int(np.argmin(abs(offsets)))
    candidates = base[:, None, :] + normal[:, None, :]*offsets[None, :, None]
    valid = ((candidates[:, :, 0] >= 0) & (candidates[:, :, 0] <= width-1)
             & (candidates[:, :, 1] >= 0) & (candidates[:, :, 1] <= height-1))
    signal = ndi.map_coordinates(model['refinement_signal'],
                                 [candidates[:, :, 1], candidates[:, :, 0]], order=1, mode='nearest')
    high = np.max(np.where(valid, signal, -np.inf), axis=1)
    low = np.min(np.where(valid, signal, np.inf), axis=1)
    contrast = high-low
    data_cost = p['data_weight']*(high[:, None]-signal)/(contrast[:, None]+p['profile_contrast_floor'])
    unary = data_cost + p['offset_penalty']*offsets[None, :]**2
    unary[~valid] = np.inf
    unary[[0, -1], :] = np.inf
    unary[0, zero], unary[-1, zero] = data_cost[0, zero], data_cost[-1, zero]
    transition = p['neighbor_offset_penalty']*(offsets[:, None]-offsets[None, :])**2
    costs = unary[0].copy()
    predecessors = np.zeros((len(base), len(offsets)), dtype=np.int16)
    for index in range(1, len(base)):
        previous_costs = costs[:, None]+transition
        choice = np.argmin(previous_costs, axis=0)
        predecessors[index] = choice
        costs = unary[index]+previous_costs[choice, np.arange(len(offsets))]
    chosen = np.empty(len(base), dtype=np.int16)
    chosen[-1] = zero
    for index in range(len(base)-1, 0, -1):
        chosen[index-1] = predecessors[index, chosen[index]]
    selected_offsets = offsets[chosen]
    refined = base + normal*selected_offsets[:, None]
    refined[0], refined[-1] = xy[0], xy[-1]
    metrics = measure_path(refined, p['smoothing_sigma_px'])
    full_points = metrics.pop('points')
    full = np.asarray(full_points)
    displacement = _distances_to_polyline(full, xy)
    support = ndi.map_coordinates(model['support'], [refined[:, 1], refined[:, 0]], order=1, mode='nearest')
    edge_lengths = np.linalg.norm(np.diff(refined, axis=0), axis=1)
    weights = np.r_[edge_lengths[0]/2, (edge_lengths[:-1]+edge_lengths[1:])/2, edge_lengths[-1]/2]
    supported = float(np.dot(support >= p['supported_threshold'], weights)/weights.sum())
    gap = _longest_gap(edge_lengths, support, p['gap_support_threshold'])
    before = float(np.sum(data_cost[:, zero]))
    after = float(costs[zero])
    diagnostics.update(initial_n_points=len(xy), resampled_n_points=len(base),
                       raw_displacement_max_px=float(np.max(np.abs(selected_offsets))),
                       raw_displacement_mean_px=float(np.mean(np.abs(selected_offsets))),
                       smoothed_distance_to_initial_max_px=float(displacement.max()),
                       smoothed_distance_to_initial_q95_px=float(np.quantile(displacement, .95)),
                       bound_hit_fraction=float(np.mean(np.abs(selected_offsets) >= p['maximum_offset_px']-1e-8)),
                       mean_cross_section_contrast=float(np.mean(contrast)),
                       objective_before=before, objective_after=after,
                       supported_arc_fraction=supported,
                       maximum_unsupported_gap_px=float(gap))
    if displacement.max() > p['maximum_offset_px']+1e-8:
        status = 'corridor_violation'
    elif gap > p['maximum_unsupported_gap_px']:
        status = 'unsupported_gap'
    elif supported < p['minimum_supported_arc_fraction']:
        status = 'weak_signal'
    else:
        status = 'ok'
    return dict(mode='local_image_ridge_refinement', status=status,
                full_points=full_points, raw_points=refined.tolist(),
                raw_refined_points=refined.tolist(), metrics=metrics, **metrics,
                requires_review=True, diagnostics=diagnostics)

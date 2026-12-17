"""Continuous image-cost tracing between supplied endpoints only.

This is an endpoint-assisted candidate generator, not autonomous fiber detection.
Reference interior coordinates, reference lengths, and reference-derived regions
are deliberately absent from the API. Isotropic image costs cannot establish
fiber identity at a crossing; all returned paths require visual review.
"""
from __future__ import annotations

import math

import numpy as np
from skimage.graph import MCP_Geometric

from analyze_fibers import measure_path, ridge_image


IMAGE_GEODESIC_PARAMETERS = {
    'ridge_scale_percentile': 99.5,
    'ridge_support_weight': 0.8,
    'residual_support_weight': 0.2,
    'background_cost_penalty': 24.0,
    'background_cost_power': 3.0,
    'roi_min_margin_px': 128,
    'roi_distance_margin_ratio': 0.4,
    'roi_max_margin_px': 512,
    'supported_threshold': 0.20,
    'minimum_supported_arc_fraction': 0.65,
    'gap_support_threshold': 0.10,
    'maximum_unsupported_gap_px': 12.0,
    'smoothing_sigma_px': 2.0,
}


class ImageGeodesicModel(dict):
    """Mapping model with an inspectable parameter attribute for run records."""

    @property
    def parameters(self):
        return self['parameters']


def prepare_image_geodesic(raw):
    """Prepare a continuous ridge/residual cost field once per 2D image.

    Defaults are fixed for the pilot before real-reference evaluation. Weak
    locations remain traversable at high cost so threshold-mask discontinuity
    can be studied; unsupported output gaps are checked after route extraction.
    """
    image = np.asarray(raw)
    if (image.ndim != 2 or min(image.shape) < 2 or image.dtype.kind not in 'iuf'
            or not np.isfinite(image).all()):
        raise ValueError('Expected a finite real 2D grayscale image at least 2x2 pixels.')
    parameters = dict(IMAGE_GEODESIC_PARAMETERS)
    norm, ridge, _, _ = ridge_image(image)
    scale = float(np.percentile(ridge, parameters['ridge_scale_percentile']))
    ridge_support = np.sqrt(np.clip(ridge / max(scale, 1e-12), 0, 1))
    support = np.clip(parameters['ridge_support_weight'] * ridge_support
                      + parameters['residual_support_weight'] * norm, 0, 1).astype(np.float32)
    costs = (1.0 + parameters['background_cost_penalty']
             * (1.0 - support) ** parameters['background_cost_power']).astype(np.float32)
    low, high = np.percentile(image, [20, 99.8])
    has_signal = bool(high - low > max(1e-12, abs(float(high)) * 1e-12)
                      and float(np.max(ridge)) > 1e-12)
    return ImageGeodesicModel(mode='image_endpoint_assisted', shape=tuple(image.shape),
                              support=support, costs=costs, has_signal=has_signal,
                              ridge_scale=scale, parameters=parameters)


def _failure(status, diagnostics=None):
    return dict(mode='image_endpoint_assisted', status=status, full_points=[],
                raw_points=[], metrics=None, requires_review=True,
                diagnostics=diagnostics or {})


def _longest_gap(edge_lengths, support, threshold):
    longest = current = 0.0
    for distance, value in zip(edge_lengths, (support[:-1] + support[1:]) / 2):
        current = current + float(distance) if value < threshold else 0.0
        longest = max(longest, current)
    return longest


def trace_image_endpoints(model, start_xy, end_xy):
    """Generate and screen one image-supported path using two endpoint clicks.

    Endpoints are snapped only to their nearest image pixel (<=sqrt(.5) px),
    never to a remote detected fiber. Crop bounds use the two clicks and the
    fixed margin rule only. A rejected candidate may retain coordinates for
    inspection, but its status is not ``ok`` and it is not a valid comparison.
    """
    try:
        endpoints = np.asarray([start_xy, end_xy], dtype=float)
    except (ValueError, TypeError):
        return _failure('invalid_endpoint')
    height, width = model['shape']
    if (endpoints.shape != (2, 2) or not np.isfinite(endpoints).all()
            or (endpoints[:, 0] < 0).any() or (endpoints[:, 0] > width-1).any()
            or (endpoints[:, 1] < 0).any() or (endpoints[:, 1] > height-1).any()):
        return _failure('invalid_endpoint')
    rounded = np.rint(endpoints).astype(int)
    snap_distances = np.linalg.norm(endpoints - rounded, axis=1)
    parameters = model['parameters']
    diagnostics = dict(endpoint_pixel_snap_distances_px=snap_distances.tolist(),
                       parameters=dict(parameters), ridge_scale=model['ridge_scale'],
                       uses_reference_interior=False, endpoint_agreement_is_input_condition=True,
                       crossing_identity_unresolved=True,
                       shortcut_ambiguity='Isotropic image costs may switch fibers at crossings.',
                       image_evidence_is_not_fiber_identity=True)
    if np.array_equal(rounded[0], rounded[1]):
        return _failure('coincident_endpoints', diagnostics)
    if not model['has_signal']:
        return _failure('weak_signal', diagnostics)
    endpoint_distance = float(np.linalg.norm(endpoints[1] - endpoints[0]))
    margin = min(parameters['roi_max_margin_px'], max(parameters['roi_min_margin_px'],
                 int(math.ceil(endpoint_distance * parameters['roi_distance_margin_ratio']))))
    x0 = max(0, int(rounded[:, 0].min()) - margin)
    x1 = min(width, int(rounded[:, 0].max()) + margin + 1)
    y0 = max(0, int(rounded[:, 1].min()) - margin)
    y1 = min(height, int(rounded[:, 1].max()) + margin + 1)
    start = (int(rounded[0, 1]-y0), int(rounded[0, 0]-x0))
    end = (int(rounded[1, 1]-y0), int(rounded[1, 0]-x0))
    diagnostics.update(roi_xyxy=[x0, y0, x1, y1], roi_margin_px=margin,
                       roi_defined_by='two endpoints and fixed margin only')
    try:
        mcp = MCP_Geometric(model['costs'][y0:y1, x0:x1], fully_connected=True)
        cumulative, _ = mcp.find_costs([start], [end])
        if not np.isfinite(cumulative[end]):
            return _failure('no_path', diagnostics)
        route = np.asarray(mcp.traceback(end), dtype=int)
    except (ValueError, RuntimeError) as exc:
        diagnostics['failure_detail'] = str(exc)
        return _failure('no_path', diagnostics)
    xy = np.column_stack([route[:, 1] + x0, route[:, 0] + y0]).astype(float)
    values = model['support'][route[:, 0]+y0, route[:, 1]+x0]
    edge_lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    weights = np.r_[edge_lengths[0]/2,
                    (edge_lengths[:-1]+edge_lengths[1:])/2, edge_lengths[-1]/2]
    supported = float(np.dot(values >= parameters['supported_threshold'], weights) / weights.sum())
    longest_gap = _longest_gap(edge_lengths, values, parameters['gap_support_threshold'])
    interior = route[1:-1]
    local_boundary = bool(len(interior) and (
        ((interior[:, 1] == 0) & (x0 > 0))
        | ((interior[:, 1] == x1-x0-1) & (x1 < width))
        | ((interior[:, 0] == 0) & (y0 > 0))
        | ((interior[:, 0] == y1-y0-1) & (y1 < height))).any())
    image_boundary = bool(((xy[:, 0] == 0) | (xy[:, 0] == width-1)
                           | (xy[:, 1] == 0) | (xy[:, 1] == height-1)).any())
    metrics = measure_path(xy, parameters['smoothing_sigma_px'])
    full_points = metrics.pop('points')
    diagnostics.update(path_cost=float(cumulative[end]), supported_arc_fraction=supported,
                       mean_support=float(np.dot(values, weights)/weights.sum()),
                       support_p10=float(np.quantile(values, 0.1)),
                       maximum_unsupported_gap_px=longest_gap,
                       roi_boundary_touch=local_boundary, crop_censored=local_boundary,
                       image_boundary_touch=image_boundary,
                       raw_route_length_px=float(edge_lengths.sum()))
    if longest_gap > parameters['maximum_unsupported_gap_px']:
        status = 'unsupported_gap'
    elif supported < parameters['minimum_supported_arc_fraction']:
        status = 'weak_signal'
    elif local_boundary:
        status = 'roi_censored'
    else:
        status = 'ok'
    return dict(mode='image_endpoint_assisted', status=status,
                full_points=full_points, raw_points=xy.tolist(), metrics=metrics,
                **metrics, requires_review=True, diagnostics=diagnostics)

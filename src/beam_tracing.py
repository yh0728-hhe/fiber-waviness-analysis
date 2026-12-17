"""Continuous-angle endpoint-assisted image tracing with a finite beam.

Only two supplied endpoints enter the tracer. Expert interiors, lengths,
tangents, and curve-derived regions are not accepted by this API. A supported
route is still a geometric candidate requiring review at crossings.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from analyze_fibers import measure_path
from directional_geodesic import prepare_directional_geodesic
from image_geodesic import _longest_gap


BEAM_PARAMETERS = {
    'step_length_px': 2.0,
    'heading_count': 64,
    'turn_bin_offsets': [-4, -2, -1, 0, 1, 2, 4],
    'beam_width': 192,
    'diversity_position_px': 2.0,
    'diversity_heading_bins': 2,
    'turn_cost_coefficient_px': 12.0,
    'curvature_change_cost_coefficient_px': 4.0,
    'orientation_alignment_weight': 2.0,
    'endpoint_coherence_threshold': 0.4,
    'endpoint_tangent_tolerance_degrees': 22.5,
    'goal_radius_px': 3.0,
    'maximum_route_distance_ratio': 4.0,
    'maximum_route_extra_px': 128.0,
    'maximum_selected_states': 180000,
    'maximum_endpoint_candidates': 32,
    'alternative_cost_ratio': 1.03,
    'alternative_path_separation_px': 8.0,
}


def prepare_beam_model(raw):
    """Prepare the same image evidence and image-derived tangent maps once."""
    model = prepare_directional_geodesic(raw)
    model['mode'] = 'beam_endpoint_assisted'
    for name in ('grid_spacing_px', 'max_states', 'allowed_heading_change_degrees', 'turn_penalty_px'):
        model.parameters.pop(name, None)
    model.parameters.update({k: list(v) if isinstance(v, list) else v for k, v in BEAM_PARAMETERS.items()})
    model['beam_tangent_cos2'] = np.cos(2*model['tangent_angle']).astype(np.float32)
    model['beam_tangent_sin2'] = np.sin(2*model['tangent_angle']).astype(np.float32)
    return model


def _failure(status, diagnostics):
    return dict(mode='beam_endpoint_assisted', status=status, full_points=[], raw_points=[],
                metrics=None, requires_review=True, diagnostics=diagnostics)


def _sample(array, points):
    return ndi.map_coordinates(array, [points[:, 1], points[:, 0]], order=1, mode='nearest')


def _axis_difference(angle, tangent):
    return np.abs((angle-tangent+np.pi/2) % np.pi-np.pi/2)


def _axes(model, points):
    # Axes are pi-periodic; interpolate their double-angle vectors, not angles.
    return .5*np.arctan2(_sample(model['beam_tangent_sin2'], points),
                        _sample(model['beam_tangent_cos2'], points))


def _key(points, headings, parameters, roi):
    x0, y0, x1, _ = roi
    scale = parameters['diversity_position_px']
    nx = int(math.ceil((x1-x0)/scale))+2
    px = np.rint((points[:, 0]-x0)/scale).astype(np.int64)
    py = np.rint((points[:, 1]-y0)/scale).astype(np.int64)
    nh = parameters['heading_count']//parameters['diversity_heading_bins']
    return ((py*nx+px)*nh+headings//parameters['diversity_heading_bins']).tolist()


def _route(node, parents, positions, end):
    ids = []
    while node >= 0:
        ids.append(node)
        node = parents[node]
    ids.reverse()
    xy = np.vstack([np.asarray([positions[i] for i in ids], dtype=float), end])
    return xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-10]]


def _screen(model, xy, roi):
    p = model.parameters
    values = _sample(model['support'], xy)
    lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    weights = np.r_[lengths[0]/2, (lengths[:-1]+lengths[1:])/2, lengths[-1]/2]
    supported = float(np.dot(values >= p['supported_threshold'], weights)/weights.sum())
    longest_gap = _longest_gap(lengths, values, p['gap_support_threshold'])
    x0, y0, x1, y1 = roi
    h, w = model['shape']
    middle = xy[1:-1]
    boundary = bool(len(middle) and (((middle[:, 0] <= x0+.1) & (x0 > 0))
                    | ((middle[:, 0] >= x1-1-.1) & (x1 < w))
                    | ((middle[:, 1] <= y0+.1) & (y0 > 0))
                    | ((middle[:, 1] >= y1-1-.1) & (y1 < h))).any())
    # Returning to the same small spatial bin after a long interval is unsafe;
    # crossing identity is not resolved by the image alone.
    bins = np.rint(xy/2).astype(int)
    seen = {}
    loop = False
    for index, point in enumerate(map(tuple, bins)):
        if point in seen and index-seen[point] > 8:
            loop = True
            break
        seen.setdefault(point, index)
    status = ('looping_route' if loop else 'unsupported_gap' if longest_gap > p['maximum_unsupported_gap_px']
              else 'weak_signal' if supported < p['minimum_supported_arc_fraction']
              else 'roi_censored' if boundary else 'ok')
    return status, dict(supported_arc_fraction=supported, mean_support=float(np.dot(values, weights)/weights.sum()),
                        maximum_unsupported_gap_px=float(longest_gap), roi_boundary_touch=boundary,
                        crop_censored=boundary, looping_route=loop,
                        raw_route_length_px=float(lengths.sum()))


def trace_beam_endpoints(model, start_xy, end_xy):
    """Search smooth local continuations, without reference-derived guidance.

    The finite beam is approximate and may miss a valid route. Initial and
    terminal tangent axes are estimated from the image only when coherent.
    Endpoints remain the supplied subpixel positions. No success status asserts
    that a crossing followed the correct biological fiber.
    """
    started = time.monotonic()
    p = model.parameters
    diagnostic = dict(parameters=dict(p), uses_reference_interior=False,
                      endpoint_agreement_is_input_condition=True, crossing_identity_unresolved=True,
                      approximate_finite_beam=True, ambiguity_search_is_incomplete=True,
                      image_evidence_is_not_fiber_identity=True)
    try:
        endpoints = np.asarray([start_xy, end_xy], dtype=float)
    except (TypeError, ValueError):
        return _failure('invalid_endpoint', diagnostic)
    h, w = model['shape']
    if (endpoints.shape != (2, 2) or not np.isfinite(endpoints).all()
            or (endpoints < 0).any() or (endpoints[:, 0] > w-1).any() or (endpoints[:, 1] > h-1).any()):
        return _failure('invalid_endpoint', diagnostic)
    distance = float(np.linalg.norm(endpoints[1]-endpoints[0]))
    if distance < 1e-8:
        return _failure('coincident_endpoints', diagnostic)
    if not model['has_signal']:
        return _failure('weak_signal', diagnostic)
    margin = min(p['roi_max_margin_px'], max(p['roi_min_margin_px'], int(math.ceil(distance*p['roi_distance_margin_ratio']))))
    rounded = np.rint(endpoints).astype(int)
    roi = [max(0, int(rounded[:, 0].min())-margin), max(0, int(rounded[:, 1].min())-margin),
           min(w, int(rounded[:, 0].max())+margin+1), min(h, int(rounded[:, 1].max())+margin+1)]
    limit = p['maximum_route_distance_ratio']*distance+p['maximum_route_extra_px']
    steps = max(1, int(math.ceil(limit/p['step_length_px'])))
    diagnostic.update(roi_xyxy=roi, roi_margin_px=margin,
                      roi_defined_by='two endpoints and fixed margin only',
                      maximum_route_length_px=float(limit), maximum_steps=steps)
    nhead = p['heading_count']
    angles = np.arange(nhead)*2*np.pi/nhead
    vectors = np.c_[np.cos(angles), np.sin(angles)]
    endpoint_coherence = _sample(model['coherence'], endpoints)
    endpoint_axes = _axes(model, endpoints)
    tolerance = math.radians(p['endpoint_tangent_tolerance_degrees'])
    headings = np.arange(nhead)
    if endpoint_coherence[0] >= p['endpoint_coherence_threshold']:
        headings = headings[_axis_difference(angles, endpoint_axes[0]) <= tolerance+1e-9]
    diagnostic.update(endpoint_image_coherence=endpoint_coherence.tolist(), endpoint_image_axes_rad=endpoint_axes.tolist(),
                      initial_heading_count=len(headings))
    positions = [endpoints[0].tolist() for _ in headings]
    parents = [-1]*len(headings)
    beam_ids = np.arange(len(headings), dtype=int)
    beam_xy = np.repeat(endpoints[[0]], len(headings), axis=0)
    beam_h = headings
    beam_g = np.zeros(len(headings))
    beam_delta = np.zeros(len(headings))
    visited = {key: 0.0 for key in _key(beam_xy, beam_h, p, roi)}
    candidates = []
    offsets = np.asarray(p['turn_bin_offsets'], dtype=int)
    turn_angles = offsets*2*np.pi/nhead
    best_complete = math.inf
    iterations = 0
    selected_states = len(positions)
    for iteration in range(steps):
        iterations = iteration+1
        if not len(beam_ids):
            break
        parent = np.repeat(np.arange(len(beam_ids)), len(offsets))
        delta = np.tile(turn_angles, len(beam_ids))
        new_h = (beam_h[parent]+np.tile(offsets, len(beam_ids))) % nhead
        new_xy = beam_xy[parent]+p['step_length_px']*vectors[new_h]
        keep = ((new_xy[:, 0] >= roi[0]) & (new_xy[:, 0] <= roi[2]-1)
                & (new_xy[:, 1] >= roi[1]) & (new_xy[:, 1] <= roi[3]-1))
        parent, delta, new_h, new_xy = parent[keep], delta[keep], new_h[keep], new_xy[keep]
        if not len(parent):
            break
        old_xy = beam_xy[parent]
        midpoint = (old_xy+new_xy)/2
        move_cost = p['step_length_px']*(_sample(model['costs'], midpoint)
                     + p['orientation_alignment_weight']*_sample(model['coherence'], midpoint)
                     * np.sin(angles[new_h]-_axes(model, midpoint))**2)
        new_g = (beam_g[parent]+move_cost+p['turn_cost_coefficient_px']*delta**2
                 + p['curvature_change_cost_coefficient_px']*(delta-beam_delta[parent])**2)
        remaining = np.linalg.norm(new_xy-endpoints[1], axis=1)
        score = new_g+remaining
        keys = _key(new_xy, new_h, p, roi)
        order = np.argsort(score, kind='stable')
        chosen, local_keys = [], set()
        for index in order:
            key = keys[index]
            if key in local_keys or new_g[index] >= visited.get(key, math.inf)-1e-9:
                continue
            if score[index] > best_complete*p['alternative_cost_ratio']:
                continue
            local_keys.add(key)
            chosen.append(int(index))
            if len(chosen) >= p['beam_width']:
                break
        if not chosen:
            break
        chosen = np.asarray(chosen)
        new_ids = []
        continuing = []
        for index in chosen:
            node = len(positions)
            positions.append(new_xy[index].tolist())
            parents.append(int(beam_ids[parent[index]]))
            new_ids.append(node)
            visited[keys[index]] = float(new_g[index])
            at_goal = remaining[index] <= p['goal_radius_px']
            at_goal = at_goal and (iteration+1)*p['step_length_px']+remaining[index] <= limit+1e-9
            if at_goal and remaining[index] > .25:
                at_goal = np.dot(vectors[new_h[index]], (endpoints[1]-new_xy[index])/remaining[index]) >= math.cos(np.pi/4)
            if at_goal and endpoint_coherence[1] >= p['endpoint_coherence_threshold']:
                at_goal = _axis_difference(angles[new_h[index]], endpoint_axes[1]) <= tolerance+1e-9
            if at_goal:
                connector_cost = remaining[index]*float(_sample(model['costs'], np.asarray([(new_xy[index]+endpoints[1])/2]))[0])
                total = float(new_g[index]+connector_cost)
                candidates.append((total, node))
                candidate_xy = _route(node, parents, positions, endpoints[1])
                if _screen(model, candidate_xy, roi)[0] == 'ok':
                    best_complete = min(best_complete, total)
            else:
                continuing.append(len(new_ids)-1)
        selected_states = len(positions)
        if selected_states >= p['maximum_selected_states']:
            break
        if candidates and len(candidates) >= p['maximum_endpoint_candidates']:
            break
        active = np.asarray(continuing, dtype=int)
        new_ids = np.asarray(new_ids, dtype=int)
        beam_ids = new_ids[active]
        beam_xy, beam_h = new_xy[chosen[active]], new_h[chosen[active]]
        beam_g, beam_delta = new_g[chosen[active]], delta[chosen[active]]
    diagnostic.update(iterations=iterations, selected_states=selected_states,
                      endpoint_candidate_count=len(candidates), budget_exhausted=bool(iterations == steps or selected_states >= p['maximum_selected_states']))
    if not candidates:
        diagnostic['duration_seconds'] = float(time.monotonic()-started)
        return _failure('search_budget_exceeded' if diagnostic['budget_exhausted'] else 'no_path', diagnostic)
    screened = []
    for cost, node in sorted(candidates):
        xy = _route(node, parents, positions, endpoints[1])
        status, quality = _screen(model, xy, roi)
        screened.append((cost, status, xy, quality))
    valid = [candidate for candidate in screened if candidate[1] == 'ok']
    cost, status, xy, quality = (valid or screened)[0]
    ambiguous = False
    selected_tree = cKDTree(xy)
    alternative_count = 0
    for alternative_cost, alternative_status, other, _ in screened:
        if alternative_status != 'ok' or alternative_cost > cost*p['alternative_cost_ratio']:
            continue
        separation = max(float(selected_tree.query(other)[0].mean()), float(cKDTree(other).query(xy)[0].mean()))
        if separation >= p['alternative_path_separation_px']:
            ambiguous = True
            alternative_count += 1
    metrics = measure_path(xy, p['smoothing_sigma_px'])
    full_points = metrics.pop('points')
    diagnostic.update(quality, path_cost=float(cost), valid_endpoint_candidate_count=len(valid),
                      near_cost_distinct_alternatives=alternative_count, ambiguous_topology=ambiguous,
                      duration_seconds=float(time.monotonic()-started))
    return dict(mode='beam_endpoint_assisted', status=status, full_points=full_points,
                raw_points=xy.tolist(), metrics=metrics, **metrics, requires_review=True,
                diagnostics=diagnostic)

"""Image-only, heading-aware routes between supplied endpoints.

The pilot settings below are fixed before reference-shape evaluation. The API
accepts no manual interior points, reference lengths, or reference-derived ROI.
Direction is image-derived; a path remains a candidate requiring review.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from analyze_fibers import measure_path
from image_geodesic import ImageGeodesicModel, prepare_image_geodesic, _longest_gap


DIRECTIONAL_GEODESIC_PARAMETERS = {
    'grid_spacing_px': 2,
    'heading_count': 8,
    'allowed_heading_change_degrees': 45,
    'turn_penalty_px': 12.0,
    'orientation_alignment_weight': 2.0,
    'gradient_sigma_px': 1.2,
    'tensor_sigma_px': 3.0,
    'max_states': 2_000_000,
}
_DIRECTIONS = np.array([(1, 0), (1, 1), (0, 1), (-1, 1),
                        (-1, 0), (-1, -1), (0, -1), (1, -1)], dtype=int)


def prepare_directional_geodesic(raw, *, grid_spacing_px=2, max_states=2_000_000):
    """Prepare costs/tangents with an explicit grid-resolution ablation.

    Grid spacing is restricted to one or two original-image pixels. Changing
    this option leaves physical ROI bounds, image costs, turn/orientation
    weights, evidence checks, and the pixel-unit smoothing sigma unchanged.
    ``max_states`` is an allocation guard, not a tracing or scoring threshold.
    """
    if (isinstance(grid_spacing_px, (bool, np.bool_))
            or not isinstance(grid_spacing_px, (int, np.integer))
            or grid_spacing_px not in (1, 2)):
        raise ValueError('grid_spacing_px must be the integer 1 or 2.')
    if (isinstance(max_states, (bool, np.bool_))
            or not isinstance(max_states, (int, np.integer)) or max_states <= 0):
        raise ValueError('max_states must be a positive integer allocation budget.')
    model = prepare_image_geodesic(raw)
    model['mode'] = 'directional_image_endpoint_assisted'
    model.parameters.update(DIRECTIONAL_GEODESIC_PARAMETERS)
    model.parameters.update(grid_spacing_px=int(grid_spacing_px), max_states=int(max_states))
    image = np.asarray(raw, dtype=np.float32)
    low, high = np.percentile(image, [20, 99.8])
    scaled = np.clip((image-low)/max(float(high-low), 1e-12), 0, 1)
    smooth = ndi.gaussian_filter(scaled, model.parameters['gradient_sigma_px'])
    gy, gx = np.gradient(smooth)
    sigma = model.parameters['tensor_sigma_px']
    jxx = ndi.gaussian_filter(gx*gx, sigma)
    jyy = ndi.gaussian_filter(gy*gy, sigma)
    jxy = ndi.gaussian_filter(gx*gy, sigma)
    strength = np.sqrt((jxx-jyy)**2+4*jxy*jxy)
    model['coherence'] = np.clip(strength/(jxx+jyy+1e-12), 0, 1).astype(np.float32)
    model['tangent_angle'] = (0.5*np.arctan2(2*jxy, jxx-jyy)+np.pi/2).astype(np.float32)
    return model


def _failure(status, diagnostics):
    return dict(mode='directional_image_endpoint_assisted', status=status,
                full_points=[], raw_points=[], metrics=None,
                requires_review=True, diagnostics=diagnostics)


def _graph(costs, tangent, coherence, spacing, parameters, start_node):
    ny, nx = costs.shape
    nodes = np.arange(ny*nx, dtype=np.int32).reshape(ny, nx)
    flat_cost, flat_tangent, flat_coherence = costs.ravel(), tangent.ravel(), coherence.ravel()
    rows, cols, data = [], [], []
    for heading, (dx, dy) in enumerate(_DIRECTIONS):
        ys = slice(max(0, -dy), min(ny, ny-dy))
        xs = slice(max(0, -dx), min(nx, nx-dx))
        yt = slice(max(0, dy), min(ny, ny+dy))
        xt = slice(max(0, dx), min(nx, nx+dx))
        source, target = nodes[ys, xs].ravel(), nodes[yt, xt].ravel()
        length = spacing*math.hypot(int(dx), int(dy))
        angle = math.atan2(int(dy), int(dx))
        mismatch = (flat_coherence[source]*np.sin(angle-flat_tangent[source])**2
                    + flat_coherence[target]*np.sin(angle-flat_tangent[target])**2)/2
        move_cost = length*((flat_cost[source]+flat_cost[target])/2
                            + parameters['orientation_alignment_weight']*mismatch)
        for incoming in ((heading-1) % 8, heading, (heading+1) % 8):
            turn_angle = min((heading-incoming) % 8, (incoming-heading) % 8)*np.pi/4
            turn_cost = parameters['turn_penalty_px']*(1-math.cos(turn_angle))**2
            rows.append(source*8+incoming)
            cols.append(target*8+heading)
            data.append(np.asarray(move_cost+turn_cost, dtype=np.float64))
    states = ny*nx*8
    rows.append(np.full(8, states, dtype=np.int32))
    cols.append(start_node*8+np.arange(8, dtype=np.int32))
    data.append(np.full(8, 1e-8))
    graph = csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(states+1, states+1))
    return graph


def trace_directional_endpoints(model, start_xy, end_xy):
    """Trace with eight incoming-heading states and straight/±45° moves only."""
    start_time = time.monotonic()
    parameters = model.parameters
    diagnostics = dict(parameters=dict(parameters), uses_reference_interior=False,
                       endpoint_agreement_is_input_condition=True,
                       crossing_identity_unresolved=True,
                       shortcut_ambiguity='Heading and image orientation constrain routes but cannot prove fiber identity.',
                       image_evidence_is_not_fiber_identity=True)
    try:
        endpoints = np.asarray([start_xy, end_xy], dtype=float)
    except (TypeError, ValueError):
        return _failure('invalid_endpoint', diagnostics)
    height, width = model['shape']
    if (endpoints.shape != (2, 2) or not np.isfinite(endpoints).all()
            or (endpoints[:, 0] < 0).any() or (endpoints[:, 0] > width-1).any()
            or (endpoints[:, 1] < 0).any() or (endpoints[:, 1] > height-1).any()):
        return _failure('invalid_endpoint', diagnostics)
    distance = float(np.linalg.norm(endpoints[1]-endpoints[0]))
    if distance <= 1e-8:
        return _failure('coincident_endpoints', diagnostics)
    if not model['has_signal']:
        return _failure('weak_signal', diagnostics)
    spacing = parameters['grid_spacing_px']
    margin = min(parameters['roi_max_margin_px'], max(parameters['roi_min_margin_px'],
                 int(math.ceil(distance*parameters['roi_distance_margin_ratio']))))
    rounded = np.rint(endpoints).astype(int)
    x0 = max(0, int(rounded[:, 0].min())-margin)
    x1 = min(width, int(rounded[:, 0].max())+margin+1)
    y0 = max(0, int(rounded[:, 1].min())-margin)
    y1 = min(height, int(rounded[:, 1].max())+margin+1)
    xs, ys = np.arange(x0, x1, spacing), np.arange(y0, y1, spacing)
    states = len(xs)*len(ys)*8
    diagnostics.update(roi_xyxy=[x0, y0, x1, y1], roi_margin_px=margin,
                       roi_defined_by='two endpoints and fixed margin only',
                       grid_shape=[len(ys), len(xs)], state_count=int(states))
    if states > parameters['max_states']:
        return _failure('state_budget_exceeded', diagnostics)
    grid = np.rint((endpoints-[x0, y0])/spacing).astype(int)
    grid[:, 0] = np.clip(grid[:, 0], 0, len(xs)-1)
    grid[:, 1] = np.clip(grid[:, 1], 0, len(ys)-1)
    snapped = np.column_stack([xs[grid[:, 0]], ys[grid[:, 1]]])
    diagnostics['endpoint_grid_snap_distances_px'] = np.linalg.norm(endpoints-snapped, axis=1).tolist()
    if np.array_equal(grid[0], grid[1]):
        return _failure('same_grid_endpoint', diagnostics)
    start_node, end_node = grid[:, 1]*len(xs)+grid[:, 0]
    coarse_cost = model['costs'][y0:y1:spacing, x0:x1:spacing]
    tangent = model['tangent_angle'][y0:y1:spacing, x0:x1:spacing]
    coherence = model['coherence'][y0:y1:spacing, x0:x1:spacing]
    graph = _graph(coarse_cost, tangent, coherence, spacing, parameters, int(start_node))
    distances, predecessors = dijkstra(graph, directed=True, indices=states, return_predecessors=True)
    targets = int(end_node)*8+np.arange(8)
    goal = int(targets[np.argmin(distances[targets])])
    if not np.isfinite(distances[goal]):
        return _failure('no_path', diagnostics)
    route = []
    current = goal
    while current != states:
        if current < 0 or len(route) > states:
            return _failure('invalid_predecessor_chain', diagnostics)
        route.append(current)
        current = int(predecessors[current])
    route.reverse()
    node_route = np.asarray(route, dtype=int)//8
    xy = np.column_stack([xs[node_route % len(xs)], ys[node_route // len(xs)]]).astype(float)
    xy = np.vstack([endpoints[0], xy, endpoints[1]])
    xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-10]]
    values = ndi.map_coordinates(model['support'], [xy[:, 1], xy[:, 0]], order=1, mode='nearest')
    edge_lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    weights = np.r_[edge_lengths[0]/2, (edge_lengths[:-1]+edge_lengths[1:])/2, edge_lengths[-1]/2]
    supported = float(np.dot(values >= parameters['supported_threshold'], weights)/weights.sum())
    longest_gap = _longest_gap(edge_lengths, values, parameters['gap_support_threshold'])
    interior = xy[1:-1]
    local_boundary = bool((((interior[:, 0] <= x0) & (x0 > 0))
                           | ((interior[:, 0] >= xs[-1]) & (x1 < width))
                           | ((interior[:, 1] <= y0) & (y0 > 0))
                           | ((interior[:, 1] >= ys[-1]) & (y1 < height))).any())
    diagnostics.update(path_cost=float(distances[goal]), directed_edges=int(graph.nnz),
                       supported_arc_fraction=supported,
                       mean_support=float(np.dot(values, weights)/weights.sum()),
                       maximum_unsupported_gap_px=longest_gap,
                       roi_boundary_touch=local_boundary, crop_censored=local_boundary,
                       duration_seconds=float(time.monotonic()-start_time))
    metrics = measure_path(xy, parameters['smoothing_sigma_px'])
    points = metrics.pop('points')
    if longest_gap > parameters['maximum_unsupported_gap_px']:
        status = 'unsupported_gap'
    elif supported < parameters['minimum_supported_arc_fraction']:
        status = 'weak_signal'
    elif local_boundary:
        status = 'roi_censored'
    else:
        status = 'ok'
    return dict(mode='directional_image_endpoint_assisted', status=status,
                full_points=points, raw_points=xy.tolist(), metrics=metrics,
                **metrics, requires_review=True, diagnostics=diagnostics)

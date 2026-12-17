"""Image-supported, endpoint-assisted tracing through skeleton junctions.

Only a 2D image and two supplied XY endpoints enter this tracer. It does not
accept a reference centerline, reference length, reference-derived ROI, or W.
The result is a route proposal requiring review, not autonomous fiber detection.
Disconnected components are never bridged in this implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

import numpy as np
from scipy.spatial import cKDTree
from skimage import morphology

from analyze_fibers import measure_path, ridge_image, mask_from_ridge, skeleton_graph


DEFAULT_PARAMETERS = dict(threshold_factor=1.0, max_snap_distance_px=8.0,
                          turn_penalty_px=25.0, ridge_cost_weight=1.0,
                          tangent_window_px=8.0, smoothing_sigma_px=2.0)


@dataclass
class _Branch:
    nodes: np.ndarray
    xy: np.ndarray
    prefix_length: np.ndarray
    prefix_cost: np.ndarray


@dataclass
class _Edge:
    source: int
    target: int
    branch: int
    xy: np.ndarray
    nodes: np.ndarray
    length: float
    cost: float
    start_tangent: np.ndarray
    end_tangent: np.ndarray


@dataclass
class EndpointGraph:
    shape: tuple
    parameters: dict
    diagnostics: dict
    pixel_ids: np.ndarray
    pixel_xy: np.ndarray
    tree: cKDTree | None
    components: dict
    branches: list
    edges: list
    outgoing: dict
    interior_locations: dict
    topological_nodes: set
    graph: dict


def _parameters(**values):
    result = {key: float(value) for key, value in values.items()}
    for key, value in result.items():
        minimum_ok = value > 0 if key in ('threshold_factor', 'max_snap_distance_px',
                                          'tangent_window_px') else value >= 0
        if not math.isfinite(value) or not minimum_ok:
            raise ValueError(f'{key} must be finite and {"positive" if key in ("threshold_factor", "max_snap_distance_px", "tangent_window_px") else "nonnegative"}.')
    return result


def _tangents(xy, window):
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    first = min(len(xy) - 1, max(1, int(np.searchsorted(lengths, window))))
    last = max(0, min(len(xy) - 2, int(np.searchsorted(lengths, lengths[-1] - window))))
    # A short closed branch can return to its own junction before ``window``.
    # Its endpoint chord is zero, so use the furthest preceding nonzero chord.
    while first > 1 and np.linalg.norm(xy[first] - xy[0]) <= 1e-10:
        first -= 1
    while last < len(xy) - 2 and np.linalg.norm(xy[-1] - xy[last]) <= 1e-10:
        last += 1
    start, end = xy[first] - xy[0], xy[-1] - xy[last]
    return start / np.linalg.norm(start), end / np.linalg.norm(end)


def _edge(branch_id, branch, first, last, window):
    nodes, xy = branch.nodes[first:last + 1], branch.xy[first:last + 1]
    tangent_start, tangent_end = _tangents(xy, window)
    length = float(branch.prefix_length[last] - branch.prefix_length[first])
    cost = float(branch.prefix_cost[last] - branch.prefix_cost[first])
    forward = _Edge(int(nodes[0]), int(nodes[-1]), branch_id, xy, nodes,
                    length, cost, tangent_start, tangent_end)
    reverse = _Edge(int(nodes[-1]), int(nodes[0]), branch_id, xy[::-1], nodes[::-1],
                    length, cost, -tangent_end, -tangent_start)
    return forward, reverse


def _build_model(mask, confidence, parameters, image_diagnostics=None):
    """Internal geometry constructor, also used for isolated synthetic tests."""
    skeleton = morphology.skeletonize(np.asarray(mask, dtype=bool))
    graph = skeleton_graph(skeleton)
    height, width = skeleton.shape
    pixel_ids = np.asarray(sorted(graph), dtype=np.int64)
    pixel_xy = np.column_stack((pixel_ids % width, pixel_ids // width)).astype(float)
    topological = {node for node, neighbors in graph.items() if len(neighbors) != 2}
    components = {}
    component_count = 0
    for root in pixel_ids.tolist():
        if root in components:
            continue
        stack, component_nodes = [root], []
        components[root] = component_count
        while stack:
            node = stack.pop()
            component_nodes.append(node)
            for neighbor in graph[node]:
                if neighbor not in components:
                    components[neighbor] = component_count
                    stack.append(neighbor)
        # A pure closed cycle has no degree !=2 vertex. Anchor one pixel so it
        # can be represented as a branch and split at query endpoints later.
        if not any(node in topological for node in component_nodes):
            topological.add(min(component_nodes))
        component_count += 1
    branches, edges, outgoing, interior = [], [], {}, {}
    visited = set()
    for first in sorted(topological):
        outgoing.setdefault(first, [])
        for neighbor in sorted(graph[first]):
            key = (min(first, neighbor), max(first, neighbor))
            if key in visited:
                continue
            nodes = [first, neighbor]
            visited.add(key)
            previous, current = first, neighbor
            while current not in topological:
                next_node = next(node for node in graph[current] if node != previous)
                visited.add((min(current, next_node), max(current, next_node)))
                nodes.append(next_node)
                previous, current = current, next_node
            node_array = np.asarray(nodes, dtype=np.int64)
            xy = np.column_stack((node_array % width, node_array // width)).astype(float)
            step_length = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            values = confidence[node_array // width, node_array % width]
            step_cost = step_length * (1 + parameters['ridge_cost_weight'] *
                                       (1 - (values[:-1] + values[1:]) / 2))
            branch = _Branch(node_array, xy, np.r_[0.0, np.cumsum(step_length)],
                             np.r_[0.0, np.cumsum(step_cost)])
            branch_id = len(branches)
            branches.append(branch)
            for index, node in enumerate(nodes[1:-1], 1):
                interior[node] = (branch_id, index)
            for edge in _edge(branch_id, branch, 0, len(nodes) - 1,
                              parameters['tangent_window_px']):
                outgoing.setdefault(edge.source, []).append(len(edges))
                edges.append(edge)
    diagnostics = dict(skeleton_pixels=len(pixel_ids), n_components=component_count,
                       n_junction_pixels=sum(len(ns) >= 3 for ns in graph.values()),
                       n_topological_nodes=len(topological), n_branches=len(branches),
                       gap_bridging=False, graph_prepared_once=True,
                       **(image_diagnostics or {}))
    return EndpointGraph((height, width), dict(parameters), diagnostics,
                         pixel_ids, pixel_xy, cKDTree(pixel_xy) if len(pixel_xy) else None,
                         components, branches, edges, outgoing, interior,
                         topological, graph)


def prepare_endpoint_graph(raw, *, threshold_factor=1.0, max_snap_distance_px=8.0,
                           turn_penalty_px=25.0, ridge_cost_weight=1.0,
                           tangent_window_px=8.0, smoothing_sigma_px=2.0):
    """Prepare an image-only graph once, reusing it for many endpoint pairs.

    Fixed settings apply to the image and all endpoint queries. Junction pixels
    remain connected; the existing detector's mask and intensity preprocessing
    are unchanged. ``max_snap_distance_px`` is a strict endpoint support limit.
    """
    parameters = _parameters(threshold_factor=threshold_factor,
                             max_snap_distance_px=max_snap_distance_px,
                             turn_penalty_px=turn_penalty_px,
                             ridge_cost_weight=ridge_cost_weight,
                             tangent_window_px=tangent_window_px,
                             smoothing_sigma_px=smoothing_sigma_px)
    image = np.asarray(raw)
    if image.ndim != 2 or min(image.shape) < 3 or not np.isfinite(image).all():
        raise ValueError('raw must be a finite 2D image of at least 3x3 pixels.')
    norm, ridge, threshold, scale = ridge_image(image)
    mask = mask_from_ridge(norm, ridge, threshold, parameters['threshold_factor'])
    ridge_scale = float(np.percentile(ridge[mask], 99)) if mask.any() else 1.0
    confidence = np.clip(ridge / max(ridge_scale, 1e-12), 0, 1)
    return _build_model(mask, confidence, parameters,
                        dict(otsu_ridge_threshold=float(threshold),
                             normalization_residual_scale=float(scale),
                             confidence_ridge_scale=ridge_scale,
                             detected_signal_area_fraction=float(mask.mean())))


def _snap(model, point):
    distance, _ = model.tree.query(point, k=1)
    # Resolve equidistant snap locations deterministically; retain their count.
    candidates = model.tree.query_ball_point(point, float(distance) + 1e-9)
    best = min(candidates, key=lambda index: (float(np.linalg.norm(model.pixel_xy[index] - point)),
                                             int(model.pixel_ids[index])))
    minimum = float(np.linalg.norm(model.pixel_xy[best] - point))
    ties = sum(abs(float(np.linalg.norm(model.pixel_xy[index] - point)) - minimum) < 1e-8
               for index in candidates)
    return int(model.pixel_ids[best]), minimum, int(ties)


def _query_edges(model, start, end):
    """Split up to two branches at query endpoints without mutating the model."""
    splits = {}
    for node in (start, end):
        if node in model.interior_locations:
            branch_id, index = model.interior_locations[node]
            splits.setdefault(branch_id, set()).add(index)
    blocked, added, outgoing = set(splits), [], {}
    first_id = len(model.edges)
    for branch_id, locations in splits.items():
        branch = model.branches[branch_id]
        indices = [0, *sorted(locations), len(branch.nodes) - 1]
        for first, last in zip(indices[:-1], indices[1:]):
            for edge in _edge(branch_id, branch, first, last,
                              model.parameters['tangent_window_px']):
                outgoing.setdefault(edge.source, []).append(first_id + len(added))
                added.append(edge)

    def edge_at(index):
        return model.edges[index] if index < first_id else added[index - first_id]

    def edges_from(node):
        base = [index for index in model.outgoing.get(node, [])
                if model.edges[index].branch not in blocked]
        return base + outgoing.get(node, [])

    return edge_at, edges_from


def trace_endpoints(model, start_xy, end_xy):
    """Propose an ordered route using only the supplied start and end points.

    ``status='ok'`` means a supported graph route was found, not that fiber
    identity is correct. Every result is explicitly endpoint-assisted and needs
    review, particularly at crossings. No disconnected gap is bridged.
    """
    result = dict(mode='endpoint_assisted', status='no_path', full_points=[],
                  raw_points=[], parameters=dict(model.parameters),
                  diagnostics=dict(model.diagnostics), candidate_review_required=True,
                  flags=['endpoint_assisted'], waviness=None, straightness=None,
                  contour_length_px=None, end_to_end_px=None)
    try:
        endpoints = np.asarray([start_xy, end_xy], dtype=float)
    except (TypeError, ValueError):
        result['status'] = 'invalid_endpoints'
        return result
    if endpoints.shape != (2, 2) or not np.isfinite(endpoints).all():
        result['status'] = 'invalid_endpoints'
        return result
    result['input_endpoints_xy'] = endpoints.tolist()
    height, width = model.shape
    if ((endpoints[:, 0] < -0.5) | (endpoints[:, 0] > width - 0.5) |
        (endpoints[:, 1] < -0.5) | (endpoints[:, 1] > height - 0.5)).any():
        result['status'] = 'endpoints_outside_image'
        return result
    if float(np.linalg.norm(endpoints[1] - endpoints[0])) <= 1e-8:
        result['status'] = 'coincident_endpoints'
        return result
    if model.tree is None:
        result['status'] = 'empty_graph'
        return result
    start, d_start, ties_start = _snap(model, endpoints[0])
    end, d_end, ties_end = _snap(model, endpoints[1])
    result.update(snap_distances_px=[d_start, d_end],
                  snap_tie_counts=[ties_start, ties_end],
                  snapped_endpoints_xy=[[start % width, start // width],
                                        [end % width, end // width]],
                  skeleton_component_ids=[model.components[start], model.components[end]])
    if max(d_start, d_end) > model.parameters['max_snap_distance_px']:
        result['status'] = 'endpoint_too_far'
        return result
    if start == end:
        result['status'] = 'same_snapped_endpoint'
        return result
    if model.components[start] != model.components[end]:
        result['status'] = 'disconnected'
        return result
    edge_at, edges_from = _query_edges(model, start, end)
    heap, distance, previous = [], {}, {}
    for edge_id in edges_from(start):
        edge = edge_at(edge_id)
        distance[edge_id], previous[edge_id] = edge.cost, None
        heapq.heappush(heap, (edge.cost, edge_id))
    goal, visited_states = None, 0
    while heap:
        cost, edge_id = heapq.heappop(heap)
        if cost != distance.get(edge_id):
            continue
        edge = edge_at(edge_id)
        visited_states += 1
        if edge.target == end:
            goal = edge_id
            break
        for next_id in edges_from(edge.target):
            following = edge_at(next_id)
            if following.target == edge.source and following.branch == edge.branch:
                continue  # An immediate branch reversal cannot help a simple route.
            dot = float(np.clip(np.dot(edge.end_tangent, following.start_tangent), -1, 1))
            turn = model.parameters['turn_penalty_px'] * (1 - dot) ** 2
            new_cost = cost + following.cost + turn
            if new_cost < distance.get(next_id, math.inf):
                distance[next_id], previous[next_id] = new_cost, edge_id
                heapq.heappush(heap, (new_cost, next_id))
    result['diagnostics']['visited_directed_states'] = visited_states
    if goal is None:
        return result
    route = []
    state = goal
    while state is not None:
        route.append(state)
        state = previous[state]
    route.reverse()
    nodes = np.concatenate([edge_at(route[0]).nodes,
                            *[edge_at(index).nodes[1:] for index in route[1:]]])
    if len(set(nodes.tolist())) != len(nodes):
        result['status'] = 'looping_route'
        result['flags'].append('route_repeats_skeleton_pixels')
        return result
    xy = np.column_stack((nodes % width, nodes // width)).astype(float)
    raw = np.vstack((endpoints[0], xy, endpoints[1]))
    raw = raw[np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > 1e-10]]
    metrics = measure_path(raw, model.parameters['smoothing_sigma_px'])
    full_points = metrics.pop('points')
    junctions = sum(len(model.graph[int(node)]) >= 3 for node in nodes)
    if junctions:
        result['flags'].append('junction_identity_requires_review')
    if max(ties_start, ties_end) > 1:
        result['flags'].append('equidistant_endpoint_snap')
    if metrics['raw_waviness'] is not None and metrics['raw_waviness'] > 3:
        result['flags'].append('large_detour_requires_review')
    result.update(status='ok', full_points=full_points, raw_points=raw.tolist(),
                  **metrics, route_cost=float(distance[goal]),
                  route_branch_ids=[edge_at(index).branch for index in route],
                  junctions_traversed=int(junctions),
                  ambiguity=dict(exhaustively_assessed=False,
                                 junction_identity_requires_review=bool(junctions),
                                 note='Shortest image-supported route is a proposal; alternative fiber identities are not ruled out.'))
    return result

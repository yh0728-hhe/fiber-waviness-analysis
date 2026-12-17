"""Fully automatic, image-supported curved-gap joining of extracted fragments.

Only the image and original automatic fragments enter this API. Candidate gap
endpoints and tangent directions come from those fragments, never from expert
annotations. The experiment preserves source identities and requires review.
"""
from __future__ import annotations

from collections import Counter
import copy
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric

from analyze_fibers import PARAMETERS, measure_path
from image_geodesic import prepare_image_geodesic, _longest_gap
from link_segments import _clean, _outward_tangent, _FATAL_FLAGS, _ADMISSIBLE_REJECTION_FLAGS


AUTOMATIC_GAP_PARAMETERS = {
    'maximum_gap_px': 32.0,
    'maximum_angle_degrees': 35.0,
    'minimum_component_length_px': 10.0,
    'source_tangent_arc_px': 10.0,
    'route_tangent_arc_px': 4.0,
    'route_roi_margin_px': 8,
    'maximum_route_length_ratio': 1.5,
    'maximum_route_length_extra_px': 4.0,
    'minimum_supported_arc_fraction': 0.85,
    'support_threshold': 0.20,
    'unsupported_threshold': 0.10,
    'maximum_unsupported_gap_px': 6.0,
    'partner_relative_margin': 0.25,
    'partner_absolute_margin_px': 2.0,
    'angle_score_weight_px': 8.0,
    'excess_length_score_weight': 0.10,
    'maximum_routed_pairs': 20_000,
    'maximum_endpoint_count': 20_000,
    'smoothing_sigma_px': 2.0,
}


def _sample_path(xy, spacing=.5):
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    if arc[-1] <= 1e-10:
        return xy[:1]
    grid = np.linspace(0., arc[-1], max(3, int(math.ceil(arc[-1]/spacing))+1))
    return np.c_[np.interp(grid, arc, xy[:, 0]), np.interp(grid, arc, xy[:, 1])]


def _route_gap(model, a, b, outward_a, outward_b, parameters):
    """Small endpoint-derived ROI; independent of any expert path or region."""
    p = parameters
    height, width = model['shape']
    gap = float(np.linalg.norm(b-a))
    if gap < 1e-8:
        return None, 'coincident_gap_endpoints'
    rounded = np.rint([a, b]).astype(int)
    margin = p['route_roi_margin_px']
    x0 = max(0, int(rounded[:, 0].min())-margin)
    x1 = min(width, int(rounded[:, 0].max())+margin+1)
    y0 = max(0, int(rounded[:, 1].min())-margin)
    y1 = min(height, int(rounded[:, 1].max())+margin+1)
    start = (int(rounded[0, 1]-y0), int(rounded[0, 0]-x0))
    end = (int(rounded[1, 1]-y0), int(rounded[1, 0]-x0))
    if start == end:
        route = np.array([a, b])
        path_cost = float(gap*model['costs'][rounded[0, 1], rounded[0, 0]])
    else:
        solver = MCP_Geometric(model['costs'][y0:y1, x0:x1], fully_connected=True)
        cumulative, _ = solver.find_costs([start], [end])
        if not np.isfinite(cumulative[end]):
            return None, 'no_gap_route'
        pixels = np.asarray(solver.traceback(end), dtype=int)
        route = np.c_[pixels[:, 1]+x0, pixels[:, 0]+y0].astype(float)
        route = np.vstack([a, route, b])
        route = route[np.r_[True, np.linalg.norm(np.diff(route, axis=0), axis=1)>1e-10]]
        path_cost = float(cumulative[end])
    length = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
    if length > p['maximum_route_length_ratio']*gap+p['maximum_route_length_extra_px']:
        return None, 'gap_route_detour'
    inside = route[1:-1]
    if len(inside) and (((inside[:, 0] == x0) & (x0>0)) |
                       ((inside[:, 0] == x1-1) & (x1<width)) |
                       ((inside[:, 1] == y0) & (y0>0)) |
                       ((inside[:, 1] == y1-1) & (y1<height))).any():
        return None, 'gap_roi_censored'
    # _outward_tangent points from an interior location toward the endpoint;
    # its negative is the bridge direction entering the gap at either side.
    route_a = _outward_tangent(route, 0, p['route_tangent_arc_px'])
    route_b = _outward_tangent(route, 1, p['route_tangent_arc_px'])
    if route_a is None or route_b is None:
        return None, 'undefined_gap_tangent'
    align_a, align_b = float(np.dot(-route_a, outward_a)), float(np.dot(-route_b, outward_b))
    cosine = math.cos(math.radians(p['maximum_angle_degrees']))
    if min(align_a, align_b) < cosine:
        return None, 'routed_tangent_mismatch'
    sampled = _sample_path(route)
    values = ndi.map_coordinates(model['support'], [sampled[:, 1], sampled[:, 0]],
                                 order=1, mode='constant', cval=0.)
    edge_lengths = np.linalg.norm(np.diff(sampled, axis=0), axis=1)
    # Exclude the two already-detected source endpoints from evidence fraction.
    supported = float(np.mean(values[1:-1] >= p['support_threshold'])) if len(values)>2 else 0.
    unsupported = _longest_gap(edge_lengths, values, p['unsupported_threshold'])
    if unsupported > p['maximum_unsupported_gap_px']:
        return None, 'unsupported_gap'
    if supported < p['minimum_supported_arc_fraction']:
        return None, 'weak_gap_signal'
    score = (path_cost + p['angle_score_weight_px']*(2-align_a-align_b)
             + p['excess_length_score_weight']*max(0., length-gap))
    return dict(raw_points=route.tolist(), gap_px=gap, route_length_px=length,
                path_cost=path_cost, score=float(score), support_fraction=supported,
                maximum_unsupported_gap_px=float(unsupported),
                routed_tangent_cosines=[align_a, align_b],
                roi_xyxy=[x0, y0, x1, y1]), None


def _assemble(items, ordered, oriented_bridges, identifier, parameters):
    points = []
    for position, (index, side) in enumerate(ordered):
        source = items[index]['raw'] if side == 0 else items[index]['raw'][::-1]
        if position:
            points.extend(oriented_bridges[position-1]['raw_points'][1:-1])
        points.extend(source.tolist())
    raw = _clean(points, identifier)
    metrics = measure_path(raw, parameters['smoothing_sigma_px'])
    full = metrics.pop('points')
    display = [[round(x, 2), round(y, 2)] for x, y in full[::3]]
    if display[-1] != [round(full[-1][0], 2), round(full[-1][1], 2)]:
        display.append([round(full[-1][0], 2), round(full[-1][1], 2)])
    source_ids = [items[index]['id'] for index, _ in ordered]
    source_flags = {items[index]['id']: list(items[index]['source'].get('flags', [])) for index, _ in ordered}
    flags = set(f for values in source_flags.values() for f in values)
    flags.update(('automatic_image_gap_paths', 'requires_manual_review'))
    if metrics['waviness'] is None:
        flags.add('undefined_ratio')
    return dict(segment_id=identifier, status='review', mode='automatic_gap_paths',
                flags=sorted(flags), source_segment_ids=source_ids, source_flags=source_flags,
                source_statuses={items[index]['id']: items[index]['source'].get('status', '') for index, _ in ordered},
                n_bridges=len(oriented_bridges), bridges=oriented_bridges,
                full_points=full, raw_points=raw.tolist(), points=display, **metrics)


def connect_automatic_gaps(raw, segments):
    """Join automatic fragment ends only; return (reviewable paths, diagnostics).

    Every chosen pair is the mutually preferred image-supported partner, and
    each endpoint must have either one compatible candidate or a fixed score
    margin. Chains have no forks; cyclic groups remain separate. Budget
    exhaustion abstains from ALL joins rather than selecting a truncated set.
    """
    raw = np.asarray(raw)
    if raw.ndim != 2 or min(raw.shape) < 2 or raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all():
        raise ValueError('raw must be a finite real two-dimensional image at least 2x2.')
    p = dict(AUTOMATIC_GAP_PARAMETERS)
    height, width = raw.shape
    ids = [str(s.get('segment_id', '')) for s in segments]
    if any(not name for name in ids) or len(set(ids)) != len(ids):
        raise ValueError('Source segment IDs must be unique nonempty values.')
    items, exclusions, admitted = [], Counter(), []
    for index, source in enumerate(segments):
        if 'raw_points' not in source or 'full_points' not in source:
            raise ValueError('Retain raw_points and full_points in source automatic segments.')
        xy = _clean(source['raw_points'], ids[index])
        _clean(source['full_points'], ids[index])
        flags = set(source.get('flags', []))
        length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        reason = None
        if flags & _FATAL_FLAGS:
            reason = 'fatal_source_flags'
        elif np.linalg.norm(xy[-1]-xy[0]) <= 1e-8:
            reason = 'coincident_source_endpoints'
        elif ((xy[:, 0]<0) | (xy[:, 0]>width-1) | (xy[:, 1]<0) | (xy[:, 1]>height-1)).any():
            reason = 'source_outside_image'
        elif length < p['minimum_component_length_px']:
            reason = 'source_too_short'
        elif source.get('status') == 'rejected' and not ('junction_truncated' in flags and flags <= _ADMISSIBLE_REJECTION_FLAGS):
            reason = 'other_source_rejection'
        if reason:
            exclusions[reason] += 1
        elif source.get('status') == 'rejected':
            admitted.append(ids[index])
        items.append(dict(id=ids[index], source=source, raw=xy, eligible=reason is None,
                          exclusion_reason=reason,
                          tangents=[_outward_tangent(xy, side, p['source_tangent_arc_px']) for side in (0, 1)]))
    diag = dict(mode='automatic_gap_paths', status='completed', parameters=p,
                uses_manual_reference=False, uses_manual_endpoints=False,
                n_input_segments=len(items), n_eligible_components=sum(item['eligible'] for item in items),
                n_experimentally_admitted_short_fragments=len(admitted), admitted_segment_ids=admitted,
                excluded_counts=dict(exclusions), n_endpoint_pairs_within_gap=0,
                n_tangent_compatible_pairs=0, n_routed_pairs=0,
                n_image_supported_pairs=0, rejection_counts={}, n_ambiguous_endpoints=0,
                n_mutual_partner_links=0, n_cycle_links_rejected=0,
                n_links=0, n_joined_paths=0,
                notes=['Only image pixels and automatic fragment ends/tangents are used.',
                       'Gap routes are local image-supported proposals, not established fiber identity.',
                       'All joined paths and newly admitted short fragments require review.'])
    points, keys, tangents = [], [], []
    for index, item in enumerate(items):
        if item['eligible']:
            for side in (0, 1):
                tangent = item['tangents'][side]
                if tangent is not None:
                    points.append(item['raw'][0 if side == 0 else -1])
                    keys.append((index, side))
                    tangents.append(tangent)
    candidates = []
    rejections = Counter()
    if len(points) > p['maximum_endpoint_count']:
        diag['status'] = 'endpoint_budget_exceeded'
    elif len(points) >= 2:
        points, tangents = np.asarray(points), np.asarray(tangents)
        pairs = sorted(cKDTree(points).query_pairs(p['maximum_gap_px']))
        compatible = []
        cosine = math.cos(math.radians(p['maximum_angle_degrees']))
        for first, second in pairs:
            a, b = keys[first], keys[second]
            if a[0] == b[0]:
                continue
            diag['n_endpoint_pairs_within_gap'] += 1
            vector = points[second]-points[first]
            distance = float(np.linalg.norm(vector))
            if distance <= 1e-8:
                continue
            unit = vector/distance
            if min(float(np.dot(tangents[first], unit)), float(np.dot(tangents[second], -unit))) >= cosine:
                compatible.append((first, second))
        diag['n_tangent_compatible_pairs'] = len(compatible)
        if len(compatible) > p['maximum_routed_pairs']:
            diag['status'] = 'routing_budget_exceeded'
        elif compatible:
            model = prepare_image_geodesic(raw)
            diag['image_cost_parameters'] = dict(model.parameters)
            for first, second in compatible:
                diag['n_routed_pairs'] += 1
                route, reason = _route_gap(model, points[first], points[second], tangents[first], tangents[second], p)
                if route is None:
                    rejections[reason] += 1
                    continue
                a, b = keys[first], keys[second]
                route.update(from_segment_id=items[a[0]]['id'], from_endpoint=a[1],
                             to_segment_id=items[b[0]]['id'], to_endpoint=b[1])
                candidates.append((a, b, route))
    diag['rejection_counts'] = dict(rejections)
    diag['n_image_supported_pairs'] = len(candidates)
    partner_lists = {}
    for edge_index, (a, b, route) in enumerate(candidates):
        for endpoint in (a, b):
            partner_lists.setdefault(endpoint, []).append((route['score'], edge_index))
    choices = {}
    for endpoint, partners in partner_lists.items():
        partners.sort()
        unique = len(partners) == 1
        if not unique:
            first, second = partners[0][0], partners[1][0]
            unique = (second-first >= p['partner_absolute_margin_px']
                      and second >= first*(1+p['partner_relative_margin']))
        if unique:
            choices[endpoint] = partners[0][1]
        else:
            diag['n_ambiguous_endpoints'] += 1
    edges = [(a, b, route) for index, (a, b, route) in enumerate(candidates)
             if choices.get(a) == choices.get(b) == index]
    diag['n_mutual_partner_links'] = len(edges)
    adjacency = {}
    for edge_id, (a, b, _) in enumerate(edges):
        adjacency.setdefault(a[0], []).append(edge_id)
        adjacency.setdefault(b[0], []).append(edge_id)
    groups, visited = [], set()
    for start in sorted(adjacency):
        if start in visited:
            continue
        stack, nodes, edge_ids = [start], set(), set()
        while stack:
            node = stack.pop()
            if node in nodes:
                continue
            nodes.add(node)
            visited.add(node)
            for edge_id in adjacency[node]:
                edge_ids.add(edge_id)
                a, b, _ = edges[edge_id]
                stack.append(b[0] if a[0] == node else a[0])
        if len(edge_ids) >= len(nodes):
            diag['n_cycle_links_rejected'] += len(edge_ids)
            continue
        first = min(node for node in nodes if len(adjacency[node]) == 1)
        first_edge = edges[adjacency[first][0]]
        outgoing = first_edge[0][1] if first_edge[0][0] == first else first_edge[1][1]
        ordered, bridges, node, entry, previous = [], [], first, 1-outgoing, None
        while True:
            ordered.append((node, entry))
            following = [edge for edge in adjacency[node] if edge != previous]
            if not following:
                break
            edge_id = following[0]
            a, b, route = edges[edge_id]
            bridge = copy.deepcopy(route)
            other = b if a[0] == node else a
            if a[0] != node:
                bridge['raw_points'].reverse()
            bridges.append(bridge)
            node, entry, previous = other[0], other[1], edge_id
        groups.append((nodes, ordered, bridges))
    grouped, outputs = set(), []
    starts = {min(nodes): (nodes, ordered, bridges) for nodes, ordered, bridges in groups}
    for index, item in enumerate(items):
        if index in grouped:
            continue
        if index in starts:
            nodes, ordered, bridges = starts[index]
            identifier = f'{item["id"]}_imagegap{len(outputs)+1:04d}'
            outputs.append(_assemble(items, ordered, bridges, identifier, p))
            grouped.update(nodes)
            diag['n_links'] += len(bridges)
            diag['n_joined_paths'] += 1
        else:
            output = copy.deepcopy(item['source'])
            output.update(mode='automatic_gap_paths', source_segment_ids=[item['id']],
                          source_flags={item['id']: list(item['source'].get('flags', []))},
                          source_statuses={item['id']: item['source'].get('status', '')},
                          n_bridges=0, bridges=[])
            if not item['eligible']:
                output['status'] = 'rejected'
                output['flags'] = sorted(set(output.get('flags', [])) | {'automatic_gap_source_excluded'})
                output['source_exclusion_reason'] = item['exclusion_reason']
            elif item['id'] in admitted:
                output['status'] = 'review'
                output['flags'] = sorted(set(output.get('flags', [])) |
                                         {'experimentally_admitted_short_fragment', 'requires_manual_review'})
            outputs.append(output)
    diag.update(n_output_segments=len(outputs),
                output_status_counts=dict(Counter(s.get('status', '') for s in outputs)))
    return outputs, diag

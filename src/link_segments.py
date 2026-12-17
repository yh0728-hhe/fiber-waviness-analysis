"""Conservative image-only reconnection of automatically extracted segments.

No reference curves or reference endpoints are accepted by this interface.
All joined paths, and intentionally admitted short rejected fragments, require
review. Their status is never automatic acceptance. This is a separate pilot
experiment; it does not alter the baseline tracing algorithm.
"""
from __future__ import annotations

from collections import Counter
import copy
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from analyze_fibers import PARAMETERS, measure_path, ridge_image


_FATAL_FLAGS = {'closed_or_non_path', 'incomplete_graph_path', 'undefined_ratio', 'image_edge'}
_ADMISSIBLE_REJECTION_FLAGS = {'junction_truncated', 'short_contour', 'short_endpoint_distance'}


def _clean(points, context):
    xy = np.asarray(points, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
        raise ValueError(f'{context}: ordered finite Nx2 coordinates are required.')
    xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-10]]
    if len(xy) < 2:
        raise ValueError(f'{context}: at least two distinct consecutive points are required.')
    return xy


def _outward_tangent(xy, side, arc_distance=10.0):
    """Endpoint tangent estimated from a fixed amount of internal arc length."""
    ordered = xy if side == 0 else xy[::-1]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ordered, axis=0), axis=1))]
    distance = min(float(arc[-1]), arc_distance)
    inside = np.array([np.interp(distance, arc, ordered[:, axis]) for axis in (0, 1)])
    outward = ordered[0] - inside
    length = float(np.linalg.norm(outward))
    return outward / length if length > 1e-8 else None


def _gap_support(a, b, norm, ridge, ridge_threshold):
    """Test the proposed bridge, not a tube supplied by any reference path."""
    gap = float(np.linalg.norm(b - a))
    count = max(3, int(math.ceil(gap / .5)) + 1)
    xy = np.linspace(a, b, count)
    residual_values = ndi.map_coordinates(norm, [xy[:, 1], xy[:, 0]], order=1, mode='constant', cval=0.)
    ridge_values = ndi.map_coordinates(ridge, [xy[:, 1], xy[:, 0]], order=1, mode='constant', cval=0.)
    supported = ((residual_values >= PARAMETERS['min_normalized_signal']) &
                 (ridge_values >= ridge_threshold * PARAMETERS['hysteresis_low_ratio']))
    # Exclude source endpoint pixels from the support fraction. They are
    # already part of the extracted paths and should not hide a dark gap.
    interior = supported[1:-1]
    fraction = float(interior.mean())
    longest, run = 0, 0
    for value in interior:
        run = 0 if value else run + 1
        longest = max(longest, run)
    spacing = gap / (count - 1) if count > 1 else 0.
    unsupported_run = float(longest * spacing)
    passed = fraction >= .9 - 1e-10 and unsupported_run <= 1.0 + 1e-10
    return bool(passed), dict(gap_px=gap, support_fraction=fraction,
                              maximum_unsupported_run_px=unsupported_run,
                              minimum_residual_signal=float(residual_values[1:-1].min()),
                              minimum_ridge_response=float(ridge_values[1:-1].min()))


def _linked_segment(items, ordered, bridges, identifier):
    points = []
    for position, (index, side) in enumerate(ordered):
        xy = items[index]['raw'] if side == 0 else items[index]['raw'][::-1]
        if points:
            a, b = np.asarray(points[-1]), xy[0]
            connector = np.linspace(a, b, max(2, int(math.ceil(np.linalg.norm(b - a))) + 1))
            points.extend(connector[1:-1].tolist())
        points.extend(xy.tolist())
    raw = _clean(points, identifier)
    metrics = measure_path(raw, PARAMETERS['smoothing_sigma_px'])
    full = metrics.pop('points')
    display = [[round(x, 2), round(y, 2)] for x, y in full[::3]]
    last = [round(full[-1][0], 2), round(full[-1][1], 2)]
    if display[-1] != last:
        display.append(last)
    source_ids = [items[index]['id'] for index, _ in ordered]
    source_flags = {items[index]['id']: list(items[index]['segment'].get('flags', [])) for index, _ in ordered}
    flags = sorted(set(flag for values in source_flags.values() for flag in values) |
                   {'auto_reconnected', 'requires_manual_review'})
    if any(items[index]['segment'].get('status') == 'rejected' for index, _ in ordered):
        flags.append('contains_experimentally_admitted_fragment')
    if metrics['end_to_end_px'] < PARAMETERS['minimum_endpoint_distance_px']:
        flags = sorted(set(flags) | {'short_endpoint_distance'})
    if metrics['waviness'] is None:
        flags = sorted(set(flags) | {'undefined_ratio'})
    return dict(segment_id=identifier, status='review', mode='auto_reconnected',
                flags=flags, source_segment_ids=source_ids, source_flags=source_flags,
                source_statuses={items[index]['id']: items[index]['segment'].get('status', '')
                                 for index, _ in ordered},
                bridges=bridges, n_bridges=len(bridges), full_points=full,
                raw_points=raw.tolist(), points=display,
                waviness_sigma1=measure_path(raw, 1.)['waviness'],
                waviness_sigma3=measure_path(raw, 3.)['waviness'], **metrics)


def link_segments(raw, segments, max_gap_px=12.0, max_angle_degrees=25.0,
                  min_component_length_px=10.0, enable_linking=True):
    """Return (experimental segments, diagnostics) using image evidence only.

    Both ``raw_points`` and ``full_points`` must have been retained by the
    analyzer. Only eligible endpoints with exactly one image-supported,
    tangent-compatible candidate each are joined; all competing endpoints and
    cyclic groups remain separate. No original array/dictionary is changed.

    Rejected junction fragments can be admitted if their only flags concern
    junction truncation/shortness and raw length >=10px. This intentional QC
    change is explicit. ``enable_linking=False`` supplies the eligibility-only
    control with the same admissions but no reconnection.
    """
    raw = np.asarray(raw)
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError('raw must be a finite two-dimensional image.')
    values = [max_gap_px, max_angle_degrees, min_component_length_px]
    if not np.isfinite(values).all() or max_gap_px <= 0 or min_component_length_px <= 0 or not 0 < max_angle_degrees < 90:
        raise ValueError('Gap/length must be finite positive values and angle must be between 0 and 90 degrees.')
    mode = 'auto_reconnected' if enable_linking else 'eligibility_only'
    ids = [str(segment.get('segment_id', '')) for segment in segments]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError('Every source segment needs a unique nonempty segment_id.')
    height, width = raw.shape
    items, exclusions, admitted = [], Counter(), []
    for index, segment in enumerate(segments):
        if 'raw_points' not in segment or 'full_points' not in segment:
            raise ValueError('Retain raw_points and full_points with analyze_array(..., retain_full_points=True).')
        xy = _clean(segment['raw_points'], ids[index])
        _clean(segment['full_points'], ids[index])
        flags = set(segment.get('flags', []))
        length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        reason = None
        if flags & _FATAL_FLAGS:
            reason = 'fatal_source_flags'
        elif np.linalg.norm(xy[-1] - xy[0]) <= 1e-8:
            reason = 'coincident_source_endpoints'
        elif ((xy[:, 0] < 0) | (xy[:, 0] > width-1) |
              (xy[:, 1] < 0) | (xy[:, 1] > height-1)).any():
            reason = 'coordinates_outside_image'
        elif length < min_component_length_px:
            reason = 'component_too_short'
        elif segment.get('status') == 'rejected' and not (
                'junction_truncated' in flags and flags <= _ADMISSIBLE_REJECTION_FLAGS):
            reason = 'other_rejection_reason'
        if reason:
            exclusions[reason] += 1
        elif segment.get('status') == 'rejected':
            admitted.append(ids[index])
        items.append(dict(id=ids[index], segment=segment, raw=xy, eligible=reason is None,
                          tangents=[_outward_tangent(xy, 0), _outward_tangent(xy, 1)]))

    diagnostics = dict(mode=mode, parameters=dict(max_gap_px=float(max_gap_px),
                       max_angle_degrees=float(max_angle_degrees), min_component_length_px=float(min_component_length_px),
                       tangent_arc_px=10., minimum_gap_support_fraction=.9,
                       maximum_unsupported_run_px=1., smoothing_sigma_px=PARAMETERS['smoothing_sigma_px'],
                       minimum_residual_signal=PARAMETERS['min_normalized_signal'],
                       ridge_low_ratio=PARAMETERS['hysteresis_low_ratio'],
                       unique_candidate_rule='exactly_one_compatible_partner_at_both_endpoints'),
                       n_input_segments=len(segments), n_eligible_components=sum(item['eligible'] for item in items),
                       n_experimentally_admitted_short_fragments=len(admitted), admitted_segment_ids=admitted,
                       excluded_counts=dict(exclusions), n_endpoint_pairs_within_gap=0,
                       n_tangent_compatible_pairs=0, n_image_supported_pairs=0,
                       n_ambiguous_endpoints=0, n_ambiguity_rejected_pairs=0,
                       n_cycle_links_rejected=0, n_links=0, n_joined_paths=0,
                       notes=['No manual traces/endpoints, reference length, or reference corridor are used.',
                              'Every joined path and newly admitted fragment requires review.',
                              'Source flags and component IDs remain available.'])
    candidate_edges = []
    endpoints, endpoint_keys, tangent_vectors = [], [], []
    if enable_linking:
        for index, item in enumerate(items):
            if not item['eligible']:
                continue
            for side in (0, 1):
                tangent = item['tangents'][side]
                if tangent is not None:
                    endpoints.append(item['raw'][0 if side == 0 else -1])
                    endpoint_keys.append((index, side))
                    tangent_vectors.append(tangent)
        if len(endpoints) >= 2:
            norm, ridge, threshold, _ = ridge_image(raw)
            diagnostics['otsu_ridge_threshold'] = float(threshold)
            endpoints, tangent_vectors = np.asarray(endpoints), np.asarray(tangent_vectors)
            pairs = sorted(cKDTree(endpoints).query_pairs(float(max_gap_px)))
            cosine = math.cos(math.radians(max_angle_degrees))
            for first, second in pairs:
                a, b = endpoint_keys[first], endpoint_keys[second]
                if a[0] == b[0]:
                    continue
                diagnostics['n_endpoint_pairs_within_gap'] += 1
                vector = endpoints[second] - endpoints[first]
                gap = float(np.linalg.norm(vector))
                if gap < 1e-8:
                    alignment_a = alignment_b = float(-np.dot(tangent_vectors[first], tangent_vectors[second]))
                else:
                    unit = vector / gap
                    alignment_a = float(np.dot(tangent_vectors[first], unit))
                    alignment_b = float(np.dot(tangent_vectors[second], -unit))
                if min(alignment_a, alignment_b) < cosine:
                    continue
                diagnostics['n_tangent_compatible_pairs'] += 1
                supported, support = _gap_support(endpoints[first], endpoints[second], norm, ridge, threshold)
                if not supported:
                    continue
                diagnostics['n_image_supported_pairs'] += 1
                support.update(from_segment_id=items[a[0]]['id'], from_endpoint=a[1],
                               to_segment_id=items[b[0]]['id'], to_endpoint=b[1],
                               tangent_cosines=[alignment_a, alignment_b])
                candidate_edges.append((a, b, support))
    degree = Counter(endpoint for a, b, _ in candidate_edges for endpoint in (a, b))
    diagnostics['n_ambiguous_endpoints'] = sum(value > 1 for value in degree.values())
    edges = [(a, b, support) for a, b, support in candidate_edges if degree[a] == degree[b] == 1]
    diagnostics['n_ambiguity_rejected_pairs'] = len(candidate_edges) - len(edges)
    adjacency = {}
    for edge_index, (a, b, _) in enumerate(edges):
        adjacency.setdefault(a[0], []).append(edge_index)
        adjacency.setdefault(b[0], []).append(edge_index)
    groups, visited = [], set()
    for root in sorted(adjacency):
        if root in visited:
            continue
        stack, nodes, edge_ids = [root], set(), set()
        while stack:
            node = stack.pop()
            if node in nodes:
                continue
            nodes.add(node)
            visited.add(node)
            for edge_index in adjacency[node]:
                edge_ids.add(edge_index)
                a, b, _ = edges[edge_index]
                stack.append(b[0] if a[0] == node else a[0])
        if len(edge_ids) >= len(nodes):
            diagnostics['n_cycle_links_rejected'] += len(edge_ids)
            continue
        first = min(node for node in nodes if len(adjacency[node]) == 1)
        edge_index = adjacency[first][0]
        a, b, _ = edges[edge_index]
        outgoing_side = a[1] if a[0] == first else b[1]
        ordered, bridges, node, entry_side, previous = [], [], first, 1-outgoing_side, None
        while True:
            ordered.append((node, entry_side))
            following = [edge for edge in adjacency[node] if edge != previous]
            if not following:
                break
            current = following[0]
            a, b, support = edges[current]
            other = b if a[0] == node else a
            bridges.append(support)
            node, entry_side, previous = other[0], other[1], current
        groups.append((nodes, ordered, bridges))

    grouped, outputs = set(), []
    group_starts = {min(nodes): (nodes, ordered, bridges) for nodes, ordered, bridges in groups}
    for index, item in enumerate(items):
        if index in grouped:
            continue
        if index in group_starts:
            nodes, ordered, bridges = group_starts[index]
            identifier = f'{items[min(nodes)]["id"]}_joined{len(outputs)+1:04d}'
            outputs.append(_linked_segment(items, ordered, bridges, identifier))
            grouped.update(nodes)
            diagnostics['n_links'] += len(bridges)
            diagnostics['n_joined_paths'] += 1
        else:
            segment = copy.deepcopy(item['segment'])
            segment['mode'] = mode
            segment['source_segment_ids'] = [item['id']]
            segment['source_flags'] = {item['id']: list(item['segment'].get('flags', []))}
            segment['source_statuses'] = {item['id']: item['segment'].get('status', '')}
            segment['n_bridges'] = 0
            segment['bridges'] = []
            if item['id'] in admitted:
                segment['status'] = 'review'
                segment['flags'] = sorted(set(segment.get('flags', [])) |
                                          {'experimentally_admitted_short_fragment', 'requires_manual_review'})
            outputs.append(segment)
    diagnostics.update(n_output_segments=len(outputs),
                       output_status_counts=dict(Counter(segment.get('status', '') for segment in outputs)))
    return outputs, diagnostics

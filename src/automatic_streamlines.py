"""Image-only bidirectional fiber-continuation proposals.

Seeds are selected from automatically generated image fragments, never from
manual references or supplied endpoints. All proposals require human review;
local continuation cannot prove biological identity at a projected crossing.
"""
from __future__ import annotations

from collections import Counter
import math
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from analyze_fibers import analyze_array, measure_path
from directional_geodesic import prepare_directional_geodesic


AUTOMATIC_STREAMLINE_PARAMETERS = {
    'seed_tile_px': 64,
    'maximum_seeds': 256,
    'minimum_seed_length_px': 40.0,
    'minimum_seed_mean_support': 0.35,
    'seed_tangent_window_px': 8.0,
    'step_length_px': 2.0,
    'lookahead_distances_px': [2.0, 4.0, 6.0],
    'turn_degrees': [-30, -20, -10, -5, 0, 5, 10, 20, 30],
    'orientation_alignment_weight': 2.0,
    'turn_cost_coefficient_px': 8.0,
    'curvature_change_cost_coefficient_px': 4.0,
    'coherence_threshold': 0.4,
    'maximum_direction_length_px': 600.0,
    'maximum_unsupported_gap_px': 12.0,
    'gap_support_threshold': 0.10,
    'supported_threshold': 0.20,
    'minimum_proposal_length_px': 40.0,
    'dedup_distance_px': 3.0,
    'dedup_bidirectional_fraction': 0.90,
    'ambiguity_heading_separation_degrees': 20.0,
    'ambiguity_score_difference': 0.5,
    'loop_bin_px': 2.0,
    'loop_minimum_step_separation': 8,
    'smoothing_sigma_px': 2.0,
}


def _sample(array, points):
    points = np.asarray(points)
    return ndi.map_coordinates(array, [points[:, 1], points[:, 0]], order=1, mode='nearest')


def _image_axes(model, points):
    return .5*np.arctan2(_sample(model['auto_tangent_sin2'], points),
                        _sample(model['auto_tangent_cos2'], points))


def _polyline(value):
    try:
        points = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        return None
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-10]]
    return points if len(points) >= 2 else None


def _select_seeds(model, segments, p):
    height, width = model['shape']
    choices = []
    excluded = Counter()
    ids = set()
    for number, segment in enumerate(segments):
        source_id = str(segment.get('segment_id', f'automatic_fragment_{number+1}'))
        if source_id in ids:
            raise ValueError('Automatic source segment IDs must be unique.')
        ids.add(source_id)
        if segment.get('status') == 'rejected':
            excluded['rejected_source'] += 1
            continue
        points = _polyline(segment.get('full_points'))
        if points is None:
            points = _polyline(segment.get('raw_points', segment.get('points')))
        if points is None:
            excluded['invalid_source_geometry'] += 1
            continue
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        if arc[-1] < p['minimum_seed_length_px']:
            excluded['short_source'] += 1
            continue
        middle = arc[-1]/2
        window = p['seed_tangent_window_px']
        positions = np.array([max(0, middle-window), middle, min(arc[-1], middle+window)])
        triplet = np.c_[np.interp(positions, arc, points[:, 0]), np.interp(positions, arc, points[:, 1])]
        center = triplet[1]
        if not (0 <= center[0] <= width-1 and 0 <= center[1] <= height-1):
            excluded['outside_image'] += 1
            continue
        tangent = triplet[-1]-triplet[0]
        if np.linalg.norm(tangent) < 1e-8:
            excluded['undefined_tangent'] += 1
            continue
        support = float(np.mean(_sample(model['support'], triplet)))
        if support < p['minimum_seed_mean_support']:
            excluded['weak_seed'] += 1
            continue
        tile = tuple(np.floor(center/p['seed_tile_px']).astype(int).tolist())
        choices.append(dict(source_segment_id=source_id, point=center.tolist(),
                            theta=float(math.atan2(tangent[1], tangent[0])),
                            mean_support=support, source_length_px=float(arc[-1]),
                            tile=tile, rank=support*math.sqrt(float(arc[-1]))))
    # Only image geometry/support sets priorities; labels and reference metadata
    # do not enter either spatial selection or the global allocation cap.
    choices.sort(key=lambda s: (-s['rank'], -s['source_length_px'], s['source_segment_id']))
    winners, used_tiles = [], set()
    for candidate in choices:
        if candidate['tile'] in used_tiles:
            continue
        used_tiles.add(candidate['tile'])
        winners.append(candidate)
    selected = winners[:p['maximum_seeds']]
    return selected, dict(n_candidate_seeds=len(choices), n_spatial_tile_winners=len(winners),
                          n_seed_cap_excluded=max(0, len(winners)-len(selected)),
                          excluded_source_counts=dict(excluded))


def _grow(model, seeds, p):
    count = 2*len(seeds)
    points = np.repeat(np.asarray([s['point'] for s in seeds]), 2, axis=0)
    angles = np.repeat(np.asarray([s['theta'] for s in seeds]), 2)
    angles[1::2] += np.pi
    deltas = np.zeros(count)
    paths = [[point.copy()] for point in points]
    supports = [[float(_sample(model['support'], point[None])[0])] for point in points]
    visited = [{tuple(np.rint(point/p['loop_bin_px']).astype(int)): 0} for point in points]
    active = np.ones(count, dtype=bool)
    stops = ['route_budget']*count
    gaps = np.zeros(count)
    last_supported = np.zeros(count, dtype=int)
    ambiguous_steps = np.zeros(count, dtype=int)
    crossing_steps = np.zeros(count, dtype=int)
    turn = np.deg2rad(np.asarray(p['turn_degrees'], dtype=float))
    lookahead = np.asarray(p['lookahead_distances_px'])
    h, w = model['shape']
    max_steps = int(math.floor(p['maximum_direction_length_px']/p['step_length_px']))
    for iteration in range(max_steps):
        selected = np.flatnonzero(active)
        if not len(selected):
            break
        heading = angles[selected, None]+turn[None, :]
        vectors = np.stack([np.cos(heading), np.sin(heading)], axis=-1)
        probes = points[selected, None, None, :]+vectors[:, :, None, :]*lookahead[None, None, :, None]
        shape = probes.shape[:-1]
        flat = probes.reshape(-1, 2)
        valid = ((probes[..., 0] >= 0) & (probes[..., 0] <= w-1)
                 & (probes[..., 1] >= 0) & (probes[..., 1] <= h-1)).all(axis=2)
        image_cost = _sample(model['costs'], flat).reshape(shape).mean(axis=2)
        coherence = _sample(model['coherence'], flat).reshape(shape)
        axes = _image_axes(model, flat).reshape(shape)
        # At an isotropic crossing, preserve incoming direction rather than
        # trusting the local single-axis tensor to pick another bright fiber.
        reliable = np.where(coherence >= p['coherence_threshold'], coherence, 0)
        alignment = (reliable*np.sin(heading[:, :, None]-axes)**2).mean(axis=2)
        scores = (image_cost+p['orientation_alignment_weight']*alignment
                  + p['turn_cost_coefficient_px']*turn[None, :]**2
                  + p['curvature_change_cost_coefficient_px']*(turn[None, :]-deltas[selected, None])**2)
        scores[~valid] = np.inf
        chosen = np.argmin(scores, axis=1)
        next_points = probes[np.arange(len(selected)), chosen, 0]
        next_support = _sample(model['support'], next_points)
        local_coherence = coherence[np.arange(len(selected)), chosen, 0]
        for local, front in enumerate(selected):
            choice = int(chosen[local])
            if not np.isfinite(scores[local, choice]):
                active[front] = False
                stops[front] = 'image_edge'
                continue
            difference = abs(np.asarray(p['turn_degrees'])-p['turn_degrees'][choice])
            competing = ((difference >= p['ambiguity_heading_separation_degrees'])
                         & (scores[local]-scores[local, choice] <= p['ambiguity_score_difference']))
            ambiguous_steps[front] += int(competing.any())
            crossing_steps[front] += int(local_coherence[local] < p['coherence_threshold']
                                         and next_support[local] >= p['supported_threshold'])
            position = next_points[local]
            key = tuple(np.rint(position/p['loop_bin_px']).astype(int))
            if key in visited[front] and len(paths[front])-visited[front][key] > p['loop_minimum_step_separation']:
                active[front] = False
                stops[front] = 'loop'
                continue
            visited[front].setdefault(key, len(paths[front]))
            points[front] = position
            angles[front] = heading[local, choice]
            deltas[front] = turn[choice]
            paths[front].append(position.copy())
            supports[front].append(float(next_support[local]))
            if next_support[local] >= p['supported_threshold']:
                last_supported[front] = len(paths[front])-1
            gaps[front] = gaps[front]+p['step_length_px'] if next_support[local] < p['gap_support_threshold'] else 0
            if gaps[front] > p['maximum_unsupported_gap_px']:
                active[front] = False
                stops[front] = 'weak_gap'
                paths[front] = paths[front][:last_supported[front]+1]
                supports[front] = supports[front][:last_supported[front]+1]
    return paths, supports, stops, ambiguous_steps, crossing_steps


def _deduplicate(proposals, p):
    ranked = sorted(proposals, key=lambda r: (-r['raw_contour_length_px'], -r['mean_image_support'], r['segment_id']))
    kept, trees, bboxes = [], [], []
    duplicate_count = 0
    for proposal in ranked:
        xy = np.asarray(proposal['raw_points'])
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        tree = None
        duplicate = None
        for index, (other_lo, other_hi) in enumerate(bboxes):
            if (lo > other_hi+p['dedup_distance_px']).any() or (hi < other_lo-p['dedup_distance_px']).any():
                continue
            first_fraction = float(np.mean(trees[index].query(xy)[0] <= p['dedup_distance_px']))
            if first_fraction < p['dedup_bidirectional_fraction']:
                continue
            if tree is None:
                tree = cKDTree(xy)
            other = np.asarray(kept[index]['raw_points'])
            second_fraction = float(np.mean(tree.query(other)[0] <= p['dedup_distance_px']))
            if second_fraction >= p['dedup_bidirectional_fraction']:
                duplicate = index
                break
        if duplicate is not None:
            duplicate_count += 1
            kept[duplicate]['source_segment_ids'].extend(proposal['source_segment_ids'])
            kept[duplicate]['duplicate_seed_count'] += 1
            continue
        kept.append(proposal)
        trees.append(tree if tree is not None else cKDTree(xy))
        bboxes.append((lo, hi))
    return kept, duplicate_count


def trace_automatic_streamlines(raw, segments=None):
    """Return automatic image-only continuation proposals and diagnostics.

    ``segments`` optionally supplies precomputed automatic image fragments.
    The API does not accept reference curves, manually selected endpoints,
    target lengths, specimen metadata, or reference-derived regions.
    """
    started = time.monotonic()
    p = {key: list(value) if isinstance(value, list) else value
         for key, value in AUTOMATIC_STREAMLINE_PARAMETERS.items()}
    model = prepare_directional_geodesic(raw)
    model['auto_tangent_cos2'] = np.cos(2*model['tangent_angle']).astype(np.float32)
    model['auto_tangent_sin2'] = np.sin(2*model['tangent_angle']).astype(np.float32)
    diagnostic = dict(mode='automatic_streamlines', parameters=p,
                      uses_manual_reference=False, uses_supplied_endpoints=False,
                      candidate_review_required=True, crossing_identity_unresolved=True,
                      image_evidence_is_not_fiber_identity=True,
                      seed_source='provided_automatic_image_fragments' if segments is not None else 'automatic_analyze_array')
    if not model['has_signal']:
        diagnostic.update(status='weak_signal', n_seeds=0, n_proposals=0,
                          elapsed_seconds=float(time.monotonic()-started))
        return [], diagnostic
    if segments is None:
        segments = analyze_array(raw, 'automatic_seed', retain_full_points=True)[0]
    seeds, seed_diagnostic = _select_seeds(model, segments, p)
    diagnostic.update(seed_diagnostic, n_seeds=len(seeds))
    if not seeds:
        diagnostic.update(status='no_eligible_image_seed', n_proposals=0,
                          elapsed_seconds=float(time.monotonic()-started))
        return [], diagnostic
    paths, supports, stops, ambiguous, crossings = _grow(model, seeds, p)
    proposals = []
    too_short = 0
    for index, seed in enumerate(seeds):
        forward, backward = paths[index*2], paths[index*2+1]
        xy = np.vstack([np.asarray(backward)[::-1], np.asarray(forward)[1:]])
        if len(xy) < 2:
            too_short += 1
            continue
        xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-10]]
        raw_length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        if raw_length < p['minimum_proposal_length_px']:
            too_short += 1
            continue
        metrics = measure_path(xy, p['smoothing_sigma_px'])
        full_points = metrics.pop('points')
        stop_reasons = stops[index*2:index*2+2]
        flags = ['automatic_streamline', 'requires_human_review']
        flags += [f'stop_{reason}' for reason in sorted(set(stop_reasons))]
        if int(ambiguous[index*2:index*2+2].sum()):
            flags.append('ambiguous_local_continuation')
        mean_support = float(np.mean(supports[index*2]+supports[index*2+1]))
        proposals.append(dict(segment_id=f'automatic_streamline_{index+1:04d}', status='review', flags=flags,
                              mode='automatic_streamlines', full_points=full_points, raw_points=xy.tolist(),
                              points=full_points[::3]+[full_points[-1]], **metrics,
                              source_segment_ids=[seed['source_segment_id']], seed_point=seed['point'],
                              seed_tile=list(seed['tile']), mean_image_support=mean_support,
                              duplicate_seed_count=0,
                              tracing_diagnostics=dict(stop_reasons=stop_reasons,
                                  ambiguous_steps=int(ambiguous[index*2:index*2+2].sum()),
                                  low_coherence_supported_steps=int(crossings[index*2:index*2+2].sum()),
                                  uses_manual_reference=False, uses_supplied_endpoints=False)))
    kept, duplicate_count = _deduplicate(proposals, p)
    diagnostic.update(status='completed', n_raw_proposals=len(proposals), n_proposals=len(kept),
                      n_too_short_proposals=too_short, n_duplicate_proposals=duplicate_count,
                      stop_counts=dict(Counter(stops)),
                      elapsed_seconds=float(time.monotonic()-started))
    return kept, diagnostic

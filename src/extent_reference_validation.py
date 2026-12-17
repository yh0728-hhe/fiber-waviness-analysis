"""Evaluate recovery of an ENTIRE annotated extent in automatic proposals.

No union of fragments can pass. A single independently generated path must cover
the whole expert extent before an evaluation-only crop of that prediction is
tested bidirectionally. Manual endpoints never enter proposal generation.
This is annotated-extent proposal coverage, not biological instance precision.
"""
from __future__ import annotations

from collections import Counter
import math

import numpy as np
from scipy.spatial import cKDTree

from reference_matching import _metrics, _pair, _polyline, _project, _sample
from local_reference_validation import _trim_reference


def _endpoint_projection_ambiguous(point, path, radius=1.0, arc_separation=20.0):
    starts, vectors = path[:-1], np.diff(path, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    offset = point - starts
    fraction = np.clip(np.einsum('ij,ij->i', offset, vectors)/(lengths*lengths), 0, 1)
    distances = np.linalg.norm(offset-fraction[:,None]*vectors, axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    positions = np.sort(arc[:-1][distances <= distances.min()+radius]
                        + fraction[distances <= distances.min()+radius]*lengths[distances <= distances.min()+radius])
    # Dense lingering/repeated visits may have no large gap between nearby arc
    # positions. Their TOTAL arc range still makes the endpoint projection
    # nonunique; selecting one such visit would be an evaluation oracle.
    return bool(len(positions)>1 and np.ptp(positions)>arc_separation)


def _same_span(a, b):
    sa, _ = _sample(a, 1.)
    sb, _ = _sample(b, 1.)
    da, _ = _project(sa, b)
    db, _ = _project(sb, a)
    return (max(float(np.quantile(da,.95)),float(np.quantile(db,.95))) <= 1.
            and float(np.linalg.norm(a[[0,-1]]-b[[0,-1]],axis=1).max()) <= 2.)


def compare_annotated_extents(references, proposals, distance_tolerance_px=5.,
                             endpoint_tolerance_px=10., min_extent_length_px=40.):
    """Return per-expert-extent rows and proposal-completeness accounting.

    Expert curves are never shortened. Predictions may extend beyond an expert's
    selected segment; only the evaluated prediction span is cropped. The entire
    original proposal and its source ID remain separate. Equivalence grouping
    prevents duplicate proposals from being mistaken for distinct identities.
    """
    if any(not math.isfinite(float(v)) or float(v)<=0 for v in
           (distance_tolerance_px,endpoint_tolerance_px,min_extent_length_px)):
        raise ValueError('Extent tolerances and minimum length must be finite and positive.')
    tol, end_tol, min_length = map(float,(distance_tolerance_px,endpoint_tolerance_px,min_extent_length_px))
    spacing = min(1.,tol/4)
    prepared, seen, excluded = [], set(), 0
    for index, proposal in enumerate(proposals):
        identifier = str(proposal.get('segment_id',f'proposal_{index+1}'))
        if identifier in seen:
            raise ValueError('Proposal IDs must be unique.')
        seen.add(identifier)
        xy = _polyline(proposal.get('full_points'))
        if proposal.get('status')=='rejected' or xy is None:
            excluded += 1
            continue
        samples, weights = _sample(xy,spacing)
        prepared.append(dict(id=identifier,xy=xy,samples=samples,weights=weights,
                             metrics=_metrics(xy),tree=cKDTree(samples),
                             status=proposal.get('status','review'),bbox_min=xy.min(axis=0),bbox_max=xy.max(axis=0)))
    rows, reference_ids = [], set()
    for index, reference in enumerate(references):
        ref_id=reference.get('reference_id',index+1)
        if str(ref_id) in reference_ids:
            raise ValueError('Reference IDs must be unique.')
        reference_ids.add(str(ref_id))
        xy=_polyline(reference.get('points'))
        row=dict(reference_id=ref_id,status='unmatched',proposal_complete=False,
                 matched_segment_id=None,nearest_segment_id=None,reference_waviness=None,
                 auto_waviness=None,waviness_error=None,relative_waviness_error=None,
                 absolute_waviness_error=None,comparison_eligible=False,
                 coverage_fraction=0.,best_individual_coverage_fraction=0.,
                 coverage_is_best_observed_single_path=True,
                 maximum_single_path_coverage_upper_bound=0.,
                 predicted_span_points=[],source_span_s0_px=None,source_span_s1_px=None,
                 source_span_fraction=None,n_eligible_proposals=0,n_distinct_span_groups=0,
                 equivalent_source_ids=[],ambiguity_reasons=[],candidate_diagnostics=[],
                 endpoint_projection_ambiguities=[],matched_diagnostics=None,
                 manual_input_to_generation=False,prediction_crop_is_evaluation_only=True,
                 human_review='pending',scope='entire annotated extent; not a biological fiber instance')
        rows.append(row)
        if xy is None:
            row['status']='invalid_reference';continue
        metrics=_metrics(xy)
        row.update(reference_waviness=metrics['waviness'],reference_contour_length_px=metrics['contour_length_px'],
                   reference_end_to_end_px=metrics['end_to_end_px'])
        if metrics['contour_length_px']<min_length or metrics['waviness'] is None:
            row['status']='invalid_reference';continue
        samples,weights=_sample(xy,spacing)
        ref=dict(xy=xy,samples=samples,weights=weights,metrics=metrics)
        ref_min,ref_max=xy.min(axis=0),xy.max(axis=0)
        candidates,observed,upper_records=[],[],[]
        for auto in prepared:
            separation=np.linalg.norm(np.maximum(np.maximum(auto['bbox_min']-ref_max,ref_min-auto['bbox_max']),0.))
            if separation>tol:continue
            approx,_=auto['tree'].query(samples)
            upper=float(np.dot(approx<=tol+spacing/2+1e-9,weights)/weights.sum())
            upper_records.append((upper,auto))
        row['maximum_single_path_coverage_upper_bound']=max((x[0] for x in upper_records),default=0.)
        upper_records.sort(key=lambda item:item[0],reverse=True)
        for rank,(upper,auto) in enumerate(upper_records):
            if upper<.95-1e-10 and rank>0:continue
            distances,positions=_project(samples,auto['xy'])
            covered=float(np.dot(distances<=tol,weights)/weights.sum())
            observed.append((covered,auto['id']))
            if covered<.95-1e-10 or float(np.quantile(distances,.95))>tol:
                continue
            if max(float(distances[0]),float(distances[-1]))>end_tol:continue
            if (_endpoint_projection_ambiguous(xy[0],auto['xy'])
                    or _endpoint_projection_ambiguous(xy[-1],auto['xy'])):
                row['endpoint_projection_ambiguities'].append(auto['id']);continue
            start,end=float(positions[0]),float(positions[-1])
            if abs(end-start)<min_length:continue
            cropped=_trim_reference(auto['xy'],start,end)
            cropped_metrics=_metrics(cropped)
            cropped_samples,cropped_weights=_sample(cropped,spacing)
            candidate=dict(id=auto['id'],status=auto['status'],xy=cropped,
                           samples=cropped_samples,weights=cropped_weights,
                           metrics=cropped_metrics,points_source='full_points')
            pair=_pair(ref,candidate,tol,end_tol)
            if not pair['diagnostic']['whole_match_candidate']:continue
            candidates.append(dict(source_id=auto['id'],span=cropped,s0=start,s1=end,
                                   span_fraction=cropped_metrics['contour_length_px']/auto['metrics']['contour_length_px'],
                                   metrics=cropped_metrics,diagnostic=pair['diagnostic'],cost=float(pair['cost']),
                                   source_full_contour_length_px=auto['metrics']['contour_length_px']))
        if observed:
            coverage,nearest=max(observed,key=lambda item:item[0])
            row.update(coverage_fraction=coverage,best_individual_coverage_fraction=coverage,nearest_segment_id=nearest)
            if coverage>0:row['status']='partial'
        candidates.sort(key=lambda c:(c['cost'],c['source_id']))
        row['n_eligible_proposals']=len(candidates)
        row['candidate_diagnostics']=[dict(source_id=c['source_id'],geometry_cost=c['cost'],
                                          source_span_s0_px=c['s0'],source_span_s1_px=c['s1'],
                                          geometry=c['diagnostic']) for c in candidates]
        if not candidates:continue
        row['proposal_complete']=True
        groups=[]
        for candidate in candidates:
            group=next((g for g in groups if _same_span(candidate['span'],g[0]['span'])),None)
            if group is None:groups.append([candidate])
            else:group.append(candidate)
        row['n_distinct_span_groups']=len(groups)
        best=groups[0][0]
        row.update(nearest_segment_id=best['source_id'],predicted_span_points=best['span'].tolist(),
                   source_span_s0_px=best['s0'],source_span_s1_px=best['s1'],source_span_fraction=best['span_fraction'],
                   source_full_contour_length_px=best['source_full_contour_length_px'],
                   equivalent_source_ids=[c['source_id'] for c in groups[0]],
                   matched_diagnostics=best['diagnostic'],coverage_fraction=best['diagnostic']['reference_coverage_fraction'],
                   best_individual_coverage_fraction=best['diagnostic']['reference_coverage_fraction'])
        if len(groups)>1 and groups[1][0]['cost']-best['cost']<=.05:
            row['status']='ambiguous';row['ambiguity_reasons'].append('near_tied_distinct_proposal_spans');continue
        error=best['metrics']['waviness']-metrics['waviness']
        row.update(status='matched',matched_segment_id=best['source_id'],auto_waviness=best['metrics']['waviness'],
                   auto_contour_length_px=best['metrics']['contour_length_px'],auto_end_to_end_px=best['metrics']['end_to_end_px'],
                   waviness_error=error,absolute_waviness_error=abs(error),relative_waviness_error=error/metrics['waviness'],
                   comparison_eligible=True)
    measured=[r for r in rows if r['comparison_eligible']]
    summary=dict(n_reference_extents=len(rows),n_nonrejected_proposals=len(prepared),n_excluded_proposals=excluded,
                 n_geometrically_covered_extents=sum(r['proposal_complete'] for r in rows),
                 n_unambiguous_extent_associations=len(measured),
                 n_unique_source_paths=len({r['matched_segment_id'] for r in measured}),
                 status_counts=dict(Counter(r['status'] for r in rows)),
                 median_absolute_relative_W_difference=float(np.median([abs(r['relative_waviness_error']) for r in measured])) if measured else None,
                 no_union_of_fragments=True,manual_input_to_generation=False,
                 scope='proposal coverage of complete annotated extents; not instance precision, biological recall, or expert validation',
                 parameters=dict(distance_tolerance_px=tol,endpoint_tolerance_px=end_tol,min_extent_length_px=min_length))
    return rows,summary

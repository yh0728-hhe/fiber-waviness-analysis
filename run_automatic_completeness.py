#!/usr/bin/env python3
"""Fully automatic proposals; expert-extent evaluation happens afterwards."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime,timezone
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from run_reference_validation import check_output,sha256,write_csv,write_json,polyline_metrics
from run_tracing_experiments import load_baseline,save_method,EVALUATION_PARAMETERS

METHODS=('automatic_extent_baseline','automatic_curved_gaps','automatic_streamlines')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def extent_review_record(original,proposals,rows):
    """Keep all full proposals; separate clearly named evaluation-only spans."""
    record=copy.deepcopy(original)
    record['segments']=copy.deepcopy([p for p in proposals if p.get('status')!='rejected'])
    updated=[]
    for row in rows:
        display=copy.deepcopy(row)
        source_id=row.get('matched_segment_id') or row.get('nearest_segment_id')
        display['source_full_path_id']=source_id
        span=row.get('predicted_span_points')
        if span and source_id:
            identifier=f'{source_id}_eval_ref{row["reference_id"]}'
            metrics=polyline_metrics(span)
            record['segments'].append(dict(segment_id=identifier,status='review',
                                           flags=['evaluation_only_crop','not_an_additional_generated_path'],
                                           full_points=span,points=span,source_full_path_id=source_id,**metrics))
            if row['status']=='matched':display['matched_segment_id']=identifier
            display['nearest_segment_id']=identifier
        updated.append(display)
    record['n_original_nonrejected_proposals']=sum(p.get('status')!='rejected' for p in proposals)
    record['n_evaluation_only_span_layers']=len(record['segments'])-record['n_original_nonrejected_proposals']
    return record,updated


def execute(args):
    output=args.output_dir.resolve()
    loaded=[];image_ids=set()
    for directory in args.baseline_dir:
        directory=directory.resolve()
        if output==directory or directory in output.parents or output in directory.parents:
            raise ValueError('Use a separate fresh automatic experiment directory.')
        records,_,inputs=load_baseline(directory)
        for record in records:
            if record['image_id'] in image_ids:raise ValueError('Duplicate image ID across baselines.')
            image_ids.add(record['image_id'])
        check_output(output,directory/'reference_manifest_resolved.csv',list(inputs.values()))
        loaded.append((directory,records,inputs))
    output.mkdir(parents=True)
    from automatic_gap_paths import AUTOMATIC_GAP_PARAMETERS
    from automatic_streamlines import AUTOMATIC_STREAMLINE_PARAMETERS
    sources=[Path(__file__).resolve(),ROOT/'run_reference_validation.py',ROOT/'run_tracing_experiments.py',*sorted((ROOT/'src').glob('*.py'))]
    plan=dict(status='running',started_at=datetime.now(timezone.utc).isoformat(),
              manual_endpoints_used_for_generation=False,reference_curves_used_for_generation=False,
              evaluation_parameters=EVALUATION_PARAMETERS,minimum_annotated_extent_px=40.,
              no_union_of_fragments=True,prediction_crop_is_evaluation_only=True,
              curved_gap_parameters=AUTOMATIC_GAP_PARAMETERS,streamline_parameters=AUTOMATIC_STREAMLINE_PARAMETERS,
              python=sys.version,versions={n:importlib.metadata.version(n) for n in ('numpy','scipy','scikit-image','Pillow')},
              baselines=[dict(path=str(d),geometry_sha256=sha256(d/'full_trace_geometry.json.gz')) for d,_,_ in loaded],
              source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sources})
    if args.new_field_plan:
        newplan=json.loads(args.new_field_plan.read_text())
        for name,digest in newplan['frozen_source_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Automatic generator changed after new-field freeze.')
        plan['new_field_plan']=newplan
    write_json(output/'experiment_manifest.json',plan)
    for source in sources:
        target=output/'source_snapshot'/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    method_records={m:[] for m in METHODS};method_rows={m:[] for m in METHODS}
    summary_rows=[];generation_diagnostics=[]
    try:
        from automatic_gap_paths import connect_automatic_gaps
        from automatic_streamlines import trace_automatic_streamlines
        from extent_reference_validation import compare_annotated_extents
        from build_reference_review import build_reference_review
        for directory,records,inputs in loaded:
            for original in records:
                image_id=original['image_id'];split=inputs[image_id].get('split','development')
                split='development' if split=='pilot' else split
                with Image.open(inputs[image_id]['image_path']) as image:raw=np.asarray(image)
                baseline_hash=canonical_hash(original['segments'])
                for method in METHODS:
                    started=time.monotonic();print(f'{split} {image_id}: {method} generation',flush=True)
                    # These APIs receive only pixels and prior AUTOMATIC paths.
                    # References first enter the evaluator below, after saving.
                    if method=='automatic_extent_baseline':
                        proposals=copy.deepcopy(original['segments']);diag=dict(method='unchanged original automatic paths')
                    elif method=='automatic_curved_gaps':proposals,diag=connect_automatic_gaps(raw,original['segments'])
                    else:proposals,diag=trace_automatic_streamlines(raw,original['segments'])
                    if canonical_hash(original['segments'])!=baseline_hash:raise ValueError('Generator mutated original automatic paths.')
                    method_dir=output/method;method_dir.mkdir(exist_ok=True)
                    generated_path=method_dir/f'{image_id}_generated_proposals.json.gz'
                    with gzip.open(generated_path,'wt') as handle:json.dump(proposals,handle,allow_nan=False)
                    generated_hash=sha256(generated_path)
                    print(f'  generated {sum(p.get("status")!="rejected" for p in proposals)} nonrejected proposals; evaluating entire annotations',flush=True)
                    rows,summary=compare_annotated_extents(original['reference_traces'],proposals,**EVALUATION_PARAMETERS)
                    if sha256(generated_path)!=generated_hash:raise ValueError('Evaluation changed generated proposals.')
                    for row in rows:row.update(image_id=image_id,method=method,study_split=split)
                    summary.update(image_id=image_id,method=method,study_split=split,
                                   proposal_geometry_sha256=generated_hash,elapsed_seconds=time.monotonic()-started)
                    summary_rows.append(summary)
                    generation_diagnostics.append(dict(image_id=image_id,method=method,study_split=split,diagnostics=diag))
                    write_json(method_dir/f'{image_id}_extent_rows.json',rows)
                    review_record,display_rows=extent_review_record(original,proposals,rows)
                    method_records[method].append(save_method(review_record,display_rows,method,raw,output))
                    method_rows[method].extend(display_rows)
                    print(f'  covered {summary["n_geometrically_covered_extents"]}/{len(rows)} entire annotated extents; unique associations {summary["n_unambiguous_extent_associations"]}',flush=True)
        for method in METHODS:
            path=output/method
            write_csv(path/'comparison.csv',method_rows[method]);write_json(path/'match_diagnostics.json',method_rows[method])
            with gzip.open(path/'review_geometry.json.gz','wt') as handle:json.dump(method_records[method],handle,allow_nan=False)
            build_reference_review(path,method_records[method],method_rows[method],tracing_mode=method)
        write_json(output/'summary.json',summary_rows);write_csv(output/'summary.csv',summary_rows)
        write_json(output/'generation_diagnostics.json',generation_diagnostics)
        lines=['# Fully automatic tracing completeness: fixed-method pilot','',
               'All generators use only image pixels and existing automatic fragments. They receive no manual endpoints, reference interior points, or reference lengths.',
               'Complete generated paths are saved and hashed before evaluation against the references. One path must cover the entire annotated extent; multiple fragments cannot be combined into a success.','',
               '| Data split | Image | Method | Complete annotated extents covered | Unambiguous candidates | Generated proposals |','|---|---|---|---:|---:|---:|']
        names=dict(automatic_extent_baseline='Original fragments',automatic_curved_gaps='Curved-gap connection',automatic_streamlines='Automatically seeded bidirectional continuation')
        for s in summary_rows:
            lines.append(f'| {s["study_split"]} | {s["image_id"]} | {names[s["method"]]} | {s["n_geometrically_covered_extents"]}/{s["n_reference_extents"]} | {s["n_unambiguous_extent_associations"]} | {s["n_nonrejected_proposals"]} |')
        lines+=['','## Review and interpretation','',
                '- [Automatically seeded bidirectional continuation](automatic_streamlines/review.html)','- [Curved-gap connection](automatic_curved_gaps/review.html)','- [Original-fragment control](automatic_extent_baseline/review.html)','',
                'At least 95% of the entire reference extent must first be covered by one path. Only then is the corresponding automatic span cropped for evaluation of the 5 px / 10 px criteria, 95% bidirectional coverage, and path order. The reference curve is not shortened. Full generated proposals and evaluation crops are saved separately.',
                'One automatic path may contain several manually selected extents. These counts describe proposal coverage of complete annotations, not biological fiber instances or image-wide precision. Ambiguity and equivalent duplicate proposals are recorded separately; all candidates require expert review.',
                'held_out_field denotes an image field that was not previously used for adjustment. Biological specimen independence is unconfirmed, so this is not specimen-level holdout and does not support a test of CD/DMSO differences.','']
        (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        plan.update(status='completed',completed_at=datetime.now(timezone.utc).isoformat());write_json(output/'experiment_manifest.json',plan)
    except Exception as exc:
        plan.update(status='failed',error=str(exc));write_json(output/'experiment_manifest.json',plan);raise
    print(output/'REPORT.md')
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir',type=Path,action='append',required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--new-field-plan',type=Path)
    raise SystemExit(execute(parser.parse_args()))

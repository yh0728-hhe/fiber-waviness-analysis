#!/usr/bin/env python3
"""Descriptive sensitivity on a FIXED local geometric-match subset.

This changes no prediction, association, or acceptance criterion. John references
are already Bezier-smoothed; common extra Gaussian smoothing is not a claim of
matched underlying smoothing conventions or independent accuracy.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from analyze_fibers import measure_path
from run_reference_validation import sha256, write_csv, write_json


def execute(args):
    local_dir, baseline, output = args.local_dir.resolve(), args.baseline_dir.resolve(), args.output_dir.resolve()
    for source in (local_dir, baseline):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Sensitivity output must be separate from input runs.')
    if output.exists():
        raise ValueError('Use a new sensitivity output directory.')
    rows = [r for r in json.loads((local_dir / 'match_diagnostics.json').read_text())
            if r['status'] == 'matched' and r.get('comparison_eligible')]
    if not rows:
        raise ValueError('No fixed local geometric comparisons are available.')
    with gzip.open(baseline / 'full_trace_geometry.json.gz', 'rt') as handle:
        records = json.load(handle)
    segments = {(r['image_id'], s['segment_id']): s for r in records for s in r['segments']}
    if any(not segments[r['image_id'], r['segment_id']].get('raw_points') for r in rows):
        raise ValueError('Sensitivity requires original raw pixel paths, not display points.')
    output.mkdir(parents=True)
    sigmas = (0.0, 1.0, 2.0, 4.0, 8.0)
    manifest = dict(scope='descriptive scale sensitivity on fixed geometry-matched local spans',
                    geometric_subset_fixed_before_smoothing=True, n_comparisons=len(rows),
                    gaussian_sigmas_px=list(sigmas), no_sigma_selected_as_best=True,
                    expert_reference_already_Bezier_smoothed=True,
                    local_diagnostics_sha256=sha256(local_dir / 'match_diagnostics.json'),
                    baseline_geometry_sha256=sha256(baseline / 'full_trace_geometry.json.gz'),
                    source_sha256={p.name: sha256(p) for p in [Path(__file__), ROOT / 'src/analyze_fibers.py']})
    write_json(output / 'analysis_manifest.json', manifest)
    all_scales, scale_summary = [], []
    for sigma in sigmas:
        current = []
        for row in rows:
            auto_raw = segments[row['image_id'], row['segment_id']]['raw_points']
            auto = measure_path(auto_raw, sigma)
            reference = measure_path(row['reference_span_points'], sigma)
            current.append(dict(image_id=row['image_id'], segment_id=row['segment_id'],
                                reference_id=row['reference_id'], sigma_px=sigma,
                                reference_already_Bezier_smoothed=True,
                                reference_waviness=reference['waviness'], auto_waviness=auto['waviness'],
                                waviness_difference=auto['waviness']-reference['waviness'],
                                relative_waviness_difference=(auto['waviness']-reference['waviness'])/reference['waviness'],
                                reference_end_to_end_px=reference['end_to_end_px'],
                                auto_end_to_end_px=auto['end_to_end_px']))
        all_scales.extend(current)
        scale_summary.append(dict(sigma_px=sigma, n_fixed_pairs=len(current),
                                  median_absolute_W_difference=float(np.median([abs(r['waviness_difference']) for r in current])),
                                  median_absolute_relative_W_difference=float(np.median([abs(r['relative_waviness_difference']) for r in current])),
                                  p90_absolute_relative_W_difference=float(np.quantile([abs(r['relative_waviness_difference']) for r in current], .9)),
                                  maximum_absolute_relative_W_difference=max(abs(r['relative_waviness_difference']) for r in current)))
    strata = []
    for low, high, label in [(1.,1.02,'1.00–1.02'),(1.02,1.05,'1.02–1.05'),(1.05,1.1,'1.05–1.10'),(1.1,float('inf'),'≥1.10')]:
        subset = [r for r in rows if low <= r['reference_waviness'] < high]
        strata.append(dict(reference_W_range=label, n_pairs=len(subset),
                           n_reference_traces=len({(r['image_id'],r['reference_id']) for r in subset}),
                           median_absolute_W_difference=float(np.median([abs(r['waviness_error']) for r in subset])) if subset else None,
                           median_absolute_relative_W_difference=float(np.median([abs(r['relative_waviness_error']) for r in subset])) if subset else None))
    groups = defaultdict(list)
    for row in rows:
        groups[row['image_id'], row['reference_id']].append(row)
    representative = [min(group, key=lambda r:r['geometry_cost']) for group in groups.values()]
    clustered = dict(n_reference_traces=len(groups), selection='one lowest-geometry-cost fragment per reference; never W-based',
                     median_absolute_relative_W_difference=float(np.median([abs(r['relative_waviness_error']) for r in representative])),
                     selected_segments=[dict(image_id=r['image_id'], reference_id=r['reference_id'], segment_id=r['segment_id']) for r in representative])
    write_csv(output / 'fixed_pair_smoothing_sensitivity.csv', all_scales)
    write_csv(output / 'smoothing_summary.csv', scale_summary)
    write_csv(output / 'curvature_strata.csv', strata)
    write_json(output / 'one_fragment_per_reference.json', clustered)
    write_json(output / 'summary.json', dict(scales=scale_summary, strata=strata, one_fragment_per_reference=clustered))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(10.5,4.2),constrained_layout=True)
    x=[r['sigma_px'] for r in scale_summary]
    axes[0].plot(x,[100*r['median_absolute_relative_W_difference'] for r in scale_summary],'o-',label='Median')
    axes[0].plot(x,[100*r['p90_absolute_relative_W_difference'] for r in scale_summary],'o-',label='90th percentile')
    axes[0].set(xlabel='Declared extra Gaussian sigma (original-image px)',ylabel='Absolute relative W difference (%)',title='Fixed 145-pair scale sensitivity')
    axes[0].legend()
    axes[1].bar([r['reference_W_range'] for r in strata],[r['n_pairs'] for r in strata],color='#199f92')
    axes[1].set(xlabel='Expert W on local span, original definition',ylabel='Number of local pairs',title='Curvature distribution of the evaluated subset')
    for ax in axes:ax.grid(axis='y',alpha=.2)
    fig.suptitle('No rematching, no best-sigma selection; expert curves already Bezier-smoothed',fontsize=10)
    fig.savefig(output/'scale_sensitivity.png',dpi=170);plt.close(fig)
    print(output)
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-dir',type=Path,required=True)
    parser.add_argument('--baseline-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    raise SystemExit(execute(parser.parse_args()))

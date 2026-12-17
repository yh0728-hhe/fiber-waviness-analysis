# Tracing development after the sparse-reference pilot

The first pilot found no whole-reference matches. Its nonrejected automatic paths were much shorter than the expert paths; retaining junctions alone also left most endpoint pairs disconnected. This experiment tests the causes separately while preserving the original results and matching criteria.

```bash
.venv/bin/python run_tracing_experiments.py \
  --baseline-dir runs/reference-pilot-20261216 \
  --output-dir runs/tracing-experiments-20261216
```

Use a fresh output directory. The baseline geometry, original microscopy files, and reference annotations are read-only. Source and input hashes, package versions, fixed parameters, and run status are recorded. The two previously inspected images remain **development data**, not a held-out accuracy test.

## Separate questions and controls

1. **Original full-auto baseline** remains unchanged.
2. **Eligibility only** admits usable short junction-truncated paths under the same source rules as reconnection, but makes no joins. This distinguishes the effect of admitting fragments from the effect of joining them.
3. **Image-only reconnection** uses original automatic raw paths, endpoint distance at most 12 pixels, tangent angle at most 25 degrees, image/ridge support, and an unambiguous compatible partner at each end. Cycles and fatal source paths are excluded. Joined paths are marked for review, not validated acceptance. No expert endpoints or intermediate curves are used.
4. **Skeleton endpoint assistance** receives only two supplied endpoints. A graph retaining junctions uses directional branch costs; endpoints must snap within 8 pixels. It does not bridge disconnected components.
5. **Continuous-image endpoint assistance** also receives only two endpoints. A continuous ridge/residual image cost with eight-neighbor geodesic routing can traverse locations cut out by a binary threshold. Its crop is determined only by endpoints and a fixed margin rule. Blank images, weak routes, long unsupported gaps, and crop-censored routes fail explicitly. An image-supported route can still switch fibers at a crossing.

The endpoint-assisted modes are **semiautomatic**. Endpoint agreement is an input condition, not an independent success measure. The intermediate expert curve is unavailable to the tracer; it enters only the subsequent evaluation. No reference-derived tube, curve bounding box, target length, or intermediate waypoint is used to generate a path.

## Evaluation

All methods retain the first pilot's 5-pixel path and 10-pixel endpoint tolerances, bidirectional geometry and coverage checks, ordered overlap checks, and conservative ambiguity handling. The experiment does not relax criteria to increase match counts. Image-only paths use one-to-one association; each endpoint query is evaluated only against the reference that supplied its two endpoints.

Only geometrically eligible whole-path candidates receive a waviness difference. John’s supplied Bezier polyline is measured without additional smoothing; newly reconstructed raw pixel paths use the original sigma-2 automatic measurement rule once. Their full coordinates are retained. Error summaries describe the matched subset, not all annotated fibers, all tissue fibers, or unseen specimens.

## Outputs

`REPORT.md` and `method_summary.csv` compare methods. Each method folder contains its own offline review page, per-reference CSV, diagnostics, exact coordinates, and overlays. Review pages state whether endpoints were supplied and keep their browser decision stores separate. `experiment_manifest.json` records provenance; `tracing_diagnostics.json` separates routing failures, new fragment admissions, and joins.

Inspect successes **and** failures, particularly crossings and shortcuts. Independent expert review and new specimen-level evaluation data are still needed before claiming tracing accuracy or comparing treatment effects.

## Direction-aware endpoint experiment

The continuous isotropic cost can follow a bright detour or switch fibers even when almost the whole route has signal support. A separate fixed development experiment adds local image-derived tangent/coherence and heading-change costs:

```bash
.venv/bin/python run_directional_experiment.py \
  --baseline-dir runs/reference-pilot-20261216 \
  --previous-experiment-dir runs/tracing-experiments-20261216 \
  --output-dir runs/directional-experiment-20261216
```

It uses an explicit two-pixel grid, eight incoming-heading states, straight or adjacent-heading transitions, fixed turn/alignment penalties, and a finite state budget. Its crop and endpoints use the same endpoint-only information boundary. Direction is estimated from the image, never from the reference tangent. Parameters and source snapshots are saved before reference-shape scoring. It remains endpoint-assisted and is compared under the unchanged geometric evaluation settings.

A separate original-pixel-resolution control uses `--grid-spacing-px 1 --max-states 5000000` in a new output directory. All image costs, ROI rules, direction/turn weights, support screening, and smoothing remain fixed. This checks the grid-related measurement tradeoff on development data; it does not establish independent accuracy. The grid-2 method also preserves supplied subpixel endpoints, so its comparison with the isotropic method is not a pure direction-only ablation.

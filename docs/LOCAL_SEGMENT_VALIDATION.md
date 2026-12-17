# Local segment measurement against expert references

The original prototype measures **candidate segments**, often shorter than an expert's entire trace. Whole-fiber reconstruction and local segment measurement are different targets. Both must be reported; a good local measurement is not evidence that a whole fiber was recovered.

```bash
.venv/bin/python run_followup_validation.py \
  --baseline-dir runs/reference-pilot-20261216 \
  --initializer-dir runs/tracing-experiments-20261216/image_endpoint_assisted \
  --output-dir runs/followup-validation-20261216
```

This creates a local-segment reference benchmark and two separate endpoint-assisted experiments. Original images, annotations, predictions, and previous runs are read-only. A fresh output directory is required.

## Local comparison: expert cropping is evaluation only

The automatic path is generated before looking at the expert reference. Its full-resolution, already-smoothed coordinates remain unchanged during comparison.

For each nonrejected automatic path, its two endpoints are projected onto a candidate expert curve. Only the expert curve is cropped to this corresponding span. The entire automatic path is then compared to that expert span; the algorithm does not select a favorable subpart of the prediction or fit the prediction to the expert.

The same 5-pixel path, 10-pixel endpoint, 95% bidirectional coverage, and ordered-overlap criteria remain in force. Local spans must be at least 40 pixels long with endpoint distance at least 10 pixels. Association uses geometric cost, not waviness error; near-tied expert identities remain ambiguous. Legacy display-only paths do not produce exact measurement errors.

Reference waviness uses the supplied Bezier polyline without additional smoothing. Automatic waviness uses its original full smoothed path. Their actual endpoint distances are retained separately: nearby endpoints can still change `D` enough to affect `L/D` on a short segment.

Several automatic fragments may correspond to the same expert curve. Report the number of local comparisons, the number of unique expert curves, and automatic-QC strata separately. The rows are not independent biological replicates. Unmatched automatic paths may be outside sparse annotations and cannot be labeled false positives.

## Review and interpretation

`local_segment_validation/comparison.csv` contains every tested nonrejected path, including unmatched and ambiguous results. The review page contains only geometrically eligible measurement candidates. A review label such as `14–2` means the second evaluated local span associated with original expert trace 14; it does not identify an additional fiber.

`measurement_agreement.png` shows paired W values and signed differences, including outliers. Near `W=1`, a small percentage of total W may be a large part of the excess waviness `W−1`; report absolute differences and curvature strata as well as relative differences. Do not infer overall accuracy from the matched subset alone.

This benchmark applies to the two supplied maximum projections. It is not validation of every one of the original 68 Z slices. Geometry-based candidate associations still need visual/expert review, and independent specimens are needed for a final accuracy study.

## Separate image-only path experiments

- `beam_endpoint_assisted` uses two supplied endpoints with continuous 2-pixel stepping, 64 headings, finite beam search, and curvature continuation. Its intermediate path is generated from image evidence; finite search and ambiguity limits are explicit.
- `refined_endpoint_assisted` starts from the frozen continuous-image route's raw coordinates. It adjusts them using image signal and offset smoothness within 6 pixels of the initializer, preserves endpoints, and applies the original measurement smoothing once. It can refine local centerlines but cannot repair a path on the wrong fiber.

Neither endpoint-assisted result is a full-auto detection estimate. Parameter declarations, source snapshots, failed routes, and complete coordinates are retained alongside the local measurement benchmark.

# Importing John’s sparse manual references

`run_reference_validation.py` analyzes the **same 2D maximum projection** on which the expert traced fibers. It bypasses the slice-filename parser in `run_pipeline.py`; do not invent a Z index for a projection.

The workflow imports MATLAB traces, draws references and endpoints, runs the existing algorithm without condition-specific parameter changes, and creates an offline review page. Geometry-based matches remain **candidates until a person checks them**.

## Run

Keep original laboratory files locally under ignored `data/` (or outside the repository). Use the existing virtual environment and pinned requirements:

```bash
.venv/bin/python run_reference_validation.py \
  --manifest data/manual_reference/reference_manifest.csv \
  --output-dir runs/reference-pilot \
  --dry-run

.venv/bin/python run_reference_validation.py \
  --manifest data/manual_reference/reference_manifest.csv \
  --output-dir runs/reference-pilot
```

The output directory must be fresh and outside the input directories. The workflow records input and source SHA-256 values, versions, parameters, coordinate conventions, and any failure. It never modifies source images or annotations.

## Manifest

Use [the example manifest](../examples/reference_manifest.example.csv). Paths are relative to the manifest, unless absolute. Each row explicitly pairs an image with annotations. Required columns are `image_id`, `image_path`, `smooth_trace_path`, `coordinate_order` (`xy` or `yx`), and `coordinate_origin` (`0` or `1`). Optional raw and straightness paths add consistency checks. Optional `smooth_variable`, `raw_variable`, and `straightness_variable` select a MATLAB variable when a file has several plausible arrays.

Record treatment, coverslip condition, filename sample, annotation set, source URLs, and pilot/tuning/evaluation split separately. Leave `specimen_id` blank until biological identity is confirmed. Preserve `v2` and `set2`; they must not be merged by removing suffixes.

The pilot explicitly uses MATLAB-style XY coordinates with an origin of 1, subtracting 1 for Python image coordinates. Global overlays were visually checked for alignment. This is not independent expert confirmation of the exact coordinate convention. Review the overlays before accepting associations.

## MATLAB import and metrics

The loader accepts ordered `N×2` arrays, supported cell arrays, and declared three-dimensional layouts. The inspected John files have preallocated `[trace, point, xy]` arrays. For this recognized format, trailing zero slots are padding; original MATLAB trace IDs are retained. Interior zeros and generic coordinate arrays are not silently discarded. Scalar values are indexed by original trace ID, not by a compressed row number. Unsupported or ambiguous layouts fail explicitly. MATLAB v7.3 files should be resaved with `save(..., '-v7')` before import.

John’s supplied Bezier curves are measured directly, with **no additional smoothing**. Reference waviness is the exact supplied-polyline length divided by endpoint distance. The saved straightness vector is checked against `D/L`; its name alone is not used as proof of its definition. Automatic paths keep the prototype’s existing arc-length resampling and sigma-2 smoothing. Their full-resolution smoothed and raw points are retained for this workflow; the old display coordinates remain unchanged.

## Matching and review

The pilot distance settings are 5 pixels for path proximity and 10 pixels for endpoints. They are inspectable settings, not independently validated acceptance thresholds. Whole-reference associations require endpoint and bidirectional-geometry checks and are one-to-one. Partial or fragmented paths retain coverage diagnostics but do not produce an error against the full-reference waviness. Crossings and competing associations need manual inspection.

Open `review.html` in a browser. Select a reference, inspect its endpoints and candidate automatic path, and record confirmed/rejected/uncertain decisions and notes. Export the manual-review CSV. The page works offline and stores draft decisions in that browser’s local storage; export them to retain a portable record.

Outputs include:

- `comparison.csv` and `match_diagnostics.json`: per-reference association diagnostics and eligible measurement comparisons.
- `full_trace_geometry.json.gz`: full reference and automatic coordinates, not only display points.
- `images/`: static reference, automatic, and side-by-side overlays.
- `summary.json` and `README.md`: pilot accounting and limitations.
- `run_manifest.json`: input/source hashes, versions, parameters, and status.

The labels are **sparse**. Automatic paths outside the annotations cannot be called false positives. Reference coverage is proximity to the annotated subset, not whole-image biological recall. A precise false-positive estimate needs fully reviewed regions. Use confirmed specimens to separate tuning from final evaluation; adjacent slices or multiple fields are not automatically independent specimens. This pilot does not test CD/DMSO biological differences.

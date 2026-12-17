# Collagen fiber waviness analysis

An exploratory image-analysis prototype for quantifying collagen fiber waviness in dorsal mesentery SHG images. The goal is to reduce the manual tracing burden while retaining reviewable centerlines and explicit measurement definitions.

**Current status: numerical consistency checked; biological fiber tracing not yet validated.** The saved results describe selected two-dimensional candidate segments. They do not establish a CD-versus-DMSO biological difference.

## Latest progress: fully automatic tracing

The [December 2026 reference-study report](docs/REFERENCE_STUDY_RESULTS.md) compares three automatic methods on **four maximum-projection fields with 279 sparse manual annotations**. Image-seeded bidirectional tracing uses image pixels and prior automatic fragments; it receives no manual endpoints or reference curves.

| Complete annotated-extent candidates | Original fragments | Automatic streamlines |
|---|---:|---:|
| Two development fields, 165 annotations | 0 | 7 (6 unambiguous) |
| Two new fields, 114 annotations | 0 | 4 (4 unambiguous) |
| All four fields, 279 annotations | 0 | 11 (10 unambiguous) |

The 10 unambiguous associations come from **9 distinct generated paths**, because one path covers two selected annotation extents. All candidates remain pending expert review. They are not counts of confirmed biological fibers.

In the new fields, median maximum **single-path proximity coverage** increased from **20.4% to 57.9%** within 5 pixels. This descriptive measure does not establish fiber identity or tracing accuracy. Across all four fields, total proposed contour length increased **6.91-fold** despite fewer proposals, and strict complete-extent coverage remains low. [Read the criteria, negative results, and limitations](docs/REFERENCE_STUDY_RESULTS.md).

- [Automatic completeness workflow](docs/AUTOMATIC_COMPLETENESS.md) and [aggregate reference-study results](results/reference_study/).
- [Sparse MATLAB reference import](docs/MANUAL_REFERENCE.md), [local-segment measurement benchmark](docs/LOCAL_SEGMENT_VALIDATION.md), and [separate endpoint-assisted experiments](docs/TRACING_EXPERIMENTS.md).
- All new review-interface text and generated reports are in English. Generate a private offline review using the supplied workflow; raw reference TIFF/MAT files and full reference-study review exports are not included in this public update.

The **68-slice results and reviewer below are the original snapshot**. They are separate from the maximum-projection study and have not been overwritten or reinterpreted as validated fibers.

## Start here

1. Read the [professor overview](docs/PROFESSOR_OVERVIEW.md) for the research question, current findings, and requested reference data.
2. Inspect the [representative trace overlays](results/representative_overlays.jpg), then the [validation and limitations](docs/VALIDATION.md).
3. Download [the interactive reviewer](https://github.com/yh0728-hhe/fiber-waviness-analysis/blob/main/report/review.html?raw=1) and open it in Safari or Chrome. GitHub's file preview does not execute the report. The downloaded HTML is self-contained and includes seven central slices. This compact viewer shows automatically retained and needs-review paths; all excluded paths remain in the compressed full snapshot.

![Field-level technical overview](results/overview.png)

The lines above show ranges of observed slice medians, not confidence intervals. Adjacent slices are repeated observations. The low-yield DMSO field is explicitly marked as insufficient tracing.

## What was measured

For each ordered centerline, waviness is **W = contour length / endpoint distance**. Straightness is the reciprocal **S = 1/W**. Both equal 1 for a straight trace. Lengths are in original-image pixels; physical calibration and XY spacing still need confirmation.

| Saved snapshot | Result |
|---|---:|
| TIFF slices / image fields | 68 / 7 |
| Automatically retained candidate segments | 1,592 |
| Candidate segments requiring review | 11,362 |
| Median accepted fraction of detected graph length | 8.96% |
| Numerical and synthetic software checks | 75 checks, 0 failures |
| Validation against expert real-image traces | Pending |

Automatic QC is a geometric filter, not confirmation of a complete or correctly identified fiber. The graph-length fraction includes noise in its denominator and is not biological recall. Fragmentation, missed junctions, smoothing, brightness, and segment-length selection affect the estimates. One DMSO field retained only three segments across seven slices. [Read the full audit](results/AUDIT_SUMMARY.txt).

## Results and code

- [Automatically filtered segment measurements](results/auto_qc_segments.csv), [per-image results](results/images.csv), and [field summaries](results/series_summary.csv).
- [All candidate paths](results/segments.csv.gz), [trace coordinates and report metadata](results/report_data.json.gz), and [all 68 preview/overlay/mask sets](results/images/).
- [Threshold sensitivity](results/threshold_sensitivity.csv), [synthetic checks](results/validation/validation_results.json), and [expanded consistency/smoothing audit](results/validation/audit_results.json).
- [Analysis source](src/analyze_fibers.py), [validation harness](src/validate_pipeline.py), [audit harness](src/audit_pipeline.py), and [report generator](src/build_review.py).

All 68 preview/overlay/mask sets are stored in [results/images/](results/images/). The [full candidate table](results/segments.csv.gz) and [full coordinate JSON](results/report_data.json.gz) use lossless gzip compression. A [smaller quick-review package](https://github.com/yh0728-hhe/fiber-waviness-analysis/blob/main/downloads/fiber-waviness-quick-review.zip?raw=1) contains the offline viewer, selected CSVs, figures, and summary. Download the entire repository with **Code → Download ZIP** or [this archive link](https://github.com/yh0728-hhe/fiber-waviness-analysis/archive/refs/heads/main.zip).

The image previews are contrast enhanced for display. The measured coordinates use original image dimensions. The reviewer separates automatic results from manual decisions and manual raw-polyline measurements.

## Run locally

Use **Python 3.12 or newer**. The original snapshot used Python 3.12.14; the reference experiments used Python 3.14.2 with the pinned dependencies in `requirements.txt`. No NVIDIA GPU is required for this image-analysis pipeline.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_pipeline.py --input-dir /path/to/extracted_training_data --output-dir runs/my_analysis
```

Use `python run_pipeline.py --help` for the supported workflow. New runs use a separate output directory and do not overwrite the supplied `results/` snapshot. Original raw TIFFs are required to repeat image extraction; the saved snapshot can be restored with `python unpack_snapshot.py` for a full audit of the recorded outputs.

To restore the two large saved files after downloading or cloning, run:

```bash
python unpack_snapshot.py
python src/audit_pipeline.py --base results --source-dir src
```

The unpacker verifies SHA-256 values and refuses to overwrite a different existing file.

Run the unit regression suite with:

```bash
python -m unittest discover -s tests -v
```

The reference-study update passed 152 unit tests before the English publication edits; the [publication checks](results/reference_study/publication_checks.json) record the checks for the published version. These software checks are separate from the original 75 numerical/synthetic assertions and do not establish biological tracing accuracy.

## Next validation step

Compare a prespecified set of traces with knowledgeable annotators using the same fibers and endpoints. Record missed detections, false detections, splits, merges, waviness error, and review time. Confirm specimen IDs, pixel calibration, coverslip conditions, and biological independence before making treatment comparisons.

For the supplied sparse MATLAB annotations on maximum-projection TIFFs, use the [manual-reference import and review workflow](docs/MANUAL_REFERENCE.md). It creates explicit pairings, expert-curve overlays, same-image automatic tracing, full-coordinate diagnostics, and an offline human-review page. Candidate associations still require human confirmation; this tooling does not change the validation status of the saved `results/` snapshot.

The [tracing development experiments](docs/TRACING_EXPERIMENTS.md) separately test image-only fragment reconnection and endpoint-assisted routing against that baseline. Supplied-endpoint results are explicitly semiautomatic and are not automatic-detection accuracy estimates.

The [local segment reference benchmark](docs/LOCAL_SEGMENT_VALIDATION.md) evaluates the prototype's actual segment measurements on corresponding expert spans. Expert cropping occurs only during evaluation; automatic coordinates remain unchanged. Local agreement and full-fiber reconstruction are reported separately.

The [fully automatic completeness experiment](docs/AUTOMATIC_COMPLETENESS.md) generates image-seeded bidirectional paths and curved gap connections without manual endpoints. It separately evaluates complete annotated extents on development fields and two new fields, retaining original proposals before any reference-based evaluation.

## Data provenance and sharing

This project includes laboratory image derivatives and numerical results. It does not include the original microscopy ZIP/TIFF/CZI files, correspondence, screenshots, or thesis PDF. [Data provenance](docs/DATA_PROVENANCE.md) identifies the input archive, unconfirmed labels, exclusions, and reuse considerations. No redistribution license for laboratory data is inferred.

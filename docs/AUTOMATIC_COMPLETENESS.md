# Fully automatic annotated-extent completeness

These methods generate paths from image data and earlier **automatic** fragments. They do not receive John’s endpoints, interior points, trace lengths, or trace bounding boxes.

```bash
.venv/bin/python run_automatic_completeness.py \
  --baseline-dir runs/reference-pilot-20261216 \
  --baseline-dir runs/new-field-baseline-20261216 \
  --new-field-plan data/manual_reference_new_fields/study_plan.json \
  --output-dir runs/automatic-completeness-20261216
```

Use a fresh output directory. `run_reference_validation.py` prepares each baseline from an explicit image/MAT manifest. The generation parameters are fixed and recorded before new-field evaluation.

## Generators

- **Original baseline:** unchanged automatic candidate segments.
- **Curved gap connection:** automatically generated fragment endpoints and tangents select nearby candidate gaps. Continuous-image routing checks curved gaps up to 32 px, angle, image support, detour length, partner margins, mutual selection, and cycles. Source admissions and all joins remain reviewable.
- **Automatic streamlines:** choose image-supported seeds from existing nonrejected fragments in 64 px spatial tiles, at most 256 per image. Grow each seed in both directions with 2 px steps, image orientation, local lookahead, and incoming-direction continuity at low-coherence crossings. Weak signal, gaps, loops, image boundaries, and finite length stop the trace. Reference-independent overlap rules remove duplicate proposals.

Every full proposal is saved and hashed **before** the expert curve enters evaluation. Original automatic fragments and source files must remain unchanged.

## Evaluation target

Manual annotations select particular visible extents, whose endpoints need not be natural ends of a biological fiber. A longer automatically generated path can recover such an entire extent. This is evaluated without sending manual endpoints to the generator:

1. One continuous automatic proposal must cover at least 95% of the **entire** manual reference within the declared 5 px proximity rule. Several fragments cannot be unioned to pass.
2. Only then is the corresponding prediction span cropped for evaluation using endpoint projections. The manual curve remains intact. The full automatic proposal remains separately available.
3. The evaluated span must pass the original bidirectional q95/95% coverage, 10 px endpoint, and ordered-overlap checks. Revisited/lingering endpoint positions are flagged rather than selecting a favorable visit.
4. Geometrically equivalent duplicate spans are grouped. Near-tied distinct spans remain ambiguous; they do not yield a W difference.

Report proposal coverage of complete **annotated extents**, unambiguous associations, and unique source paths separately. One source path can include several manually selected extents; those are not additional detected biological fibers. Unannotated extensions and other proposals have unknown correctness under sparse labels. This benchmark cannot estimate image-wide precision.

## Development and new fields

The original two fields were used for development. CD s3 img1 and DMSO s1 img1 were selected before their annotation evaluation; source hashes record the frozen automatic generators. The field plan also records a synthetic endpoint-revisit correctness fix made before scoring automatic proposals. No generation parameter was tuned to the new fields.

Filename sample IDs have not been confirmed as independent biological specimens. New-field results are **field-level tests**, not specimen-level generalization or treatment-effect evidence. All geometric candidate correspondences still need expert review.

The interactive viewer shows full proposals as context and adds clearly identified evaluation-only span layers. Those display layers are not additional generated paths. `*_generated_proposals.json.gz` is the authoritative pre-evaluation geometry; hashes in the summary identify it.

## Descriptive single-path coverage

To describe partial recovery without changing the strict success criterion:

```bash
.venv/bin/python analyze_automatic_coverage.py \
  --experiment-dir runs/automatic-completeness-20261216 \
  --output-dir runs/automatic-single-path-coverage-20261216
```

This post hoc analysis reads the saved, hashed, pre-evaluation proposals. For each complete manual extent, it finds the maximum fraction within 5 px of **one** automatic path, using fixed 1 px arc quadrature and exact sample-to-polyline distances. It never unions fragments or uses evaluation-cropped display layers. Safe distance bounds prune paths without changing the maximum under that quadrature. The result measures spatial proximity, not fiber identity, ordered recovery, precision, or a new full-recovery success. Report it alongside the unchanged strict test and the number and total contour length of proposals; longer and more numerous paths can increase proximity coverage.

Paired changes are calculated per manual extent before taking their median. They are not differences between two group medians. Fields and correlated annotations do not establish independent biological replicates; this descriptive analysis performs no significance tests or confidence intervals.

Run the regression checks with `.venv/bin/python -m unittest discover -s tests -v`.

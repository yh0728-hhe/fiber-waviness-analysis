# Fully automatic tracing: reference-study results

Analysis completed December 16, 2026; English repository update December 17, 2026.

Image-seeded bidirectional tracing improved geometric coverage of sparse manual annotations on four maximum-projection images. **Eleven of 279 complete annotated extents have geometrically eligible proposals, compared with zero for the original automatic fragments. Ten associations are unambiguous; all still require expert review.** Complete-extent coverage remains low, and these results do not establish reliable automatic fiber identification.

The generators receive image pixels and prior automatic fragments. They receive no manual endpoints, interior reference coordinates, reference lengths, or reference bounding boxes. Full generated proposals were saved and hashed before reference-based evaluation.

## Complete annotated extents

| Field | Study role | Manual extents | Original fragments | Curved-gap proposals | Automatic streamlines | Unambiguous streamline associations |
|---|---|---:|---:|---:|---:|---:|
| CD s1 img2 | Development | 83 | 0 | 0 | 6 | 6 |
| DMSO s6 img2 | Development | 82 | 0 | 0 | 1 | 0 |
| CD s3 img1 | New field | 72 | 0 | 0 | 2 | 2 |
| DMSO s1 img1 | New field | 42 | 0 | 0 | 2 | 2 |
| Total | Four fields | 279 | 0 | 0 | 11 | 10 |

One continuous automatic proposal must first cover at least 95% of the **entire manual extent** within 5 pixels. Only then may its corresponding prediction span be cropped for evaluation. That span must pass bidirectional distance/95% coverage, 10-pixel endpoint, and ordered-overlap checks. The reference is never shortened, and fragments cannot be unioned into a success. Equivalent proposals are grouped; distinct near-tied alternatives remain ambiguous and yield no waviness difference.

The ten unambiguous associations come from **nine distinct full source paths**: one development-field path covers two manually selected extents. The eleventh covered extent, in the development DMSO field, has two distinct eligible alternatives. An annotated extent is not necessarily an entire biological fiber, and these counts are not detected-fiber instance counts, image-wide precision, or biological recall.

The two new fields were selected and the automatic generators frozen before their annotation evaluation. A synthetic endpoint-revisit counterexample prompted a documented evaluation-correctness fix before scoring; generation settings and distance tolerances were unchanged. No generation parameter was tuned on these new fields. Their specimen identities and biological independence remain unconfirmed, so this is a **field-level test**, not specimen-level generalization.

## Descriptive partial coverage

To describe partial recovery, a separate post hoc analysis finds the maximum fraction of each entire manual extent within 5 pixels of **one saved generated path**. It uses fixed 1-pixel arc quadrature with exact sample-to-polyline distances. Safe distance bounds prune candidates without changing the maximum under that quadrature. Evaluation-cropped display layers and unions of fragments are excluded.

| Group | Manual extents | Original-fragment median | Streamline median | Median paired change |
|---|---:|---:|---:|---:|
| Development fields | 165 | 22.1% | 62.7% | +36.9 percentage points |
| New fields | 114 | 20.4% | 57.9% | +34.6 percentage points |
| All fields | 279 | 21.2% | 61.2% | +36.1 percentage points |

Paired changes are calculated for each annotation before taking their median; they are not differences between group medians. In the new fields, proximity coverage increased for 111 annotations, was unchanged for one, and decreased for two. No confidence intervals or significance tests are reported for these correlated annotations.

![Descriptive single-path proximity coverage](../results/reference_study/single_path_coverage_cdf.png)

Proximity does not establish ordered, bidirectional recovery or fiber identity. The **57.9% figure is not tracing accuracy**, and this supplementary analysis does not change the strict complete-extent counts above.

## Proposal burden and retained failures

| Method | Nonrejected proposals, all four fields | Total proposed contour length, pixels |
|---|---:|---:|
| Original fragments | 1,386 | 88,625 |
| Curved-gap proposals | 2,993 | 162,099 |
| Automatic streamlines | 899 | 612,546 |

Streamlines propose fewer but much longer paths: their total contour length is **6.91 times** the baseline. Longer paths have more opportunity to pass near an annotation and can extend too far. This is not a comparison at fixed total contour length or fixed review effort. Sparse labels cannot determine the correctness of unannotated extensions or estimate image-wide precision.

Curved-gap proposals improved partial proximity coverage but yielded no complete-extent candidates in this run. This negative result is retained. Streamline stopping, loops, weak signal, and branch selection at crossings remain unresolved.

For example, new-field DMSO annotation 40 has 95.17% single-path proximity coverage from proposal 0055 but fails the fixed 10-pixel endpoint gate: one endpoint misses by 11.29 pixels. An additional check of its corresponding cropped span gives only 92.64% reverse coverage, also below 95%. It remains a failure; high one-sided proximity is insufficient for complete recovery or an identity claim.

## Measurement agreement is a separate question

The [local-segment benchmark](LOCAL_SEGMENT_VALIDATION.md) retains automatic fragment coordinates and crops only the reference for like-span measurement comparisons. It found 145 geometrically eligible local comparisons across 107 reference curves in development fields, and 117 across 77 reference curves in new fields. Median absolute relative waviness differences were approximately 0.98% and 0.97%, respectively. Many selected spans are short and nearly straight; multiple fragments can belong to one annotation. The development maximum difference was 13.89%, and expert pair confirmation is pending. These conditional differences are neither automatic tracing accuracy nor evidence of complete-fiber reconstruction.

Endpoint-assisted routing is documented separately in [tracing experiments](TRACING_EXPERIMENTS.md). Supplying manual endpoints makes those methods semiautomatic; their results must not be combined with the automatic counts on this page.

## Reproduction and public artifacts

- [Strict per-field results](../results/reference_study/completeness_summary.csv), [per-field proximity summaries](../results/reference_study/coverage_per_field.csv), [paired descriptive summaries](../results/reference_study/paired_summary.json), and [proposal burden](../results/reference_study/proposal_burden.csv).
- [Study metadata and frozen source hashes](../results/reference_study/study_metadata.json) identify the executed numerical versions. English presentation edits do not imply a new numerical run.
- [Automatic workflow](AUTOMATIC_COMPLETENESS.md) and [manual-reference import](MANUAL_REFERENCE.md) describe the commands and required private image/MAT manifest. Use fresh output directories. Generators, evaluation, and review display remain separate.
- [Publication checks](../results/reference_study/publication_checks.json) record the current regression tests and artifact/language checks. The new-field generator replay reproduced all 255 CD and 141 DMSO proposal geometries using only pixels and automatic fragments.

The repository update publishes source code, English UI/report generators, documentation, and aggregate results. The four raw projection TIFFs, MATLAB files, full reference coordinates, private review exports, correspondence, and historical execution directories remain local. Existing 68-slice results and their downloadable reviewer are retained as a separate original snapshot. Current source and aggregate summaries alone cannot reproduce the private-image experiment without its inputs.

The offline reference reviewer has passed static payload, source-path lookup, CSV-export logic, and JavaScript syntax checks. Interactive browser operation has not been tested. No expert identity review or CD/DMSO biological inference is claimed.

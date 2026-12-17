# Sparse-reference study: aggregate results

These files summarize the December 16, 2026 maximum-projection experiment. Read the [English results report](../../docs/REFERENCE_STUDY_RESULTS.md) before interpreting the numbers.

| File | Contents |
|---|---|
| `completeness_summary.csv` | Strict complete-annotated-extent results for three methods on four fields |
| `coverage_per_field.csv` | Descriptive maximum single-path 5-pixel proximity summaries |
| `coverage_per_split.json` | The same descriptive measure pooled by development/new-field role |
| `paired_summary.json` | Per-annotation paired proximity changes, summarized by field and role |
| `proposal_burden.csv` | Proposal counts and total/median proposed contour length |
| `single_path_coverage_cdf.png` | Descriptive proximity distributions; no accuracy or identity claim |
| `study_metadata.json` | Parameters, executed source hashes, input basenames/hashes, and scope |
| `publication_checks.json` | Checks on the current English repository update |

The strict result is 11/279 annotated extents with geometrically eligible proposals, including ten unambiguous associations supported by nine distinct selected source paths. The two new fields contribute four of 114 extents. All associations await expert confirmation. Single-path proximity is a separate descriptive measure and cannot be read as tracing accuracy. Total streamline proposal length is 6.91 times the original-fragment baseline.

No new raw TIFF/MAT files, full reference coordinates, image previews, private review exports, correspondence, or local execution directories are included here. Existing original-snapshot results elsewhere in this repository are unchanged. Reproduction requires separately obtained image and annotation inputs; see the [workflow](../../docs/AUTOMATIC_COMPLETENESS.md).

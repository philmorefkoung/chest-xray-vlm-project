# BenchMD integration and result provenance

The project brief requests BenchMD's harmonization infrastructure. The current pipeline uses an adapted portion of that infrastructure for label harmonization. It retains the project's cohort assembly and image processing. This document identifies exactly what is reused and distinguishes this later integration from the code used for the published experiments.

## Reused component

[`src/vlm_data.py`](../src/vlm_data.py) delegates label harmonization to [`src/benchmd_harmonization.py`](../src/benchmd_harmonization.py). The latter adapts these parts of BenchMD's CheXpert implementation:

- The 14-label `CHEXPERT_LABELS` dictionary.
- The five-target index sequence `[8, 2, 6, 5, 10]`, yielding Atelectasis, Cardiomegaly, Consolidation, Edema, and Pleural Effusion in that order.
- Missing entries filled with zero and the `np.maximum(labels, 0)` U-zero operation, which maps uncertain `-1` entries to zero.

The local adaptation selects source columns by name, supports explicit dataset aliases, validates the allowed values, preserves row/index order, and returns a five-column `int8` DataFrame with policy counts. An entirely absent source-label row remains a cohort-level exclusion; it is not converted into a disease-negative row. The adapter still requires an edema column and does not manufacture positive or missing-class labels for VinDr.

The runtime therefore executes adapted upstream harmonization logic. It does not execute BenchMD's complete dataset classes, download routines, split selection, or image transforms. Custom key-based joins, official MIMIC splits, retained-image selection, DICOM rendering, and model preprocessing remain in the existing project modules. No separate BenchMD package installation is required. [Component tests](../tests/test_benchmd_harmonization.py) check the reused mapping and the local wrapper behavior.

## Source and attribution

The source is pinned to BenchMD commit `2d1fe92290c65b685ad524b2f3c42306c704e212`:

- [Upstream `src/datasets/chest_xray/chexpert.py`](https://github.com/rajpurkarlab/BenchMD/blob/2d1fe92290c65b685ad524b2f3c42306c704e212/src/datasets/chest_xray/chexpert.py).
- [Verbatim local source snapshot](../third_party/benchmd/upstream/chexpert.py).
- [Upstream MIT license and copyright notice](../third_party/benchmd/LICENSE).
- [Provenance, file hashes, and adaptation scope](../third_party/benchmd/PROVENANCE.json).

The MIT notice applies to the reused BenchMD code. Dataset, pretrained-model, and other upstream terms remain separate.

## Published results and verification status

The published 25 fits were trained with the original custom adapters before this integration. Their source hashes, manifests, checkpoints, predictions, and completion receipts remain the historical record. Updating the repository does not mean those fits originally executed BenchMD code.

**The full-cohort equivalence audit passed all 24 checks.** The three cohort CSV manifests and their combined manifest were byte-identical to the frozen originals: 243,324 MIMIC images, 518 CheXpert images, and 3,000 VinDr images, totaling 246,842 rows. The seed-42 nested 1%, 10%, and 100% training subsets also retained identical ordered patient and image membership. The aggregate evidence is [`results/benchmd_equivalence_audit.json`](../results/benchmd_equivalence_audit.json).

The audit rebuilt manifests from the local source metadata and compared every field and row order with the frozen manifests. It also checked source-metadata hashes, label policy and exclusion counts, patient splits, nested patient subsets, cached-image identities, and linkage to the frozen report-pair manifest. It read VinDr age/sex headers but did not decode image pixels or read report text. Image processing and report deduplication were addressed by the separate checks below.

Two additional checks passed: static comparison preserved 14 existing function/class definitions outside label harmonization and eight downstream processing/training modules; a separate report-text check recomputed the original pair membership, retaining 212,878 training and 1,733 validation pairs with the same membership hash. These checks accompany the manifest comparison in the aggregate record. The report-text check is separate from the metadata-only CLI below. All 57 repository tests also passed, including the component and audit checks.

Together, these checks establish identical experimental inputs and unchanged downstream processing for this integration. The original checkpoints and results are therefore retained without retraining. This conclusion applies to this code change and these cohorts; it does not establish equivalence to every behavior of BenchMD's complete loaders or change the original run history.

## Reproduce the equivalence audit

Keep the frozen pre-integration data artifacts and a copy of the original `vlm_data.py`. From the repository root, use a fresh audit output directory:

```bash
python src/audit_benchmd_equivalence.py --data-root /path/to/raw --frozen-manifest-dir work/full_project/manifests --cached-manifest work/full_project/image_cache/cached_manifest.csv --report-manifest work/full_project/manifests/paired_reports.csv --reference-source /path/to/pre-integration/vlm_data.py --output-dir work/benchmd_equivalence
```

Replace paths with the actual frozen artifacts from the same completed run. `--reference-source` is optional; omitting it skips only the unchanged-function source comparison and records that limitation. Retain the adapter from the pre-integration repository revision for this check; it is project code, not part of the vendored BenchMD snapshot.

The audit does not train models, run inference, or require a GPU. It writes regenerated private manifests and an aggregate-only `audit.json` in the output directory. A matching image count alone is insufficient: inspect the audit's individual comparisons and overall outcome.

The full runner records source fingerprints and refuses to resume an old frozen run after this source change. Do not overwrite those fingerprints or pass off new receipts as the old run. Use fresh work/output directories for new training with the integrated code. The audit is a separate comparison, not a resumed experiment.

If a comparison fails, resolve the difference before applying the old results to the new pipeline. Changed evaluation labels or grouping may permit recomputation from saved predictions; changed evaluation pixels require new inference. Changes to training inputs or checkpoint selection require reassessing the affected fits.

## Data boundary

Raw files, frozen and regenerated manifests, report-pair manifests, cached images, and individual predictions remain private. Only reviewed aggregate counts, comparison outcomes, and hashes may be published. The repository's existing aggregate result tables retain their original provenance.

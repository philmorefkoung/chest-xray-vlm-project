# Audited aggregate results

These tables describe the completed full-cohort coursework run. They contain cohort-level statistics, not patient-level records or predictions. The run used one optimization seed, 42. No experiments were rerun to prepare this publication copy.

| File | Rows | Contents |
|---|---:|---|
| [metrics_summary.csv](metrics_summary.csv) | 112 | Model, labeled fraction, cohort, split, selected epoch, macro AUROC/average precision, and 95% intervals |
| [per_label_metrics_ci.csv](per_label_metrics_ci.csv) | 560 | Five findings for every summary panel, with counts, prevalence, AUROC, average precision, intervals, threshold-based metrics, and Brier score |
| [paired_principal_comparisons.csv](paired_principal_comparisons.csv) | 45 | Paired bootstrap differences between each VLM-based classifier and the validation-selected conventional comparator |
| [publication_audit.json](publication_audit.json) | — | Source/publication hashes, transformations, schema review, and publication boundary |

The tables include both `validate` and `test` rows; filter `split == "test"` for final test results. Paired comparisons contain test results only. Rows are aggregate evaluation panels, not individual patients, studies, or images.

## Evaluation definitions

- **Targets:** Atelectasis, Cardiomegaly, Consolidation, Edema, and Pleural Effusion. Uncertain and unmentioned labels use the saved U-zero policy. Entirely missing source-label rows are excluded.
- **Scoring unit:** retained frontal-image logits are averaged within a study before computing metrics. MIMIC-CXR and CheXpert can have multiple images per study. Each VinDr-CXR test image is treated as one study/image cluster because patient linkage is unavailable.
- **Primary macro:** an unweighted mean across all five findings, defined only when every constituent metric is defined. AUROC needs both positive and negative cases; average precision is undefined here when there are no positive cases. Empty CSV cells retain undefined values; they are not zeros.
- **VinDr supplement:** VinDr has no edema-positive test cases, so its primary five-label macro AUROC and average precision are undefined. `supplemental_macro4_*` uses the same four findings excluding Edema on every cohort. It is a separately reported supplement, not a replacement for the five-label primary metric.
- **Average precision:** fields named `auprc` contain scikit-learn average precision, not trapezoidal integration of the precision-recall curve. Average precision depends on prevalence.
- **Intervals:** `_low` and `_high` are 95% percentile bootstrap bounds from 1,000 resamples, seed 42. MIMIC-CXR and CheXpert resample patient clusters; VinDr resamples image clusters. Only defined replicates contribute to an interval; per-label valid-replicate counts are retained.
- **Threshold-based fields:** precision, recall, specificity, F1, and TP/FP/FN/TN use the prespecified, uncalibrated threshold `logit >= 0`, equivalent to sigmoid probability at least 0.5. Counts are aggregated across the full evaluation panel.
- **Brier score:** the mean squared difference between sigmoid-transformed logits and reference labels. It uses probabilities, not thresholded predictions; these scores were not calibrated.
- **Fractions:** `0.01`, `0.1`, and `1.0` mean 1%, 10%, and 100% of official MIMIC training patients, selected as nested seed-42 subsets. All retained images from those patients are included. Zero-shot rows use `fraction = 0.0` as a display convention, not as a claim that no report supervision was used.

| Test cohort | Retained images | Evaluation studies | Bootstrap clusters |
|---|---:|---:|---:|
| MIMIC-CXR | 3,403 | 3,041 | 289 patients |
| CheXpert | 518 | 500 | 500 patients |
| VinDr-CXR | 3,000 | 3,000 | 3,000 images; distinct patient count unavailable |

## Methods and comparisons

`resnet50`, `densenet121`, `convnext_tiny`, `vit`, and `swin_t` are the five conventional image classifiers. `original_probe` trains a linear classifier on frozen original BiomedCLIP features. `continued_probe` uses frozen features after image/report contrastive continuation; the figure calls this the **adapted probe**. `vlm_lora` fine-tunes visual LoRA and a classifier from original BiomedCLIP, rather than from the continued checkpoint. Zero-shot rows distinguish original versus continued encoders and the primary versus wording-sensitivity prompt sets.

Image classifiers and probes use MIMIC validation study-level five-label macro AUROC for checkpoint selection. Contrastive continuation uses minimum validation InfoNCE. The continued encoder receives the full retained training report-pair pool at every labeled fraction, so low disease-label use does not mean low report-supervision exposure.

In `paired_principal_comparisons.csv`, `delta_vlm_minus_baseline` is the VLM-based model's AUROC minus the conventional comparator's AUROC. The comparator is selected independently at each fraction using MIMIC validation macro AUROC among the five conventional families: ConvNeXt-Tiny at 1%/10%, and DenseNet-121 at 100%. Paired intervals use the same resampled cases for both models. MIMIC/CheXpert include both five-label primary and four-label supplemental differences; VinDr includes only the defined four-label supplement. Intervals are exploratory and unadjusted for multiple comparisons.

## Aggregate figure

![Test label efficiency across three cohorts](../docs/figures/label_efficiency.png)

**Label efficiency on the three test cohorts.** Points show study-level test macro AUROC at 1%, 10%, and 100% of labeled MIMIC training patients; shaded bands show pointwise 95% bootstrap intervals. MIMIC-CXR and CheXpert panels use all five findings. The VinDr-CXR panel is explicitly supplemental and excludes Edema. Dashed and dotted horizontal lines show original and adapted primary-prompt zero-shot point estimates. The image is an exact copy of the revised aggregate manuscript figure and contains no chest radiographs, attribution overlays, or case-level identifiers. Its source is the test rows of `metrics_summary.csv`.

Cross-cohort score differences also reflect reference-label provenance, prevalence, imaging projection, and case mix. Bootstrap intervals quantify evaluation-sample variability, not training-seed variability. The external test images had been evaluated in the earlier coursework pilot; these final external results are not an untouched confirmation set. Selected examples or test rankings did not change the final validation-based comparator choice.

## Source fidelity and hashes

The three original tables come from the frozen full run's `full_results/analysis/` directory. The original `metrics_summary.csv` contained absolute machine paths in `results_file`; the publication copy changes only those cell strings to relative `full_results/.../results.json` provenance paths with forward slashes. Those result JSON files are not bundled here. Every metric/count string, row order, and other byte is preserved. The other two CSV files and the figure are byte-identical copies.

| Publication file | SHA-256 |
|---|---|
| `metrics_summary.csv` | `267245e875543dfcdba0c35fabc0c4441789e9b4fb3afc14334c75ef6c784773` |
| `per_label_metrics_ci.csv` | `accf35b457946909cf4e8d147e2fecdbebb0f88254adae15e49150b9982d7da9` |
| `paired_principal_comparisons.csv` | `92544007e06a312575d6facf301a5b452edf9d68f6c09803590583fba76c32b2` |
| `../docs/figures/label_efficiency.png` | `5b5917fed5889a5253e92f76dbf691649232a57fe665715a74917fe2b13a5a4f` |

Original summary-table SHA-256 before path sanitization: `b7716451a832c9ac6fc2c229110ad59ed8020d58647485bf50b46726ce00d966`. The audit JSON records both source and publication hashes for every included data asset.

The publication boundary excludes patient/study/image identifiers, individual predictions, clinical reports, source radiographs, explanation overlays, dataset manifests/caches, model checkpoints, credentials, and binary manuscripts or presentation decks containing radiographs. The CSV schemas and string fields were inspected, identifier/path/credential patterns were scanned, and the aggregate PNG and its metadata were reviewed before copying.

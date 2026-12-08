# Experimental protocol and reproduction

The published aggregate results come from the completed full-data run, not the earlier partial-data pilot. This document describes that run and the corresponding portable command-line entrypoints.

## Design and completed model matrix

The task is multi-label classification of Atelectasis, Cardiomegaly, Consolidation, Edema, and Pleural Effusion. All supervised training and checkpoint selection use the official MIMIC training and validation partitions. MIMIC test, CheXpert test, and VinDr test supply final evaluation cohorts.

Training fractions select nested groups of MIMIC patients, with subset seed 42. Every retained training image belonging to a selected patient is included. Fractions are not independently sampled image subsets.

| Fraction | Patients | Images |
|---|---:|---:|
| 1% | 632 | 2,489 |
| 10% | 6,317 | 24,174 |
| 100% | 63,169 | 237,962 |

| Result identifier | Meaning | Trained fits |
|---|---|---:|
| `resnet50`, `densenet121`, `convnext_tiny`, `vit`, `swin_t` | ImageNet-initialized ResNet-50, DenseNet-121, ConvNeXt-Tiny, ViT-B/16, and Swin-T; fully fine-tuned at all three fractions | 15 |
| `vlm_lora` | Original BiomedCLIP image-encoder attention LoRA plus a supervised five-output head, at each fraction | 3 |
| `original_probe` | A five-output affine head trained on frozen original BiomedCLIP image features | 3 |
| `continued_probe` | A fresh affine head trained on frozen report-adapted BiomedCLIP image features | 3 |
| Contrastive continuation | One shared image–report adaptation of BiomedCLIP before downstream probes/zero-shot inference | 1 |

This gives **25 fits**. There are also four zero-shot configurations: original/continued encoders, each with primary/alternate prompt wording. The 24 supervised configurations plus four zero-shot configurations, evaluated on four partitions, produce **112 result panels** and **560 per-label result rows**.

“Continued,” “report-adapted,” and “image–report adapted” refer to the same model. “Frozen probe” means the encoder is frozen while fitting the downstream disease classifier. The supervised `vlm_lora` model starts from original BiomedCLIP, not from the continued checkpoint. CheXzero and ConVIRT inform the study's related work but are not separately implemented or evaluated.

## Data and preprocessing

See [Data access](DATA_ACCESS.md) for exact cohort sizes and required files. The adapters select target columns by name, join images and labels by their keys, and preserve official MIMIC partitions. BenchMD supplies target semantics and the U-zero convention; this is a custom audited implementation rather than an unmodified run of its dataset loaders.

All images use RGB conversion, bicubic shortest-edge resize to 224, and a 224-pixel center crop, without augmentation. Normalization follows the respective pretrained model. VinDr decoding handles DICOM rescale/window information and MONOCHROME1 inversion. The uint8 image cache records source identities, geometry, completion, and per-image checksums. Frozen-feature caches additionally identify the model, checkpoint, prompts, and preprocessing configuration.

## Training recipes

| Component | Optimizer and batch | Budget and selection |
|---|---|---|
| Conventional models and supervised visual LoRA | AdamW, learning rate 0.0001, weight decay 0.01, batch 32; unweighted multi-label BCE | Up to 50 epochs, patience 7; highest MIMIC validation study-level macro AUROC |
| Frozen probes | AdamW, learning rate 0.003, weight decay 0.01, batch 256 | Up to 100 epochs, patience 20; highest MIMIC validation study-level macro AUROC |
| Image–report continuation | AdamW, learning rate 0.0001, adapter weight decay 0.01, batch 32; symmetric InfoNCE | 3 epochs; lowest validation contrastive loss |

Optimization seed is 42. Conventional models update their full backbone. Visual LoRA uses rank 8, scale alpha 16, dropout 0, and attention query/key/value and output projections; its base weights remain frozen. The downstream frozen probe has 2,565 trainable parameters. Hyperparameters are shared within each training recipe rather than tuned separately for every architecture.

Continuation updates low-rank adapters in both the image and text encoders and learns the contrastive temperature. For normalized image and report embeddings, the custom objective averages image-to-text and text-to-image cross-entropy over matched pairs. Original encoders remain frozen outside their adapters. The learned temperature is restored with the adapters for downstream inference. The selected checkpoint was epoch 3, so the results do not establish that longer continuation would fail to improve performance.

Continuation uses genuine MIMIC report text, one deterministically selected frontal image per study, and the full training-report corpus at every disease-label budget. Normalized report-text duplicates spanning training/validation are excluded from training; within-training duplicates are removed. This leaves 212,878 training and 1,733 validation study pairs before batches are assembled. Batches contain distinct patients; incomplete/conflicting pairs omitted by the batching policy reduce the contrastive validation count to 1,678. Text is limited to 256 tokens. No disease labels are converted into synthetic reports.

Original BiomedCLIP is loaded from revision `9f341de24bfb00180f1b847274256e9b65a3a32e`; tokenizer/configuration files use text-model revision `d673b8835373c6fa116d6d8006b33d48734e305d`. The loader verifies source file hashes and records checkpoint provenance.

## Zero-shot evaluation

Each finding is scored independently with the learned inverse temperature times the difference between positive- and negative-prompt cosine similarity. There is no softmax that forces the five diseases to compete.

| Wording | Positive | Negative |
|---|---|---|
| Primary | `A chest x-ray showing {finding}.` | `A chest x-ray without {finding}.` |
| Alternate | `There is {finding} on this chest radiograph.` | `There is no {finding} on this chest radiograph.` |

Both wordings were fixed before the full-run evaluation. Their difference is a limited prompt-sensitivity check, not a search for the best prompt. Images and fixed disease prompts are used at inference; patient reports are not required.

Finding names are lowercased when inserted into these templates.

## Metrics and interpretation

Image logits are averaged within a study before scoring. Primary discrimination is strict five-label macro AUROC. Average precision, stored under `auprc` fields, uses scikit-learn's average-precision definition, not trapezoidal integration of the precision–recall curve. Per-label metrics accompany the macro values.

An undefined per-label AUROC/AP makes the strict macro undefined. In particular, the VinDr test cohort has zero positive edema labels. `supplemental_macro4_*` consistently excludes edema in every dataset; it is never silently substituted for the primary five-label metric.

Confidence intervals are percentile intervals from 1,000 resamples, clustered by patient for MIMIC and CheXpert and by image for VinDr, where patient linkage is unavailable. Principal differences use paired resamples of the same evaluation units. Invalid resamples are tracked. The conventional comparator is selected by MIMIC validation AUROC separately at each label budget: ConvNeXt-Tiny at 1%/10%, DenseNet-121 at 100%.

Precision, recall, F1, and specificity use the fixed logit-zero threshold. Brier scores use continuous sigmoid probabilities. These probabilities were not calibrated, and thresholds were not optimized for clinical use. View and available age/sex subgroup results are descriptive. Gradient × input maps measure score sensitivity; they do not establish causal reasoning, validated lesion localization, or clinical plausibility.

## Run the pipeline

Install dependencies and obtain the datasets as described in the [README](../README.md) and [Data access](DATA_ACCESS.md). From the repository root:

```bash
python src/prepare_chexpert_index.py --data-root /path/to/raw/chexpert
python src/verify_local_data.py --data-root /path/to/raw/mimic --output-dir work/download_verification
python src/run_full_project.py --data-root /path/to/raw --download-dir work/download_verification --work-dir work/full_project --output-dir runs/full_results --plan-only
python src/run_full_project.py --data-root /path/to/raw --download-dir work/download_verification --work-dir work/full_project --output-dir runs/full_results
```

`--plan-only` (also `--write-plan`) writes the planned commands without training. `--check-ready-once` checks readiness once without starting fits. The execution command waits for successful verification, then runs one GPU workload at a time. The default Python executable is the environment invoking the runner.

The stages build/audit manifests, verify the complete cohort, decode the image cache, pair reports, extract original features, train original probes and all image models, adapt image/report encoders, extract adapted features, train adapted probes, and finally evaluate all selected models. Analysis and explanation generation follow evaluation. Checkpoint choices are made before the full-run external metrics are computed.

The runner records a plan, hashes, status, and stage logs. After inspecting a failure and confirming the previous child process has exited, resume with the same paths:

```bash
python src/run_full_project.py --data-root /path/to/raw --download-dir work/download_verification --work-dir work/full_project --output-dir runs/full_results --resume
```

Completed stages with matching plan records and expected files are reused, while supported incomplete stages resume. Do not edit source, manifests, or training arguments inside an existing run; use new work/output directories for a changed protocol. Memory-mapped image and feature caches retain per-item progress so extraction need not restart from zero.

For inspecting or rerunning one component, the main entrypoints are:

```bash
python src/vlm_data.py --help
python src/image_cache.py --help
python src/continue_pretrain.py --help
python src/run_experiments.py --help
python src/train_image_models.py --help
python src/analyze_full_results.py --help
```

For example, after the orchestrator has created a verified cached manifest and data audit:

```bash
python src/run_experiments.py extract --manifest work/full_project/image_cache/cached_manifest.csv --audit work/full_project/manifests/data_audit.json --cache work/full_project/features_original --batch-size 128 --workers 4
python src/run_experiments.py probe --manifest work/full_project/image_cache/cached_manifest.csv --audit work/full_project/manifests/data_audit.json --cache work/full_project/features_original --output runs/full_results/vlm_original --epochs 100 --patience 20 --lr 0.003 --seed 42 --subset-seed 42 --bootstrap 1000 --defer-external
```

For adapted features, use a separate feature-cache directory and pass `--checkpoint runs/full_results/contrastive_continuation/best.pt` to `extract`. Probe/evaluation stages read the verified cache provenance. Defer test evaluation until every planned model has been selected; the full orchestrator enforces this order.

An explicitly requested partial-data pilot can use `--allow-partial` in supported individual CLIs and a separate output directory. It is not equivalent to this complete-cohort protocol and must not be presented as the published full run.

## Outputs and reproducibility limits

Local runs retain per-fit `protocol.json`, training histories, selection/checkpoint records, and completion receipts. Evaluation writes result JSON/CSV and image-level predictions with source-manifest hashes. The analysis directory assembles aggregate metrics, paired comparisons, per-label intervals, subgroup tables, trajectories, and prediction audits. Explanations are generated locally because they include restricted source images and identifiers.

Published tables are in [`results/`](../results/). Their [provenance record](../results/publication_audit.json) identifies the completed-run source and any path sanitization; no model has been retrained merely to prepare the repository. The aggregate figure is reproduced from those completed results.

The central finding is improved label efficiency after report adaptation, not a universal advantage over fully fine-tuned classifiers. At 100% labels, the adapted probe loses to the validation-selected DenseNet on MIMIC and VinDr and wins on CheXpert; full-label ConvNeXt has the highest observed test scores among the conventional models. The CheXpert gain over DenseNet is concentrated in consolidation, illustrating why per-finding results matter.

The study uses one optimization seed, fixed budgets, and no architecture-specific hyperparameter search. Some probe fits reached their epoch caps. Evaluation bootstrap intervals do not cover training randomness, and paired comparisons are exploratory and unadjusted for multiplicity. External cohorts were used during earlier exploratory work. Annotation standards, disease prevalence, image projection, and case mix differ across cohorts; subgroup differences alone cannot isolate a cause. Reports can encode expert interpretation, clinical history, comparisons, and additional views, so adaptation is not simply a duplicate of a single frontal image. Its larger unlabeled training corpus and the frozen-probe versus full-fine-tuning distinction both qualify causal claims about the source of improvement.

## Upstream methods

- [BiomedCLIP paper](https://arxiv.org/abs/2303.00915) and [released model](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224).
- [LoRA](https://arxiv.org/abs/2106.09685), [OpenCLIP](https://github.com/mlfoundations/open_clip), and [BenchMD](https://github.com/rajpurkarlab/BenchMD).
- [ConVIRT](https://proceedings.mlr.press/v182/zhang22a.html) and [CheXzero](https://doi.org/10.1038/s41551-022-00936-9) for related image–text learning approaches.
- [Gradient-based attribution analysis](https://arxiv.org/abs/1711.06104) for context on input-sensitivity explanations.

Dataset and upstream model/software terms remain those of their respective providers.

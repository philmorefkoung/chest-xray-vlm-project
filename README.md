# Chest X-ray VLM: label efficiency and external generalization

This course project compares conventional image classifiers with BiomedCLIP for five chest X-ray findings. It asks whether image–report adaptation helps when disease labels are scarce, and whether that benefit carries from MIMIC-CXR to CheXpert and VinDr-CXR.

The completed study contains **25 trained fits**, using nested **1%, 10%, and 100% training-patient subsets**, plus zero-shot and prompt-wording evaluations. The repository contains runnable source, tests, and aggregate results. Patient images, reports, manifests, individual predictions, trained weights, and the image-containing manuscript/presentation are excluded.

## Main findings

Report-adapted BiomedCLIP features were most helpful at small label budgets. At 1% labels, the adapted frozen probe exceeded the conventional model selected on MIMIC validation in all three test cohorts. The advantage narrowed with more labels; at 100%, the selected conventional model performed better on MIMIC and VinDr, while the adapted probe performed better on CheXpert.

| Training patients | Model | MIMIC test AUROC, 5 findings | CheXpert test AUROC, 5 findings | VinDr test AUROC, 4 findings |
|---|---|---:|---:|---:|
| 1% | Report-adapted frozen probe | 0.769 | 0.893 | 0.914 |
| 1% | Validation-selected ConvNeXt-Tiny | 0.710 | 0.825 | 0.835 |
| 10% | Report-adapted frozen probe | 0.781 | 0.904 | 0.925 |
| 10% | Validation-selected ConvNeXt-Tiny | 0.772 | 0.885 | 0.911 |
| 100% | Report-adapted frozen probe | 0.785 | 0.904 | 0.926 |
| 100% | Validation-selected DenseNet-121 | 0.797 | 0.880 | 0.939 |

VinDr has **zero edema-positive test examples**. Its five-finding macro AUROC is undefined; the table explicitly uses the fixed four-finding supplement, excluding edema. These columns should not be read as identical cross-dataset tasks. Among all full-label conventional models, ConvNeXt had the highest observed test AUROC in all three cohorts; that is a posthoc ranking, separate from validation-based comparator selection.

![Label efficiency across the three test cohorts](docs/figures/label_efficiency.png)

See [all aggregate metrics and confidence intervals](results/metrics_summary.csv), [paired comparisons](results/paired_principal_comparisons.csv), [Table 5 subgroup intervals](results/subgroup_ci.csv), and [result definitions and provenance](results/README.md).

## What was implemented

| Approach | Training |
|---|---|
| ResNet-50, DenseNet-121, ConvNeXt-Tiny, ViT-B/16, Swin-T | Full image-model fine-tuning at each label budget: 15 fits |
| Original BiomedCLIP visual LoRA + classifier | Supervised adapter training at each label budget: 3 fits |
| Original BiomedCLIP frozen probe | Train a linear classifier on frozen image features: 3 fits |
| Report-adapted BiomedCLIP frozen probe | Train a new linear classifier after image–report adaptation: 3 fits |
| Image–report continuation | Custom symmetric InfoNCE, learned temperature, and image/text LoRA: 1 fit |

Original and report-adapted BiomedCLIP also receive zero-shot evaluation with two fixed positive/negative prompt wordings. “Frozen” describes the probe-training stage: the report-adapted encoder has already learned from MIMIC image–report pairs.

**BenchMD requirement and implementation.** The project brief asks for BenchMD's harmonization infrastructure. We follow [BenchMD's](https://github.com/rajpurkarlab/BenchMD) five target definitions and U-zero convention through custom adapters in [`src/vlm_data.py`](src/vlm_data.py). They select label columns by name, join images and labels by keys, and retain official MIMIC patient splits. The code does not import BenchMD or invoke its loaders; BenchMD is not a runtime dependency. This substitutes custom adapters for the requested upstream infrastructure while preserving the intended common target definitions. [Data/metric tests](tests/test_data_metrics.py) exercise the named mappings, uncertainty handling, source-label exclusions, and study alignment; they do not establish equivalence to every upstream loader behavior.

## Reproduce the study

The original run used Python 3.13.11, PyTorch 2.10.0/CUDA 12.8, and one RTX 5090 with 32 GB VRAM. See [requirements-recorded.txt](requirements-recorded.txt) for that environment; [requirements.txt](requirements.txt) provides portable package pins. Hardware and numerical kernels can affect repeatability.

```bash
git clone https://github.com/philmorefkoung/chest-xray-vlm-project.git
cd chest-xray-vlm-project
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in PowerShell, then:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Obtain the restricted datasets through their providers and arrange them as described in [Data access](docs/DATA_ACCESS.md). The full run requires a CUDA-capable environment and substantial local storage. To verify your files and inspect the plan before training:

```bash
python src/prepare_chexpert_index.py --data-root /path/to/raw/chexpert
python src/verify_local_data.py --data-root /path/to/raw/mimic --output-dir work/download_verification
python src/run_full_project.py --data-root /path/to/raw --download-dir work/download_verification --work-dir work/full_project --output-dir runs/full_results --plan-only
```

Run the `run_full_project.py` command without `--plan-only` to execute the full pipeline. Replace `/path/to/raw` with your own directory; quote paths containing spaces. The runner verifies the cohort, builds caches, trains and selects checkpoints, then evaluates the fixed models. [Experiment details](docs/EXPERIMENTS.md) describe individual commands, resuming, metrics, and outputs.

The [Table 5 reproduction command](docs/EXPERIMENTS.md#reproduce-table-5-subgroup-intervals) computes the exploratory subgroup intervals from saved predictions on CPU, without retraining or a GPU.

## Repository map

- [`src/`](src/): data adapters, caching, training, evaluation, explanations, and orchestration.
- [`tests/`](tests/): synthetic checks for the implementation; no patient data required.
- [`results/`](results/): aggregate tables from the completed full study, with publication provenance.
- [`docs/`](docs/): dataset preparation and the experimental protocol.
- `work/` and `runs/`: ignored local caches and experiment outputs created when reproducing the study.

## Interpretation and sources

This is an exploratory, retrospective comparison with one training seed and fixed optimization budgets. Report adaptation uses the full training-report corpus even at 1% disease labels, and frozen probes and fully fine-tuned baselines have different capacity to adapt. The external datasets were also used in our earlier exploratory work. Bootstrap intervals measure evaluation-sample uncertainty, not training variability. Differences in reference standards, prevalence, projection, and case mix also affect cross-dataset comparisons.

The project builds on [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224), [OpenCLIP](https://github.com/mlfoundations/open_clip), and [LoRA](https://arxiv.org/abs/2106.09685), with the BenchMD relationship described above. Dataset citations and access terms are linked in [Data access](docs/DATA_ACCESS.md).

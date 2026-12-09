# Data access and local preparation

Datasets are obtained separately from their official providers. This repository does not distribute images, reports, patient/study identifiers, or per-example predictions. Keep raw files and all generated manifests, caches, and explanation images in private local storage.

## Obtain the required releases

| Resource | Files needed for this project | Official access and citation |
|---|---|---|
| MIMIC-CXR-JPG 2.1.0 | Full JPG image tree, official `SHA256SUMS.txt`, and every root `.csv.gz` file listed in it, including split, metadata, and CheXpert labels | [PhysioNet release](https://physionet.org/content/mimic-cxr-jpg/2.1.0/), [dataset DOI](https://doi.org/10.13026/jsn5-t979) |
| MIMIC-CXR 2.1.0 | `mimic-cxr-reports.zip`, containing real study reports | [PhysioNet release](https://physionet.org/content/mimic-cxr/2.1.0/), [dataset paper](https://doi.org/10.1038/s41597-019-0322-0) |
| CheXpert official test set | Test images, study-level `groundtruth.csv`, and an image/view index | [Dataset page](https://stanfordmlgroup.github.io/competitions/chexpert/), [official test labels and image-access link](https://github.com/rajpurkarlab/cheXpert-test-set-labels), [paper](https://arxiv.org/abs/1901.07031) |
| VinDr-CXR 1.0.0 | Official test DICOM files and `annotations/image_labels_test.csv` | [PhysioNet release](https://physionet.org/content/vindr-cxr/1.0.0/), [dataset paper](https://doi.org/10.1038/s41597-022-01498-w) |

The linked PhysioNet releases require credentialing, the specified research training, and a signed data-use agreement. Follow the current access instructions on each release page. CheXpert images are obtained through the provider linked by the official dataset/test-label pages, subject to its access terms. No credentials or download tokens belong in this repository.

The ordinary CheXpert train/validation package does not replace the 500-study official test cohort. Its test reference standard is the majority vote of five radiologists, not the automatically extracted training labels. Use the full PhysioNet VinDr annotation release; a reduced competition label set is not an interchangeable input.

## Expected layout

Choose a local directory outside the checkout, or use an ignored `data/` directory. Pass its absolute path as `--data-root`.

```text
raw/
  mimic/
    files/                         # original nested JPG hierarchy
    SHA256SUMS.txt                  # official JPG-release checksums
    mimic-cxr-2.0.0-split.csv.gz
    mimic-cxr-2.0.0-metadata.csv.gz
    mimic-cxr-2.0.0-chexpert.csv.gz
    <other root .csv.gz files>      # every one listed in SHA256SUMS.txt
    mimic-cxr-reports.zip
  chexpert/
    groundtruth.csv
    test_image_index.csv
    test_labels.csv                # optional consistency cross-check
    CheXpert/
      test/                        # original patient/study/image hierarchy
  vindr/
    annotations/
      image_labels_test.csv
    test/
      <image_id>.dicom
```

The MIMIC CSV filenames retain `2.0.0` even when obtained from the 2.1.0 release. Keep the distributed filenames. CheXpert images under `CheXpert-v1.0/test/` are also supported; VinDr accepts `.dicom` or `.dcm`. Do not rename image identifiers or flatten directory structures.

`test_image_index.csv` has columns `Path` and `Frontal/Lateral`, with one row per CheXpert test image. The completed run used 668 rows: 518 frontal and 150 lateral. The `Path` values identify the supplied test-image hierarchy, and the view comes from the official filename suffix (`_frontal.jpg` or `_lateral.jpg`). Labels are joined separately by study to `groundtruth.csv`; CSV row order is never used for matching. An optional `test_labels.csv` is checked against that join, not used as an alternative reference standard.

After obtaining the test images and `groundtruth.csv`, create the local index:

```bash
python src/prepare_chexpert_index.py --data-root /path/to/raw/chexpert
```

This helper reads the explicit view suffixes and checks study matches. It writes only the local image index, without deriving view from disease labels or changing the supplied images.

## Verify before fitting

```bash
python src/verify_local_data.py --data-root /path/to/raw/mimic --output-dir work/download_verification
python src/run_full_project.py --data-root /path/to/raw --download-dir work/download_verification --work-dir work/full_project --output-dir runs/full_results --check-ready-once
```

The local verifier performs no downloads. It checks the full MIMIC JPG inventory, report archive, root metadata files, and a seeded sample of JPG checksums, and writes `status.json` and `download_validation.json`. Supply the official `SHA256SUMS.txt` and all root `.csv.gz` files it lists, including metadata unused directly by training. The subsequent cohort/cache stages verify retained image–label matches, split separation, and decoding of every retained image. These checks serve different purposes; an inventory count alone is not a pixel-integrity check.

The full-run gate expects the original complete JPG release: 377,110 files totaling 612,235,462,201 bytes. Although training uses frontal images only, retaining just that subset will not satisfy this gate. Budget additional storage for the reports, external data, approximately 37 GB of decoded RGB image cache, feature caches, and checkpoints. Model files are fetched separately from their upstream providers on first use.

## Expected retained cohorts

| Cohort | Images | Studies | Patients or resampling clusters |
|---|---:|---:|---:|
| MIMIC train | 237,962 | 213,357 | 63,169 patients |
| MIMIC validation | 1,959 | 1,733 | 487 patients |
| MIMIC test | 3,403 | 3,041 | 289 patients |
| CheXpert test | 518 | 500 | 500 patients |
| VinDr test | 3,000 | 3,000 | 3,000 image clusters; patient linkage unavailable |

MIMIC keeps AP/PA views in its official partitions; ten otherwise eligible frontal images with an entirely absent label row are excluded. CheXpert keeps frontal images without inferring AP versus PA. VinDr is PA according to its release documentation. Available VinDr `PatientAge` and `PatientSex` header values support descriptive subgroup analysis; missing values are not inferred, and non-year age units are not silently treated as years.

The five targets are Atelectasis, Cardiomegaly, Consolidation, Edema, and Pleural Effusion. The [dataset adapters](../src/vlm_data.py) call an [adapted BenchMD harmonization component](../src/benchmd_harmonization.py) for this target order and U-zero rule. Named source columns, key-based joins, official MIMIC splits, and source-label exclusions remain project code; the full upstream loaders are not executed. MIMIC uncertain and unmentioned label entries are mapped to zero within an existing label row. VinDr's official test set has no edema-positive cases, so five-label macro AUROC/AP is undefined. The evaluation retains this result and separately reports the same fixed four-label supplement across all cohorts.

The published cohorts and results were produced before the BenchMD component was integrated. See [integration and provenance](BENCHMD_INTEGRATION.md) for the pinned source, retained historical artifacts, and separate equivalence audit. The audit regenerates private manifests in a fresh directory; it does not overwrite the manifests used for the completed study.

Generated files may contain restricted identifiers or image pixels even when they are not raw downloads. Keep `work/`, `runs/`, manifests, model outputs, and explanation panels private; the published `results/` directory contains only reviewed aggregate statistics.

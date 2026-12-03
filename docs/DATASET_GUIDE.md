# Dataset Guide

Do not download restricted datasets automatically. Verify data-use terms and authorization before use.

Supported registration categories:

- NIH ChestX-ray14: patient-level multi-label X-ray classification.
- Licensed Kaggle brain tumor MRI dataset: glioma, meningioma, pituitary tumor, and no-tumor classes.
- BraTS: authorized brain tumor segmentation.
- COVID-19 Radiography Dataset: optional supplementary chest research.
- Open-i: images and reports.

Required preparation:

1. Validate file integrity and duplicate hashes.
2. Use patient-level or subject-level identifiers for splitting.
3. Keep test subjects separate from training and validation subjects.
4. Preserve ground-truth annotations for segmentation; never derive masks from class labels.
5. Record license, source, preprocessing, split seed, and exclusion criteria.

## Verified brain MRI candidate

The publicly listed Kaggle "Brain Tumor MRI Dataset" (Masoud Nickparvar, dataset version 2) is suitable for the four-class MRI pipeline:

- Source: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
- License reported by Kaggle: Attribution 4.0 International (CC BY 4.0)
- Verified archive size: 167,848,957 bytes (approximately 160 MB)
- Listed structure: `Training/` and `Testing/`, with `glioma`, `meningioma`, `pituitary`, and `notumor` directories
- Listed counts: 1,400 training and 400 testing images per class
- The dataset description reports no overlap between training and testing, but patient identifiers are not exposed in the published structure.
- Therefore this release must use the supplied train/testing partition if downloaded, and should document that patient-level leakage cannot be independently proven. Reproducible stratification cannot replace missing patient identifiers.

The pipeline maps directories as follows:

| Directory | RadiaSense label |
|---|---|
| `glioma` or `glioma_tumor` | `Glioma` |
| `meningioma` or `meningioma_tumor` | `Meningioma` |
| `pituitary` or `pituitary_tumor` | `Pituitary tumor` |
| `notumor`, `no_tumor`, or `normal` | `No tumor` |

Unknown directory names are rejected rather than silently mislabeled. Data is not downloaded or extracted automatically. Downloading this approximately 160 MB archive requires explicit approval.

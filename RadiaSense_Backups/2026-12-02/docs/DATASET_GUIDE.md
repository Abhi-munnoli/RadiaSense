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

# API Reference

Interactive OpenAPI documentation is available at `/docs`.

Authentication:

- `POST /api/auth/register`
- `POST /api/auth/login`
- `POST /api/auth/logout`
- `GET /api/auth/me`

Core resources:

- Dashboard: `/api/dashboard/summary`, `/api/dashboard/activity`
- Scans: `/api/scans`, `/api/scans/upload`, `/api/scans/{scan_id}`
- Analysis: `/api/analysis/xray/{scan_id}`, `/api/analysis/mri/{scan_id}`, `/api/analysis/{scan_id}/results`
- Segmentation: `/api/segmentation/{scan_id}`, `/api/segmentation/{scan_id}/results`
- Explainability: `/api/explainability/{scan_id}`, `/api/explainability/{scan_id}/heatmap`
- Reports: `/api/reports`, `/api/reports/{scan_id}/generate`, `/api/reports/{report_id}/download`
- Models and datasets: `/api/models`, `/api/datasets`
- Health: `/health`, `/api/system/status`

All resource endpoints require bearer authentication except health and documentation.

## X-ray analysis response

`POST /api/analysis/xray/{scan_id}` returns one prediction per disease label in this order:

1. Atelectasis
2. Cardiomegaly
3. Effusion
4. Infiltration
5. Mass
6. Nodule
7. Pneumonia
8. Pneumothorax
9. Consolidation
10. Edema
11. Emphysema
12. Fibrosis
13. Pleural Thickening
14. Hernia

Each prediction contains `label`, `probability`, `threshold`, and `positive`. `No Finding` is dataset metadata, not a prediction. With no checkpoint, the response remains in demo mode and contains all 14 labels with unavailable probabilities. A legacy or otherwise incompatible X-ray checkpoint returns HTTP 409 instead of silently falling back or loading.

`POST /api/explainability/{scan_id}` uses the compatible 14-output X-ray checkpoint to generate Grad-CAM for its highest-logit class. MRI and demo-mode explainability behavior remain unchanged.

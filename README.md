# RadiaSense
### Explainable AI-Powered Diagnostic Imaging Research Assistant

RadiaSense is a research-oriented medical imaging application for experimenting with AI-assisted analysis of **chest X-ray** and **brain MRI** images. It combines a React web workspace, FastAPI backend, machine-learning inference components, scan-history management, report workflows, and Grad-CAM-based visual explainability.

> **Research-use disclaimer:** RadiaSense is an academic/research prototype, not a medical device. Predictions and visual explanations are experimental and may be inaccurate. Do not use them for diagnosis, treatment, triage, or clinical decisions. All outputs require review by a qualified medical professional. A Grad-CAM overlay indicates model activation; it does not confirm a disease or establish causation.

---

## Contents
- [Project overview](#project-overview)
- [Application screenshots](#application-screenshots)
- [Features](#features)
- [Technology stack](#technology-stack)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Run the application](#run-the-application)
- [Using RadiaSense](#using-radiasense)
- [Models and datasets](#models-and-datasets)
- [Explainability](#explainability)
- [API documentation](#api-documentation)
- [Testing](#testing)
- [Security and data handling](#security-and-data-handling)
- [Known limitations](#known-limitations)
- [Future improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

## Project overview

RadiaSense provides a research workspace to upload imaging studies, route them through modality-specific machine-learning components, review stored scans, generate reports, and inspect visual model-activation overlays.

| Modality | Research task | Model implementation | Status |
|---|---|---|---|
| Chest X-ray | Multi-label prediction across 14 labels | DenseNet121 | Experimental checkpoint and inference pipeline are present |
| Brain MRI | Four-class image classification | ResNet18 | MRI model/training components are implemented; verify that a trained checkpoint has been installed and activated before expecting real MRI inference |

The application supports research experimentation and software demonstrations. It has not been clinically validated.

## Application screenshots

The screenshots below are from the local RadiaSense interface. Counts and report totals are records from the captured development session, not model-performance metrics.

### Dashboard
![RadiaSense dashboard](docs/images/dashboard-overview.webp)

### Recent scan activity and modality distribution
![Recent activity and modality distribution](docs/images/dashboard-activity-and-modality.webp)

### New scan upload
![New scan upload](docs/images/new-scan-upload.webp)

The upload workflow allows modality selection and an optional pseudonymous reference. Do not upload direct patient identifiers.

### Scan history
![Scan history](docs/images/scan-history.webp)

### Reports
![Reports workspace](docs/images/reports.webp)

### Explainability — Grad-CAM
![Grad-CAM explainability result](docs/images/explainability-gradcam.webp)

The captured example displays an X-ray image and its generated DenseNet121 Grad-CAM overlay. The interface notes that the current API returns a combined overlay rather than a separate raw heatmap or structured target-class field.

### User profile
![User profile](docs/images/user-profile.webp)

## Features

- Research dashboard with workspace-level scan and report summaries.
- Imaging upload workflow with modality selection and file validation.
- Experimental DenseNet121 chest X-ray inference with 14 output labels.
- ResNet18-based MRI model and training components for four configured classes.
- Scan history with search, modality/status filtering, and record access.
- Grad-CAM visualization for supported active model architectures.
- Report listing, preview, and PDF-generation workflow where configured.
- Authentication and user profile pages.
- Separate X-ray and MRI model directories/manifests.

Feature availability depends on backend configuration, data, model checkpoint, and database state.

## Technology stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI, Uvicorn |
| Database | SQLite, SQLAlchemy |
| Machine learning | PyTorch, torchvision |
| Image processing | Pillow and project image-processing dependencies |
| Explainability | Grad-CAM for supported model architectures |
| Testing | pytest |
| Development | VS Code, Node.js, npm, Python virtual environment |

## Architecture

```mermaid
flowchart TD
    U[User] --> FE[React and TypeScript frontend]
    FE -->|HTTP API| API[FastAPI backend]
    API --> AUTH[Authentication]
    API --> DB[(SQLite database)]
    API --> IMG[Image validation and preprocessing]
    IMG --> ROUTER[Modality routing]
    ROUTER --> X[X-ray inference: DenseNet121]
    ROUTER --> M[MRI inference: ResNet18]
    X --> G[Grad-CAM explainability]
    M --> G
    X --> R[Analysis and scan records]
    M --> R
    G --> R
    R --> DB
    API --> PDF[Report generation]
    API --> FE
```

## Project structure

Representative structure based on the current project layout; retain any additional files already present in your repository.

```text
RadiaSense/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   └── ml/
│   │       ├── inference.py
│   │       ├── mri_model.py
│   │       └── mri_training.py
│   └── tests/
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.ts
├── docs/
│   └── images/
│       ├── dashboard-overview.webp
│       ├── dashboard-activity-and-modality.webp
│       ├── new-scan-upload.webp
│       ├── scan-history.webp
│       ├── reports.webp
│       ├── explainability-gradcam.webp
│       └── user-profile.webp
├── .env.example
├── .gitignore
└── README.md
```

## Requirements

- Windows 10/11, Linux, or macOS.
- Python 3.11 recommended for the current development environment.
- Node.js and npm.
- Git (optional).
- Disk space for datasets, checkpoints, uploaded images, and generated outputs.

Use the dependency files already present in the repository. Do not create or install a second dependency set blindly.

## Installation

### 1. Open the project

```powershell
git clone <YOUR_REPOSITORY_URL>
cd RadiaSense
```

If the project is already on your computer, open its existing folder in VS Code.

### 2. Create and activate the Python environment

From the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install backend dependencies

```powershell
python -m pip install --upgrade pip
```

If `requirements.txt` is in the project root:

```powershell
python -m pip install -r requirements.txt
```

If the dependency file is located elsewhere, use its actual path.

### 4. Install frontend dependencies

**Important:** the frontend `package.json` is inside `frontend`, not the project root.

```powershell
cd frontend
npm install
cd ..
```

## Run the application

Run the backend and frontend in two separate PowerShell terminals.

### Terminal 1 — Backend

From the project root:

```powershell
cd "A:\glowlogics p3\RadiaSense"
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Wait for the backend startup-complete message.

- API documentation: `http://127.0.0.1:8000/docs`
- Health endpoint, if enabled: `http://127.0.0.1:8000/health`

### Terminal 2 — Frontend

Open a second PowerShell terminal:

```powershell
cd "A:\glowlogics p3\RadiaSense\frontend"
npm run dev
```

Open the local URL printed by Vite. In the current development setup:

`http://localhost:5173`

To create a production build:

```powershell
cd "A:\glowlogics p3\RadiaSense\frontend"
npm run build
```

Do not run `npm run dev` from the project root unless a root-level `package.json` has deliberately been added.

## Using RadiaSense

1. Start the backend and frontend.
2. Sign in with an account configured in the local database.
3. Open **New Scan**.
4. Select the correct modality: Chest X-ray or Brain MRI.
5. Choose an image file supported by the application.
6. If required, enter a pseudonymous reference. Do not enter patient names, phone numbers, addresses, or other direct identifiers.
7. Submit the scan and wait for the backend response.
8. Open **Scan History** to locate the stored scan.
9. Review available analysis results and reports.
10. Open **Explainability**, enter the scan ID, and select **Generate view** if the active model supports Grad-CAM.
11. Treat all outputs as experimental and obtain qualified human review.

Accepted file formats, size limits, account credentials, and report availability depend on the actual application configuration. Demo records do not necessarily represent successful model inference.

## Models and datasets

### Chest X-ray

The X-ray research pipeline uses DenseNet121 with 14 output labels and is associated with the NIH ChestX-ray14 dataset.

Local development data layout:

```text
A:\RadiaSense_Data\
├── datasets\
│   └── xray\
│       ├── labels.csv
│       └── images\
│           └── images-224\
│               └── images-224\
├── models\
│   └── xray\
│       ├── active.json
│       └── <model-checkpoint>.pth
└── outputs\
```

Dataset and checkpoint files are stored outside the application repository and are not included in this README package.

The documented X-ray experiment used a limited training subset and produced modest evaluation results. These are experimental results, not clinical performance evidence. Re-evaluate using a documented, leakage-aware split before publishing metrics.

### Brain MRI

The MRI implementation uses a ResNet18-based architecture with four configured classes:

- Glioma
- Meningioma
- Pituitary tumour
- No tumour

Local development layout:

```text
A:\RadiaSense_Data\
├── datasets\
│   └── mri\
├── models\
│   └── mri\
└── outputs\
    └── mri\
```

The presence of model and training code does not mean a trained MRI checkpoint is installed or active. The MRI dataset must be obtained, inspected, split, trained, evaluated, and explicitly activated before real MRI inference is available.

### Dataset and model governance

- Follow dataset licences and terms of use.
- Keep datasets and model checkpoints outside Git unless redistribution is permitted.
- Record dataset source/version, preprocessing, split strategy, training configuration, and checkpoint hash.
- Avoid patient-level leakage between training, validation, and test sets.
- Do not claim patient-level separation if reliable patient identifiers are unavailable.
- Do not use demo records as evaluation data.
- Do not activate an unverified checkpoint.

## Explainability

The Grad-CAM workflow is intended for supported model architectures:

1. The user provides a scan ID.
2. The backend retrieves the scan and its modality.
3. The corresponding active model is loaded.
4. The image is preprocessed using the model's expected pipeline.
5. Grad-CAM calculates activation information from a supported model layer.
6. The API returns the visualization and associated metadata.
7. The frontend displays the original image beside the model overlay.

**Limitations:** Grad-CAM visualizes model activation/sensitivity; it is not a clinical explanation. Highlighted regions can be misleading or unstable and do not prove pathology. Explainability requires a compatible active model. A successful overlay does not validate the model.

## API documentation

FastAPI provides interactive API documentation at:

`http://127.0.0.1:8000/docs`

The following routes have been used during development; the running Swagger page is the authoritative source for the current route list and request schemas.

| Area | Example route |
|---|---|
| Health | `GET /health` |
| Current user | `GET /api/auth/me` |
| Dashboard summary | `GET /api/dashboard/summary` |
| Dashboard activity | `GET /api/dashboard/activity` |
| Model information | `GET /api/models` |
| Explainability | `POST /api/explainability/{scan_id}` |

Other scan, analysis, history, and report endpoints may be available in the current backend. Check `/docs` rather than relying on an outdated route list.

## Testing

### Backend tests

From the project root with the virtual environment activated:

```powershell
python -m pytest backend/tests -q
```

### Frontend build

```powershell
cd frontend
npm run build
```

A successful frontend build confirms compilation and bundling; it does not prove every API or ML workflow works.

### Manual smoke-test checklist

- [ ] Backend starts without import or database errors.
- [ ] Frontend loads at the Vite URL.
- [ ] Login and current-user display work.
- [ ] Dashboard data loads from the backend.
- [ ] A permitted test image can be uploaded.
- [ ] Scan history displays the stored scan.
- [ ] Analysis runs only when the correct model is configured.
- [ ] Explainability works for a supported active model.
- [ ] Reports can be previewed or generated where configured.
- [ ] MRI inference is not represented as available until a trained checkpoint is activated.

## Security and data handling

- Keep passwords, API keys, and secrets in environment variables or a local `.env` file.
- Never commit `.env`, private patient data, uploaded clinical images, database files, or model checkpoints without authorization.
- Use de-identified images and pseudonymous references for research demonstrations.
- Back up SQLite and model manifests before database or model-management changes.
- Keep X-ray and MRI checkpoints/manifests separate.
- Verify checkpoint architecture, labels, preprocessing, and checksum before activation.
- Configure CORS, authentication, upload validation, and file-size limits before deployment.
- Use HTTPS and secure storage for any deployment involving sensitive data.

## Known limitations

- RadiaSense is a prototype and has not been clinically validated.
- X-ray model performance is experimental and must not be generalized to clinical populations.
- MRI model code exists, but a trained/activated MRI checkpoint must be verified separately.
- Dataset composition, label noise, class imbalance, domain shift, and image-acquisition differences can affect outputs.
- Grad-CAM overlays may be incomplete or misleading.
- Demo-mode dashboard values and seeded records are not evidence of model performance.
- SQLite and a local development server are intended for prototyping, not automatically for production or regulated clinical use.

## Future improvements

- Complete MRI dataset inspection, training, and independent evaluation.
- Add calibration and class-wise performance reporting.
- Support explicit Grad-CAM target selection and separately retrievable heatmap data.
- Record model/version provenance with each analysis and report.
- Strengthen audit logging and role-based access controls.
- Add automated API and end-to-end frontend tests.
- Improve accessibility and responsive layouts.
- Evaluate robustness on external datasets and acquisition settings.
- Complete formal clinical, security, privacy, and regulatory reviews before any clinical use.

## Contributing

1. Create a feature branch.
2. Keep changes focused and document configuration changes.
3. Add or update tests for changed functionality.
4. Run backend tests and the frontend production build.
5. Do not commit datasets, private images, secrets, databases, or model checkpoints.
6. Submit a pull request describing the changes and test results.

## License

Add the licence selected for this repository before public distribution. Verify the licences and usage conditions of all datasets, pretrained weights, libraries, and third-party assets.

<div align="center">

# RadiaSense
### Explainable AI-Powered Diagnostic Imaging Research Assistant

**Explore medical-imaging AI. Inspect model outputs. Understand model activations.**

<p>
  <img src="docs/images/dashboard-overview.webp" alt="RadiaSense research dashboard" width="900">
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React">
  <img src="https://img.shields.io/badge/TypeScript-Frontend-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript">
  <img src="https://img.shields.io/badge/PyTorch-ML-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/SQLite-Database-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite">
</p>

<p>
  <a href="#overview">Overview</a> •
  <a href="#features">Features</a> •
  <a href="#screenshots">Screenshots</a> •
  <a href="#getting-started">Get Started</a> •
  <a href="#models--datasets">Models</a> •
  <a href="#explainability">Explainability</a>
</p>

</div>

> [!WARNING]
> **Research prototype only — not for clinical use.** RadiaSense has not been clinically validated and is not a medical device. Predictions and visual explanations may be inaccurate. They must not be used for diagnosis, treatment, triage, or clinical decisions. All outputs require review by a qualified medical professional. Grad-CAM highlights model activation; it does not confirm disease or establish causation.

---

## <a id="overview"></a>01 · Overview

RadiaSense is a research-oriented medical-imaging application for experimenting with AI-assisted analysis of **chest X-ray** and **brain MRI** images. It brings image upload, modality-specific inference components, scan-history management, report workflows, and Grad-CAM visual explainability into one web workspace.

The application is designed to support academic exploration of machine learning and explainable AI—not to replace radiologists or other healthcare professionals.

| Imaging modality | Research task | Model implementation | Current project status |
|---|---|---|---|
| **Chest X-ray** | Multi-label prediction across 14 labels | DenseNet121 | Experimental checkpoint and inference pipeline are present |
| **Brain MRI** | Four-class image classification | ResNet18 | Model/training components are implemented; a trained and activated checkpoint must be verified before real MRI inference |

## <a id="features"></a>02 · Core capabilities

<table>
<tr>
<td width="50%" valign="top">

### <img src="https://img.shields.io/badge/01-Workspace-0D6E75?style=flat-square" alt="01"> Research dashboard
Workspace overview with scan summaries, modality distribution, and recent activity.

### <img src="https://img.shields.io/badge/02-Imaging-0D6E75?style=flat-square" alt="02"> Scan upload
Upload workflow with modality selection, file validation, and optional pseudonymous reference.

### <img src="https://img.shields.io/badge/03-Models-0D6E75?style=flat-square" alt="03"> AI model workflows
Separate X-ray and MRI inference components, subject to model/checkpoint availability.

</td>
<td width="50%" valign="top">

### <img src="https://img.shields.io/badge/04-History-0D6E75?style=flat-square" alt="04"> Scan history
Search and review stored imaging records with modality and status filters.

### <img src="https://img.shields.io/badge/05-XAI-0D6E75?style=flat-square" alt="05"> Grad-CAM explainability
Visualize model activation overlays for supported active model architectures.

### <img src="https://img.shields.io/badge/06-Reports-0D6E75?style=flat-square" alt="06"> Reports and profile
Report listing/preview workflows and authenticated user profile.

</td>
</tr>
</table>

Feature availability depends on backend configuration, database state, image availability, and the relevant active model checkpoint.

## <a id="screenshots"></a>03 · Application preview

The screenshots below are captured from the local development application. Dashboard totals and report counts represent records in that development session; they are **not model-performance metrics**.

<details open>
<summary><strong>Research dashboard</strong></summary>
<br>
<p align="center">
  <img src="docs/images/dashboard-overview.webp" alt="RadiaSense dashboard overview" width="100%">
</p>
<p align="center"><sub>Workspace overview, scan summaries, recent activity and modality insights.</sub></p>
</details>

<details>
<summary><strong>Recent scan activity and modality distribution</strong></summary>
<br>
<p align="center">
  <img src="docs/images/dashboard-activity-and-modality.webp" alt="Recent scan activity and modality distribution" width="100%">
</p>
</details>

<details>
<summary><strong>New scan upload</strong></summary>
<br>
<p align="center">
  <img src="docs/images/new-scan-upload.webp" alt="New scan upload workflow" width="100%">
</p>
<p align="center"><sub>Select the imaging modality and provide a pseudonymous reference when needed. Do not upload direct patient identifiers.</sub></p>
</details>

<details>
<summary><strong>Scan history</strong></summary>
<br>
<p align="center">
  <img src="docs/images/scan-history.webp" alt="RadiaSense scan history" width="100%">
</p>
</details>

<details>
<summary><strong>Reports workspace</strong></summary>
<br>
<p align="center">
  <img src="docs/images/reports.webp" alt="RadiaSense reports workspace" width="100%">
</p>
</details>

<details open>
<summary><strong>Explainability — Grad-CAM</strong></summary>
<br>
<p align="center">
  <img src="docs/images/explainability-gradcam.webp" alt="Original chest X-ray and generated Grad-CAM overlay" width="100%">
</p>
<p align="center"><sub>Original image alongside a generated activation overlay. The current API response shown in this capture is a combined overlay, not a separately exposed raw heatmap or structured target-class field.</sub></p>
</details>

<details>
<summary><strong>User profile</strong></summary>
<br>
<p align="center">
  <img src="docs/images/user-profile.webp" alt="RadiaSense user profile" width="100%">
</p>
</details>

## 04 · Technology stack

| Component | Technology |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend/API | Python, FastAPI, Uvicorn |
| Database/ORM | SQLite, SQLAlchemy |
| Deep learning | PyTorch, torchvision |
| Image processing | Pillow and project image-processing dependencies |
| Explainability | Grad-CAM for supported architectures |
| Testing | pytest |
| Development | VS Code, Node.js, npm, Python virtual environment |

## 05 · System architecture

```mermaid
flowchart TB
    USER([Research user])
    subgraph CLIENT[Frontend]
      UI[React + TypeScript + Vite]
    end
    subgraph SERVER[FastAPI backend]
      API[REST API]
      AUTH[Authentication]
      VALIDATE[Image validation and preprocessing]
      ROUTER[Modality routing]
      XRAY[Chest X-ray inference<br/>DenseNet121]
      MRI[Brain MRI inference<br/>ResNet18]
      XAI[Grad-CAM visualization]
      REPORT[Report generation]
    end
    DB[(SQLite database)]
    USER --> UI
    UI <-->|HTTP requests| API
    API --> AUTH
    API --> VALIDATE --> ROUTER
    ROUTER --> XRAY
    ROUTER --> MRI
    XRAY --> XAI
    MRI --> XAI
    API --> REPORT
    API <--> DB
    XRAY --> DB
    MRI --> DB
    XAI --> DB
```

## 06 · Repository layout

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

This is a representative structure. Keep additional files already present in your working project.

## <a id="getting-started"></a>07 · Getting started

### Prerequisites

- Windows 10/11, Linux, or macOS
- Python 3.11 recommended for the current development environment
- Node.js and npm
- Git (optional)
- Sufficient disk space for datasets, checkpoints, uploads, and generated outputs

### 1. Open the project

```powershell
git clone <YOUR_REPOSITORY_URL>
cd RadiaSense
```

If the project is already on your computer, open the existing project folder in VS Code.

### 2. Create and activate the Python environment

Run from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation in the current terminal session:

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

If the dependency file is in another directory, use its actual path. Use the dependency files already in your repository.

### 4. Install frontend dependencies

> **Important:** In the current project layout, `package.json` is inside `frontend`, not the project root.

```powershell
cd frontend
npm install
cd ..
```

## 08 · Launch RadiaSense

Start the backend and frontend in **two separate PowerShell terminals**.

<details open>
<summary><strong>Terminal 1 — FastAPI backend</strong></summary>

From the project root:

```powershell
cd "A:\glowlogics p3\RadiaSense"
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Wait for the application startup-complete message.

- API documentation: `http://127.0.0.1:8000/docs`
- Health endpoint, if enabled: `http://127.0.0.1:8000/health`

</details>

<details open>
<summary><strong>Terminal 2 — React/Vite frontend</strong></summary>

Open a second PowerShell terminal:

```powershell
cd "A:\glowlogics p3\RadiaSense\frontend"
npm run dev
```

Open the URL printed by Vite. In the current development environment:

`http://localhost:5173`

To create a production build:

```powershell
npm run build
```

Run the build command from the `frontend` directory. Do not run `npm run dev` from the project root unless a root-level `package.json` has deliberately been added.

</details>

## 09 · Typical workflow

1. Start the backend and frontend.
2. Sign in with an account configured in the local database.
3. Open **New Scan** and select the correct modality.
4. Choose an image file supported by the application.
5. Use a pseudonymous reference if required; never enter direct patient identifiers.
6. Submit the scan and wait for the backend response.
7. Open **Scan History** to locate the stored record.
8. Review available analysis results and reports.
9. Open **Explainability**, enter the scan ID, and choose **Generate view** when the active model supports Grad-CAM.
10. Treat all outputs as experimental and obtain qualified human review.

Accepted file formats, file-size limits, account credentials, and report availability depend on the current application configuration. Demo records do not necessarily represent successful model inference.

## <a id="models--datasets"></a>10 · Models and datasets

### Chest X-ray — DenseNet121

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

### Brain MRI — ResNet18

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

The presence of model and training code does **not** mean a trained MRI checkpoint is installed or active. The MRI dataset must be obtained, inspected, split, trained, evaluated, and explicitly activated before real MRI inference is available.

### Dataset and model governance

- Follow dataset licences and terms of use.
- Keep datasets and model checkpoints outside Git unless redistribution is permitted.
- Record dataset source/version, preprocessing, split strategy, training configuration, and checkpoint hash.
- Avoid patient-level leakage between training, validation, and test sets.
- Do not claim patient-level separation if reliable patient identifiers are unavailable.
- Do not use demo records as evaluation data.
- Do not activate an unverified checkpoint.

## <a id="explainability"></a>11 · Explainability with Grad-CAM

The Grad-CAM workflow is intended for supported model architectures:

1. The user provides a scan ID.
2. The backend retrieves the scan and its modality.
3. The corresponding active model is loaded.
4. The image is preprocessed using the model's expected pipeline.
5. Grad-CAM calculates activation information from a supported model layer.
6. The API returns the visualization and associated metadata.
7. The frontend displays the original image beside the model overlay.

> **Interpretation boundary:** Grad-CAM visualizes model activation/sensitivity; it is not a clinical explanation. Highlighted regions can be misleading or unstable and do not prove pathology. Explainability requires a compatible active model. A successful overlay does not validate the model.

## 12 · API documentation

FastAPI interactive documentation:

`http://127.0.0.1:8000/docs`

The following routes have been used during development. The running Swagger page is the authoritative source for the current route list and request schemas.

| Area | Example route |
|---|---|
| Health | `GET /health` |
| Current user | `GET /api/auth/me` |
| Dashboard summary | `GET /api/dashboard/summary` |
| Dashboard activity | `GET /api/dashboard/activity` |
| Model information | `GET /api/models` |
| Explainability | `POST /api/explainability/{scan_id}` |

Other scan, analysis, history, and report endpoints may be available in the current backend. Check `/docs` rather than relying on an outdated endpoint list.

## 13 · Testing and verification

### Backend tests

From the project root, with the virtual environment activated:

```powershell
python -m pytest backend/tests -q
```

### Frontend production build

```powershell
cd frontend
npm run build
```

A successful frontend build confirms compilation and bundling; it does not prove every API or machine-learning workflow works.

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

## 14 · Security and responsible data handling

- Keep passwords, API keys, and secrets in environment variables or a local `.env` file.
- Never commit `.env`, private patient data, uploaded clinical images, database files, or model checkpoints without authorization.
- Use de-identified images and pseudonymous references for research demonstrations.
- Back up SQLite and model manifests before database or model-management changes.
- Keep X-ray and MRI checkpoints/manifests separate.
- Verify checkpoint architecture, labels, preprocessing, and checksum before activation.
- Configure CORS, authentication, upload validation, and file-size limits before deployment.
- Use HTTPS and secure storage for any deployment involving sensitive data.

## 15 · Known limitations

- RadiaSense is a prototype and has not been clinically validated.
- X-ray model performance is experimental and must not be generalized to clinical populations.
- MRI model code exists, but a trained/activated MRI checkpoint must be verified separately.
- Dataset composition, label noise, class imbalance, domain shift, and image-acquisition differences can affect outputs.
- Grad-CAM overlays may be incomplete or misleading.
- Demo-mode dashboard values and seeded records are not evidence of model performance.
- SQLite and a local development server are intended for prototyping, not automatically for production or regulated clinical use.

## 16 · Roadmap

- [ ] Complete MRI dataset inspection, training, and independent evaluation.
- [ ] Add calibration and class-wise performance reporting.
- [ ] Support explicit Grad-CAM target selection and separately retrievable heatmap data.
- [ ] Record model/version provenance with each analysis and report.
- [ ] Strengthen audit logging and role-based access controls.
- [ ] Add automated API and end-to-end frontend tests.
- [ ] Improve accessibility and responsive layouts.
- [ ] Evaluate robustness on external datasets and acquisition settings.
- [ ] Complete formal clinical, security, privacy, and regulatory reviews before any clinical use.

## 17 · Contributing

1. Create a feature branch.
2. Keep changes focused and document configuration changes.
3. Add or update tests for changed functionality.
4. Run backend tests and the frontend production build.
5. Do not commit datasets, private images, secrets, databases, or model checkpoints.
6. Submit a pull request describing the changes and test results.

## 18 · License

Add the licence selected for this repository before public distribution. Verify the licences and usage conditions of all datasets, pretrained weights, libraries, and third-party assets.

---

<div align="center">

**RadiaSense · Imaging Intelligence for Research**

*Built for experimentation in medical imaging AI and explainability.*

</div>

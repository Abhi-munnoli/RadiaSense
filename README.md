# 🏥 RadiaSense
### ✨ Explainable AI-Powered Diagnostic Imaging Assistant
**Intelligent Chest X-Ray & Brain MRI Analysis | Deep Learning | Explainable AI**

<p align="center">
  <img src="https://img.shields.io/badge/AI-Medical%20Imaging-142B4A?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/React-TypeScript-61DAFB?style=for-the-badge&logo=react" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch" />
</p>

---

## 🌟 About RadiaSense

**RadiaSense** is an AI-powered medical imaging research platform designed to support the analysis of chest X-rays and brain MRI scans.

It integrates deep learning, medical image processing, and Explainable AI into a unified application, providing an interface for image uploads, modality-specific analysis, visual explanations, scan management, and PDF report generation.

Our goal is to make medical imaging research workflows more accessible, structured, and explainable.

> 🧬 **AI-Assisted Imaging. Explainable Results. Human-Centered Research.**

<details>
<summary><strong>🎯 Project Objectives</strong></summary>

- Develop an integrated X-ray and MRI analysis platform.
- Apply deep learning to medical image classification.
- Support Grad-CAM-based visual explanations.
- Provide secure image upload and scan management.
- Maintain independent AI models for each imaging modality.
- Generate structured PDF analysis reports.

</details>

---

## 🚀 Key Features

| Feature | Description |
|---|---|
| 🩻 Chest X-Ray AI | DenseNet121-based 14-label classification |
| 🧠 Brain MRI AI | Independent ResNet18-based four-class classification |
| 🔬 Explainable AI | Grad-CAM visualization for supported models |
| 📤 Smart Upload | PNG, JPG, JPEG and DICOM support |
| 🔐 Secure Access | Authenticated application workflows |
| 📊 Analytics Dashboard | Scan statistics and activity |
| 📁 Scan History | Persistent SQLite-backed records |
| 📄 PDF Reports | Structured analysis report generation |
| ⚙️ Model Management | Independent checkpoint validation |
| 📱 Responsive UI | Modern React-based interface |

---

## 🧠 AI-Powered Imaging Modules

### 🩻 01 — Chest X-Ray Analysis

<details>
<summary><strong>Explore X-Ray classification details</strong></summary>

**Model:** DenseNet121

**Framework:** PyTorch

**Dataset:** NIH ChestX-ray14

**14 Classification Labels:**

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

</details>

### 🧠 02 — Brain MRI Analysis

<details>
<summary><strong>Explore MRI classification details</strong></summary>

**Model:** ResNet18

**Framework:** PyTorch

**Dataset candidate:** Brain Tumor MRI Dataset

**Four Classification Labels:**

- Glioma
- Meningioma
- Pituitary tumor
- No tumor

MRI has an independent model architecture, preprocessing pipeline, and checkpoint activation mechanism.

</details>

---

## 🖥️ Technology Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,react,typescript,vite,fastapi,pytorch,sqlite,git,vscode" />
</p>

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI |
| AI / ML | PyTorch, Torchvision |
| Image Processing | Pillow, NumPy, pydicom |
| Database | SQLite, SQLAlchemy |
| Authentication | JWT |
| Explainability | Grad-CAM |
| Development | VS Code, Git, PowerShell |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["🏥 RadiaSense Frontend"] --> B["FastAPI Backend"]
    B --> C["Authentication & Image Processing"]
    C --> D{"Imaging Modality"}
    D --> E["🩻 Chest X-Ray"]
    D --> F["🧠 Brain MRI"]
    E --> G["DenseNet121"]
    F --> H["ResNet18"]
    G --> I["Analysis Results"]
    H --> I
    I --> J["Explainability"]
    I --> K["PDF Reports"]
    I --> L["SQLite Database"]
```

### Independent AI Model Management

| Model | Architecture | Checkpoint Directory |
|---|---|---|
| X-Ray | DenseNet121 | `models/xray/` |
| MRI | ResNet18 | `models/mri/` |

Each model has independent checkpoint validation and activation using SHA-256 verification.

---

## 📂 Project Structure

```text
RadiaSense/
│
├── 📁 backend/
│   ├── 📁 app/
│   │   ├── 📁 core/
│   │   ├── 📁 ml/
│   │   │   ├── inference.py
│   │   │   ├── training.py
│   │   │   ├── xray_model.py
│   │   │   ├── mri_model.py
│   │   │   └── mri_training.py
│   │   ├── 📁 services/
│   │   ├── main.py
│   │   └── database.py
│   └── 📁 tests/
│
├── 📁 frontend/
│   ├── 📁 src/
│   ├── 📁 public/
│   └── package.json
│
├── 📁 scripts/
│   ├── setup.ps1
│   ├── run.ps1
│   └── train.ps1
│
├── 📁 docs/
│   ├── ARCHITECTURE.md
│   ├── DATASET_GUIDE.md
│   ├── MODEL_TRAINING.md
│   ├── API_REFERENCE.md
│   └── IMPLEMENTATION_SCOPE.md
│
├── .env.example
├── docker-compose.yml
└── README.md
```

---

## ⚡ Installation & Setup

### 📋 Prerequisites

- Python 3.11
- Node.js 20+
- npm
- Git
- Visual Studio Code

### 1️⃣ Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RadiaSense
```

### 2️⃣ Install dependencies

```powershell
PowerShell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

### 3️⃣ Configure environment

```powershell
Copy-Item .env.example .env -Force
```

Configure your local paths and secure application secrets in `.env`.

---

## ▶️ Run RadiaSense

### Option A — Automatic startup

```powershell
PowerShell -ExecutionPolicy Bypass -File .\scripts\run.ps1
```

### Option B — Manual startup

**Terminal 1 — Backend**

```powershell
& .\.venv\Scripts\Activate.ps1

uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — Frontend**

```powershell
cd frontend
npm run dev
```

### 🌐 Access the application

| Service | Address |
|---|---|
| 🏥 RadiaSense | http://localhost:5173 |
| ⚙️ Backend API | http://127.0.0.1:8000 |
| 📘 Swagger Documentation | http://127.0.0.1:8000/docs |

**Default local development account (if initialized by setup):**

- Email: `admin@radiasense.example`
- Password: `Admin123!`

Change or remove default credentials before shared deployment.

---

## 📚 Dataset Configuration

Datasets are managed locally and are not automatically downloaded.

### 🩻 Chest X-Ray Dataset

**NIH ChestX-ray14**

Expected directory:

```text
A:\RadiaSense_Data\datasets\xray\
├── labels.csv
└── images\
    └── images-224\
        └── images-224\
```

### 🧠 Brain MRI Dataset

**Brain Tumor MRI Dataset — Masoud Nickparvar**

🔗 [View Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

- Reported images: 7,200
- Reported license: CC BY 4.0
- Classes: Glioma, Meningioma, Pituitary, No Tumor

Expected destination:

```text
A:\RadiaSense_Data\datasets\mri\
```

The published dataset does not provide patient identifiers in its folder structure. Patient-level separation cannot therefore be independently verified. Preserve the published testing set and avoid using it for model selection.

---

## 🤖 Model Training

### 🩻 X-Ray Training

```powershell
PowerShell -ExecutionPolicy Bypass -File .\scripts\train.ps1 `
  -Dataset "A:\RadiaSense_Data\datasets\xray" `
  -Epochs 2 `
  -BatchSize 4 `
  -TrainSamples 5000 `
  -ValidationSamples 500 `
  -CalibrationSamples 500
```

Optional local ImageNet weights can be supplied using `-ImagenetWeights` when they pass the configured checksum verification.

X-ray inference uses only the explicitly activated checkpoint in:

```text
A:\RadiaSense_Data\models\xray\active.json
```

### 🧠 MRI Training

After dataset preparation and validation:

```powershell
& .\.venv\Scripts\Activate.ps1

& .\.venv\Scripts\python.exe -m backend.app.ml.mri_training `
  --dataset "A:\RadiaSense_Data\datasets\mri" `
  --model-dir "A:\RadiaSense_Data\models\mri" `
  --output-dir "A:\RadiaSense_Data\outputs\mri" `
  --epochs 10 `
  --batch-size 16 `
  --learning-rate 0.0001 `
  --seed 42
```

**Important:** Training creates timestamped checkpoints and evaluation history. It does not automatically activate a checkpoint.

Review model validation results before activating an MRI checkpoint.

---

## 🔌 API Documentation

RadiaSense uses FastAPI to provide application endpoints.

Access the interactive API documentation:

**Swagger UI:** http://127.0.0.1:8000/docs

The backend supports authenticated uploads, analysis, scan history, reporting, and explainability workflows.

---

## 🧪 Testing & Verification

### Backend tests

```powershell
& .\.venv\Scripts\Activate.ps1

python -m pytest backend/tests -q
```

### Frontend production build

```powershell
cd frontend
npm run build
```

---

## 🔐 Research Safety & Limitations

> ⚠️ **Important Medical Disclaimer**
>
> RadiaSense is an academic research prototype. It is not a clinically validated diagnostic system and must not be used to make medical decisions.

- All model predictions require qualified human review.
- Demo mode does not fabricate probabilities or medical findings.
- X-ray and MRI require separate trained and activated checkpoints.
- Grad-CAM is an experimental visualization, not proof of disease.
- Segmentation is unavailable without a compatible trained segmentation model.
- No clinical performance or accuracy claims are made without independent evaluation.

---

## 🔮 Future Enhancements

- 🔬 Advanced medical image segmentation.
- 🧠 Improved explainability and visualization.
- 📈 Model calibration and uncertainty estimation.
- 🏥 Evaluation using independent clinical datasets.
- 📊 Advanced research analytics.
- 🩻 Enhanced DICOM visualization.
- 🔗 Expanded healthcare workflow integration.

---

## 👨‍💻 Project Information

| Field | Details |
|---|---|
| Project Name | RadiaSense |
| Project Title | Explainable AI-Powered Diagnostic Imaging Assistant for X-Ray and MRI Analysis |
| Domain | Artificial Intelligence & Medical Imaging |
| Frontend | React + TypeScript |
| Backend | Python + FastAPI |
| Database | SQLite |
| Deep Learning | PyTorch |
| Project Type | Academic Research Prototype |

---

<p align="center">

## 🏥 RADIASENSE

### Making Medical Imaging Research More Explainable.

**AI-Powered Research • Responsible Innovation • Human-Centered Review**

⭐ If you find this project interesting, consider giving the repository a star!

</p>

# RadiaSense

RadiaSense is an explainable medical-imaging research application for chest X-ray and brain MRI workflows. It provides authenticated uploads, SQLite-backed scan history, modality-specific analysis adapters, Grad-CAM placeholders, segmentation status, evidence-linked PDF reports, and dataset/model administration.

> This is a research prototype. It does not provide a diagnosis or treatment recommendation. Every trained-model result requires qualified human review. Demo mode never invents probabilities or medical findings.

## Requirements

- Windows 10/11 or Linux
- Python 3.11 recommended
- Node.js 20+
- Python 3.11 and CPU PyTorch 2.5.1 for X-ray model training

## Windows installation

```powershell
cd "A:\glowlogics p3\RadiaSense"
PowerShell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
Copy-Item .env.example .env -Force
```

## Start the application

```powershell
PowerShell -ExecutionPolicy Bypass -File .\scripts\run.ps1
```

Open `http://localhost:5173`. The initial local account is:

- Email: `admin@radiasense.example`
- Password: `Admin123!`

Change or remove this account before any shared deployment.

Manual startup:

```powershell
& .\.venv\Scripts\Activate.ps1
uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000

# In a second terminal
cd frontend
npm run dev
```

API documentation: `http://127.0.0.1:8000/docs`

## Docker

```powershell
docker compose up --build
```

Frontend: `http://localhost:5173`

## Dataset preparation

Datasets are not downloaded automatically. Obtain datasets only under their licenses and place them locally:

- NIH ChestX-ray14
- Appropriate licensed brain MRI tumor dataset
- BraTS for segmentation when access is authorized
- COVID-19 Radiography Dataset
- Open-i Chest X-ray Collection

Use the Dataset Management screen or:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/datasets/validate" -Headers @{Authorization="Bearer $token"} -Body '{"name":"My Dataset","path":"D:\\datasets\\xray"}' -ContentType "application/json"
```

Training entry point:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\scripts\train.ps1 `
  -Dataset A:\RadiaSense_Data\datasets\xray `
  -Epochs 2 -BatchSize 4 -TrainSamples 5000 `
  -ValidationSamples 500 -CalibrationSamples 500
```

Training uses DenseNet121 on CPU with 14 ordered NIH disease outputs. Prepare a local `labels.csv` and patient-level train/validation/calibration/test partitions first; datasets and pretrained weights are never downloaded automatically. An optional local ImageNet DenseNet121 weight file is accepted only when its checksum matches the official torchvision weight hash prefix:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\scripts\train.ps1 `
  -Dataset A:\RadiaSense_Data\datasets\xray `
  -Epochs 2 -BatchSize 4 -TrainSamples 5000 `
  -ValidationSamples 500 -CalibrationSamples 500 `
  -ImagenetWeights "D:\weights\densenet121-a639ec97.pth"
```

Training saves timestamped X-ray checkpoints beneath the configured `MODEL_DIR\xray` and refuses to overwrite an existing checkpoint. X-ray inference uses only the checkpoint named in `MODEL_DIR\xray\active.json`; it will not automatically select a checkpoint based on modification time. See the [training guide](docs/MODEL_TRAINING.md) for manifest format, activation instructions, and options. No trained checkpoint is included.

### Brain MRI

The MRI pipeline uses a separate ResNet18 classifier for `Glioma`, `Meningioma`, `Pituitary tumor`, and `No tumor`. It does not reuse X-ray weights. A suitable publicly listed candidate is the Kaggle Brain Tumor MRI Dataset (Masoud Nickparvar, 7,200 images, approximately 160 MB, CC BY 4.0). It is not downloaded automatically. Patient identifiers are not present in the published structure, so this limitation must be recorded and the supplied reproducible partition used.

Place an approved local dataset at `A:\RadiaSense_Data\datasets\mri`, then train explicitly:

```powershell
& .\.venv\Scripts\Activate.ps1
& .\.venv\Scripts\python.exe -m backend.app.ml.mri_training `
  --dataset "A:\RadiaSense_Data\datasets\mri" `
  --model-dir "A:\RadiaSense_Data\models\mri" `
  --output-dir "A:\RadiaSense_Data\outputs\mri" `
  --epochs 10 --batch-size 16 --learning-rate 0.0001 --seed 42
```

Training creates timestamped checkpoints and JSON history only; it does not activate them. Activate one only after validation:

```powershell
$Checkpoint = "A:\RadiaSense_Data\models\mri\<checkpoint>.pth"
$Active = @{
  checkpoint = Split-Path $Checkpoint -Leaf
  sha256 = (Get-FileHash $Checkpoint -Algorithm SHA256).Hash.ToLowerInvariant()
}
$Active | ConvertTo-Json | Set-Content "A:\RadiaSense_Data\models\mri\active.json" -Encoding utf8
```

## Tests

```powershell
& .\.venv\Scripts\Activate.ps1
python -m pytest backend/tests -q
```

Frontend build:

```powershell
cd frontend
npm run build
```

## Model and evaluation status

- No pretrained medical checkpoint is supplied.
- Demo mode returns supported label names but no probabilities.
- X-ray DenseNet121 inference and Grad-CAM run only for a compatible checkpoint explicitly activated by its SHA-256 manifest.
- MRI uses a separate ResNet18 adapter and requires a separately activated `MODEL_DIR\mri\active.json` checkpoint; it never inherits or probes X-ray checkpoints.
- Segmentation remains unavailable without a trained segmentation model.
- No real model metrics are fabricated.
- Experimental targets in the specification (Dice >95%, BLEU-4 >0.41) are targets only; actual results must be produced from reproducible evaluations.

See [architecture](docs/ARCHITECTURE.md), [dataset guide](docs/DATASET_GUIDE.md), [training guide](docs/MODEL_TRAINING.md), [API reference](docs/API_REFERENCE.md), and [implementation scope](docs/IMPLEMENTATION_SCOPE.md).

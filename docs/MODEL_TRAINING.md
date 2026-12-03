# Model Training

The X-ray pipeline uses DenseNet121 on CPU, with one logit for each of the 14 NIH disease labels below in the stated order. It uses `BCEWithLogitsLoss` with training-split-only per-label positive weights. By default the network starts with random initialization. You may supply a local official torchvision DenseNet121 ImageNet weight file; the loader verifies its published SHA-256 prefix, loads it with `weights_only=True`, and copies only the feature layers. It never downloads weights. Training is a separate explicit command and does not modify the SQLite database.

## Manifest format

The CSV requires `image_path`, `patient_id`, and `split`, followed by the 14 ordered binary disease columns and a separate binary `No Finding` column:

```csv
image_path,patient_id,split,Atelectasis,Cardiomegaly,Effusion,Infiltration,Mass,Nodule,Pneumonia,Pneumothorax,Consolidation,Edema,Emphysema,Fibrosis,Pleural Thickening,Hernia,No Finding
images/example.png,patient-001,train,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1
images/validation.png,patient-002,val,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0
```

`No Finding` is not a model output; its value must be 0 whenever a disease label is positive. Labels must be binary `0`/`1`. Paths are relative to the dataset root, and all images belonging to a patient must be in the same split. Use `train` and `val` (or `validation`); optional `test` rows are checked for leakage and never used in training or validation.

Label order: Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural Thickening, Hernia.

## Evaluation and checkpoints

For each label, training computes `pos_weight = clip(negative_count / positive_count, 1, 10)` from the selected training records only. A label with no training positives gets weight `1`; weights are never reduced below `1` and are capped at `10` to limit the effect of sparse labels. This vector is used by `BCEWithLogitsLoss` for training and validation loss.

Validation reports include per-class ROC-AUC, average precision, precision, recall/sensitivity, F1, specificity, accuracy, TP/FP/TN/FN, and positive support. ROC-AUC is undefined when there is no positive or no negative validation case; average precision is undefined when there are no positives. Precision, recall, F1, or specificity is `null` when its denominator is zero. Macro averages include only defined values.

The evaluation reports both the default threshold (`0.5`) and per-label thresholds selected by maximizing F1 on validation probabilities. Candidate cutoffs are observed probabilities plus `0.5`; ties prefer the cutoff nearest to `0.5`, then the higher cutoff. If validation has no positive cases for a label, its selected threshold remains `0.5` and the report marks it as not selected. These validation-derived thresholds may overfit small validation subsets and are preliminary research measurements, not clinical validation. Timestamped `thresholds_*.json` and `thresholds_*.csv` files record the method, validation sample count, thresholds, metrics, and confusion counts.

Each checkpoint stores the exact label order, output count, format version, CPU device, class weights, pretraining provenance, and per-label thresholds. The inference adapter strictly checks the label order, thresholds, format, model name, modality, and classifier state shape. Legacy 10-output checkpoints are rejected with an explicit incompatibility error; they are never loaded as 14-output models.

X-ray inference does not choose a checkpoint by file timestamp. To activate a trained checkpoint, place it in `MODEL_DIR\xray`, calculate its SHA-256, and write `MODEL_DIR\xray\active.json`:

```powershell
$ModelDir = "A:\RadiaSense_Data\models"
$Checkpoint = Join-Path $ModelDir "xray\densenet121_best_<timestamp>.pth"
$Manifest = Join-Path $ModelDir "xray\active.json"
if (Test-Path $Manifest) {
  Copy-Item $Manifest "$Manifest.bak-$(Get-Date -Format yyyyMMddHHmmss)"
}
$Active = @{
  checkpoint = Split-Path $Checkpoint -Leaf
  sha256 = (Get-FileHash $Checkpoint -Algorithm SHA256).Hash.ToLowerInvariant()
}
$Active | ConvertTo-Json | Set-Content -LiteralPath $Manifest -Encoding utf8
```

The manifest checkpoint filename must refer to a `.pt` or `.pth` file in that same X-ray directory. If no manifest exists, inference stays in demo mode. A missing, malformed, incompatible, or hash-mismatched active checkpoint fails explicitly. MRI checkpoint selection and behavior are unchanged.

Preprocessing is shared between training and inference: grayscale conversion, 224x224 resize, three-channel replication, and ImageNet normalization. Grad-CAM targets one of the 14 output logits (the highest logit by default). It is only generated when a compatible checkpoint exists and is a research visualization, not a clinical explanation.

## Run

Defaults are configured in `.env`: dataset, checkpoint, log, and metric storage are on the A: drive; batch size is 4; epochs default to 1. Training remains opt-in:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\scripts\train.ps1 -Epochs 10 -BatchSize 4
```

Training uses `num_workers=0`, does not pin or cache the dataset, and streams batches from disk. Logs and metrics use the configured training output directory; checkpoints are saved under `MODEL_DIR\xray` with unique timestamped names. Existing checkpoints are not overwritten. No model is considered trained until training and validation complete successfully and the metrics file is written.

For the original bounded training mode, optional `--train-samples` and `--validation-samples` choose deterministic image subsets only from their respective manifest splits. `--seed` controls subset selection, initialization, and training order, and `--learning-rate` sets the optimizer rate. Omitting either subset option preserves full-split training. For example:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\scripts\train.ps1 `
  -Dataset A:\RadiaSense_Data\datasets\xray `
  -Epochs 3 -BatchSize 4 -TrainSamples 2000 -ValidationSamples 500 `
  -LearningRate 0.0001 -Seed 42
```

`-ImagenetWeights` optionally specifies a local copy of torchvision's official `DenseNet121_Weights.IMAGENET1K_V1` file (`densenet121-a639ec97.pth`). The expected SHA-256 prefix is checked before loading; an arbitrary `.h5` file or an unverified state dictionary is rejected. For example, the official file can be obtained separately and verified with:

```powershell
Get-FileHash "D:\weights\densenet121-a639ec97.pth" -Algorithm SHA256
```

Do not treat an unverified or differently trained checkpoint as ImageNet initialization.

### Patient-separated research experiment

Supplying `--calibration-samples` enables the research workflow. It selects complete patient groups from the existing train and validation splits, with separate model-validation and calibration patients. Test rows are ignored during partitioning and model selection. The best epoch is selected by minimum training-weighted model-validation BCE loss; calibration data is not used for training or epoch selection.

Calibration maximizes per-label F1 only when there are at least 10 positive and 10 negative calibration cases. Candidate thresholds are constrained to `[0.1, 0.9]`; lower-support classes keep `0.5`. After the calibrated checkpoint and metrics are saved, `--evaluate-test` loads the official test split and performs one streamed evaluation pass with the frozen thresholds. Test metrics are never used to update the model or thresholds.

The workflow writes timestamped best checkpoints, calibration JSON/CSV, training metrics, and (when requested) official-test JSON/CSV reports. Test reports include the frozen checkpoint SHA-256, per-class confusion counts and metrics, plus macro and micro averages. All results remain preliminary research results, not clinical validation.

Example bounded invocation:

```powershell
.\.venv\Scripts\python.exe -m backend.app.ml.training `
  --dataset A:\RadiaSense_Data\datasets\xray `
  --epochs 2 --batch-size 4 --train-samples 5000 `
  --validation-samples 500 --calibration-samples 500 `
  --learning-rate 0.0001 --seed 42 --evaluate-test
```

## MRI training and activation

MRI uses a separate CPU-only ResNet18 classifier with RGB 224x224 preprocessing and ImageNet normalization metadata. It does not reuse X-ray DenseNet121 weights or checkpoints.

The MRI dataset may use the published Kaggle-style directory layout:

```text
Training/
  glioma/
  meningioma/
  pituitary/
  notumor/
Testing/
  glioma/
  meningioma/
  pituitary/
  notumor/
```

Or it may use `labels.csv` with `image_path,label,split` and explicit class mappings. Unknown class names are rejected. The training split and validation/test split are separated; patient-level identifiers are unavailable for the published candidate dataset, so patient-level leakage can only be checked when identifiers are supplied.

Run training explicitly:

```powershell
& .\.venv\Scripts\Activate.ps1
& .\.venv\Scripts\python.exe -m backend.app.ml.mri_training `
  --dataset "A:\RadiaSense_Data\datasets\mri" `
  --model-dir "A:\RadiaSense_Data\models\mri" `
  --output-dir "A:\RadiaSense_Data\outputs\mri" `
  --epochs 10 --batch-size 16 --learning-rate 0.0001 --seed 42
```

Training writes a timestamped `.pth` checkpoint and timestamped JSON history under the separate MRI directories. It does not activate the checkpoint. Validation reports include accuracy, per-class precision/recall/F1/support, confusion matrix, and macro ROC-AUC where each class has both positive and negative validation cases.

Activate an MRI checkpoint only after reviewing the checkpoint and metrics:

```powershell
$Checkpoint = "A:\RadiaSense_Data\models\mri\resnet18-mri-<timestamp>.pth"
$Manifest = "A:\RadiaSense_Data\models\mri\active.json"
$Active = @{
  checkpoint = Split-Path $Checkpoint -Leaf
  sha256 = (Get-FileHash $Checkpoint -Algorithm SHA256).Hash.ToLowerInvariant()
}
$Active | ConvertTo-Json | Set-Content -LiteralPath $Manifest -Encoding utf8
```

Inference requires `active.json`, verifies the filename, directory containment, SHA-256, ResNet18 metadata, label order, preprocessing metadata, and strict state dictionary loading. Missing or invalid activation remains demo mode or an explicit compatibility error. MRI and X-ray manifests are independent.

# Implementation Scope

Implemented:

- FastAPI and SQLite application
- Authentication, protected routes, role fields, and audit records
- Image/DICOM validation and preprocessing
- Scan storage and history
- X-ray/MRI modality routing
- Demo-safe analysis adapter and strict 14-label X-ray checkpoint inference
- 14-label X-ray DenseNet121 CPU training/inference pipeline and checkpoint validation
- X-ray Grad-CAM for compatible 14-label checkpoints; explicit demo placeholder without a checkpoint
- Unavailable segmentation status
- Template PDF generation
- React navigation and workflows
- Docker configuration
- Windows setup/run scripts
- API and image tests

Not implemented as an actual clinical model:

- Trained DenseNet121, ResNet50, VGG16, or ViT weights
- Trained U-Net or Mask R-CNN weights
- A trained X-ray checkpoint or measured ROC-AUC from model training
- Measured Dice, IoU, BLEU-4, or ROUGE values
- NVIDIA or HIPAA-specific deployment certification

These omissions are explicit so that the application cannot present demo or unavailable outputs as medical diagnoses.

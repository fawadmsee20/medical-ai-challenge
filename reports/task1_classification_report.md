# Task 1 — CNN Classification Report

## 1. Model Architecture

**Model**: EfficientNet-B0 (pretrained ImageNet via `timm`)

**Justification**: EfficientNet-B0 offers an excellent accuracy-to-parameter ratio.
With only ~5.3M parameters it outperforms many larger models while remaining
fast enough for CPU training. ImageNet pretraining provides rich low-level feature
detectors that transfer well to chest X-rays despite the domain shift.
The 28×28 PneumoniaMNIST images are upsampled to 224×224 to match the model's
expected input resolution.

**Head modification**: The final classifier layer is replaced with a linear layer
outputting 2 logits (Normal / Pneumonia), optimised with CrossEntropyLoss.

## 2. Training Methodology

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | AdamW |
| Learning rate | 1e-3 (cosine decay to 1e-6) |
| Weight decay | 1e-4 |
| Batch size | 64 |
| Epochs | 20 (early stopping, patience=5) |
| Scheduler | CosineAnnealingLR |

**Data augmentation (train only)**:
- RandomHorizontalFlip (p=0.5) — X-rays may be flipped in practice
- RandomRotation(±10°) — slight patient positioning variation
- ColorJitter(brightness=0.2, contrast=0.2) — scanner intensity variation

## 3. Evaluation Metrics

| Metric | Value |
|--------|-------|
| Accuracy | 0.9071 |
| Precision | 0.8952 |
| Recall | 0.9641 |
| F1 Score | 0.9284 |
| AUC | 0.9685 |

## 4. Visualisations

### Training Curves
![Training Curves](figures/task1/training_curves.png)

### Confusion Matrix
![Confusion Matrix](figures/task1/confusion_matrix.png)

- True Negatives (Normal→Normal):     190
- False Positives (Normal→Pneumonia):  44
- False Negatives (Pneumonia→Normal):  14
- True Positives (Pneumonia→Pneumonia):376

### ROC Curve
![ROC Curve](figures/task1/roc_curve.png)

### Sample Predictions
![Correct Predictions](figures/task1/correct_predictions.png)

### Failure Cases
![Failure Cases](figures/task1/failure_cases.png)

## 5. Failure Case Analysis

Failure cases fall into two categories:

**False Negatives (Pneumonia → Normal)**: The model misses pneumonia cases.
This is the clinically dangerous error. Likely causes:
- Early-stage or mild pneumonia with subtle infiltrates
- Atypical presentations at 28×28 resolution where fine detail is lost
- Class imbalance (PneumoniaMNIST has ~3× more pneumonia than normal cases)

**False Positives (Normal → Pneumonia)**: The model over-predicts pneumonia.
Likely causes:
- Normal anatomical variants (prominent vascular markings) resembling infiltrates
- Suboptimal image quality or positioning artefacts at low resolution

## 6. Strengths and Limitations

**Strengths**:
- High AUC demonstrates strong discriminative ability
- Transfer learning from ImageNet accelerates convergence on small datasets
- Augmentation strategies are clinically motivated

**Limitations**:
- 28×28 resolution is extremely low — fine diagnostic features are lost
- Model is not calibrated; raw softmax probabilities should not be interpreted as clinical confidence
- No external validation dataset; performance may degrade in real clinical distributions
- EfficientNet was designed for RGB images; adapting grayscale via channel replication may not be optimal
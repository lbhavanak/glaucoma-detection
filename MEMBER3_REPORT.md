# Member 3 – Glaucoma Classification

## 1. Objective
Develop and compare deep-learning models to classify retinal fundus images into Glaucoma and Normal categories.

## 2. Dataset
Dataset: processed_data/classification

| Split | Glaucoma | Normal | Total |
|---|---:|---:|---:|
| Training | 372 | 368 | 740 |
| Validation | 93 | 92 | 185 |
| Testing | 173 | 193 | 366 |
| Total | 638 | 653 | 1291 |

## 3. Models
- ResNet50 with ImageNet pretrained weights.
- EfficientNetB0 with ImageNet pretrained weights.
- Transfer learning with frozen feature extractors.
- Input image size: 224 × 224.
- Batch size: 16.
- Maximum epochs: 8.
- Early stopping and learning-rate reduction callbacks.

## 4. Corrected Test Results

| Metric | ResNet50 | EfficientNetB0 |
|---|---:|---:|
| Accuracy | 82.51% | 80.87% |
| Precision | 81.87% | 78.14% |
| Sensitivity | 80.92% | 82.66% |
| Specificity | 83.94% | 79.27% |
| F1-score | 81.40% | 80.34% |
| ROC-AUC | 0.8723 | 0.8771 |

## 5. Confusion Matrices

Positive class: Glaucoma.

ResNet50:
- True Positive: 140
- True Negative: 162
- False Positive: 31
- False Negative: 33

EfficientNetB0:
- True Positive: 143
- True Negative: 153
- False Positive: 40
- False Negative: 30

## 6. Model Selection
EfficientNetB0 achieved the highest validation ROC-AUC (0.9447) and test ROC-AUC (0.8771).

ResNet50 achieved higher test accuracy (82.51%), precision, specificity and F1-score.

Both models are retained for downstream integration.

## 7. Deliverables
- models/resnet50_glaucoma.keras
- models/efficientnetb0_glaucoma.keras
- scripts/train_classification_models.py
- scripts/evaluate_classification_models.py
- results/corrected_classification_comparison.csv
- results/resnet50_confusion_matrix.txt
- results/efficientnetb0_confusion_matrix.txt

## 8. Limitations
These are experimental results on the available dataset and do not establish clinical diagnostic performance. External validation is required before any medical use.

# Diabetic Retinopathy Detection Using Weighted Ensemble Learning

## Project Overview

This project uses deep learning to detect and classify diabetic
retinopathy into five severity stages using retinal fundus images.

Two pretrained CNN models, EfficientNetB3 and MobileNetV2,
are combined using weighted ensemble learning to improve
classification performance.

## Dataset

APTOS 2019 Blindness Detection Dataset

- Total labelled images: 3662
- Training images: 2563
- Validation images: 549
- Testing images: 550
- Image size: 224 x 224 x 3

Dataset Link:
https://www.kaggle.com/competitions/aptos2019-blindness-detection/data

## Disease Classes

- Class 0: No Diabetic Retinopathy
- Class 1: Mild
- Class 2: Moderate
- Class 3: Severe
- Class 4: Proliferative Diabetic Retinopathy

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Scikit-learn
- Google Colab

## Models Used

### EfficientNetB3

A pretrained CNN architecture that uses compound scaling
for efficient image feature extraction.

### MobileNetV2

A lightweight CNN architecture that uses depthwise
separable convolutions and inverted residual blocks.

### Weighted Ensemble

The prediction probabilities of both models are combined
using validation-selected weights.

Final Probability = 0.7 × EfficientNetB3 + 0.3 × MobileNetV2

## Methodology

1. Dataset loading and exploration
2. Image preprocessing
3. Stratified dataset splitting
4. Class weight calculation
5. Data augmentation
6. Transfer learning
7. EfficientNetB3 training
8. MobileNetV2 training
9. Weighted ensemble optimization
10. Performance evaluation
11. Severity-distance error analysis

## Experimental Results

| Metric | EfficientNetB3 | MobileNetV2 | Weighted Ensemble |
|---|---:|---:|---:|
| Accuracy | 69.27% | 64.91% | 70.00% |
| Macro-Precision | 52.48% | 47.25% | 52.72% |
| Macro-Recall | 54.14% | 49.63% | 54.97% |
| Macro-F1 Score | 51.59% | 46.03% | 52.37% |
| QWK | 0.7760 | 0.7844 | 0.7933 |
| MAGE | 0.4236 | 0.4782 | 0.4091 |

## Key Findings

- Accuracy improved by 0.73 percentage points compared
  with EfficientNetB3.
- The ensemble achieved the highest precision, recall,
  F1-score and QWK.
- The ensemble achieved the lowest Mean Absolute Grade Error.
- The improvement was modest but measurable on the held-out
  test dataset.

## Severity-Distance Error Analysis

Mean Absolute Grade Error (MAGE) measures the average
absolute difference between actual and predicted disease grades.

Quadratic Weighted Kappa (QWK) measures chance-adjusted
agreement while penalizing larger severity-grade errors.

## How to Run

1. Download the APTOS 2019 dataset.
2. Upload train.csv and train_images to Google Drive.
3. Open the project code in Google Colab.
4. Enable GPU runtime.
5. Mount Google Drive.
6. Update the dataset path if required.
7. Execute the code sequentially.

## Future Scope

- Fine-tuning pretrained model layers
- Grad-CAM for Explainable AI
- Higher-resolution retinal image processing
- External validation using the EyePACS dataset
- Improved minority-class classification
## Experimental Visualizations

### Dataset Class Distribution
![Class Distribution](results/class_distribution.png)

### Sample Retinal Images
![Sample Images](results/sample_images.png)

### Model Performance Comparison
![Performance Comparison](results/performance_comparison.png)

### Confusion Matrices
![Confusion Matrix](results/confusion_matrix.png)

### Severity-Distance Error Analysis
![Severity Distance](results/severity_distance.png)

### Training Accuracy and Loss
![Training Curves](results/training_curves.png)

### Final Prediction
![Sample Prediction](results/sample_prediction.png)

## Conclusion

The weighted ensemble of EfficientNetB3 and MobileNetV2
achieved better performance than both individual models
in our experiment.

This project demonstrates the application of transfer learning,
ensemble learning and severity-aware evaluation in medical
image classification.

## Project Contributors

- Deepanshi Shukla
- Maulik Saxena
- Soham Manna

## Disclaimer

This project is developed for academic and research purposes.
It is not a clinically validated medical diagnosis system.

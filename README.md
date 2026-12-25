# Brain Tumour MRI Classifier
Classifies brain MRI images as glioma, meningioma, pituitary tumour or no tumour.

Status: in progress. Learning project only, not for medical diagnosis.

## Demo
![App screenshot](demo.png)

## Data
[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle. 171 exact duplicate training images were removed.

## Approach
EfficientNetB0 transfer learning with fine-tuning, compared against a baseline CNN.

## Results
| Measure | Score |
|---|---|
| Baseline CNN validation accuracy | 79.1% |
| EfficientNetB0 validation accuracy | 90.4% |
| Test accuracy | 86% |
| Average tumour recall | 82% |

![Confusion matrix](confusion_matrix.png)
![Grad-CAM](gradcam.png)

## Limitations
- Glioma recall is only 70%.
- Grad-CAM shows the model sometimes focuses away from the expected region.
- One public dataset, no patient-level split check, only exact duplicates removed.
- Some tumour scans are predicted as "no tumour", including 25 of 400 gliomas.
- Not clinically validated.

# Plant Disease Detection

A Streamlit app that identifies plant diseases from a leaf image and reports a confidence score.

## Problem

Early identification of crop disease from leaf photos can help growers act before damage spreads. This project classifies a leaf image into one of **15 classes** covering pepper, potato and tomato plants (healthy and diseased), trained on the **PlantVillage** dataset.

## Model

- Custom CNN implemented in **PyTorch** (`PlantCNN`)
- Four convolutional blocks (32 → 64 → 128 → 256 channels), each with batch normalisation, ReLU and max-pooling
- Fully connected classifier head over 15 classes
- Inference loads trained weights from `plant_model.pth` and class names from `class_names.pkl`

## Results

The app reports approximately **99% accuracy**, with the strongest classes including Tomato healthy (99.7%), Potato early blight (99.1%) and Tomato mosaic virus (98.8%).

> Transparency note: the train/validation/test split and full evaluation protocol are not yet included in this repository, so these figures should be read as author-reported until the evaluation code is published. Adding the split details, confusion matrix and per-class report is the next step.

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload a JPG/PNG leaf image and the app returns the predicted class with a confidence score.

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI, CNN definition and inference |
| `plant_model.pth` | Trained model weights |
| `class_names.pkl` | Ordered class labels |
| `requirements.txt` | Python dependencies |

## Limitations & next steps

- PlantVillage images are collected under controlled conditions; field photos with varied lighting/backgrounds may perform worse.
- Planned: publish training + evaluation code, data augmentation details, confusion matrix, and a comparison with a transfer-learning baseline (e.g. ResNet/EfficientNet).

## Author

Ayush Kumar Jha — BS Computer Science & Data Analytics, IIT Patna (Class of 2028).

🌹# Deep Learning Assignment: CNN Image Classification on CIFAR-10 and Oxford Flower 17

Implementation and evaluation of Convolutional Neural Networks (CNNs) for image classification on two datasets—**CIFAR-10** and the **Oxford 17 Category Flower Dataset (Flower 17 / 10-17)**—using TensorFlow/Keras.

---

## Table of Contents
- [Overview](#overview)
- [Datasets](#datasets)
- [Preprocessing](#preprocessing)
- [Model Architectures & Hyperparameters](#model-architectures--hyperparameters)
- [Data Augmentation](#data-augmentation)
- [Final Results](#final-results)
- [Overfitting Analysis](#overfitting-analysis)
- [MAE & MSE vs. Accuracy](#mae--mse-vs-accuracy)
- [Project Structure](#project-structure)
- [Installation & Usage](#installation--usage)
- [Outputs & Video](#outputs--video)
- [References](#references)

---

## Overview

This project investigates the design, training, and regularization of CNNs on two image classification benchmarks with very different characteristics:
1. **CIFAR-10:** Medium-sized dataset with low-resolution natural images (10 classes).
2. **Oxford Flower 17:** Very small dataset with high-resolution flower images (17 classes, variable dimensions).

The workflow covers:
- Dataset loading, shape inspection, and sample visualization.
- Normalization, resizing (where required), and stratified 25% validation splitting.
- Baseline CNN training and overfitting diagnosis.
- Dataset-specific data augmentation, retraining, and comparative analysis.
- Evaluation of regression metrics (MAE/MSE) as alternatives to classification accuracy.

---

## Datasets

1. **CIFAR-10**
   - 60,000 RGB images of size `32×32×3` across 10 classes.
   - 50,000 training images, 10,000 test images.
   - Official page: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

2. **Oxford 17 Category Flower Dataset (Flower 17 / 10-17)**
   - 1,360 RGB images across 17 classes (80 images per class).
   - Large variations in scale, pose, and lighting; variable image resolutions.
   - Standard splits (`trn1`, `tst1`) loaded from `datasplits.mat`: 680 training images and 340 test images.
   - Official page: [Oxford Flower 17](https://www.robots.ox.ac.uk/~vgg/data/flowers/17/)

---

## Preprocessing

- **Normalization:** Pixel values converted to `float32` and scaled to `[0, 1]` by dividing by `255.0`.
- **Resizing (Flower 17 only):** Variable-sized images resized to a fixed `128×128×3` resolution.
- **Validation Split:** 25% of the training set separated as a validation set using stratified sampling (`random_state=42`):
  - **CIFAR-10:** 37,500 train | 12,500 validation | 10,000 test
  - **Flower 17:** 510 train | 170 validation | 340 test

---

## Model Architectures & Hyperparameters

### 1. CIFAR-10 CNN
- **Input:** `32×32×3`
- **Convolutional Blocks (3x):**
  - `Conv2D(32, 64, 128, kernel=(3,3), padding='same', activation='relu')`
  - `BatchNormalization`
  - `MaxPooling2D((2,2))`
- **Classifier Head:**
  - `Flatten` → `Dense(128, relu)` → `Dropout(0.5)` → `Dense(10, softmax)`
- **Training Setup:**
  - Optimizer: Adam (`lr=1e-3`)
  - Loss: `sparse_categorical_crossentropy`
  - Batch Size: 64
  - Max Epochs: 20 (Base) / 30 (Augmented)
  - EarlyStopping: `patience=5` (Base) / `patience=8` (Augmented), `restore_best_weights=True`

### 2. Flower 17 CNN
- **Input:** `128×128×3`
- **Convolutional Blocks (4x):**
  - `Conv2D(32, 64, 128, 256, kernel=(3,3), padding='same', activation='relu')`
  - `BatchNormalization`
  - `MaxPooling2D((2,2))`
- **Classifier Head:**
  - `GlobalAveragePooling2D` → `Dropout(0.4)` → `Dense(128, relu)` → `Dropout(0.3)` → `Dense(17, softmax)`
- **Training Setup:**
  - Optimizer: Adam (`lr=1e-3` Base / `5e-4` Augmented)
  - Loss: `sparse_categorical_crossentropy`
  - Batch Size: 32
  - Max Epochs: 30 (Base) / 80 (Augmented)
  - EarlyStopping: `monitor='val_loss', patience=6` (Base) / `monitor='val_accuracy', mode='max', patience=15` (Augmented)

---

## Data Augmentation

### CIFAR-10 (Mild Augmentation)
Chosen to preserve low-resolution details and natural object orientation:
- `horizontal_flip=True`
- `rotation_range=10`
- `width_shift_range=0.1`, `height_shift_range=0.1`
- `zoom_range=0.1`
- *(Vertical flip and heavy shear/brightness were omitted as unnatural for low-res objects.)*

### Flower 17 (Moderate Augmentation)
Chosen to compensate for the very small training set (~30 images per class):
- `rotation_range=20`
- `width_shift_range=0.1`, `height_shift_range=0.1`
- `zoom_range=0.15`
- `horizontal_flip=True`
- `fill_mode='nearest'`
- *(Aggressive augmentation initially caused model collapse; parameters were tuned to a stable moderate setting.)*

---

## Final Results

| Dataset / Model | Train Acc | Val Acc | Test Acc | Train-Val Gap | Overfitting Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CIFAR-10 (Base) | 0.8441 | 0.7016 | 0.7284 | 0.1425 | Moderate |
| **CIFAR-10 (Aug)** | 0.7840 | 0.7908 | **0.7851** | **-0.0068** | Resolved |
| Flower 17 (Base) | 0.4706 | 0.0941 | 0.0912 | 0.3765 | Severe |
| **Flower 17 (Aug)** | 0.9196 | 0.7118 | **0.7618** | **0.2078** | Significantly Reduced / Mild-Moderate |

---

## Overfitting Analysis

- **CIFAR-10 (Base):** Train-Val gap of `0.1425` with validation loss diverging after Epoch 8 → moderate overfitting. Data augmentation reduced the gap to `-0.0068` and improved test accuracy by **+5.67%** (from 72.84% to 78.51%).
- **Flower 17 (Base):** Train-Val gap of `0.3765`; validation accuracy (~9.4%) remained near random guessing (`1/17 ≈ 5.9%`) while validation loss increased continuously → severe overfitting due to limited data.
- **Flower 17 (Aug):** Test accuracy jumped from 9.12% to **76.18%**, and the gap dropped by ~45%. Residual overfitting is expected given only ~30 training images per class.

---


## Datasets & Download Links

> **Important Note:** Due to GitHub's file size limit (100 MB), the raw dataset files are **not included** in this repository. Please download them from the official links below and place them next to the notebook before running.

### 1. CIFAR-10
- **Description:** 60,000 RGB images (`32×32×3`) across 10 classes — 50,000 training images and 10,000 test images.
- **Official Page:** [https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)
- **Direct Download (Python version, 163 MB):** [cifar-10-python.tar.gz](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz)

### 2. Oxford 17 Category Flower Dataset (Flower 17 / 10-17)
- **Description:** 1,360 RGB images across 17 classes (80 images per class) with variable resolutions and large variations in scale, pose, and lighting. Standard splits (`trn1`, `tst1`) are loaded from `datasplits.mat`.
- **Official Page:** [https://www.robots.ox.ac.uk/~vgg/data/flowers/17/](https://www.robots.ox.ac.uk/~vgg/data/flowers/17/)
- **Direct Download (Images):** [17flowers.tgz](https://www.robots.ox.ac.uk/~vgg/data/flowers/17/17flowers.tgz)
- **Direct Download (Splits):** [datasplits.mat](https://www.robots.ox.ac.uk/~vgg/data/flowers/17/datasplits.mat)

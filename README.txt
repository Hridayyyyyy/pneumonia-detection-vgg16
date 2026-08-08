# 🫁 Pneumonia Detection Using VGG16

A deep learning-based image classification project that detects **Pneumonia** from chest X-ray images using **Transfer Learning with VGG16**.

The project uses a pretrained VGG16 convolutional neural network and adapts it for binary classification between **Normal** and **Pneumonia** chest X-rays.

---

## 🚀 Project Overview

Pneumonia is a respiratory infection that can be identified through abnormalities in chest X-ray images.

In this project, I built a computer vision classification pipeline that:

- Loads and preprocesses chest X-ray images
- Uses **VGG16 pretrained on ImageNet**
- Applies transfer learning
- Performs data augmentation
- Handles class imbalance using class weights
- Uses dropout to reduce overfitting
- Evaluates the model on an unseen test dataset
- Generates predictions for individual X-ray images
- Evaluates performance using multiple machine learning metrics

> **Disclaimer:** This project is for educational and demonstration purposes only and is not intended for medical diagnosis.

---

## 🧠 Model Architecture

The project uses **VGG16** as the convolutional base.

### Architecture

```text
Input Chest X-ray
       │
       ▼
Image Preprocessing
       │
       ▼
VGG16
Pretrained on ImageNet
       │
       ▼
Global Average Pooling
       │
       ▼
Dense Layer (128 neurons)
       │
       ▼
Dropout (0.5)
       │
       ▼
Sigmoid Output
       │
       ▼
Normal / Pneumonia
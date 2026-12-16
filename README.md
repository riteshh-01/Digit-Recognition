<div align="center">

# Handwritten Digit Recognition

**Real-time handwritten digit classification (0–9) powered by a TensorFlow/Keras ANN and Streamlit.**

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-18181b?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras_3-18181b?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Streamlit-Web_App-18181b?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/OpenCV-Preprocessing-18181b?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/NumPy-Computation-18181b?style=flat-square&logo=numpy&logoColor=white" alt="NumPy" />
</p>

<p>
  <a href="#overview">Overview</a> •
  <a href="#inference-pipeline">Pipeline</a> •
  <a href="#model-architecture">Architecture</a> •
  <a href="#project-structure">Structure</a> •
  <a href="#quick-start">Quick Start</a>
</p>

</div>

---

## Overview

A lightweight deep learning web application that classifies uploaded handwritten digit images into digits `0–9`. Built with a pre-trained Sequential Artificial Neural Network (`ann_model.keras`) and a minimal Streamlit interface, the app handles grayscale conversion, resizing, pixel normalization, and single-pass inference automatically.

### Highlights

- **Instant Inference:** Loads a compact `109,386`-parameter Keras model (`compile=False`) for fast predictions without retraining.
- **Format Agnostic:** Accepts `.png`, `.jpg`, and `.jpeg` uploads in RGB or grayscale.
- **Automated Preprocessing:** Converts images to single-channel luminance, resizes to `28×28`, and normalizes pixel values to `[0, 1]`.
- **Included Test Set:** Ships with ready-to-use sample digit images inside `samples/`.

<!-- Uncomment once you add an app screenshot to the repository root
## Demo

<div align="center">
  <img src="demo.png" alt="Handwritten Digit Recognition App Preview" width="720" />
</div>
-->

---

## Inference Pipeline

```mermaid
flowchart LR
    A[Upload Image<br/>PNG / JPG / JPEG] --> B[Grayscale Conversion<br/>PIL Mode 'L']
    B --> C[Resize<br/>28 × 28 px]
    C --> D[Normalize & Reshape<br/>0–1 · Shape 1,28,28]
    D --> E[Keras ANN<br/>ann_model.keras]
    E --> F[Argmax Output<br/>Predicted Digit 0–9]
```

---

## Model Architecture

The classifier uses a fully connected Sequential ANN trained with **Adam** (`lr=0.001`) and **Sparse Categorical Cross-Entropy** loss.

| Layer | Type | Output Shape | Activation | Parameters |
| :--- | :--- | :--- | :--- | ---: |
| Input | `InputLayer` | `(None, 28, 28)` | — | `0` |
| Flatten | `Flatten` | `(None, 784)` | — | `0` |
| Hidden 1 | `Dense` | `(None, 128)` | `relu` | `100,480` |
| Hidden 2 | `Dense` | `(None, 64)` | `relu` | `8,256` |
| Output | `Dense` | `(None, 10)` | `softmax` | `650` |
| **Total** | | | | **`109,386`** |

---

## Tech Stack

| Category | Tools |
| :--- | :--- |
| **Core Language** | Python |
| **Deep Learning** | TensorFlow, Keras |
| **Image Processing** | OpenCV, Pillow, NumPy |
| **Web Interface** | Streamlit |

---

## Project Structure

```text
Handwritten-Digit-Recognition/
├── main.py              # Streamlit interface & image inference pipeline
├── ann_model.keras      # Pre-trained Keras Sequential ANN weights & config
├── requirements.txt     # Python package dependencies
├── samples/             # Sample 28×28-compatible digit images for testing
├── .gitignore           # Ignored cache and environment files
└── README.md            # Project documentation
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone [https://github.com/riteshh-01/Handwritten-Digit-Recognition.git](https://github.com/riteshh-01/Handwritten-Digit-Recognition.git)
cd Handwritten-Digit-Recognition
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the application

```bash
streamlit run main.py
```

> [!TIP]
> For best accuracy, upload images featuring a **white digit on a dark/black background** (such as the files inside `samples/`). If you are testing dark ink on a white page, uncomment `# img = 255 - img` in `main.py`.

---

<div align="center">
  Built by <a href="https://github.com/riteshh-01">Ritesh Kumar Anand</a>
</div>

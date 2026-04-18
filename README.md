# Brain Tumour Detection & Classification with GAN-based Curriculum Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![TensorFlow 2.15](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Deployment-red.svg)](https://streamlit.io/)

A state-of-the-art medical imaging system designed to detect and classify brain tumours using a **Conditional GAN (cGAN)** with **WGAN-GP loss** and an innovative **Curriculum Learning** strategy. This system addresses the challenge of data scarcity in clinical diagnostics by generating high-fidelity synthetic MRI data to augment a robust **MobileNetV2**-based classifier.

---

## 🎯 Project Objectives

1.  **High-Fidelity Synthetic Data Generation**: Leverage WGAN-GP to generate realistic MRI images for four classes (Glioma, Meningioma, Pituitary, No Tumor).
2.  **Robust Classification**: Train a deep learning classifier that benefits from both real and synthetic data (DAugment).
3.  **Curriculum Innovation**: Implement a staged learning approach for the GAN to ensure stable training and higher diversity.
4.  **Clinical Interpretability**: Integrate Grad-CAM to provide visual heatmaps for diagnostic explainability.
5.  **Interactive Deployment**: Provide a complete, user-friendly Streamlit dashboard for real-world simulation.

---

## 🚀 Key Innovations & Improvements

### 1. Curriculum Learning in GANs
Unlike standard GANs that attempt to learn all classes simultaneously, our system employs a **Staged Curriculum**:
*   **🟢 Stage 1 (Easy)**: Focuses on "No Tumor" vs "Glioma" (distinct textures).
*   **🟡 Stage 2 (Medium)**: Introduces "Pituitary" tumours.
*   **🔴 Stage 3 (Hard)**: Introduces "Meningioma" (complex boundaries).
This prevents mode collapse and ensures the Generator learns fundamental MRI structures before mastering subtle tumour features.

### 2. WGAN-GP Stability
We utilize **Wasserstein GAN with Gradient Penalty (WGAN-GP)**. This replaces the standard binary cross-entropy with a 1-Lipschitz continuity constraint, providing stable gradients even for high-resolution medical imaging and preventing the vanishing gradient problem.

### 3. Dual-Stream Evaluation (FID & FS)
Beyond simple accuracy, we evaluate generative quality using:
*   **FID (Fréchet Inception Distance)**: Measures statistical similarity between real and fake feature distributions.
*   **FS (Fréchet Segmentation Score)**: A domain-specific metric using classifier-level features to assess the clinical relevance of generated tumours.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Raw MRI Data] --> B[Preprocessing & Splitting]
    B --> C{Curriculum Controller}
    C -->|Stage 1, 2, 3| D[Conditional WGAN-GP]
    D --> E[Generator Checkpoints]
    E --> F[Synthetic Augmentation Layer]
    B --> G[Real Training Data]
    G & F --> H[MobileNetV2 Classifier]
    H --> I[Evaluation: FID/FS/Accuracy]
    H --> J[Explainability: Grad-CAM]
    I & J --> K[Streamlit App]
```

---

## 📂 Project Structure

```text
├── app/
│   └── streamlit_app.py      # Interactive Dashboard
├── src/
│   ├── data/                 # Loading, curriculum filtering, preprocessing
│   ├── gan/                  # Generator, Discriminator, WGAN-GP core
│   ├── classifier/           # MobileNetV2 architecture & training
│   ├── augmentation/         # Synthetic data generation logic
│   ├── evaluation/           # FID, FS, and Metric computation
│   ├── explainability/       # Grad-CAM Heatmap logic
│   └── utils/                # Config, Helpers, Seeding
├── data/
│   ├── raw/                  # Source dataset (glioma, etc.)
│   └── processed/            # NPZ files for fast loading
├── models/                   # Saved .keras weights
├── outputs/                  # Gan samples, logs, metric plots
├── main.py                   # Unified CLI entry point
└── requirements.txt          # Dependency list
```

---

## 🛠️ Installation & Usage

### 1. Prerequisities
```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset
Place the Kaggle Brain Tumor MRI dataset in `data/raw/` with subfolders for each class.

### 3. Run Pipeline
The system is controlled via a unified CLI in `main.py`:
```bash
# Run everything from scratch
python main.py all --epochs 200

# Or run specific stages
python main.py preprocess
python main.py train-gan --epochs 200
python main.py generate --num-synthetic 500
python main.py train-classifier --epochs 50
python main.py evaluate
```

### 4. Interactive App
```bash
streamlit run app/streamlit_app.py
```

---

## 📈 Outcomes & Results

*   **Quantitative**: Improved Multi-class Accuracy through GAN-based augmentation compared to baseline rotation/flipping.
*   **Generative Quality**: Low FID scores across all four classes, with curriculum learning producing significantly sharper tumour boundaries.
*   **Reliability**: Grad-CAM heatmaps consistently highlight the same region of interest (ROI) identified by radiologists.

---

## 📜 License
This project is released under the **MIT License**.

> [!NOTE]
> This system is designed for research and educational purposes. Always clinical decisions should be made by certified medical professionals.

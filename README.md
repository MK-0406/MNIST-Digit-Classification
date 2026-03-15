# MNIST Digit Classification

This repository contains a Jupyter Notebook for classifying MNIST handwritten digits and evaluating model performance with common machine learning metrics and visualizations.

Demo link: https://colab.research.google.com/drive/1_5QiXmAeciktFxoG9xPDDZg8cntztEfl?usp=sharing

The core work happens in the notebook [SourceCode.ipynb](SourceCode.ipynb). It:
- Loads MNIST via TensorFlow’s dataset loader
- Preprocesses data (flattening, normalization, deduplication)
- Trains a K-Nearest Neighbors (KNN) classifier
- Tunes hyperparameters with GridSearchCV
- Evaluates with accuracy, precision, recall, F1, confusion matrix, PR and ROC curves
- Visualizes correct/incorrect predictions and per-digit error rates

## Requirements
- Python 3.9+ (3.10 recommended)
- Jupyter Notebook or JupyterLab
- Packages:
  - numpy
  - pandas
  - scikit-learn
  - matplotlib
  - seaborn
  - tensorflow (for dataset loading)

## Quick Start
1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn tensorflow jupyter
```

3. Launch Jupyter and open the notebook:

```bash
jupyter notebook
```

Open [SourceCode.ipynb](SourceCode.ipynb) and Run All cells.

## Data
- The notebook uses `tf.keras.datasets.mnist.load_data()` to download and load MNIST automatically.
- A local folder [Dataset](Dataset) exists with raw IDX files, but the notebook does not read from it.

## Notebook Outline
- 1.0 Data Preparation
  - Load MNIST, sanity checks, normalization, deduplication
- 2.0 Data Training (KNN)
  - Train baseline KNN
  - Hyperparameter tuning with GridSearchCV
  - Performance metrics and visualizations:
    - Accuracy, precision, recall, F1
    - Confusion matrix heatmaps
    - Precision–Recall (per class)
    - ROC curves and micro-average ROC
    - Correct/incorrect prediction galleries
    - Per-digit error rate and most confused pairs

## Typical Results
- With tuned KNN, test accuracy is around 97% on MNIST (e.g., ~0.9714).
- Per-class precision/recall/F1 are reported in the notebook output cells.
- Plots provide deeper insights into class-specific behavior and misclassifications.

## Reproducibility Notes
- Visual samples use random selection; results and sample images can vary between runs.
- Training and evaluation use scikit-learn; hyperparameters are tuned via 5-fold CV.

## Project Structure
- [SourceCode.ipynb](SourceCode.ipynb) — main notebook
- [Dataset](Dataset) — raw MNIST IDX files (not used by the notebook)


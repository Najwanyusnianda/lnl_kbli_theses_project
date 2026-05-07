# KBLI Classification Models

This repository contains experiments and models for classifying Indonesian Standard Industrial Classification (KBLI) codes using various machine learning and deep learning approaches.

## Overview

The project aims to benchmark and develop robust models for KBLI text classification. It includes experiments comparing classical machine learning techniques (like TF-IDF + Logistic Regression) with advanced deep learning models such as IndoBERT, BGE-M3, and custom approaches like Co-Teaching with Label Smoothing to handle noisy labels.

## Project Structure

- `kaggle_experiments/`: Contains Jupyter notebooks and Python scripts for running the classification experiments, evaluating models, and constructing domain knowledge.
- `data/`: Directory for storing datasets (e.g., KBLI codebooks, train/validation/test splits). *Note: This directory is ignored by Git.*
- `result/`: Directory for storing evaluation results, model predictions, and performance reports. *Note: This directory is ignored by Git.*
- `temp/`: Temporary directory for intermediate processing files. *Note: This directory is ignored by Git.*

## Key Experiments

- Baseline Models (TF-IDF, Standard IndoBERT)
- Label Smoothing Models
- Co-Teaching Models (Dual-network architecture for robust learning)
- Domain Knowledge Integration (KBLI-based label distribution learning)
- Hierarchical Evaluation (Accuracy and F1-Scores)

## Setup

1. Clone the repository.
2. Install the required Python packages (e.g., `transformers`, `torch`, `scikit-learn`, `pandas`).
3. Place the dataset files in the `data/` directory.
4. Run the desired experiment scripts located in the `kaggle_experiments/` folder.

## License

[Add License Information Here]

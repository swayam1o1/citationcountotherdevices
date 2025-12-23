# ANN Citation Count Prediction

Comprehensive hyperparameter search for Artificial Neural Network (ANN) models to predict 2022 citation counts.

## Overview

This project runs the same hyperparameter search as the MLP project, generating 7,500 experiments to find the optimal ANN configuration for citation prediction.

## Architecture

- **Type:** Feedforward Artificial Neural Network
- **Hidden Layers:** [128, 64, 32]
- **Dropout:** 0.2
- **Batch Normalization:** Yes
- **Output:** Single neuron (regression)

## Search Space

- **Train/Test Splits:** 5 options (50/50, 60/40, 70/30, 80/20, 90/10)
- **Epochs:** 4 options (50, 100, 200, 300) with early stopping
- **Batch Sizes:** 5 options (8, 16, 32, 64, 128)
- **Learning Rates:** 5 options (1e-4, 5e-4, 1e-3, 3e-3, 1e-2)
- **Optimizers:** 3 options (Adam, RMSprop, SGD)
- **Activations:** 5 options (ReLU, LeakyReLU, ELU, Tanh, Sigmoid)

**Total Experiments:** 5 × 4 × 5 × 5 × 3 × 5 = 7,500

## Features

Same as MLP project:
- Historical citations (2019, 2020, 2021)
- TF-IDF similarity metrics (mean, max, min, std, median)
- Jaccard similarity metrics (mean, max, min, std, median)
- Derived features (growth rates, trends, cumulative citations)

**Total Features:** 18

## Usage

### 1. Run Hyperparameter Search

```bash
cd ann_citation_prediction
source ../venv/bin/activate
python ann_hyperparameter_search.py
```

This will take ~6-8 hours to complete.

### 2. Process Results

```bash
python process_ann_results.py
```

This generates:
- Integer predictions (rounded, non-negative)
- Accuracy metrics for all experiments
- Top 10 models by accuracy

## Output Files

### Per Experiment:
- `predictions.csv` - Original decimal predictions
- `predictions_rounded.csv` - Rounded with comparison
- `predictions_integers.csv` - Clean integer-only predictions
- `config.json` - Model configuration

### Summary Files:
- `all_results.csv` - All 7,500 experiments with R², MAE, RMSE
- `ann_accuracy_analysis.csv` - Accuracy metrics for all experiments
- `TOP10_ANN_ACCURACY.csv` - Top 10 models by accuracy

## Key Metrics

- **Accuracy:** Percentage of exact matches (rounded predictions)
- **Within ±1:** Predictions within 1 citation of actual
- **Within ±2:** Predictions within 2 citations of actual
- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **R²:** Coefficient of determination

## Notes

- Same dataset and features as MLP project
- Predictions are rounded to integers (citations must be whole numbers)
- Negative predictions are clamped to 0
- Early stopping with patience=10 to prevent overfitting
- All experiments use random_state=42 for reproducibility

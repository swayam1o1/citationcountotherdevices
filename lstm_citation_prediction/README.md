# LSTM Citation Prediction

LSTM-based hyperparameter search for citation prediction using minimal features.

## Features Used
- **2021 citation count** - Single year, no multicollinearity
- **TF-IDF overall similarity** - Paper-to-trending-topics similarity

**NO DERIVED FEATURES** - Only 2 raw features for fair comparison with ANN/MLP.

## Architecture
- **Model**: LSTM (Long Short-Term Memory)
- **Dropout**: 0.2
- **Batch Normalization**: True
- **Early Stopping**: Patience = 10 epochs

## Hyperparameter Search Space
- **Train/Test Splits**: 5 options (50/50, 60/40, 70/30, 80/20, 90/10)
- **Epochs**: 4 options (50, 100, 200, 300)
- **Batch Sizes**: 5 options (8, 16, 32, 64, 128)
- **Learning Rates**: 5 options (1e-4, 5e-4, 1e-3, 3e-3, 1e-2)
- **Optimizers**: 3 options (Adam, RMSprop, SGD)
- **Hidden Dimensions**: 4 options (32, 64, 128, 256)
- **Number of Layers**: 3 options (1, 2, 3)

**Total Experiments**: 5 × 4 × 5 × 5 × 3 × 4 × 3 = **18,000 experiments**

## Files

### Core Files
- `lstm_model.py` - LSTM model architecture
- `lstm_trainer.py` - Training utilities and data loaders
- `lstm_2021_tfidf_only.py` - Main hyperparameter search script

### Results
- `results/all_results.csv` - All experiment results
- `results/top10_configurations.csv` - Best 10 configurations by R²
- `results/summary_report.txt` - Summary statistics
- `results/experiment_XXXXX/` - Individual experiment folders
  - `predictions.csv` - Actual vs predicted values
  - `config.json` - Hyperparameter configuration

## Usage

```bash
# Run hyperparameter search
cd /Users/swayam/citation-count/lstm_citation_prediction
/Users/swayam/citation-count/.venv/bin/python lstm_2021_tfidf_only.py
```

## Comparison with ANN/MLP
- Same features (2021 + TF-IDF)
- Same train/test splits
- Same epochs, batch sizes, learning rates, optimizers
- Different architecture: LSTM vs feedforward ANN/MLP
- LSTM has variable hidden dimensions and layer counts
- Can compare which architecture works better for citation prediction

## Expected Runtime
- ~18,000 experiments
- ~10-15 seconds per experiment (LSTM is slower than ANN)
- **Total: ~50-75 hours** on Apple Silicon GPU (MPS)

## Metrics
- **R²** (R-squared) - Primary metric for ranking
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **MSE** (Mean Squared Error)

## Device Support
- CUDA (NVIDIA GPU)
- MPS (Apple Silicon GPU)
- CPU (fallback)

# RNN Citation Prediction

## Overview
Vanilla RNN for predicting 2022 citation counts using only 2 features:
1. 2021 citation count
2. TF-IDF overall similarity to trending topics

## Architecture
- **RNN Type**: Vanilla RNN (not LSTM/GRU)
- **RNN Hidden Size**: 64
- **RNN Layers**: 2
- **Bidirectional**: No
- **FC Layers**: [64, 32] (after RNN)
- **Dropout**: 0.2
- **Batch Normalization**: Yes
- **Gradient Clipping**: Yes (max_norm=1.0 for stability)

## Hyperparameter Search Space
- **Train/Test Splits**: 50/50, 60/40, 70/30, 80/20, 90/10
- **Epochs**: 50, 100, 200, 300
- **Batch Sizes**: 8, 16, 32, 64, 128
- **Learning Rates**: 1e-4, 5e-4, 1e-3, 3e-3, 1e-2
- **Optimizers**: Adam, RMSprop, SGD
- **Activations**: ReLU, LeakyReLU, ELU, Tanh, Sigmoid (for FC layers)

**Total Experiments**: 7,500 (5 splits × 1,500 combinations each)

## How to Run

```bash
cd /Users/swayam/citation-count/rnn_citation_prediction
/Users/swayam/citation-count/.venv/bin/python rnn_2021_tfidf_only.py
```

Or use background execution:
```bash
nohup /Users/swayam/citation-count/.venv/bin/python rnn_2021_tfidf_only.py > rnn_search.log 2>&1 &
```

## Results Location
- `results/all_results.csv` - All experiment results
- `results/top10_configurations.csv` - Top 10 by R²
- `results/summary_report.txt` - Summary statistics
- `results/experiment_XXXXX/` - Individual experiment results

## Comparison with Other Models
Vanilla RNN processes features recurrently, maintaining hidden states. Key differences:
- **vs LSTM**: Simpler architecture, no gating mechanisms, may suffer from vanishing gradients
- **vs CNN**: Sequential processing instead of local pattern extraction
- **vs MLP/ANN**: Recurrent connections vs fully connected layers

Expected performance: Vanilla RNN may struggle compared to LSTM due to lack of gating, but provides a baseline for recurrent architectures.

## Note on Training Stability
- Gradient clipping is applied (max_norm=1.0) to prevent exploding gradients
- RNN dropout is applied between layers (not within layers)
- Orthogonal initialization for hidden-to-hidden weights

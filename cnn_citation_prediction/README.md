# CNN Citation Prediction

## Overview
1D Convolutional Neural Network for predicting 2022 citation counts using only 2 features:
1. 2021 citation count
2. TF-IDF overall similarity to trending topics

## Architecture
- **Conv Layers**: 3 layers with filters [64, 32, 16]
- **Kernel Sizes**: [3, 3, 3]
- **Pooling**: None (pool_size=1) due to small feature space
- **FC Layers**: [64, 32]
- **Dropout**: 0.2
- **Batch Normalization**: Yes

## Hyperparameter Search Space
- **Train/Test Splits**: 50/50, 60/40, 70/30, 80/20, 90/10
- **Epochs**: 50, 100, 200, 300
- **Batch Sizes**: 8, 16, 32, 64, 128
- **Learning Rates**: 1e-4, 5e-4, 1e-3, 3e-3, 1e-2
- **Optimizers**: Adam, RMSprop, SGD
- **Activations**: ReLU, LeakyReLU, ELU, Tanh, Sigmoid

**Total Experiments**: 7,500 (5 splits × 1,500 combinations each)

## How to Run

```bash
cd /Users/swayam/citation-count/cnn_citation_prediction
/Users/swayam/citation-count/.venv/bin/python cnn_2021_tfidf_only.py
```

Or use background execution:
```bash
nohup /Users/swayam/citation-count/.venv/bin/python cnn_2021_tfidf_only.py > cnn_search.log 2>&1 &
```

## Results Location
- `results/all_results.csv` - All experiment results
- `results/top10_configurations.csv` - Top 10 by R²
- `results/summary_report.txt` - Summary statistics
- `results/experiment_XXXXX/` - Individual experiment results

## Comparison with Other Models
CNN uses 1D convolutions to extract local patterns from the feature vector, treating the 2 features as a sequence. This is different from:
- **MLP/ANN**: Fully connected layers without spatial/sequential processing
- **LSTM**: Designed for temporal sequences (overkill for 2 static features)
- **RNN**: Vanilla recurrent processing

Expected performance: CNN may not outperform simpler MLPs for just 2 features, but provides a controlled comparison.

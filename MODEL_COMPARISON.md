# Citation Prediction Model Comparison

## Overview
Three different neural network architectures tested on the same citation prediction task with minimal features.

---

## Feature Configuration

### Common Features (All Models)
- **2021 citation count** - Previous year citations
- **TF-IDF overall similarity** - Paper-to-trending-topics similarity

**Total Features: 2**

### Excluded
- ❌ Jaccard similarity (not used in final models)
- ❌ Derived features (growth rates, aggregations, trends)
- ❌ Per-topic similarities (108 features)
- ❌ Multiple years (to avoid multicollinearity)

---

## Model Architectures

### 1. MLP (Multi-Layer Perceptron)
- **Status**: ✅ COMPLETE (7,183/7,666 experiments)
- **Architecture**: [128, 64, 32] hidden layers
- **Type**: Feedforward neural network
- **Features**: 217 initially → Reduced to 2 for final comparison
- **Best Result**: 75.19% accuracy, R² = 0.9925

### 2. ANN (Artificial Neural Network)
- **Status**: 🔄 IN PROGRESS (7,191/7,500 = 95.9% complete)
- **Architecture**: [128, 64, 32] hidden layers
- **Type**: Feedforward neural network
- **Features**: 2 (2021 + TF-IDF overall)
- **Experiments**: 7,500 total
  - 310 missing (mostly in Split 2)
  - Currently running completion script
- **Expected Completion**: ~46 minutes from 12:01 PM → ~12:47 PM

### 3. LSTM (Long Short-Term Memory)
- **Status**: ⏳ READY TO RUN
- **Architecture**: Variable hidden dims (32/64/128/256), variable layers (1/2/3)
- **Type**: Recurrent neural network
- **Features**: 2 (2021 + TF-IDF overall)
- **Experiments**: 18,000 total
- **Expected Runtime**: 50-75 hours

---

## Hyperparameter Search Spaces

| Parameter | MLP | ANN | LSTM |
|-----------|-----|-----|------|
| Train/Test Splits | 5 | 5 | 5 |
| Epochs | 4 | 4 | 4 |
| Batch Sizes | 5 | 5 | 5 |
| Learning Rates | 5 | 5 | 5 |
| Optimizers | 3 | 3 | 3 |
| Architecture Variations | 1 | 1 | 12 (4 hidden × 3 layers) |
| Activation Functions | 5 | 5 | - |
| **Total Experiments** | **7,666** | **7,500** | **18,000** |

---

## Key Differences

### MLP vs ANN
- **Same architecture**: [128, 64, 32] layers
- **Same hyperparameters**: epochs, batch sizes, learning rates, optimizers
- **Different feature sets initially**: MLP had 217 features, ANN has 2 features
- **Purpose**: Compare impact of feature engineering vs minimal features

### ANN vs LSTM
- **Same features**: Both use 2 features (2021 + TF-IDF)
- **Different architecture**: 
  - ANN: Feedforward (128→64→32)
  - LSTM: Recurrent (variable hidden size and layers)
- **Purpose**: Compare feedforward vs recurrent architectures for citation prediction

---

## Comparison Goals

### 1. Feature Complexity
- **Question**: Do 217 features (MLP) perform significantly better than 2 features (ANN)?
- **Expected Insight**: Is simplicity sufficient for citation prediction?

### 2. Architecture Type
- **Question**: Does LSTM (sequence model) outperform feedforward ANN?
- **Expected Insight**: Are temporal patterns important for citation prediction?

### 3. Hyperparameter Sensitivity
- **Question**: Which hyperparameters matter most for each architecture?
- **Expected Insight**: Optimal learning rates, batch sizes, optimizers per architecture

### 4. Computational Efficiency
- **Question**: What's the accuracy/time trade-off?
- **Comparison**:
  - MLP: ~7,666 experiments (completed)
  - ANN: ~7,500 experiments (~56 hours)
  - LSTM: ~18,000 experiments (~50-75 hours)

---

## Expected Results

### Performance Ranking (Predicted)
1. **MLP** (217 features) - Highest R², most feature information
2. **ANN** (2 features) - Good R², much simpler
3. **LSTM** (2 features) - May excel if temporal patterns exist

### Efficiency Ranking
1. **ANN** - Fastest per experiment, minimal features
2. **MLP** - Fast, but more features to process
3. **LSTM** - Slowest due to recurrent computations

---

## Current Status Summary

| Model | Progress | Best R² | Best MAE | Status |
|-------|----------|---------|----------|--------|
| MLP | 7,183/7,666 (93.7%) | 0.9925 | ~1.0 | ✅ Complete |
| ANN | 7,191/7,500 (95.9%) | TBD | TBD | 🔄 Completing missing 310 |
| LSTM | 0/18,000 (0%) | TBD | TBD | ⏳ Ready to start |

---

## Next Steps

1. ✅ Complete ANN missing experiments (~46 mins remaining)
2. ✅ Generate ANN top 10 configurations
3. ✅ Compare ANN vs MLP results
4. ⏳ Run LSTM hyperparameter search (~50-75 hours)
5. ⏳ Generate comprehensive comparison report
6. ⏳ Analyze which features/architectures work best for citation prediction

---

## Files Structure

```
citation-count/
├── mlp_citation_prediction/
│   └── results/
│       ├── all_results.csv (7,183 experiments)
│       └── TOP10_MLP_ACCURACY_SUMMARY.csv
├── ann_citation_prediction/
│   ├── ann_2021_tfidf_only.py
│   └── results/
│       ├── all_results.csv (7,191 experiments)
│       ├── all_results_7191_backup.csv
│       └── missing_experiments.txt (310 IDs)
└── lstm_citation_prediction/
    ├── lstm_model.py
    ├── lstm_trainer.py
    ├── lstm_2021_tfidf_only.py
    └── results/ (empty, ready to run)
```

---

## Research Questions Addressed

1. **Feature Engineering Impact**: MLP (217) vs ANN (2) features
2. **Architecture Selection**: Feedforward (ANN) vs Recurrent (LSTM)
3. **Minimal Viable Features**: Can 2021 citations + TF-IDF predict 2022?
4. **Hyperparameter Importance**: Which settings matter most?
5. **Computational Trade-offs**: Accuracy vs training time

---

**Date Created**: December 19, 2025  
**Status**: ANN completing, LSTM ready to run

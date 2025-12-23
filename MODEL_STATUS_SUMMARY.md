# Citation Prediction Models - Status Summary
**Date**: December 23, 2025

## ✅ Completed Models

### 1. **MLP (Multi-Layer Perceptron)**
- **Status**: ✅ COMPLETE
- **Total Experiments**: 7,183/7,666 (93.7%)
- **Best Accuracy**: 75.19%
- **Features**: 217 (2021 citations + 108 TF-IDF per topic + 108 Jaccard per topic)
- **Location**: `/Users/swayam/citation-count/mlp_citation_prediction/`

### 2. **ANN (Artificial Neural Network)**
- **Status**: ✅ COMPLETE
- **Total Experiments**: 7,500/7,500 (100%)
- **Best R²**: 0.9564
- **Best MAE**: 1.0368
- **Best RMSE**: 2.4033
- **Features**: 2 (2021 citations + TF-IDF overall similarity)
- **Architecture**: [128, 64, 32] hidden layers
- **Location**: `/Users/swayam/citation-count/ann_citation_prediction/results/`
- **Best Config**: 
  - Train/Test: 60/40
  - Epochs: 200
  - Batch Size: 8
  - Learning Rate: 0.0005
  - Optimizer: SGD
  - Activation: LeakyReLU

## 🚀 Ready to Run

### 3. **LSTM (Long Short-Term Memory)**
- **Status**: ⏳ READY TO RUN
- **Total Experiments**: 162 (3 splits × 54 combinations)
- **Features**: 2 (2021 citations + TF-IDF overall similarity)
- **Location**: `/Users/swayam/citation-count/lstm_citation_prediction/`
- **Run Command**:
  ```bash
  cd /Users/swayam/citation-count/lstm_citation_prediction
  nohup /Users/swayam/citation-count/.venv/bin/python lstm_2021_tfidf_only.py > lstm_search.log 2>&1 &
  ```

### 4. **CNN (Convolutional Neural Network)**
- **Status**: ⏳ READY TO RUN
- **Total Experiments**: 7,500 (5 splits × 1,500 combinations)
- **Features**: 2 (2021 citations + TF-IDF overall similarity)
- **Architecture**: Conv1D [64, 32, 16] filters → FC [64, 32]
- **Location**: `/Users/swayam/citation-count/cnn_citation_prediction/`
- **Run Command**:
  ```bash
  cd /Users/swayam/citation-count/cnn_citation_prediction
  nohup /Users/swayam/citation-count/.venv/bin/python cnn_2021_tfidf_only.py > cnn_search.log 2>&1 &
  ```

### 5. **RNN (Recurrent Neural Network)**
- **Status**: ⏳ READY TO RUN
- **Total Experiments**: 7,500 (5 splits × 1,500 combinations)
- **Features**: 2 (2021 citations + TF-IDF overall similarity)
- **Architecture**: Vanilla RNN (64 hidden) → FC [64, 32]
- **Location**: `/Users/swayam/citation-count/rnn_citation_prediction/`
- **Run Command**:
  ```bash
  cd /Users/swayam/citation-count/rnn_citation_prediction
  nohup /Users/swayam/citation-count/.venv/bin/python rnn_2021_tfidf_only.py > rnn_search.log 2>&1 &
  ```

## 📊 Key Findings (ANN vs MLP)

### Feature Comparison
- **MLP**: 217 features (per-topic similarities)
- **ANN**: 2 features (overall similarities)
- **Result**: ANN with 2 features achieved 95.6% R² vs MLP's 75.19% accuracy

### Insight
**Overall similarity outperforms per-topic features!** This suggests:
1. Aggregated topic similarity is more predictive than individual topic scores
2. Simpler feature sets can achieve better performance
3. Per-topic features may introduce noise or overfitting

## 🎯 Next Steps

1. **Run LSTM** (~30 minutes, 162 experiments)
2. **Run CNN** (~2-3 hours, 7,500 experiments)  
3. **Run RNN** (~2-3 hours, 7,500 experiments)
4. **Compare all 5 models** on same 2-feature dataset
5. **Analyze** which architecture performs best for citation prediction

## 📁 File Structure

```
citation-count/
├── mlp_citation_prediction/     # MLP with 217 features
│   └── results/
├── ann_citation_prediction/     # ANN with 2 features ✅
│   └── results/
│       ├── all_results_complete_clean.csv (7,500 experiments)
│       └── top10_configurations.csv
├── lstm_citation_prediction/    # LSTM with 2 features
│   ├── lstm_model.py
│   ├── lstm_trainer.py
│   └── lstm_2021_tfidf_only.py
├── cnn_citation_prediction/     # CNN with 2 features
│   ├── cnn_model.py
│   ├── cnn_trainer.py
│   └── cnn_2021_tfidf_only.py
└── rnn_citation_prediction/     # RNN with 2 features
    ├── rnn_model.py
    ├── rnn_trainer.py
    └── rnn_2021_tfidf_only.py
```

## 🔍 Monitoring Running Experiments

Check progress with:
```bash
# For any running model
tail -f <model>_search.log

# Check process status
ps aux | grep python | grep "<model>_2021_tfidf_only.py"

# Quick progress check (LSTM example)
tail -20 lstm_search.log | grep "Progress:"
```

## 📈 Expected Completion Times

- **LSTM**: ~30 minutes (162 experiments)
- **CNN**: ~2-3 hours (7,500 experiments)
- **RNN**: ~2-3 hours (7,500 experiments)

**Total remaining time**: ~5-6 hours for all three models

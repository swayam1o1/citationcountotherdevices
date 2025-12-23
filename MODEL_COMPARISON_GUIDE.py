"""
Complete Model Comparison Setup
================================

ALL MODELS READY TO RUN!

We now have 5 neural network architectures for citation prediction:
1. MLP (Multi-Layer Perceptron) - ✅ COMPLETE (7,183/7,666 experiments)
2. ANN (Artificial Neural Network) - ⏳ IN PROGRESS (172/310 remaining, ~54 mins)
3. LSTM (Long Short-Term Memory) - ✅ READY TO RUN
4. CNN (Convolutional Neural Network) - ✅ READY TO RUN
5. RNN (Recurrent Neural Network) - ✅ READY TO RUN

================================================================================
FEATURES (ALL MODELS)
================================================================================
Using ONLY 2 features:
  1. 2021 citation count
  2. TF-IDF overall similarity (paper to 108 trending topics)

NO derived features, NO per-topic features, NO multiple years

================================================================================
HYPERPARAMETER SEARCH SPACE (ALL MODELS)
================================================================================
- Train/Test Splits: [0.5, 0.6, 0.7, 0.8, 0.9]
- Epochs: [50, 100, 200, 300]
- Batch Sizes: [8, 16, 32, 64, 128]
- Learning Rates: [1e-4, 5e-4, 1e-3, 3e-3, 1e-2]
- Optimizers: ['adam', 'rmsprop', 'sgd']
- Activations: ['relu', 'leakyrelu', 'elu', 'tanh', 'sigmoid']

Total: 7,500 experiments per model

================================================================================
HOW TO RUN EACH MODEL
================================================================================

1. LSTM (recommended to run first - faster convergence)
   --------------------------------------------------------
   cd /Users/swayam/citation-count/lstm_citation_prediction
   nohup /Users/swayam/citation-count/.venv/bin/python lstm_2021_tfidf_only.py > lstm_search.log 2>&1 &
   
   Monitor: tail -f lstm_search.log
   Check: ps aux | grep lstm_2021_tfidf_only.py

2. CNN (1D convolutions)
   --------------------------------------------------------
   cd /Users/swayam/citation-count/cnn_citation_prediction
   nohup /Users/swayam/citation-count/.venv/bin/python cnn_2021_tfidf_only.py > cnn_search.log 2>&1 &
   
   Monitor: tail -f cnn_search.log
   Check: ps aux | grep cnn_2021_tfidf_only.py

3. RNN (vanilla RNN)
   --------------------------------------------------------
   cd /Users/swayam/citation-count/rnn_citation_prediction
   nohup /Users/swayam/citation-count/.venv/bin/python rnn_2021_tfidf_only.py > rnn_search.log 2>&1 &
   
   Monitor: tail -f rnn_search.log
   Check: ps aux | grep rnn_2021_tfidf_only.py

================================================================================
CURRENT STATUS
================================================================================

✅ MLP: 7,183/7,666 experiments complete (93.7%)
   - Best R²: 0.9925
   - Best Accuracy: 75.19%
   - Results: mlp_citation_prediction/results/

⏳ ANN: 172/310 experiments complete (55.5%)
   - Completing missing experiments from previous run
   - ETA: ~54 minutes (around 1:45 PM)
   - Will have 7,500 total when complete
   - Results: ann_citation_prediction/results/

✅ LSTM: Ready to run (0/7,500)
   - Files created and configured
   - Results will be saved to: lstm_citation_prediction/results/

✅ CNN: Ready to run (0/7,500)
   - Files created and configured
   - Results will be saved to: cnn_citation_prediction/results/

✅ RNN: Ready to run (0/7,500)
   - Files created and configured
   - Results will be saved to: rnn_citation_prediction/results/

================================================================================
ESTIMATED RUNTIMES
================================================================================

Based on ANN performance (~0.39 minutes per experiment):

- LSTM: ~49 hours (7,500 × 0.39 min ≈ 2,925 min)
- CNN: ~49 hours (similar to ANN/LSTM)
- RNN: ~49 hours (similar to ANN/LSTM)

RECOMMENDATION: Run all three in parallel on different terminals/sessions

================================================================================
ARCHITECTURE COMPARISON
================================================================================

MLP/ANN:
  - Fully connected layers: [128, 64, 32]
  - Direct feature-to-output mapping
  - No spatial/temporal assumptions

LSTM:
  - Hidden dim: 64, Layers: 2
  - Gated recurrent units (forget, input, output gates)
  - Designed for sequences (overkill for 2 static features)

CNN:
  - Filters: [64, 32, 16], Kernel: [3, 3, 3]
  - FC layers: [64, 32]
  - 1D convolutions for local pattern extraction

RNN:
  - Hidden size: 64, Layers: 2
  - Vanilla recurrent connections (no gating)
  - Gradient clipping for stability

================================================================================
RESULTS STRUCTURE
================================================================================

Each model will generate:
  - all_results.csv (all 7,500 experiments with metrics)
  - top10_configurations.csv (best 10 by R²)
  - summary_report.txt (statistics and best results)
  - experiment_XXXXX/ folders (individual predictions and configs)

================================================================================
FILES CREATED
================================================================================

lstm_citation_prediction/
  ├── lstm_model.py ✅
  ├── lstm_trainer.py ✅
  ├── lstm_2021_tfidf_only.py ✅
  ├── README.md ✅
  └── results/ (empty, ready for experiments)

cnn_citation_prediction/
  ├── cnn_model.py ✅
  ├── cnn_trainer.py ✅
  ├── cnn_2021_tfidf_only.py ✅
  ├── README.md ✅
  └── results/ (empty, ready for experiments)

rnn_citation_prediction/
  ├── rnn_model.py ✅
  ├── rnn_trainer.py ✅
  ├── rnn_2021_tfidf_only.py ✅
  ├── README.md ✅
  └── results/ (empty, ready for experiments)

================================================================================
NEXT STEPS
================================================================================

1. Wait for ANN to complete (~54 minutes)
   
2. Start LSTM search:
   cd /Users/swayam/citation-count/lstm_citation_prediction
   nohup /Users/swayam/citation-count/.venv/bin/python lstm_2021_tfidf_only.py > lstm_search.log 2>&1 &

3. Start CNN search:
   cd /Users/swayam/citation-count/cnn_citation_prediction
   nohup /Users/swayam/citation-count/.venv/bin/python cnn_2021_tfidf_only.py > cnn_search.log 2>&1 &

4. Start RNN search:
   cd /Users/swayam/citation-count/rnn_citation_prediction
   nohup /Users/swayam/citation-count/.venv/bin/python rnn_2021_tfidf_only.py > rnn_search.log 2>&1 &

5. Monitor all processes:
   ps aux | grep "_2021_tfidf_only.py" | grep -v grep

6. After all complete, compare results:
   - Best R² across all models
   - Best MAE/RMSE
   - Which architecture works best for 2-feature prediction
   - Training time comparisons

================================================================================
QUESTIONS THIS WILL ANSWER
================================================================================

1. Do complex architectures (LSTM, CNN, RNN) outperform simple MLPs for 2 features?
2. Is temporal/recurrent processing useful for static features?
3. Do convolutional filters extract useful patterns from 2 features?
4. What's the trade-off between model complexity and performance?
5. Which optimizer/activation/hyperparameters work best across architectures?

================================================================================
"""

print(__doc__)

# MLP Citation Prediction - Comprehensive Hyperparameter Search

## Overview

This project performs a comprehensive hyperparameter search to predict 2022 citation counts using historical citation data (2019-2021) and similarity metrics (TF-IDF and Jaccard). The system tests all combinations of hyperparameters across multiple train-test splits to identify the best-performing MLP configuration.

## Features

- **Comprehensive Grid Search**: Tests all combinations of hyperparameters
- **Multiple Train-Test Splits**: 50/50, 60/40, 70/30, 80/20, 90/10
- **Feature Engineering**: Uses historical citations, citation growth rates, trends, and similarity metrics
- **Early Stopping**: Prevents overfitting with patience=10
- **Production-Quality Code**: Modular architecture, comprehensive logging, reproducible results
- **Detailed Results**: Generates actual vs predicted values for each configuration

## Project Structure

```
mlp_citation_prediction/
├── src/
│   ├── data/
│   │   ├── dataset_loader.py      # Load and engineer features
│   │   ├── preprocess.py          # Data preprocessing and scaling
│   │   └── __init__.py
│   ├── models/
│   │   ├── mlp.py                 # MLP architecture
│   │   └── __init__.py
│   ├── training/
│   │   ├── train.py               # Training loop
│   │   ├── early_stopping.py     # Early stopping mechanism
│   │   └── __init__.py
│   ├── evaluation/
│   │   ├── metrics.py             # Regression metrics (R², MAE, RMSE)
│   │   ├── evaluate.py            # Model evaluation
│   │   └── __init__.py
│   ├── config/
│   │   └── best_config.yaml       # Best configuration (generated after search)
│   └── utils/
│       ├── seed.py                # Random seed utilities
│       ├── logger.py              # Logging utilities
│       └── __init__.py
├── results/                        # Generated results directory
│   ├── experiment_XXXXX/          # Individual experiment results
│   │   ├── predictions.csv        # Actual vs predicted values
│   │   └── config.json            # Experiment configuration
│   ├── all_results.csv            # All experiment results
│   ├── top5_configurations.csv    # Top 5 configurations
│   ├── aggregated_results.csv     # Results aggregated by configuration
│   └── summary_report.txt         # Comprehensive summary report
├── logs/                          # Training logs
├── hyperparameter_search.py       # Main hyperparameter search script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- pandas, numpy, scikit-learn
- See `requirements.txt` for full dependencies

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run Hyperparameter Search

```bash
python hyperparameter_search.py
```

This will:
1. Load citation data and similarity metrics
2. Engineer features from historical citations and similarity scores
3. Test all hyperparameter combinations across 5 train-test splits
4. Generate comprehensive results and reports

### Hyperparameter Search Space

- **Train-Test Splits**: 50/50, 60/40, 70/30, 80/20, 90/10
- **Epochs**: 50, 100, 200, 300 (with early stopping)
- **Batch Sizes**: 8, 16, 32, 64, 128
- **Learning Rates**: 1e-4, 5e-4, 1e-3, 3e-3, 1e-2
- **Optimizers**: Adam, RMSprop, SGD (momentum=0.9)
- **Activations**: ReLU, LeakyReLU, ELU, Tanh, Sigmoid

**Total Experiments**: 5 splits × 4 epochs × 5 batch sizes × 5 learning rates × 3 optimizers × 5 activations = **7,500 experiments**

### Fixed Architecture

- **Hidden Layers**: [128, 64, 32] (3-layer MLP)
- **Dropout**: 0.2
- **Batch Normalization**: True
- **Early Stopping Patience**: 10 epochs
- **Validation Split**: 20% of training data

## Features Used

### Historical Citation Features
- Citation counts for 2019, 2020, 2021
- Citation growth rates (2019-2020, 2020-2021)
- Cumulative citations
- Average citations
- Citation trend (linear slope)

### Similarity Features
- TF-IDF similarity: mean, max, min, std, median
- Jaccard similarity: mean, max, min, std, median

### Target Variable
- 2022 citation count (regression task)

## Output Files

### Individual Experiments
Each experiment generates:
- `experiment_XXXXX/predictions.csv`: Actual vs predicted values with errors
- `experiment_XXXXX/config.json`: Full configuration for that experiment

### Aggregated Results
- `all_results.csv`: All experiments with metrics
- `top5_configurations.csv`: Top 5 performing configurations
- `aggregated_results.csv`: Results averaged across splits
- `summary_report.txt`: Comprehensive analysis and best configuration

## Evaluation Metrics

- **R² Score**: Coefficient of determination (primary metric)
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error
- **MSE**: Mean Squared Error
- **MAPE**: Mean Absolute Percentage Error

## Best Configuration Selection

The best configuration is selected based on:
1. **Highest average R² score** across all train-test splits
2. Consistent performance (low standard deviation)
3. Good balance between training time and accuracy
4. Generalization across different data splits

## Reproducibility

- Fixed random seed (42) for all experiments
- Deterministic operations enabled
- Same data preprocessing for all experiments
- Comprehensive logging of all configurations and results

## Example Results

After running the search, check:
- `results/summary_report.txt` for the best configuration
- `results/top5_configurations.csv` for the top 5 performers
- Individual experiment folders for detailed predictions

## Notes

- Training on CPU may take several hours for 7,500 experiments
- GPU acceleration recommended for faster training
- Intermediate results saved every 50 experiments
- All configurations use the same train-test splits for fair comparison

## Citation

This project predicts citation counts for the arXiv 1992 dataset using historical citation patterns and topic similarity metrics derived from TF-IDF and Jaccard similarity analysis.

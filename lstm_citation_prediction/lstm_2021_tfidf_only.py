"""
LSTM Hyperparameter Search
Features:
1. 2021 citation count
2. TF-IDF overall similarity

NOTE:
- seq_len = 1 (static features)
- LSTM used as controlled comparison, not temporal model
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import json
import time
import logging
from itertools import product

# Add parent directory
sys.path.insert(0, str(Path(__file__).parent.parent / 'mlp_citation_prediction'))

from src.data.dataset_loader import CitationDatasetLoader
from src.training.early_stopping import EarlyStopping

from lstm_model import create_lstm_model
from lstm_trainer import LSTMTrainer, create_lstm_data_loaders

# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
RESULTS_DIR = Path(__file__).parent / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEARCH_SPACE = {
    'train_test_splits': [0.6, 0.7, 0.8],   # reduced for fairness + sanity
    'epochs': [50, 100, 200],
    'batch_sizes': [16, 32, 64],
    'learning_rates': [1e-4, 1e-3, 3e-3],
    'optimizers': ['adam'],
    'hidden_dims': [32, 64, 128],
    'num_layers': [1, 2],
}

DROPOUT = 0.2
EARLY_STOPPING_PATIENCE = 10

# ---------------------------------------------------------------------
# Single Experiment
# ---------------------------------------------------------------------
def run_single_experiment(
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    config,
    experiment_id,
    device
):

    model = create_lstm_model(
        input_dim=X_train.shape[-1],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        dropout=DROPOUT
    )

    trainer = LSTMTrainer(
        model=model,
        optimizer_name=config['optimizer'],
        learning_rate=config['learning_rate'],
        device=device
    )

    train_loader, val_loader = create_lstm_data_loaders(
        X_train, y_train,
        X_val, y_val,
        batch_size=config['batch_size']
    )

    early_stopping = EarlyStopping(
        patience=EARLY_STOPPING_PATIENCE,
        min_delta=1e-4
    )

    start = time.time()
    history = trainer.train(
        train_loader,
        val_loader,
        num_epochs=config['epochs'],
        early_stopping=early_stopping,
        verbose=False
    )
    train_time = time.time() - start

    predictions = trainer.predict(X_test)

    mse = np.mean((predictions - y_test) ** 2)
    mae = np.mean(np.abs(predictions - y_test))
    rmse = np.sqrt(mse)

    ss_res = np.sum((y_test - predictions) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        'experiment_id': experiment_id,
        **config,
        'r2': r2,
        'mae': mae,
        'rmse': rmse,
        'training_time': train_time,
        'best_val_loss': history['best_val_loss'],
        'final_epoch': history['final_epoch'],
        'num_parameters': model.count_parameters()
    }

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():

    device = (
        'cuda' if torch.cuda.is_available()
        else 'mps' if torch.backends.mps.is_available()
        else 'cpu'
    )
    logger.info(f"Using device: {device}")

    # ---------------- Load data ----------------
    loader = CitationDatasetLoader(
        excel_path='/Users/swayam/Downloads/1992.xlsx',
        tfidf_path='/Users/swayam/citation-count/outputs/tfidf_similarity_overall.csv',
        jaccard_path='/Users/swayam/citation-count/outputs/jaccard_similarity_overall.csv',
        target_year=2022,
        feature_years=[2021],
        use_overall_similarity=True
    )

    loader.load_data()
    loader.engineer_features()
    X, y = loader.prepare_data(drop_zeros=False)

    X = X[['2021', 'tfidf_similarity']]
    X_np = X.values.astype(np.float32)
    y_np = y.values.astype(np.float32)

    all_results = []
    experiment_id = 1

    param_combinations = list(product(
        SEARCH_SPACE['epochs'],
        SEARCH_SPACE['batch_sizes'],
        SEARCH_SPACE['learning_rates'],
        SEARCH_SPACE['optimizers'],
        SEARCH_SPACE['hidden_dims'],
        SEARCH_SPACE['num_layers']
    ))

    # ---------------- Experiments ----------------
    for train_split in SEARCH_SPACE['train_test_splits']:

        X_train, X_test, y_train, y_test = train_test_split(
            X_np, y_np, train_size=train_split, random_state=42
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # LSTM requires 3D input
        X_train = X_train[:, None, :]
        X_test = X_test[:, None, :]

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42
        )

        for params in param_combinations:

            config = {
                'train_split': train_split,
                'epochs': params[0],
                'batch_size': params[1],
                'learning_rate': params[2],
                'optimizer': params[3],
                'hidden_dim': params[4],
                'num_layers': params[5]
            }

            logger.info(f"Running exp {experiment_id} | {config}")

            result = run_single_experiment(
                X_tr, y_tr,
                X_val, y_val,
                X_test, y_test,
                config,
                experiment_id,
                device
            )

            all_results.append(result)
            experiment_id += 1

    # ---------------- Save results ----------------
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(RESULTS_DIR / 'all_results.csv', index=False)

    top10 = results_df.nlargest(10, 'r2')
    top10.to_csv(RESULTS_DIR / 'top10_configurations.csv', index=False)

    logger.info("✅ LSTM hyperparameter search complete")


if __name__ == '__main__':
    main()

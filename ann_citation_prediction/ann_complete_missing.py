"""
Complete Missing ANN Experiments
Runs only the 310 missing experiments from the previous 95% complete run
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import json
import time
import logging

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'mlp_citation_prediction'))

from src.data.dataset_loader import CitationDatasetLoader
from src.models.mlp import create_mlp_model
from src.training.train import MLPTrainer, create_data_loaders
from src.training.early_stopping import EarlyStopping

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Results directory
RESULTS_DIR = Path(__file__).parent / 'results'

# Fixed parameters (same as original)
HIDDEN_LAYERS = [128, 64, 32]
DROPOUT = 0.2
BATCH_NORM = True
EARLY_STOPPING_PATIENCE = 10

# Search space (same as original)
SEARCH_SPACE = {
    'train_test_splits': [0.5, 0.6, 0.7, 0.8, 0.9],
    'epochs': [50, 100, 200, 300],
    'batch_sizes': [8, 16, 32, 64, 128],
    'learning_rates': [1e-4, 5e-4, 1e-3, 3e-3, 1e-2],
    'optimizers': ['adam', 'rmsprop', 'sgd'],
    'activations': ['relu', 'leakyrelu', 'elu', 'tanh', 'sigmoid'],
}


def get_config_for_experiment_id(exp_id: int) -> dict:
    """
    Reconstruct the configuration for a given experiment ID.
    Experiment IDs map to: split_idx * 1500 + param_combination_idx
    """
    from itertools import product
    
    # Generate all param combinations (same order as original)
    param_combinations = list(product(
        SEARCH_SPACE['epochs'],
        SEARCH_SPACE['batch_sizes'],
        SEARCH_SPACE['learning_rates'],
        SEARCH_SPACE['optimizers'],
        SEARCH_SPACE['activations']
    ))
    
    # Determine which split and param combination
    split_idx = (exp_id - 1) // 1500  # 0-indexed
    param_idx = (exp_id - 1) % 1500
    
    train_split = SEARCH_SPACE['train_test_splits'][split_idx]
    params = param_combinations[param_idx]
    
    config = {
        'train_split': train_split,
        'epochs': params[0],
        'batch_size': params[1],
        'learning_rate': params[2],
        'optimizer': params[3],
        'activation': params[4]
    }
    
    return config


def run_single_experiment(
    X_train, y_train, X_test, y_test,
    config: dict,
    experiment_id: int,
    device: str
) -> dict:
    """Run a single experiment."""
    
    try:
        # Create model
        model = create_mlp_model(
            input_dim=X_train.shape[1],
            hidden_dims=HIDDEN_LAYERS,
            activation=config['activation'],
            dropout=DROPOUT,
            batch_norm=BATCH_NORM
        )
        
        # Create trainer
        trainer = MLPTrainer(
            model=model,
            optimizer_name=config['optimizer'],
            learning_rate=config['learning_rate'],
            device=device
        )
        
        # Create data loaders
        train_loader, val_loader = create_data_loaders(
            X_train, y_train,
            X_train, y_train,
            batch_size=config['batch_size']
        )
        
        # Early stopping
        early_stopping = EarlyStopping(
            patience=EARLY_STOPPING_PATIENCE,
            min_delta=0.0
        )
        
        # Train
        start_time = time.time()
        history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=config['epochs'],
            early_stopping=early_stopping,
            verbose=False
        )
        training_time = time.time() - start_time
        
        # Make predictions
        predictions = trainer.predict(X_test)
        
        # Compute metrics
        mse = np.mean((predictions - y_test) ** 2)
        mae = np.mean(np.abs(predictions - y_test))
        rmse = np.sqrt(mse)
        
        # R-squared
        ss_res = np.sum((y_test - predictions) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Save predictions
        exp_dir = RESULTS_DIR / f'experiment_{experiment_id:05d}'
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        pred_df = pd.DataFrame({
            'actual': y_test,
            'predicted': predictions
        })
        pred_df.to_csv(exp_dir / 'predictions.csv', index=False)
        
        # Save config
        config_full = {
            **config,
            'hidden_layers': HIDDEN_LAYERS,
            'dropout': DROPOUT,
            'batch_norm': BATCH_NORM,
            'early_stopping_patience': EARLY_STOPPING_PATIENCE
        }
        with open(exp_dir / 'config.json', 'w') as f:
            json.dump(config_full, f, indent=2)
        
        result = {
            'experiment_id': experiment_id,
            **config,
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'training_time': training_time,
            'final_epoch': history['final_epoch'],
            'best_val_loss': history['best_val_loss']
        }
        
        logger.info(f"Exp {experiment_id}: R²={r2:.4f}, MAE={mae:.2f}, RMSE={rmse:.2f}")
        
        return result
        
    except Exception as e:
        logger.error(f"Experiment {experiment_id} failed: {str(e)}")
        return {
            'experiment_id': experiment_id,
            **config,
            'error': str(e)
        }


def main():
    """Run only missing experiments."""
    
    print('=' * 80)
    print('COMPLETING MISSING ANN EXPERIMENTS')
    print('Running only the 310 missing experiments')
    print('=' * 80)
    
    # Load missing experiment IDs
    missing_file = RESULTS_DIR / 'missing_experiments.txt'
    with open(missing_file, 'r') as f:
        missing_ids = [int(line.strip()) for line in f]
    
    logger.info(f"Found {len(missing_ids)} missing experiments")
    
    # Device selection
    if torch.cuda.is_available():
        device = 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    
    logger.info(f"Using device: {device}")
    
    # Load data
    logger.info("Loading dataset...")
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
    
    # Keep only 2021 and tfidf_similarity
    X = X[['2021', 'tfidf_similarity']]
    
    logger.info(f"Dataset shape: {X.shape}")
    logger.info(f"Features: {X.columns.tolist()}")
    
    # Convert to numpy
    X_np = X.values
    y_np = y.values
    
    # Run missing experiments
    new_results = []
    
    for idx, exp_id in enumerate(missing_ids, 1):
        logger.info(f"\nProgress: {idx}/{len(missing_ids)} - Running experiment {exp_id}")
        
        # Get configuration for this experiment
        config = get_config_for_experiment_id(exp_id)
        train_split = config['train_split']
        test_split = 1 - train_split
        
        # Split data (same random seed as original)
        X_train, X_test, y_train, y_test = train_test_split(
            X_np, y_np,
            train_size=train_split,
            random_state=42,
            shuffle=True
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Run experiment
        result = run_single_experiment(
            X_train_scaled, y_train,
            X_test_scaled, y_test,
            config,
            exp_id,
            device
        )
        
        new_results.append(result)
    
    # Load existing results and merge
    logger.info("\nMerging with existing results...")
    existing_df = pd.read_csv(RESULTS_DIR / 'all_results.csv')
    new_df = pd.DataFrame(new_results)
    
    # Combine and sort by experiment_id
    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    combined_df = combined_df.sort_values('experiment_id').reset_index(drop=True)
    
    # Save complete results
    combined_df.to_csv(RESULTS_DIR / 'all_results_complete.csv', index=False)
    logger.info(f"✅ Saved complete results: {len(combined_df)} experiments")
    
    # Generate top 10
    valid_results = combined_df[~combined_df['r2'].isna()].copy()
    top10 = valid_results.nlargest(10, 'r2')
    
    print(f"\n{'=' * 80}")
    print("TOP 10 CONFIGURATIONS (by R²)")
    print(f"{'=' * 80}")
    print(top10[['experiment_id', 'train_split', 'epochs', 'batch_size', 
                  'learning_rate', 'optimizer', 'activation', 'r2', 'mae', 'rmse']])
    
    top10.to_csv(RESULTS_DIR / 'top10_configurations.csv', index=False)
    
    print(f"\n✅ COMPLETE! All 7,500 experiments finished.")
    print(f"Results saved to: {RESULTS_DIR / 'all_results_complete.csv'}")


if __name__ == '__main__':
    main()

"""
CNN Hyperparameter Search for Citation Prediction
Features: 2021 citation count + TF-IDF overall similarity

NO DERIVED FEATURES - Using only 2 raw features:
1. 2021 citation count
2. TF-IDF overall similarity
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import json
import time
import logging
from itertools import product

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'mlp_citation_prediction'))

from src.data.dataset_loader import CitationDatasetLoader
from src.training.early_stopping import EarlyStopping
from cnn_model import create_cnn_model
from cnn_trainer import CNNTrainer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Results directory
RESULTS_DIR = Path(__file__).parent / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Fixed CNN architecture
NUM_FILTERS = [64, 32, 16]
KERNEL_SIZES = [3, 3, 3]
POOL_SIZES = [1, 1, 1]  # No pooling for small feature space
FC_DIMS = [64, 32]
DROPOUT = 0.2
EARLY_STOPPING_PATIENCE = 10

# Search space
SEARCH_SPACE = {
    'train_test_splits': [0.5, 0.6, 0.7, 0.8, 0.9],
    'epochs': [50, 100, 200, 300],
    'batch_sizes': [8, 16, 32, 64, 128],
    'learning_rates': [1e-4, 5e-4, 1e-3, 3e-3, 1e-2],
    'optimizers': ['adam', 'rmsprop', 'sgd'],
    'activations': ['relu', 'leakyrelu', 'elu', 'tanh', 'sigmoid'],
}


def create_data_loaders(X_train, y_train, X_val, y_val, batch_size):
    """Create PyTorch data loaders."""
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).reshape(-1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val).reshape(-1)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader


def run_single_experiment(
    X_train, y_train, X_test, y_test,
    config: dict,
    experiment_id: int,
    device: str
) -> dict:
    """Run a single experiment."""
    
    try:
        # Create model
        model = create_cnn_model(
            input_dim=X_train.shape[1],
            num_filters=NUM_FILTERS,
            kernel_sizes=KERNEL_SIZES,
            pool_sizes=POOL_SIZES,
            fc_dims=FC_DIMS,
            dropout=DROPOUT,
            activation=config['activation']
        )
        
        # Create trainer
        trainer = CNNTrainer(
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
            'num_filters': NUM_FILTERS,
            'kernel_sizes': KERNEL_SIZES,
            'pool_sizes': POOL_SIZES,
            'fc_dims': FC_DIMS,
            'dropout': DROPOUT,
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
    """Main hyperparameter search."""
    
    print('=' * 80)
    print('CNN HYPERPARAMETER SEARCH - 2021 + TF-IDF ONLY')
    print('=' * 80)
    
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
    
    # Verify features
    assert X.shape[1] == 2, f"Expected 2 features, got {X.shape[1]}"
    assert '2021' in X.columns and 'tfidf_similarity' in X.columns
    
    # Convert to numpy
    X_np = X.values
    y_np = y.values
    
    # Generate all combinations
    param_combinations = list(product(
        SEARCH_SPACE['epochs'],
        SEARCH_SPACE['batch_sizes'],
        SEARCH_SPACE['learning_rates'],
        SEARCH_SPACE['optimizers'],
        SEARCH_SPACE['activations']
    ))
    
    total_experiments = len(SEARCH_SPACE['train_test_splits']) * len(param_combinations)
    logger.info(f"Total experiments to run: {total_experiments}")
    
    # Run experiments
    all_results = []
    experiment_id = 1
    
    for split_idx, train_split in enumerate(SEARCH_SPACE['train_test_splits'], 1):
        test_split = 1 - train_split
        logger.info(f"\n{'='*80}")
        logger.info(f"SPLIT {split_idx}/5: Train={train_split:.0%}, Test={test_split:.0%}")
        logger.info(f"{'='*80}")
        
        # Split data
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
        
        # Run all parameter combinations for this split
        for param_idx, params in enumerate(param_combinations, 1):
            config = {
                'train_split': train_split,
                'epochs': params[0],
                'batch_size': params[1],
                'learning_rate': params[2],
                'optimizer': params[3],
                'activation': params[4]
            }
            
            logger.info(f"\nSplit {split_idx}, Exp {param_idx}/{len(param_combinations)} "
                       f"(Overall: {experiment_id}/{total_experiments})")
            
            result = run_single_experiment(
                X_train_scaled, y_train,
                X_test_scaled, y_test,
                config,
                experiment_id,
                device
            )
            
            all_results.append(result)
            experiment_id += 1
            
            # Save progress every 50 experiments
            if experiment_id % 50 == 0:
                df = pd.DataFrame(all_results)
                df.to_csv(RESULTS_DIR / 'all_results.csv', index=False)
                logger.info(f"💾 Saved progress: {len(all_results)} experiments")
    
    # Save final results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(RESULTS_DIR / 'all_results.csv', index=False)
    
    # Generate top 10
    valid_results = results_df[~results_df['r2'].isna()].copy()
    top10 = valid_results.nlargest(10, 'r2')
    
    print(f"\n{'=' * 80}")
    print("TOP 10 CONFIGURATIONS (by R²)")
    print(f"{'=' * 80}")
    print(top10[['experiment_id', 'train_split', 'epochs', 'batch_size', 
                  'learning_rate', 'optimizer', 'activation', 'r2', 'mae', 'rmse']])
    
    top10.to_csv(RESULTS_DIR / 'top10_configurations.csv', index=False)
    
    # Summary report
    with open(RESULTS_DIR / 'summary_report.txt', 'w') as f:
        f.write("CNN HYPERPARAMETER SEARCH SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Total experiments: {len(results_df)}\n")
        f.write(f"Successful: {len(valid_results)}\n")
        f.write(f"Failed: {len(results_df) - len(valid_results)}\n\n")
        f.write(f"Best R²: {valid_results['r2'].max():.4f}\n")
        f.write(f"Best MAE: {valid_results['mae'].min():.2f}\n")
        f.write(f"Best RMSE: {valid_results['rmse'].min():.2f}\n\n")
        f.write("Top 10 Configurations:\n")
        f.write(top10.to_string())
    
    print(f"\n✅ Complete! Results saved to {RESULTS_DIR}")


if __name__ == '__main__':
    main()

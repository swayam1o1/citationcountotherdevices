"""
ANN Hyperparameter Search for Citation Count Prediction
Similar to MLP but uses the MLP code as base (MLP is a type of ANN)
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'mlp_citation_prediction'))

from src.data.dataset_loader import CitationDatasetLoader
from src.models.mlp import create_mlp_model
from src.training.train import MLPTrainer, create_data_loaders
from src.training.early_stopping import EarlyStopping
from src.evaluation.metrics import compute_metrics
import torch
import pandas as pd
import numpy as np
from pathlib import Path
import json
import time
from tqdm import tqdm
from datetime import datetime
import logging

# Setup logging
log_dir = Path('logs')
log_dir.mkdir(exist_ok=True)
log_file = log_dir / f'ann_search_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Fixed architecture for consistency
HIDDEN_DIMS = [128, 64, 32]
DROPOUT = 0.2
BATCH_NORM = True

# Hyperparameter search space
TRAIN_TEST_SPLITS = [0.5, 0.6, 0.7, 0.8, 0.9]  # 50/50, 60/40, 70/30, 80/20, 90/10
EPOCHS_OPTIONS = [50, 100, 200, 300]
BATCH_SIZE_OPTIONS = [8, 16, 32, 64, 128]
LEARNING_RATE_OPTIONS = [1e-4, 5e-4, 1e-3, 3e-3, 1e-2]
OPTIMIZER_OPTIONS = ['adam', 'rmsprop', 'sgd']
ACTIVATION_OPTIONS = ['relu', 'leakyrelu', 'elu', 'tanh', 'sigmoid']

# Paths
DATA_PATH = Path('/Users/swayam/Downloads/1992.xlsx')
TFIDF_PATH = Path('/Users/swayam/citation-count/outputs/tfidf_similarity.csv')
JACCARD_PATH = Path('/Users/swayam/citation-count/outputs/jaccard_similarity.csv')
RESULTS_DIR = Path('results')
RESULTS_DIR.mkdir(exist_ok=True)


def run_single_experiment(
    experiment_id,
    train_ratio,
    max_epochs,
    batch_size,
    learning_rate,
    optimizer_name,
    activation,
    X,
    y,
    device
):
    """Run a single ANN training experiment."""
    
    try:
        # Get data splits
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, train_size=train_ratio, random_state=42
        )
        
        # Convert to tensors
        import torch
        X_train = torch.FloatTensor(X_train.values)
        X_test = torch.FloatTensor(X_test.values)
        y_train = torch.FloatTensor(y_train.values)
        y_test = torch.FloatTensor(y_test.values)
        
        input_dim = X_train.shape[1]
        
        # Create model
        model = create_mlp_model(
            input_dim=input_dim,
            hidden_dims=HIDDEN_DIMS,
            activation=activation,
            dropout=DROPOUT,
            batch_norm=BATCH_NORM,
            device=device
        )
        
        # Create data loaders
        train_loader, val_loader, test_loader = create_data_loaders(
            X_train, y_train, X_test, y_test,
            batch_size=batch_size,
            val_split=0.1
        )
        
        # Create trainer
        trainer = MLPTrainer(
            model=model,
            optimizer_name=optimizer_name,
            learning_rate=learning_rate,
            device=device
        )
        
        # Early stopping
        early_stopping = EarlyStopping(patience=10, min_delta=1e-4)
        
        # Train
        start_time = time.time()
        history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=max_epochs,
            early_stopping=early_stopping
        )
        training_time = time.time() - start_time
        
        # Get predictions
        y_pred = trainer.predict(test_loader)
        
        # Compute metrics
        metrics = compute_metrics(y_test.numpy(), y_pred)
        
        # Save predictions
        exp_dir = RESULTS_DIR / f'experiment_{experiment_id:05d}'
        exp_dir.mkdir(exist_ok=True)
        
        predictions_df = pd.DataFrame({
            'paper_id': range(len(y_test)),
            'actual': y_test.numpy(),
            'predicted': y_pred,
            'error': y_test.numpy() - y_pred,
            'abs_error': np.abs(y_test.numpy() - y_pred),
            'squared_error': (y_test.numpy() - y_pred) ** 2
        })
        predictions_df.to_csv(exp_dir / 'predictions.csv', index=False)
        
        # Save config
        config = {
            'experiment_id': experiment_id,
            'split_ratio': f'{int(train_ratio*100)}%/{int((1-train_ratio)*100)}%',
            'train_size': len(X_train),
            'test_size': len(X_test),
            'max_epochs': max_epochs,
            'final_epoch': len(history['train_loss']),
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'optimizer': optimizer_name,
            'activation': activation,
            'hidden_dims': HIDDEN_DIMS,
            'dropout': DROPOUT,
            'batch_norm': BATCH_NORM,
            'training_time': training_time
        }
        
        with open(exp_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        # Return results
        result = {
            'experiment_id': experiment_id,
            'split_idx': TRAIN_TEST_SPLITS.index(train_ratio),
            'split_ratio': config['split_ratio'],
            'train_ratio': train_ratio,
            'test_ratio': 1 - train_ratio,
            'max_epochs': max_epochs,
            'final_epoch': config['final_epoch'],
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'optimizer': optimizer_name,
            'activation': activation,
            'training_time': training_time,
            'val_r2': history['val_r2'][-1],
            'val_mae': history['val_mae'][-1],
            'val_rmse': history['val_rmse'][-1],
            'test_r2': metrics['r2'],
            'test_mae': metrics['mae'],
            'test_rmse': metrics['rmse'],
            'test_mse': metrics['mse']
        }
        
        logger.info(f"Experiment {experiment_id:05d} completed - Test R²: {metrics['r2']:.6f}, MAE: {metrics['mae']:.4f}")
        
        return result
        
    except Exception as e:
        logger.error(f"Experiment {experiment_id:05d} failed: {str(e)}")
        return None


def main():
    logger.info("="*80)
    logger.info("ANN HYPERPARAMETER SEARCH FOR CITATION COUNT PREDICTION")
    logger.info("="*80)
    logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Setup device
    device = torch.device('mps' if torch.backends.mps.is_available() else 
                         'cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load data
    logger.info("Loading dataset...")
    loader = CitationDatasetLoader(
        excel_path=DATA_PATH,
        tfidf_path=TFIDF_PATH,
        jaccard_path=JACCARD_PATH,
        target_year=2022
    )
    loader.load_data()
    loader.engineer_features()
    X, y = loader.prepare_data(drop_zeros=False)
    
    logger.info(f"Dataset loaded: {len(X)} papers, {len(X.columns)} features")
    logger.info(f"Feature columns: {X.columns.tolist()}")
    
    # Calculate total experiments
    total_experiments = (
        len(TRAIN_TEST_SPLITS) *
        len(EPOCHS_OPTIONS) *
        len(BATCH_SIZE_OPTIONS) *
        len(LEARNING_RATE_OPTIONS) *
        len(OPTIMIZER_OPTIONS) *
        len(ACTIVATION_OPTIONS)
    )
    
    logger.info(f"\nSearch Space:")
    logger.info(f"  Train/Test Splits: {len(TRAIN_TEST_SPLITS)} ({TRAIN_TEST_SPLITS})")
    logger.info(f"  Epochs: {len(EPOCHS_OPTIONS)} ({EPOCHS_OPTIONS})")
    logger.info(f"  Batch Sizes: {len(BATCH_SIZE_OPTIONS)} ({BATCH_SIZE_OPTIONS})")
    logger.info(f"  Learning Rates: {len(LEARNING_RATE_OPTIONS)} ({LEARNING_RATE_OPTIONS})")
    logger.info(f"  Optimizers: {len(OPTIMIZER_OPTIONS)} ({OPTIMIZER_OPTIONS})")
    logger.info(f"  Activations: {len(ACTIVATION_OPTIONS)} ({ACTIVATION_OPTIONS})")
    logger.info(f"\nTotal experiments: {total_experiments}")
    logger.info("="*80)
    
    # Run experiments
    all_results = []
    experiment_id = 1
    
    with tqdm(total=total_experiments, desc="Running ANN experiments") as pbar:
        for split in TRAIN_TEST_SPLITS:
            for epochs in EPOCHS_OPTIONS:
                for batch_size in BATCH_SIZE_OPTIONS:
                    for lr in LEARNING_RATE_OPTIONS:
                        for optimizer in OPTIMIZER_OPTIONS:
                            for activation in ACTIVATION_OPTIONS:
                                result = run_single_experiment(
                                    experiment_id=experiment_id,
                                    train_ratio=split,
                                    max_epochs=epochs,
                                    batch_size=batch_size,
                                    learning_rate=lr,
                                    optimizer_name=optimizer,
                                    activation=activation,
                                    X=X,
                                    y=y,
                                    device=device
                                )
                                
                                if result is not None:
                                    all_results.append(result)
                                
                                experiment_id += 1
                                pbar.update(1)
    
    # Save all results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(RESULTS_DIR / 'all_results.csv', index=False)
    
    logger.info(f"\n{'='*80}")
    logger.info(f"ANN HYPERPARAMETER SEARCH COMPLETED!")
    logger.info(f"{'='*80}")
    logger.info(f"Total experiments: {len(all_results)}")
    logger.info(f"Failed experiments: {total_experiments - len(all_results)}")
    logger.info(f"Results saved to: {RESULTS_DIR / 'all_results.csv'}")
    
    # Find top performers
    top5 = results_df.nlargest(5, 'test_r2')
    
    logger.info(f"\nTop 5 ANN configurations by test R²:")
    for idx, row in enumerate(top5.itertuples(), 1):
        logger.info(f"\nRank {idx}:")
        logger.info(f"  Test R²: {row.test_r2:.6f}")
        logger.info(f"  MAE: {row.test_mae:.4f}")
        logger.info(f"  Split: {row.split_ratio}")
        logger.info(f"  Config: epochs={row.max_epochs}, batch={row.batch_size}, lr={row.learning_rate}, opt={row.optimizer}, act={row.activation}")
    
    logger.info(f"\n{'='*80}")
    logger.info(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"{'='*80}")


if __name__ == '__main__':
    main()

"""
ANN Hyperparameter Search - Using 2019, 2020, 2021 citations (all 3 years)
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
from sklearn.model_selection import train_test_split

# Setup logging
log_dir = Path('logs')
log_dir.mkdir(exist_ok=True)
log_file = log_dir / f'ann_all_years_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Fixed architecture
HIDDEN_DIMS = [128, 64, 32]
DROPOUT = 0.2
BATCH_NORM = True

# Hyperparameter search space
TRAIN_TEST_SPLITS = [0.5, 0.6, 0.7, 0.8, 0.9]
EPOCHS_OPTIONS = [50, 100, 200, 300]
BATCH_SIZE_OPTIONS = [8, 16, 32, 64, 128]
LEARNING_RATE_OPTIONS = [1e-4, 5e-4, 1e-3, 3e-3, 1e-2]
OPTIMIZER_OPTIONS = ['adam', 'rmsprop', 'sgd']
ACTIVATION_OPTIONS = ['relu', 'leakyrelu', 'elu', 'tanh', 'sigmoid']

# Paths
DATA_PATH = Path('/Users/swayam/Downloads/1992.xlsx')
TFIDF_PATH = Path('/Users/swayam/citation-count/outputs/tfidf_similarity.csv')
JACCARD_PATH = Path('/Users/swayam/citation-count/outputs/jaccard_similarity.csv')
RESULTS_DIR = Path('results_all_years')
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
    """Run a single experiment with given hyperparameters."""
    try:
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, train_size=train_ratio, random_state=42
        )
        
        # Create data loaders
        train_loader, test_loader = create_data_loaders(
            X_train.values, y_train.values,
            X_test.values, y_test.values,
            batch_size=batch_size
        )
        
        # Create model
        input_dim = X_train.shape[1]
        model = create_mlp_model(
            input_dim=input_dim,
            hidden_dims=HIDDEN_DIMS,
            output_dim=1,
            dropout=DROPOUT,
            activation=activation,
            batch_norm=BATCH_NORM
        ).to(device)
        
        # Setup optimizer
        if optimizer_name == 'adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        elif optimizer_name == 'rmsprop':
            optimizer = torch.optim.RMSprop(model.parameters(), lr=learning_rate)
        else:  # sgd
            optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
        
        # Setup trainer
        trainer = MLPTrainer(
            model=model,
            optimizer=optimizer,
            device=device
        )
        
        # Setup early stopping
        early_stopping = EarlyStopping(patience=10, min_delta=0.001)
        
        # Train
        train_losses = []
        test_losses = []
        
        for epoch in range(max_epochs):
            train_loss = trainer.train_epoch(train_loader)
            test_loss = trainer.evaluate(test_loader)
            
            train_losses.append(train_loss)
            test_losses.append(test_loss)
            
            if early_stopping(test_loss):
                logger.info(f"Exp {experiment_id}: Early stopping at epoch {epoch+1}")
                break
        
        # Get predictions
        model.eval()
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test.values).to(device)
            predictions = model(X_test_tensor).cpu().numpy().flatten()
        
        # Compute metrics
        metrics = compute_metrics(y_test.values, predictions)
        
        # Save results
        exp_dir = RESULTS_DIR / f'experiment_{experiment_id:05d}'
        exp_dir.mkdir(exist_ok=True)
        
        # Save predictions
        pred_df = pd.DataFrame({
            'actual': y_test.values,
            'predicted': predictions,
            'error': predictions - y_test.values,
            'abs_error': np.abs(predictions - y_test.values),
            'squared_error': (predictions - y_test.values) ** 2
        })
        pred_df.to_csv(exp_dir / 'predictions.csv', index=False)
        
        # Save config
        config = {
            'experiment_id': experiment_id,
            'features': 'all_years_2019_2020_2021',
            'train_ratio': train_ratio,
            'test_ratio': 1 - train_ratio,
            'train_size': len(X_train),
            'test_size': len(X_test),
            'max_epochs': max_epochs,
            'actual_epochs': len(train_losses),
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'optimizer': optimizer_name,
            'activation': activation,
            'hidden_dims': HIDDEN_DIMS,
            'dropout': DROPOUT,
            'batch_norm': BATCH_NORM,
            'early_stopped': len(train_losses) < max_epochs
        }
        with open(exp_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        # Save metrics
        metrics_df = pd.DataFrame([metrics])
        metrics_df.to_csv(exp_dir / 'metrics.csv', index=False)
        
        return {
            'experiment_id': experiment_id,
            **config,
            **metrics
        }
        
    except Exception as e:
        logger.error(f"Experiment {experiment_id} failed: {str(e)}")
        return None


def main():
    logger.info("="*80)
    logger.info("ANN HYPERPARAMETER SEARCH - ALL YEARS (2019, 2020, 2021)")
    logger.info("="*80)
    logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Setup device
    device = torch.device('mps' if torch.backends.mps.is_available() else 
                         'cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load data with ALL years
    logger.info("Loading dataset with 2019, 2020, 2021...")
    loader = CitationDatasetLoader(
        excel_path=DATA_PATH,
        tfidf_path=TFIDF_PATH,
        jaccard_path=JACCARD_PATH,
        target_year=2022,
        feature_years=[2019, 2020, 2021]  # All 3 years
    )
    loader.load_data()
    loader.engineer_features()
    X, y = loader.prepare_data(drop_zeros=False)
    
    logger.info(f"Dataset loaded: {len(X)} papers, {X.shape[1]} features")
    logger.info(f"Features: {X.columns.tolist()}")
    
    # Calculate total experiments
    total_experiments = (len(TRAIN_TEST_SPLITS) * len(EPOCHS_OPTIONS) * 
                        len(BATCH_SIZE_OPTIONS) * len(LEARNING_RATE_OPTIONS) * 
                        len(OPTIMIZER_OPTIONS) * len(ACTIVATION_OPTIONS))
    logger.info(f"Total experiments: {total_experiments}")
    
    # Run experiments
    results = []
    experiment_id = 1
    
    with tqdm(total=total_experiments, desc="Running experiments") as pbar:
        for train_ratio in TRAIN_TEST_SPLITS:
            for max_epochs in EPOCHS_OPTIONS:
                for batch_size in BATCH_SIZE_OPTIONS:
                    for learning_rate in LEARNING_RATE_OPTIONS:
                        for optimizer_name in OPTIMIZER_OPTIONS:
                            for activation in ACTIVATION_OPTIONS:
                                result = run_single_experiment(
                                    experiment_id=experiment_id,
                                    train_ratio=train_ratio,
                                    max_epochs=max_epochs,
                                    batch_size=batch_size,
                                    learning_rate=learning_rate,
                                    optimizer_name=optimizer_name,
                                    activation=activation,
                                    X=X,
                                    y=y,
                                    device=device
                                )
                                
                                if result:
                                    results.append(result)
                                
                                experiment_id += 1
                                pbar.update(1)
    
    # Save all results
    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_DIR / 'all_results.csv', index=False)
    
    logger.info("="*80)
    logger.info(f"Completed {len(results)} / {total_experiments} experiments")
    logger.info(f"Results saved to {RESULTS_DIR}")
    logger.info(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("="*80)


if __name__ == '__main__':
    main()

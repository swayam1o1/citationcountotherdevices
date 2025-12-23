"""
Regenerate predictions for experiments that are missing them.
Re-runs only experiments with NOTE.txt (reconstructed folders).
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import json
import logging
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'mlp_citation_prediction'))

from src.data.dataset_loader import CitationDatasetLoader
from src.models.mlp import create_mlp_model
from src.training.train import MLPTrainer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('regenerate_predictions.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Paths
RESULTS_DIR = Path(__file__).parent / 'results'
CSV_FILE = RESULTS_DIR / 'all_results_complete_clean.csv'

# Fixed architecture (same as original)
HIDDEN_LAYERS = [128, 64, 32]
DROPOUT = 0.2
BATCH_NORM = True


def load_data():
    """Load the dataset (2 features only)."""
    logger.info("Loading data...")
    
    loader = CitationDatasetLoader(
        excel_path='/Users/swayam/Downloads/1992.xlsx',
        tfidf_path='../outputs/tfidf_similarity_overall.csv',
        jaccard_path='../outputs/jaccard_similarity_overall.csv',
        target_year=2022,
        feature_years=[2021],
        use_overall_similarity=True
    )
    
    loader.load_data()
    loader.engineer_features()
    X, y = loader.prepare_data(drop_zeros=False)
    
    # Keep only 2021 and tfidf_similarity
    X = X[['2021', 'tfidf_similarity']]
    
    logger.info(f"Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
    return X.values, y.values


def regenerate_predictions_for_experiment(exp_dir: Path, X: np.ndarray, y: np.ndarray, device: str):
    """Regenerate predictions for a single experiment."""
    
    exp_id = int(exp_dir.name.split('_')[1])
    config_file = exp_dir / 'config.json'
    predictions_file = exp_dir / 'predictions.csv'
    
    # Load config
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    try:
        # Split data according to config
        train_split = config['train_split']
        n_train = int(len(X) * train_split)
        
        X_train, X_test = X[:n_train], X[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]
        
        # Standardize
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Create model
        model = create_mlp_model(
            input_dim=X_train_scaled.shape[1],
            hidden_dims=config.get('hidden_layers', HIDDEN_LAYERS),
            activation=config['activation'],
            dropout=config.get('dropout', DROPOUT),
            batch_norm=config.get('batch_norm', BATCH_NORM)
        )
        
        # Create trainer
        trainer = MLPTrainer(
            model=model,
            optimizer_name=config['optimizer'],
            learning_rate=config['learning_rate'],
            device=device
        )
        
        # Create data loaders
        from src.training.train import create_data_loaders
        
        train_loader, _ = create_data_loaders(
            X_train_scaled, y_train,
            X_train_scaled, y_train,
            batch_size=config['batch_size']
        )
        
        # Train the model (no early stopping for regeneration)
        for epoch in range(config['epochs']):
            train_loss = trainer.train_epoch(train_loader)
        
        # Generate predictions
        predictions = trainer.predict(X_test_scaled)
        
        # Save predictions to CSV
        pred_df = pd.DataFrame({
            'actual': y_test,
            'predicted': predictions
        })
        pred_df.to_csv(predictions_file, index=False)
        
        return True, exp_id
        
    except Exception as e:
        logger.error(f"Experiment {exp_id} failed: {str(e)}")
        return False, exp_id


def main():
    """Main execution function."""
    
    logger.info("=" * 80)
    logger.info("REGENERATING PREDICTIONS FOR RECONSTRUCTED EXPERIMENTS")
    logger.info("=" * 80)
    
    # Device
    if torch.backends.mps.is_available():
        device = 'mps'
    elif torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'
    logger.info(f"Using device: {device}")
    
    # Load data once
    X, y = load_data()
    
    # Find all reconstructed experiments (those with NOTE.txt)
    all_exp_dirs = sorted(RESULTS_DIR.glob('experiment_*'))
    reconstructed_dirs = [d for d in all_exp_dirs if (d / 'NOTE.txt').exists()]
    
    logger.info(f"Found {len(reconstructed_dirs)} reconstructed experiments")
    logger.info("Starting prediction regeneration...")
    
    success_count = 0
    failed_count = 0
    
    for i, exp_dir in enumerate(reconstructed_dirs, 1):
        if i % 100 == 0:
            logger.info(f"Progress: {i}/{len(reconstructed_dirs)} ({100*i/len(reconstructed_dirs):.1f}%)")
        
        success, exp_id = regenerate_predictions_for_experiment(exp_dir, X, y, device)
        
        if success:
            success_count += 1
        else:
            failed_count += 1
    
    logger.info("=" * 80)
    logger.info(f"✅ Regeneration complete!")
    logger.info(f"   Success: {success_count}")
    logger.info(f"   Failed: {failed_count}")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()

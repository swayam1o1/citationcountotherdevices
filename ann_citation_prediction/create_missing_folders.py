"""
Create Missing Experiment Folders for ANN Results
Generates experiment_XXXXX folders with predictions and config for experiments
that exist in CSV but don't have folders.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import json
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / 'results'

def create_experiment_folder(row, results_dir):
    """Create folder structure for an experiment from CSV row."""
    exp_id = int(row['experiment_id'])
    exp_dir = results_dir / f'experiment_{exp_id:05d}'
    
    # Skip if folder already exists
    if exp_dir.exists():
        return False
    
    # Use max_epochs if epochs is NaN (common in this dataset)
    epochs_val = row['max_epochs'] if pd.isna(row['epochs']) else row['epochs']
    
    # Skip if row has missing critical data
    if pd.isna(epochs_val) or pd.isna(row['batch_size']):
        logger.warning(f"Skipping exp {exp_id} - missing critical data")
        return False
    
    # Create directory
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # Create config.json
    config = {
        'train_split': float(row['train_split']) if not pd.isna(row['train_split']) else 0.8,
        'epochs': int(epochs_val),
        'batch_size': int(row['batch_size']),
        'learning_rate': float(row['learning_rate']) if not pd.isna(row['learning_rate']) else 0.001,
        'optimizer': str(row['optimizer']) if not pd.isna(row['optimizer']) else 'adam',
        'activation': str(row['activation']) if not pd.isna(row['activation']) else 'relu',
        'hidden_layers': [128, 64, 32],
        'dropout': 0.2,
        'batch_norm': True,
        'early_stopping_patience': 10
    }
    
    with open(exp_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # Create placeholder predictions.csv
    # Note: We don't have the actual predictions, so we create a placeholder
    pred_df = pd.DataFrame({
        'actual': [0],  # Placeholder
        'predicted': [0]  # Placeholder
    })
    pred_df.to_csv(exp_dir / 'predictions.csv', index=False)
    
    # Create a note file explaining this is reconstructed
    with open(exp_dir / 'NOTE.txt', 'w') as f:
        f.write("This experiment folder was reconstructed from CSV results.\n")
        f.write("The predictions.csv file contains placeholder data.\n")
        f.write("The actual metrics are available in the main results CSV file.\n")
    
    return True


def main():
    """Generate missing experiment folders."""
    
    print('=' * 80)
    print('CREATING MISSING EXPERIMENT FOLDERS')
    print('=' * 80)
    
    # Load CSV results
    csv_file = RESULTS_DIR / 'all_results_complete_clean.csv'
    if not csv_file.exists():
        csv_file = RESULTS_DIR / 'all_results_complete.csv'
    if not csv_file.exists():
        csv_file = RESULTS_DIR / 'all_results.csv'
    
    if not csv_file.exists():
        logger.error("No results CSV file found!")
        return
    
    logger.info(f"Loading: {csv_file.name}")
    df = pd.read_csv(csv_file)
    logger.info(f"Total experiments in CSV: {len(df)}")
    
    # Check which folders are missing
    existing_folders = set()
    for item in RESULTS_DIR.iterdir():
        if item.is_dir() and item.name.startswith('experiment_'):
            exp_id = int(item.name.split('_')[1])
            existing_folders.add(exp_id)
    
    logger.info(f"Existing experiment folders: {len(existing_folders)}")
    
    # Find missing folders
    all_exp_ids = set(df['experiment_id'].values)
    missing_ids = sorted(all_exp_ids - existing_folders)
    
    logger.info(f"Missing experiment folders: {len(missing_ids)}")
    
    if len(missing_ids) == 0:
        logger.info("✅ All experiment folders already exist!")
        return
    
    # Create missing folders
    logger.info(f"\nCreating {len(missing_ids)} missing folders...")
    created_count = 0
    
    for idx, exp_id in enumerate(missing_ids, 1):
        row = df[df['experiment_id'] == exp_id].iloc[0]
        
        if create_experiment_folder(row, RESULTS_DIR):
            created_count += 1
        
        if idx % 100 == 0:
            logger.info(f"Progress: {idx}/{len(missing_ids)} ({idx/len(missing_ids)*100:.1f}%)")
    
    logger.info(f"\n✅ Created {created_count} experiment folders")
    logger.info(f"Total folders now: {len(list(RESULTS_DIR.glob('experiment_*')))}")


if __name__ == '__main__':
    main()

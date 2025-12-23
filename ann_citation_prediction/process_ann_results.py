#!/usr/bin/env python3
"""
Round ANN predictions to integers and compute accuracy metrics.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'mlp_citation_prediction'))

# Import from MLP project
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from tqdm import tqdm
import json


def round_and_compute_metrics(exp_dir):
    """Process a single ANN experiment."""
    predictions_file = exp_dir / 'predictions.csv'
    
    if not predictions_file.exists():
        return None
    
    try:
        # Read predictions
        df = pd.read_csv(predictions_file)
        
        # Round and clamp to 0
        df['predicted_rounded'] = df['predicted'].round(0).astype(int)
        df['predicted_rounded'] = df['predicted_rounded'].clip(lower=0)
        
        # Recalculate errors
        df['error_rounded'] = (df['actual'] - df['predicted_rounded']).astype(int)
        df['abs_error_rounded'] = np.abs(df['error_rounded']).astype(int)
        df['squared_error_rounded'] = (df['error_rounded'] ** 2).astype(int)
        
        # Save rounded predictions
        df.to_csv(exp_dir / 'predictions_rounded.csv', index=False)
        
        # Create clean integer file
        clean_df = df[['paper_id', 'actual', 'predicted_rounded', 'error_rounded', 
                       'abs_error_rounded', 'squared_error_rounded']].copy()
        clean_df.columns = ['paper_id', 'actual', 'predicted', 'error', 
                           'abs_error', 'squared_error']
        clean_df.to_csv(exp_dir / 'predictions_integers.csv', index=False)
        
        # Compute accuracy metrics
        exact_matches = (clean_df['actual'] == clean_df['predicted']).sum()
        total = len(clean_df)
        accuracy = (exact_matches / total) * 100
        
        within_1 = (clean_df['abs_error'] <= 1).sum()
        within_1_accuracy = (within_1 / total) * 100
        
        within_2 = (clean_df['abs_error'] <= 2).sum()
        within_2_accuracy = (within_2 / total) * 100
        
        mae = clean_df['abs_error'].mean()
        rmse = np.sqrt(clean_df['squared_error'].mean())
        
        # Read config
        config_file = exp_dir / 'config.json'
        if config_file.exists():
            with open(config_file, 'r') as f:
                config = json.load(f)
        else:
            config = {}
        
        return {
            'experiment_id': exp_dir.name.replace('experiment_', ''),
            'accuracy': accuracy,
            'exact_matches': exact_matches,
            'total_predictions': total,
            'within_1_accuracy': within_1_accuracy,
            'within_2_accuracy': within_2_accuracy,
            'mae': mae,
            'rmse': rmse,
            'split_ratio': config.get('split_ratio', 'N/A'),
            'max_epochs': config.get('max_epochs', 'N/A'),
            'batch_size': config.get('batch_size', 'N/A'),
            'learning_rate': config.get('learning_rate', 'N/A'),
            'optimizer': config.get('optimizer', 'N/A'),
            'activation': config.get('activation', 'N/A'),
        }
        
    except Exception as e:
        print(f"Error processing {exp_dir.name}: {e}")
        return None


def main():
    results_dir = Path('results')
    
    experiment_dirs = sorted([d for d in results_dir.iterdir() 
                             if d.is_dir() and d.name.startswith('experiment_')])
    
    print(f"Found {len(experiment_dirs)} ANN experiment directories")
    print("Processing predictions...")
    
    all_results = []
    
    for exp_dir in tqdm(experiment_dirs, desc="Processing ANN results"):
        result = round_and_compute_metrics(exp_dir)
        if result is not None:
            all_results.append(result)
    
    # Create DataFrame
    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values('accuracy', ascending=False)
    
    # Save results
    results_df.to_csv(results_dir / 'ann_accuracy_analysis.csv', index=False)
    
    print(f"\n{'='*80}")
    print("ANN ACCURACY ANALYSIS COMPLETE")
    print(f"{'='*80}")
    print(f"Experiments processed: {len(all_results)}")
    print(f"\nTop 10 by accuracy:")
    
    top10 = results_df.head(10)
    for idx, row in enumerate(top10.itertuples(), 1):
        print(f"\nRank {idx}: Experiment {row.experiment_id}")
        print(f"  Accuracy: {row.accuracy:.2f}% ({int(row.exact_matches)}/{int(row.total_predictions)})")
        print(f"  MAE: {row.mae:.4f}")
        print(f"  Config: {row.optimizer}, {row.activation}, LR={row.learning_rate}")
    
    # Save top 10
    top10_df = top10.copy()
    top10_df['predictions_file'] = top10_df['experiment_id'].apply(
        lambda x: f'experiment_{x}/predictions_integers.csv'
    )
    top10_df['config_file'] = top10_df['experiment_id'].apply(
        lambda x: f'experiment_{x}/config.json'
    )
    top10_df.to_csv(results_dir / 'TOP10_ANN_ACCURACY.csv', index=False)
    
    print(f"\n{'='*80}")
    print("Files saved:")
    print(f"  - ann_accuracy_analysis.csv (all results)")
    print(f"  - TOP10_ANN_ACCURACY.csv (top 10 models)")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()

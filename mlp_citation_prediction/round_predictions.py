#!/usr/bin/env python3
"""
Round predictions to nearest integer and recalculate metrics.
Creates predictions_rounded.csv in each experiment directory.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from tqdm import tqdm
import json


def compute_rounded_metrics(actual, predicted_rounded):
    """Compute metrics with rounded predictions."""
    r2 = r2_score(actual, predicted_rounded)
    mae = mean_absolute_error(actual, predicted_rounded)
    rmse = np.sqrt(mean_squared_error(actual, predicted_rounded))
    mse = mean_squared_error(actual, predicted_rounded)
    
    # MAPE with epsilon to avoid division by zero
    epsilon = 1e-10
    mape = np.mean(np.abs((actual - predicted_rounded) / (actual + epsilon))) * 100
    
    return {
        'r2': r2,
        'mae': mae,
        'rmse': rmse,
        'mse': mse,
        'mape': mape
    }


def round_predictions_for_experiment(exp_dir):
    """Process a single experiment directory."""
    predictions_file = exp_dir / 'predictions.csv'
    
    if not predictions_file.exists():
        return None
    
    try:
        # Read predictions
        df = pd.read_csv(predictions_file)
        
        # Round predictions to nearest integer - ensure it's actually an integer
        # Also clamp negative values to 0 (citations can't be negative)
        df['predicted_rounded'] = df['predicted'].round(0).astype(int)
        df['predicted_rounded'] = df['predicted_rounded'].clip(lower=0)
        
        # Recalculate errors with rounded predictions - also ensure integers
        df['error_rounded'] = (df['actual'] - df['predicted_rounded']).astype(int)
        df['abs_error_rounded'] = np.abs(df['error_rounded']).astype(int)
        df['squared_error_rounded'] = (df['error_rounded'] ** 2).astype(int)
        
        # Save rounded predictions
        rounded_file = exp_dir / 'predictions_rounded.csv'
        df.to_csv(rounded_file, index=False)
        
        # Calculate metrics
        metrics_original = {
            'r2': r2_score(df['actual'], df['predicted']),
            'mae': mean_absolute_error(df['actual'], df['predicted']),
            'rmse': np.sqrt(mean_squared_error(df['actual'], df['predicted']))
        }
        
        metrics_rounded = compute_rounded_metrics(df['actual'], df['predicted_rounded'])
        
        # Read config to get hyperparameters
        config_file = exp_dir / 'config.json'
        if config_file.exists():
            with open(config_file, 'r') as f:
                config = json.load(f)
        else:
            config = {}
        
        return {
            'experiment_id': exp_dir.name.replace('experiment_', ''),
            'original_r2': metrics_original['r2'],
            'original_mae': metrics_original['mae'],
            'original_rmse': metrics_original['rmse'],
            'rounded_r2': metrics_rounded['r2'],
            'rounded_mae': metrics_rounded['mae'],
            'rounded_rmse': metrics_rounded['rmse'],
            'rounded_mse': metrics_rounded['mse'],
            'rounded_mape': metrics_rounded['mape'],
            'r2_difference': metrics_original['r2'] - metrics_rounded['r2'],
            'mae_difference': metrics_rounded['mae'] - metrics_original['mae'],
            'split_ratio': config.get('split_ratio', 'N/A'),
            'optimizer': config.get('optimizer', 'N/A'),
            'activation': config.get('activation', 'N/A'),
            'learning_rate': config.get('learning_rate', 'N/A')
        }
        
    except Exception as e:
        print(f"Error processing {exp_dir.name}: {e}")
        return None


def main():
    results_dir = Path('results')
    
    # Find all experiment directories
    experiment_dirs = sorted([d for d in results_dir.iterdir() 
                             if d.is_dir() and d.name.startswith('experiment_')])
    
    print(f"Found {len(experiment_dirs)} experiment directories")
    print("Processing predictions and creating rounded files...\n")
    
    # Process all experiments
    all_results = []
    failed = 0
    
    for exp_dir in tqdm(experiment_dirs, desc="Rounding predictions"):
        result = round_predictions_for_experiment(exp_dir)
        if result is not None:
            all_results.append(result)
        else:
            failed += 1
    
    # Create DataFrame with results
    results_df = pd.DataFrame(all_results)
    
    # Sort by rounded R²
    results_df = results_df.sort_values('rounded_r2', ascending=False)
    
    # Save comprehensive results
    output_file = results_dir / 'rounded_predictions_analysis.csv'
    results_df.to_csv(output_file, index=False)
    
    print(f"\n{'='*80}")
    print(f"PROCESSING COMPLETE!")
    print(f"{'='*80}")
    print(f"Experiments processed: {len(all_results)}")
    print(f"Failed: {failed}")
    print(f"\nResults saved to: {output_file}")
    
    # Generate summary statistics
    print(f"\n{'='*80}")
    print("ROUNDED PREDICTIONS ANALYSIS")
    print(f"{'='*80}\n")
    
    print("Overall Statistics:")
    print(f"  Average R² (original):  {results_df['original_r2'].mean():.6f} ± {results_df['original_r2'].std():.6f}")
    print(f"  Average R² (rounded):   {results_df['rounded_r2'].mean():.6f} ± {results_df['rounded_r2'].std():.6f}")
    print(f"  Average R² drop:        {results_df['r2_difference'].mean():.6f} ± {results_df['r2_difference'].std():.6f}")
    print(f"\n  Average MAE (original): {results_df['original_mae'].mean():.4f} ± {results_df['original_mae'].std():.4f}")
    print(f"  Average MAE (rounded):  {results_df['rounded_mae'].mean():.4f} ± {results_df['rounded_mae'].std():.4f}")
    print(f"  Average MAE increase:   {results_df['mae_difference'].mean():.4f} ± {results_df['mae_difference'].std():.4f}")
    
    # Top 10 with rounded predictions
    print(f"\n{'='*80}")
    print("TOP 10 MODELS (BY ROUNDED R²)")
    print(f"{'='*80}\n")
    
    top10 = results_df.head(10)
    for idx, row in enumerate(top10.itertuples(), 1):
        print(f"Rank {idx}:")
        print(f"  Experiment: {row.experiment_id}")
        print(f"  Split: {row.split_ratio}")
        print(f"  Optimizer: {row.optimizer}, Activation: {row.activation}, LR: {row.learning_rate}")
        print(f"  Original  - R²: {row.original_r2:.6f}, MAE: {row.original_mae:.4f}")
        print(f"  Rounded   - R²: {row.rounded_r2:.6f}, MAE: {row.rounded_mae:.4f}, RMSE: {row.rounded_rmse:.4f}")
        print(f"  Difference - ΔR²: {row.r2_difference:.6f}, ΔMAE: {row.mae_difference:.4f}")
        print()
    
    # Save top 10 rounded
    top10_file = results_dir / 'top10_models_rounded.csv'
    top10_df = results_df.head(10).copy()
    top10_df['predictions_file'] = top10_df['experiment_id'].apply(
        lambda x: f'experiment_{x}/predictions_rounded.csv'
    )
    top10_df['config_file'] = top10_df['experiment_id'].apply(
        lambda x: f'experiment_{x}/config.json'
    )
    top10_df.to_csv(top10_file, index=False)
    print(f"Top 10 rounded models saved to: {top10_file}")
    
    # Analyze impact by split ratio
    print(f"\n{'='*80}")
    print("IMPACT OF ROUNDING BY SPLIT RATIO")
    print(f"{'='*80}\n")
    
    for split in sorted(results_df['split_ratio'].unique()):
        split_data = results_df[results_df['split_ratio'] == split]
        print(f"{split}:")
        print(f"  Experiments: {len(split_data)}")
        print(f"  Avg R² drop: {split_data['r2_difference'].mean():.6f}")
        print(f"  Avg MAE increase: {split_data['mae_difference'].mean():.4f}")
        print()
    
    print(f"{'='*80}")
    print("DONE! All experiments now have predictions_rounded.csv")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()

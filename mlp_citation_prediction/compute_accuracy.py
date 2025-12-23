#!/usr/bin/env python3
"""
Compute accuracy (exact match rate) for all models with integer predictions.
Accuracy = percentage of predictions that exactly match the actual value.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json


def compute_accuracy_for_experiment(exp_dir):
    """Compute accuracy for a single experiment."""
    predictions_file = exp_dir / 'predictions_integers.csv'
    config_file = exp_dir / 'config.json'
    
    if not predictions_file.exists():
        return None
    
    try:
        # Read integer predictions
        df = pd.read_csv(predictions_file)
        
        # Calculate accuracy (exact matches)
        exact_matches = (df['actual'] == df['predicted']).sum()
        total = len(df)
        accuracy = (exact_matches / total) * 100
        
        # Also calculate other metrics
        mae = df['abs_error'].mean()
        rmse = np.sqrt((df['squared_error']).mean())
        
        # Within-1 accuracy (predictions within ±1 of actual)
        within_1 = (df['abs_error'] <= 1).sum()
        within_1_accuracy = (within_1 / total) * 100
        
        # Within-2 accuracy
        within_2 = (df['abs_error'] <= 2).sum()
        within_2_accuracy = (within_2 / total) * 100
        
        # Read config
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
    
    # Find all experiment directories
    experiment_dirs = sorted([d for d in results_dir.iterdir() 
                             if d.is_dir() and d.name.startswith('experiment_')])
    
    print(f"Found {len(experiment_dirs)} experiment directories")
    print("Computing accuracy for all models...\n")
    
    # Process all experiments
    all_results = []
    failed = 0
    
    for exp_dir in tqdm(experiment_dirs, desc="Computing accuracy"):
        result = compute_accuracy_for_experiment(exp_dir)
        if result is not None:
            all_results.append(result)
        else:
            failed += 1
    
    # Create DataFrame with results
    results_df = pd.DataFrame(all_results)
    
    # Sort by accuracy
    results_df = results_df.sort_values('accuracy', ascending=False)
    
    # Save comprehensive results
    output_file = results_dir / 'accuracy_analysis.csv'
    results_df.to_csv(output_file, index=False)
    
    print(f"\n{'='*80}")
    print(f"ACCURACY COMPUTATION COMPLETE!")
    print(f"{'='*80}")
    print(f"Experiments processed: {len(all_results)}")
    print(f"Failed: {failed}")
    print(f"\nResults saved to: {output_file}")
    
    # Generate summary statistics
    print(f"\n{'='*80}")
    print("ACCURACY ANALYSIS - ALL MODELS")
    print(f"{'='*80}\n")
    
    print("Overall Statistics:")
    print(f"  Average Accuracy (exact match):  {results_df['accuracy'].mean():.2f}% ± {results_df['accuracy'].std():.2f}%")
    print(f"  Average Within-1 Accuracy:       {results_df['within_1_accuracy'].mean():.2f}% ± {results_df['within_1_accuracy'].std():.2f}%")
    print(f"  Average Within-2 Accuracy:       {results_df['within_2_accuracy'].mean():.2f}% ± {results_df['within_2_accuracy'].std():.2f}%")
    print(f"  Highest Accuracy:                {results_df['accuracy'].max():.2f}%")
    print(f"  Lowest Accuracy:                 {results_df['accuracy'].min():.2f}%")
    
    # Top 10 by accuracy
    print(f"\n{'='*80}")
    print("TOP 10 MODELS BY ACCURACY (EXACT MATCH)")
    print(f"{'='*80}\n")
    
    top10 = results_df.head(10)
    for idx, row in enumerate(top10.itertuples(), 1):
        print(f"Rank {idx}: Experiment {row.experiment_id}")
        print(f"  🎯 Accuracy: {row.accuracy:.2f}% ({row.exact_matches}/{row.total_predictions} exact matches)")
        print(f"  📊 Within-1: {row.within_1_accuracy:.2f}% | Within-2: {row.within_2_accuracy:.2f}%")
        print(f"  📈 MAE: {row.mae:.4f} | RMSE: {row.rmse:.4f}")
        print(f"  ⚙️  Config: {row.split_ratio} | {row.optimizer} | {row.activation} | LR={row.learning_rate}")
        print()
    
    # Save top 10 accuracy models
    top10_file = results_dir / 'top10_models_by_accuracy.csv'
    top10_df = results_df.head(10).copy()
    top10_df['predictions_file'] = top10_df['experiment_id'].apply(
        lambda x: f'experiment_{x}/predictions_integers.csv'
    )
    top10_df['config_file'] = top10_df['experiment_id'].apply(
        lambda x: f'experiment_{x}/config.json'
    )
    top10_df.to_csv(top10_file, index=False)
    print(f"Top 10 by accuracy saved to: {top10_file}")
    
    # Analyze by split ratio
    print(f"\n{'='*80}")
    print("ACCURACY BY SPLIT RATIO")
    print(f"{'='*80}\n")
    
    for split in sorted(results_df['split_ratio'].unique()):
        split_data = results_df[results_df['split_ratio'] == split]
        print(f"{split}:")
        print(f"  Experiments: {len(split_data)}")
        print(f"  Avg Accuracy: {split_data['accuracy'].mean():.2f}%")
        print(f"  Best Accuracy: {split_data['accuracy'].max():.2f}%")
        print(f"  Avg Within-1: {split_data['within_1_accuracy'].mean():.2f}%")
        print()
    
    # Compare with original top models by R²
    print(f"{'='*80}")
    print("COMPARISON: TOP R² MODELS vs ACCURACY")
    print(f"{'='*80}\n")
    
    # Check if original top models file exists
    if (results_dir / 'top10_models.csv').exists():
        top_r2 = pd.read_csv(results_dir / 'top10_models.csv')
        print("Original Top 5 by R² - Now with Accuracy:")
        for idx, exp_id in enumerate(top_r2['experiment_id'].head(5), 1):
            exp_id_str = str(exp_id).zfill(5)
            acc_row = results_df[results_df['experiment_id'] == exp_id_str]
            if not acc_row.empty:
                print(f"  Rank {idx} (Exp {exp_id_str}): Accuracy = {acc_row.iloc[0]['accuracy']:.2f}%")
    
    print(f"\n{'='*80}")
    print("DONE! All accuracy metrics computed.")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()

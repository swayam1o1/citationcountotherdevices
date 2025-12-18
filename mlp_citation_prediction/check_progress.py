#!/usr/bin/env python3
"""
Quick script to check hyperparameter search progress.
"""
import pandas as pd
from pathlib import Path
import json

results_dir = Path(__file__).parent / 'results'

# Check if intermediate results exist
intermediate_file = results_dir / 'intermediate_results.csv'
all_results_file = results_dir / 'all_results.csv'

if all_results_file.exists():
    print("=" * 80)
    print("HYPERPARAMETER SEARCH COMPLETED!")
    print("=" * 80)
    df = pd.read_csv(all_results_file)
    print(f"\nTotal experiments completed: {len(df)}")
    print(f"\nTop 5 configurations by test R²:")
    print("-" * 80)
    top5 = df.nlargest(5, 'test_r2')
    for idx, row in top5.iterrows():
        print(f"\nRank {top5.index.get_loc(idx) + 1}:")
        print(f"  Test R²: {row['test_r2']:.6f}")
        print(f"  MAE: {row['test_mae']:.4f}")
        print(f"  Split: {row['split_ratio']}")
        print(f"  Config: epochs={row['max_epochs']}, batch={row['batch_size']}, "
              f"lr={row['learning_rate']}, opt={row['optimizer']}, act={row['activation']}")
    
    print("\n" + "=" * 80)
    print("Check results/summary_report.txt for full analysis!")
    print("=" * 80)

elif intermediate_file.exists():
    print("=" * 80)
    print("HYPERPARAMETER SEARCH IN PROGRESS")
    print("=" * 80)
    df = pd.read_csv(intermediate_file)
    print(f"\nExperiments completed so far: {len(df)}/7500")
    print(f"Progress: {len(df)/7500*100:.1f}%")
    
    # Current split
    current_split = df['split_idx'].max() + 1
    experiments_this_split = len(df[df['split_idx'] == df['split_idx'].max()])
    print(f"\nCurrently on Split {current_split}/5")
    print(f"Experiments in current split: {experiments_this_split}/1500")
    
    # Best so far
    print(f"\nBest R² so far: {df['test_r2'].max():.6f}")
    best_row = df.loc[df['test_r2'].idxmax()]
    print(f"  MAE: {best_row['test_mae']:.4f}")
    print(f"  Config: epochs={best_row['max_epochs']}, batch={best_row['batch_size']}, "
          f"lr={best_row['learning_rate']}, opt={best_row['optimizer']}, act={best_row['activation']}")
    
    # Estimated time remaining
    avg_time = df['training_time'].mean()
    experiments_remaining = 7500 - len(df)
    time_remaining_seconds = avg_time * experiments_remaining
    time_remaining_minutes = time_remaining_seconds / 60
    time_remaining_hours = time_remaining_minutes / 60
    
    print(f"\nEstimated time remaining: {time_remaining_hours:.1f} hours ({time_remaining_minutes:.0f} minutes)")
    print(f"Average training time per experiment: {avg_time:.2f}s")
    
    print("\n" + "=" * 80)
    print("Run this script again to check updated progress")
    print("=" * 80)

else:
    print("=" * 80)
    print("NO RESULTS YET")
    print("=" * 80)
    print("\nHyperparameter search may still be starting up...")
    print("Run this script again in a few minutes.")
    print("=" * 80)

# Count experiment directories
experiment_dirs = list(results_dir.glob('experiment_*'))
if experiment_dirs:
    print(f"\nExperiment directories created: {len(experiment_dirs)}")

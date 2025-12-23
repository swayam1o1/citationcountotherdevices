#!/usr/bin/env python3
"""
Create clean rounded prediction files with ONLY integer predictions.
Removes the original decimal 'predicted' column.
"""

import pandas as pd
from pathlib import Path
from tqdm import tqdm


def create_clean_rounded_file(exp_dir):
    """Create a clean version with only integer predictions."""
    predictions_file = exp_dir / 'predictions_rounded.csv'
    
    if not predictions_file.exists():
        return False
    
    try:
        # Read the rounded predictions
        df = pd.read_csv(predictions_file)
        
        # Create clean version with only relevant columns
        clean_df = df[['paper_id', 'actual', 'predicted_rounded', 'error_rounded', 
                       'abs_error_rounded', 'squared_error_rounded']].copy()
        
        # Rename columns to remove '_rounded' suffix for cleaner output
        clean_df.columns = ['paper_id', 'actual', 'predicted', 'error', 
                           'abs_error', 'squared_error']
        
        # Ensure predicted values are non-negative (citations can't be negative)
        clean_df['predicted'] = clean_df['predicted'].clip(lower=0)
        
        # Save clean version
        clean_file = exp_dir / 'predictions_integers.csv'
        clean_df.to_csv(clean_file, index=False)
        
        return True
        
    except Exception as e:
        print(f"Error processing {exp_dir.name}: {e}")
        return False


def main():
    results_dir = Path('results')
    
    # Find all experiment directories
    experiment_dirs = sorted([d for d in results_dir.iterdir() 
                             if d.is_dir() and d.name.startswith('experiment_')])
    
    print(f"Found {len(experiment_dirs)} experiment directories")
    print("Creating clean integer-only prediction files...\n")
    
    success = 0
    failed = 0
    
    for exp_dir in tqdm(experiment_dirs, desc="Creating clean files"):
        if create_clean_rounded_file(exp_dir):
            success += 1
        else:
            failed += 1
    
    print(f"\n{'='*80}")
    print(f"PROCESSING COMPLETE!")
    print(f"{'='*80}")
    print(f"Success: {success}")
    print(f"Failed: {failed}")
    print(f"\nCreated 'predictions_integers.csv' in each experiment directory")
    print(f"These files contain ONLY integer predictions (no decimals)")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()

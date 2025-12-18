"""
Model evaluation utilities.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional
import logging

from .metrics import compute_metrics

logger = logging.getLogger(__name__)


def evaluate_model(
    trainer,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict[str, float]:
    """
    Evaluate model on test set.
    
    Args:
        trainer: Trained MLPTrainer instance
        X_test: Test features
        y_test: Test targets
    
    Returns:
        Dictionary of evaluation metrics
    """
    logger.info("Evaluating model on test set...")
    
    # Make predictions
    y_pred = trainer.predict(X_test)
    
    # Compute metrics
    metrics = compute_metrics(y_test, y_pred)
    
    return metrics, y_pred


def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    paper_ids: Optional[np.ndarray] = None
):
    """
    Save actual vs predicted values to CSV.
    
    Args:
        y_true: True target values
        y_pred: Predicted values
        output_path: Path to save CSV
        paper_ids: Optional paper IDs
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    data = {
        'actual': y_true,
        'predicted': y_pred,
        'error': y_true - y_pred,
        'abs_error': np.abs(y_true - y_pred),
        'squared_error': (y_true - y_pred) ** 2
    }
    
    if paper_ids is not None:
        data['paper_id'] = paper_ids
        columns = ['paper_id', 'actual', 'predicted', 'error', 'abs_error', 'squared_error']
    else:
        columns = ['actual', 'predicted', 'error', 'abs_error', 'squared_error']
    
    df = pd.DataFrame(data)
    df = df[columns]
    
    df.to_csv(output_path, index=False)
    logger.info(f"Saved predictions to {output_path}")


def create_evaluation_report(
    metrics: Dict[str, float],
    config: Dict,
    output_path: Path
):
    """
    Create detailed evaluation report.
    
    Args:
        metrics: Evaluation metrics
        config: Model configuration
        output_path: Path to save report
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("MODEL EVALUATION REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("Configuration:\n")
        f.write("-" * 40 + "\n")
        for key, value in sorted(config.items()):
            f.write(f"  {key}: {value}\n")
        f.write("\n")
        
        f.write("Evaluation Metrics:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  R² Score:              {metrics['r2']:.6f}\n")
        f.write(f"  Mean Absolute Error:   {metrics['mae']:.6f}\n")
        f.write(f"  Root Mean Squared Error: {metrics['rmse']:.6f}\n")
        f.write(f"  Mean Squared Error:    {metrics['mse']:.6f}\n")
        if 'mape' in metrics:
            f.write(f"  Mean Absolute % Error: {metrics['mape']:.2f}%\n")
        f.write("\n")
        
        f.write("=" * 80 + "\n")
    
    logger.info(f"Saved evaluation report to {output_path}")

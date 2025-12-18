"""
Evaluation metrics for regression tasks.
"""
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from typing import Dict
import logging

logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Compute regression metrics.
    
    Args:
        y_true: True target values
        y_pred: Predicted values
    
    Returns:
        Dictionary of metric names and values
    """
    metrics = {
        'r2': r2_score(y_true, y_pred),
        'mae': mean_absolute_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'mse': mean_squared_error(y_true, y_pred)
    }
    
    # Additional metrics
    metrics['mape'] = compute_mape(y_true, y_pred)
    metrics['explained_variance'] = 1 - np.var(y_true - y_pred) / np.var(y_true)
    
    return metrics


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-10) -> float:
    """
    Compute Mean Absolute Percentage Error.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        epsilon: Small constant to avoid division by zero
    
    Returns:
        MAPE value
    """
    # Avoid division by zero
    mask = np.abs(y_true) > epsilon
    if not np.any(mask):
        return 0.0
    
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return mape


def log_metrics(metrics: Dict[str, float], phase: str = ""):
    """
    Log metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metrics
        phase: Phase name (train/val/test)
    """
    phase_str = f" [{phase}]" if phase else ""
    logger.info(f"Metrics{phase_str}:")
    logger.info(f"  R² Score:  {metrics['r2']:.6f}")
    logger.info(f"  MAE:       {metrics['mae']:.6f}")
    logger.info(f"  RMSE:      {metrics['rmse']:.6f}")
    logger.info(f"  MSE:       {metrics['mse']:.6f}")
    if 'mape' in metrics:
        logger.info(f"  MAPE:      {metrics['mape']:.2f}%")

"""
Logging utilities for experiment tracking.
"""
import logging
import sys
from pathlib import Path
from datetime import datetime


def setup_logger(
    name: str,
    log_dir: Path,
    log_level: int = logging.INFO
) -> logging.Logger:
    """
    Set up a logger with file and console handlers.
    
    Args:
        name: Logger name
        log_dir: Directory for log files
        log_level: Logging level (default: INFO)
    
    Returns:
        Configured logger instance
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    
    # Prevent duplicate handlers
    if logger.handlers:
        return logger
    
    # Create formatters
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_formatter = logging.Formatter(
        '%(levelname)s - %(message)s'
    )
    
    # File handler
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f'{name}_{timestamp}.log'
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(log_level)
    file_handler.setFormatter(file_formatter)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(console_formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def log_hyperparameters(logger: logging.Logger, config: dict):
    """
    Log hyperparameter configuration.
    
    Args:
        logger: Logger instance
        config: Configuration dictionary
    """
    logger.info("=" * 80)
    logger.info("HYPERPARAMETER CONFIGURATION")
    logger.info("=" * 80)
    for key, value in sorted(config.items()):
        logger.info(f"  {key}: {value}")
    logger.info("=" * 80)


def log_metrics(logger: logging.Logger, metrics: dict, phase: str = ""):
    """
    Log evaluation metrics.
    
    Args:
        logger: Logger instance
        metrics: Dictionary of metric names and values
        phase: Phase name (train/val/test)
    """
    phase_str = f" [{phase}]" if phase else ""
    logger.info(f"Metrics{phase_str}:")
    for metric_name, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"  {metric_name}: {value:.6f}")
        else:
            logger.info(f"  {metric_name}: {value}")

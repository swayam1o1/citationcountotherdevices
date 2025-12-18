"""
Data preprocessing utilities.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocess features for MLP training."""
    
    def __init__(self, scaler_type: str = 'standard'):
        """
        Initialize preprocessor.
        
        Args:
            scaler_type: Type of scaler ('standard', 'minmax', 'robust')
        """
        self.scaler_type = scaler_type
        self.scaler = None
        self.feature_names = None
        
        if scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        elif scaler_type == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")
    
    def fit(self, X: pd.DataFrame):
        """
        Fit scaler on training data.
        
        Args:
            X: Training features
        """
        self.feature_names = X.columns.tolist()
        self.scaler.fit(X)
        logger.info(f"Fitted {self.scaler_type} scaler on {X.shape[0]} samples")
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform features using fitted scaler.
        
        Args:
            X: Features to transform
        
        Returns:
            Scaled features as numpy array
        """
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call fit() first.")
        
        X_scaled = self.scaler.transform(X)
        return X_scaled
    
    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Fit scaler and transform features.
        
        Args:
            X: Features to fit and transform
        
        Returns:
            Scaled features as numpy array
        """
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled features.
        
        Args:
            X_scaled: Scaled features
        
        Returns:
            Original scale features
        """
        return self.scaler.inverse_transform(X_scaled)


def create_train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    val_split: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train and validation sets.
    
    Args:
        X: Features
        y: Target
        val_split: Validation split ratio (default: 0.2)
        random_state: Random seed
    
    Returns:
        Tuple of (X_train, X_val, y_train, y_val)
    """
    from sklearn.model_selection import train_test_split
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_split, random_state=random_state
    )
    
    logger.info(f"Split data: Train {X_train.shape[0]}, Val {X_val.shape[0]}")
    
    return X_train, X_val, y_train, y_val

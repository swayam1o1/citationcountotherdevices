"""
Training utilities for MLP models.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, Optional, Tuple
import time
import logging

from .early_stopping import EarlyStopping

logger = logging.getLogger(__name__)


class MLPTrainer:
    """Trainer for MLP models."""
    
    def __init__(
        self,
        model: nn.Module,
        optimizer_name: str = 'adam',
        learning_rate: float = 1e-3,
        device: str = 'cpu'
    ):
        """
        Initialize trainer.
        
        Args:
            model: MLP model
            optimizer_name: Optimizer name ('adam', 'rmsprop', 'sgd')
            learning_rate: Learning rate
            device: Device to train on
        """
        self.model = model
        self.device = device
        self.model.to(device)
        
        # Loss function (MSE for regression)
        self.criterion = nn.MSELoss()
        
        # Optimizer
        self.optimizer = self._create_optimizer(optimizer_name, learning_rate)
        
        self.train_losses = []
        self.val_losses = []
        
    def _create_optimizer(self, optimizer_name: str, lr: float):
        """Create optimizer."""
        optimizer_name = optimizer_name.lower()
        
        if optimizer_name == 'adam':
            return optim.Adam(self.model.parameters(), lr=lr)
        elif optimizer_name == 'rmsprop':
            return optim.RMSprop(self.model.parameters(), lr=lr)
        elif optimizer_name == 'sgd':
            return optim.SGD(self.model.parameters(), lr=lr, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def train_epoch(
        self,
        train_loader: DataLoader
    ) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(X_batch).view(-1)  # shape: (batch_size,)
            loss = self.criterion(outputs, y_batch)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(
        self,
        val_loader: DataLoader
    ) -> float:
        """
        Validate model.
        
        Args:
            val_loader: Validation data loader
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                outputs = self.model(X_batch).view(-1)  # shape: (batch_size,)
                loss = self.criterion(outputs, y_batch)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 100,
        early_stopping: Optional[EarlyStopping] = None,
        verbose: bool = True
    ) -> Dict:
        """
        Train model with early stopping.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Maximum number of epochs
            early_stopping: Early stopping object
            verbose: Whether to print progress
        
        Returns:
            Training history dictionary
        """
        start_time = time.time()
        best_val_loss = float('inf')
        best_epoch = 0
        
        self.train_losses = []
        self.val_losses = []
        
        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate(val_loader)
            self.val_losses.append(val_loss)
            
            # Track best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
            
            # Print progress
            if verbose and (epoch % 10 == 0 or epoch == 1):
                logger.info(f"Epoch {epoch}/{num_epochs} - "
                          f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            # Early stopping
            if early_stopping is not None:
                if early_stopping(val_loss, epoch):
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
        
        training_time = time.time() - start_time
        
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'final_epoch': epoch,
            'training_time': training_time
        }
        
        logger.info(f"Training completed in {training_time:.2f}s")
        logger.info(f"Best validation loss: {best_val_loss:.6f} at epoch {best_epoch}")
        
        return history
    
    def predict(
        self,
        X: np.ndarray
    ) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input features
        
        Returns:
            Predictions
        """
        self.model.eval()
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
        
        return predictions.cpu().numpy().reshape(-1)


def create_data_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 32
) -> Tuple[DataLoader, DataLoader]:
    """
    Create PyTorch data loaders.
    
    Args:
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        batch_size: Batch size
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Convert to tensors and ensure y is 1D (will be matched with squeezed output)
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).reshape(-1)  # Ensure 1D
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val).reshape(-1)  # Ensure 1D
    
    # Create datasets
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )
    
    return train_loader, val_loader

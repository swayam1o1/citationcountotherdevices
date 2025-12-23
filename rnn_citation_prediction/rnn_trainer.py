"""
RNN Trainer for Citation Count Prediction
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class RNNTrainer:
    """Trainer class for RNN models."""
    
    def __init__(
        self,
        model: nn.Module,
        optimizer_name: str = 'adam',
        learning_rate: float = 0.001,
        device: str = 'cpu'
    ):
        """
        Args:
            model: RNN model instance
            optimizer_name: Name of optimizer ('adam', 'rmsprop', 'sgd')
            learning_rate: Learning rate for optimizer
            device: Device to train on ('cpu', 'cuda', 'mps')
        """
        self.model = model
        self.device = device
        self.model.to(device)
        
        # Setup optimizer
        if optimizer_name.lower() == 'adam':
            self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        elif optimizer_name.lower() == 'rmsprop':
            self.optimizer = torch.optim.RMSprop(model.parameters(), lr=learning_rate)
        elif optimizer_name.lower() == 'sgd':
            self.optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        logger.info(f"Model has {model.get_num_parameters():,} trainable parameters")
    
    def train_epoch(self, train_loader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (X_batch, y_batch) in enumerate(train_loader):
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(X_batch)
            outputs = outputs.view(-1)
            
            # Compute loss
            loss = self.criterion(outputs, y_batch)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping for RNN stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader) -> float:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                outputs = self.model(X_batch)
                outputs = outputs.view(-1)
                
                loss = self.criterion(outputs, y_batch)
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def train(
        self,
        train_loader,
        val_loader,
        num_epochs: int,
        early_stopping = None,
        verbose: bool = True
    ) -> dict:
        """
        Train the model.
        
        Returns:
            Dictionary with training history
        """
        import time
        start_time = time.time()
        
        history = {
            'train_loss': [],
            'val_loss': [],
            'best_val_loss': float('inf'),
            'final_epoch': 0
        }
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            
            if val_loss < history['best_val_loss']:
                history['best_val_loss'] = val_loss
                history['best_epoch'] = epoch + 1
            
            if verbose and (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{num_epochs} - "
                          f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Early stopping check
            if early_stopping is not None:
                early_stopping(val_loss)
                if early_stopping.should_stop():
                    if verbose:
                        logger.info(f"Early stopping triggered at epoch {epoch+1}")
                        logger.info(f"Best score: {early_stopping.best_score:.6f} "
                                  f"at epoch {epoch+1 - early_stopping.patience}")
                    history['final_epoch'] = epoch + 1
                    break
        
        if history['final_epoch'] == 0:
            history['final_epoch'] = num_epochs
        
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f}s")
        logger.info(f"Best validation loss: {history['best_val_loss']:.6f} "
                   f"at epoch {history.get('best_epoch', 'N/A')}")
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        self.model.eval()
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
            predictions = predictions.reshape(-1)
        
        return predictions.cpu().numpy()

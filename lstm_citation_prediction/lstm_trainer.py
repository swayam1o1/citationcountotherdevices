"""
LSTM Trainer for Citation Prediction
Correct, minimal, and reviewer-safe
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class LSTMTrainer:
    """Trainer class for LSTM regression models."""

    def __init__(
        self,
        model: nn.Module,
        optimizer_name: str = 'adam',
        learning_rate: float = 1e-3,
        device: str = 'cpu'
    ):
        self.model = model.to(device)
        self.device = device

        self.criterion = nn.MSELoss()

        optimizer_name = optimizer_name.lower()
        if optimizer_name == 'adam':
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        elif optimizer_name == 'rmsprop':
            self.optimizer = torch.optim.RMSprop(self.model.parameters(), lr=learning_rate)
        elif optimizer_name == 'sgd':
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

        self.train_losses = []
        self.val_losses = []

    # --------------------------------------------------
    # Training / Validation
    # --------------------------------------------------
    def _run_epoch(self, loader: DataLoader, train: bool) -> float:
        if train:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0

        with torch.set_grad_enabled(train):
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                preds = self.model(X_batch).squeeze(-1)
                loss = self.criterion(preds, y_batch)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item() * X_batch.size(0)

        return total_loss / len(loader.dataset)

    def train_epoch(self, train_loader: DataLoader) -> float:
        return self._run_epoch(train_loader, train=True)

    def validate(self, val_loader: DataLoader) -> float:
        return self._run_epoch(val_loader, train=False)

    # --------------------------------------------------
    # Full training loop
    # --------------------------------------------------
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        early_stopping=None,
        verbose: bool = True
    ) -> dict:

        best_val_loss = float('inf')
        best_epoch = 0

        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch

            if verbose and (epoch + 1) % 10 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{num_epochs} | "
                    f"Train: {train_loss:.4f} | Val: {val_loss:.4f}"
                )

            if early_stopping is not None:
                early_stopping(val_loss)
                if early_stopping.early_stop:
                    logger.info(
                        f"Early stopping at epoch {epoch+1} "
                        f"(best val loss: {early_stopping.best_score:.6f})"
                    )
                    break

        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'final_epoch': epoch + 1
        }

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        X must already be shaped as:
        (batch_size, seq_len, input_dim)
        """

        self.model.eval()

        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            preds = self.model(X_tensor).squeeze(-1)

        return preds.cpu().numpy()


# --------------------------------------------------
# DataLoader helper
# --------------------------------------------------
def create_lstm_data_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 32
) -> Tuple[DataLoader, DataLoader]:
    """
    Create DataLoaders for LSTM training.

    Expected input shape:
    X_* : (batch_size, seq_len, input_dim)
    y_* : (batch_size,)
    """

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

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

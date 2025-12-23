"""
LSTM Model for Citation Prediction
Proper LSTM architecture with LayerNorm (RNN-safe)
"""

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True
        )

        # LayerNorm is correct for RNNs
        self.layer_norm = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        x: (batch_size, seq_len, input_dim)
        """

        lstm_out, _ = self.lstm(x)

        # Use last time step
        last_hidden = lstm_out[:, -1, :]  # (batch_size, hidden_dim)

        last_hidden = self.layer_norm(last_hidden)
        last_hidden = self.dropout(last_hidden)

        out = self.fc(last_hidden)
        return out

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_lstm_model(
    input_dim: int,
    hidden_dim: int = 64,
    num_layers: int = 1,
    dropout: float = 0.2
) -> LSTMModel:
    return LSTMModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout
    )

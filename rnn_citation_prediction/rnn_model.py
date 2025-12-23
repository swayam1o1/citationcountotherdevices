"""
RNN Model for Citation Count Prediction
Uses vanilla RNN to process sequential features
"""

import torch
import torch.nn as nn


class RNNModel(nn.Module):
    """
    Vanilla RNN for regression tasks.
    Treats features as a sequence and processes with RNN layers.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list = [64, 32],
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
        activation: str = 'relu'
    ):
        """
        Args:
            input_dim: Number of input features (will be treated as sequence length)
            hidden_dims: List of hidden layer dimensions for FC layers after RNN
            num_layers: Number of RNN layers
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional RNN
            activation: Activation function name for FC layers
        """
        super(RNNModel, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_size = 64  # Fixed hidden size for RNN
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.activation_name = activation
        
        # Get activation function
        self.activation = self._get_activation(activation)
        
        # RNN layer (vanilla RNN)
        # Input: (batch, seq_len, input_size) where input_size=1 (each feature is a time step)
        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=self.hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Calculate RNN output size
        rnn_output_size = self.hidden_size * (2 if bidirectional else 1)
        
        # Batch normalization after RNN
        self.bn_rnn = nn.BatchNorm1d(rnn_output_size)
        
        # Dropout after RNN
        self.dropout_rnn = nn.Dropout(dropout)
        
        # Build fully connected layers
        self.fc_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        in_features = rnn_output_size
        for hidden_dim in hidden_dims:
            self.fc_layers.append(nn.Linear(in_features, hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
            self.dropouts.append(nn.Dropout(dropout))
            in_features = hidden_dim
        
        # Output layer
        self.output_layer = nn.Linear(in_features, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _get_activation(self, activation: str):
        """Get activation function by name."""
        activations = {
            'relu': nn.ReLU(),
            'leakyrelu': nn.LeakyReLU(),
            'elu': nn.ELU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid()
        }
        return activations.get(activation.lower(), nn.ReLU())
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for name, param in self.rnn.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass.
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        Returns:
            Output tensor of shape (batch_size, 1)
        """
        batch_size = x.size(0)
        
        # Reshape for RNN: (batch_size, input_dim) -> (batch_size, seq_len, input_size)
        # where seq_len = input_dim and input_size = 1
        x = x.unsqueeze(-1)  # (batch_size, input_dim, 1)
        
        # RNN forward pass
        # rnn_out: (batch_size, seq_len, hidden_size * num_directions)
        # h_n: (num_layers * num_directions, batch_size, hidden_size)
        rnn_out, h_n = self.rnn(x)
        
        # Use the last output
        x = rnn_out[:, -1, :]  # (batch_size, hidden_size * num_directions)
        
        # Batch norm and dropout
        x = self.bn_rnn(x)
        x = self.dropout_rnn(x)
        
        # Fully connected layers
        for fc, bn, dropout in zip(self.fc_layers, self.batch_norms, self.dropouts):
            x = fc(x)
            x = bn(x)
            x = self.activation(x)
            x = dropout(x)
        
        # Output layer
        x = self.output_layer(x)
        
        return x
    
    def get_num_parameters(self):
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_rnn_model(
    input_dim: int,
    hidden_dims: list = [64, 32],
    num_layers: int = 2,
    dropout: float = 0.2,
    bidirectional: bool = False,
    activation: str = 'relu'
) -> RNNModel:
    """
    Factory function to create RNN model.
    
    Args:
        input_dim: Number of input features
        hidden_dims: List of FC hidden layer dimensions
        num_layers: Number of RNN layers
        dropout: Dropout rate
        bidirectional: Whether to use bidirectional RNN
        activation: Activation function name
    
    Returns:
        RNNModel instance
    """
    model = RNNModel(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        num_layers=num_layers,
        dropout=dropout,
        bidirectional=bidirectional,
        activation=activation
    )
    return model

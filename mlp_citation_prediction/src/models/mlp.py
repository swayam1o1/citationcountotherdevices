"""
MLP model architecture for citation count prediction.
"""
import torch
import torch.nn as nn
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class MLP(nn.Module):
    """Multi-Layer Perceptron for regression."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        activation: str = 'relu',
        dropout: float = 0.0,
        batch_norm: bool = False
    ):
        """
        Initialize MLP.
        
        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions
            activation: Activation function ('relu', 'leakyrelu', 'elu', 'tanh', 'sigmoid')
            dropout: Dropout probability (0 = no dropout)
            batch_norm: Whether to use batch normalization
        """
        super(MLP, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.activation_name = activation
        self.dropout_prob = dropout
        self.use_batch_norm = batch_norm
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            # Linear layer
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            # Batch normalization
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            # Activation
            layers.append(self._get_activation(activation))
            
            # Dropout
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            
            prev_dim = hidden_dim
        
        # Output layer (no activation for regression)
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"Created MLP: input_dim={input_dim}, hidden_dims={hidden_dims}, "
                   f"activation={activation}, dropout={dropout}, batch_norm={batch_norm}")
    
    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function."""
        activation = activation.lower()
        
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'leakyrelu':
            return nn.LeakyReLU(0.2)
        elif activation == 'elu':
            return nn.ELU()
        elif activation == 'tanh':
            return nn.Tanh()
        elif activation == 'sigmoid':
            return nn.Sigmoid()
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        
        Returns:
            Output tensor of shape (batch_size, 1)
        """
        return self.network(x)
    
    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_mlp_model(
    input_dim: int,
    hidden_dims: List[int],
    activation: str = 'relu',
    dropout: float = 0.0,
    batch_norm: bool = False,
    device: str = 'cpu'
) -> MLP:
    """
    Create and initialize MLP model.
    
    Args:
        input_dim: Input feature dimension
        hidden_dims: List of hidden layer dimensions
        activation: Activation function name
        dropout: Dropout probability
        batch_norm: Whether to use batch normalization
        device: Device to place model on
    
    Returns:
        Initialized MLP model
    """
    model = MLP(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        activation=activation,
        dropout=dropout,
        batch_norm=batch_norm
    )
    
    model = model.to(device)
    
    num_params = model.get_num_parameters()
    logger.info(f"Model has {num_params:,} trainable parameters")
    
    return model

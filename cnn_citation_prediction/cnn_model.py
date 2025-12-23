"""
CNN Model for Citation Count Prediction
Uses 1D Convolutional Neural Networks to process sequential features
"""

import torch
import torch.nn as nn


class CNN1DModel(nn.Module):
    """
    1D CNN for regression tasks.
    Treats features as a 1D sequence and applies convolutions.
    """
    
    def __init__(
        self,
        input_dim: int,
        num_filters: list = [64, 32, 16],
        kernel_sizes: list = [3, 3, 3],
        pool_sizes: list = [2, 2, 2],
        fc_dims: list = [64, 32],
        dropout: float = 0.2,
        activation: str = 'relu'
    ):
        """
        Args:
            input_dim: Number of input features (will be treated as sequence length)
            num_filters: List of filter counts for each conv layer
            kernel_sizes: List of kernel sizes for each conv layer
            pool_sizes: List of pooling sizes (use 1 for no pooling)
            fc_dims: List of fully connected layer dimensions
            dropout: Dropout probability
            activation: Activation function name
        """
        super(CNN1DModel, self).__init__()
        
        self.input_dim = input_dim
        self.activation_name = activation
        
        # Get activation function
        self.activation = self._get_activation(activation)
        
        # Build convolutional layers
        self.conv_layers = nn.ModuleList()
        self.pool_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        in_channels = 1  # Start with 1 channel (unsqueezed input)
        current_length = input_dim
        
        for i, (out_channels, kernel_size, pool_size) in enumerate(
            zip(num_filters, kernel_sizes, pool_sizes)
        ):
            # Convolutional layer
            padding = kernel_size // 2  # Same padding
            self.conv_layers.append(
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
            )
            
            # Batch normalization
            self.batch_norms.append(nn.BatchNorm1d(out_channels))
            
            # Pooling layer
            if pool_size > 1:
                self.pool_layers.append(nn.MaxPool1d(pool_size))
                current_length = current_length // pool_size
            else:
                self.pool_layers.append(nn.Identity())
            
            in_channels = out_channels
        
        # Calculate flattened size after convolutions
        self.flatten_size = num_filters[-1] * max(1, current_length)
        
        # Build fully connected layers
        self.fc_layers = nn.ModuleList()
        self.fc_batch_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        in_features = self.flatten_size
        for fc_dim in fc_dims:
            self.fc_layers.append(nn.Linear(in_features, fc_dim))
            self.fc_batch_norms.append(nn.BatchNorm1d(fc_dim))
            self.dropouts.append(nn.Dropout(dropout))
            in_features = fc_dim
        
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
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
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
        # Add channel dimension: (batch_size, input_dim) -> (batch_size, 1, input_dim)
        x = x.unsqueeze(1)
        
        # Convolutional layers
        for conv, bn, pool in zip(self.conv_layers, self.batch_norms, self.pool_layers):
            x = conv(x)
            x = bn(x)
            x = self.activation(x)
            x = pool(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        for fc, bn, dropout in zip(self.fc_layers, self.fc_batch_norms, self.dropouts):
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


def create_cnn_model(
    input_dim: int,
    num_filters: list = [64, 32, 16],
    kernel_sizes: list = [3, 3, 3],
    pool_sizes: list = [2, 2, 2],
    fc_dims: list = [64, 32],
    dropout: float = 0.2,
    activation: str = 'relu'
) -> CNN1DModel:
    """
    Factory function to create CNN model.
    
    Args:
        input_dim: Number of input features
        num_filters: List of filter counts for conv layers
        kernel_sizes: List of kernel sizes
        pool_sizes: List of pooling sizes
        fc_dims: List of FC layer dimensions
        dropout: Dropout rate
        activation: Activation function name
    
    Returns:
        CNN1DModel instance
    """
    model = CNN1DModel(
        input_dim=input_dim,
        num_filters=num_filters,
        kernel_sizes=kernel_sizes,
        pool_sizes=pool_sizes,
        fc_dims=fc_dims,
        dropout=dropout,
        activation=activation
    )
    return model

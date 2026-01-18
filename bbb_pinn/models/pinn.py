#!/usr/bin/env python3
"""
BBB-PINN Model Module
=====================
Physics-Informed Neural Network for Blood-Brain Barrier Penetration Prediction.

This module implements the core PINN architecture that combines:
1. Deep Neural Network for feature extraction
2. Physics-informed loss based on convection-diffusion equation
3. Boundary condition constraints for BBB interface
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import grad
from typing import Tuple, List, Optional, Dict, Any
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Swish(nn.Module):
    """Swish activation function: x * sigmoid(x)"""
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class ResidualBlock(nn.Module):
    """Residual block with skip connection."""
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: nn.Module,
        dropout_rate: float = 0.2
    ):
        super().__init__()
        self.linear1 = nn.Linear(in_features, out_features)
        self.linear2 = nn.Linear(out_features, out_features)
        self.activation = activation
        self.dropout = nn.Dropout(dropout_rate)
        self.batch_norm1 = nn.BatchNorm1d(out_features)
        self.batch_norm2 = nn.BatchNorm1d(out_features)
        
        # Skip connection projection if dimensions differ
        self.skip = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        
        out = self.linear1(x)
        out = self.batch_norm1(out)
        out = self.activation(out)
        out = self.dropout(out)
        
        out = self.linear2(out)
        out = self.batch_norm2(out)
        
        out = out + identity
        out = self.activation(out)
        
        return out


class BBBPINN(nn.Module):
    """
    Physics-Informed Neural Network for BBB Penetration Prediction.
    
    Architecture:
        - Input layer: Nanoparticle features (size, charge, PEG density, etc.)
        - Hidden layers: Dense layers with Swish activation and dropout
        - Physics module: Enforces convection-diffusion equation constraints
        - Output layer: BBB penetration probability (0-1)
    
    Physics Constraints:
        The model incorporates the convection-diffusion equation:
        ∂C/∂t + v·∇C = D∇²C
        
        Where:
        - C: Concentration of nanoparticles
        - v: Convection velocity (blood flow)
        - D: Diffusion coefficient
    """
    
    def __init__(
        self,
        input_dim: int = 15,
        hidden_layers: List[int] = [128, 256, 128],
        output_dim: int = 1,
        activation: str = "swish",
        dropout_rate: float = 0.2,
        use_batch_norm: bool = True,
        use_residual: bool = True
    ):
        """
        Initialize BBB-PINN model.
        
        Args:
            input_dim: Number of input features
            hidden_layers: List of hidden layer sizes
            output_dim: Number of output features
            activation: Activation function ('swish', 'relu', 'tanh')
            dropout_rate: Dropout rate for regularization
            use_batch_norm: Whether to use batch normalization
            use_residual: Whether to use residual connections
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.output_dim = output_dim
        self.use_residual = use_residual
        
        # Select activation function
        if activation == "swish":
            self.activation = Swish()
        elif activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "tanh":
            self.activation = nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build network layers
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_layers):
            if use_residual and i > 0:
                layers.append(ResidualBlock(prev_dim, hidden_dim, self.activation, dropout_rate))
            else:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                if use_batch_norm:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(self.activation)
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # Output layer
        self.output_layer = nn.Sequential(
            nn.Linear(prev_dim, 64),
            nn.BatchNorm1d(64) if use_batch_norm else nn.Identity(),
            self.activation,
            nn.Linear(64, output_dim),
            nn.Sigmoid()  # Output probability between 0 and 1
        )
        
        # Physics-informed parameters (learnable)
        self.log_diffusion = nn.Parameter(torch.tensor(-23.0))  # log(D), D ~ 1e-10 m²/s
        self.log_velocity = nn.Parameter(torch.tensor(-14.0))   # log(v), v ~ 1e-6 m/s
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"Initialized BBB-PINN with {self.count_parameters()} parameters")
        
    def _init_weights(self):
        """Initialize network weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        features = self.feature_extractor(x)
        output = self.output_layer(features)
        return output
    
    def get_physics_parameters(self) -> Dict[str, float]:
        """Get learned physics parameters."""
        return {
            'diffusion_coefficient': torch.exp(self.log_diffusion).item(),
            'convection_velocity': torch.exp(self.log_velocity).item()
        }
    
    def compute_physics_residual(
        self,
        x: torch.Tensor,
        requires_grad: bool = True
    ) -> torch.Tensor:
        """
        Compute physics residual based on convection-diffusion equation.
        
        The convection-diffusion equation:
        ∂C/∂t + v·∇C - D∇²C = 0
        
        We approximate this using automatic differentiation on the network output.
        
        Args:
            x: Input tensor with requires_grad=True
            requires_grad: Whether to compute gradients
            
        Returns:
            Physics residual tensor
        """
        if requires_grad:
            x = x.clone().requires_grad_(True)
        
        # Forward pass
        C = self.forward(x)
        
        # Compute gradients with respect to input features
        # We use size (feature 0) as a proxy for spatial dimension
        if x.requires_grad:
            dC_dx = grad(
                C, x,
                grad_outputs=torch.ones_like(C),
                create_graph=True,
                retain_graph=True
            )[0]
            
            # Second derivative (Laplacian approximation)
            d2C_dx2 = grad(
                dC_dx.sum(), x,
                create_graph=True,
                retain_graph=True
            )[0]
            
            # Physics parameters
            D = torch.exp(self.log_diffusion)
            v = torch.exp(self.log_velocity)
            
            # Convection-diffusion residual
            # Simplified: v * dC/dx - D * d²C/dx² ≈ 0
            convection = v * dC_dx[:, 0:1]  # Use first feature (size) gradient
            diffusion = D * d2C_dx2[:, 0:1]
            
            residual = convection - diffusion
        else:
            residual = torch.zeros_like(C)
            
        return residual


class PhysicsInformedLoss(nn.Module):
    """
    Combined loss function for BBB-PINN training.
    
    Total Loss = λ₁·L_data + λ₂·L_physics + λ₃·L_boundary
    
    Where:
        - L_data: MSE between predictions and experimental data
        - L_physics: Residual of convection-diffusion equation
        - L_boundary: Boundary condition constraints
    """
    
    def __init__(
        self,
        data_weight: float = 1.0,
        physics_weight: float = 0.1,
        boundary_weight: float = 0.05
    ):
        """
        Initialize physics-informed loss.
        
        Args:
            data_weight: Weight for data loss (λ₁)
            physics_weight: Weight for physics loss (λ₂)
            boundary_weight: Weight for boundary loss (λ₃)
        """
        super().__init__()
        self.data_weight = data_weight
        self.physics_weight = physics_weight
        self.boundary_weight = boundary_weight
        
        self.mse_loss = nn.MSELoss()
        
    def forward(
        self,
        model: BBBPINN,
        x: torch.Tensor,
        y_true: torch.Tensor,
        compute_physics: bool = True
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined loss.
        
        Args:
            model: BBB-PINN model
            x: Input features
            y_true: True target values
            compute_physics: Whether to compute physics loss
            
        Returns:
            Tuple of (total_loss, loss_components_dict)
        """
        # Data loss
        y_pred = model(x)
        data_loss = self.mse_loss(y_pred, y_true)
        
        # Physics loss
        if compute_physics and self.physics_weight > 0:
            x_physics = x.clone().requires_grad_(True)
            physics_residual = model.compute_physics_residual(x_physics)
            physics_loss = torch.mean(physics_residual ** 2)
        else:
            physics_loss = torch.tensor(0.0, device=x.device)
        
        # Boundary loss (penetration should be in [0, 1])
        boundary_loss = torch.mean(
            F.relu(-y_pred) + F.relu(y_pred - 1)
        )
        
        # Total loss
        total_loss = (
            self.data_weight * data_loss +
            self.physics_weight * physics_loss +
            self.boundary_weight * boundary_loss
        )
        
        loss_components = {
            'total': total_loss.item(),
            'data': data_loss.item(),
            'physics': physics_loss.item(),
            'boundary': boundary_loss.item()
        }
        
        return total_loss, loss_components


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(
        self,
        patience: int = 50,
        min_delta: float = 1e-6,
        mode: str = 'min'
    ):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'min' or 'max' for loss or metric
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            score: Current validation score
            
        Returns:
            True if should stop, False otherwise
        """
        if self.best_score is None:
            self.best_score = score
            return False
            
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
            
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
                
        return False


def create_model(config: Dict[str, Any]) -> BBBPINN:
    """
    Create BBB-PINN model from configuration.
    
    Args:
        config: Model configuration dictionary
        
    Returns:
        Initialized BBBPINN model
    """
    model_config = config.get('model', {})
    
    model = BBBPINN(
        input_dim=model_config.get('input_dim', 15),
        hidden_layers=model_config.get('hidden_layers', [128, 256, 128]),
        output_dim=model_config.get('output_dim', 1),
        activation=model_config.get('activation', 'swish'),
        dropout_rate=model_config.get('dropout_rate', 0.2),
        use_batch_norm=model_config.get('use_batch_norm', True),
        use_residual=model_config.get('use_residual', True)
    )
    
    return model


if __name__ == "__main__":
    # Test model
    logging.basicConfig(level=logging.INFO)
    
    # Create model
    model = BBBPINN(input_dim=15, hidden_layers=[128, 256, 128])
    print(f"Model parameters: {model.count_parameters()}")
    
    # Test forward pass
    x = torch.randn(32, 15)
    y = model(x)
    print(f"Input shape: {x.shape}, Output shape: {y.shape}")
    
    # Test physics residual
    x_grad = x.clone().requires_grad_(True)
    residual = model.compute_physics_residual(x_grad)
    print(f"Physics residual shape: {residual.shape}")
    
    # Test loss
    loss_fn = PhysicsInformedLoss()
    y_true = torch.rand(32, 1)
    loss, components = loss_fn(model, x, y_true)
    print(f"Loss components: {components}")

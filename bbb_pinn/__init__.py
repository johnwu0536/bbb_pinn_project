"""
BBB-PINN: Physics-Informed Neural Network for Blood-Brain Barrier Penetration Prediction
========================================================================================

A deep learning framework that combines physics-informed neural networks with
biophysical transport equations to predict nanoparticle penetration across
the blood-brain barrier.

Modules:
    - models: Neural network architectures (PINN, baselines)
    - data: Data processing and loading utilities
    - visualization: Publication-quality plotting tools

Example:
    >>> from bbb_pinn.models.pinn import BBBPINN, create_model
    >>> from bbb_pinn.data.dataset import generate_synthetic_data
    >>> 
    >>> # Generate data
    >>> df = generate_synthetic_data(n_samples=1000)
    >>> 
    >>> # Create model
    >>> model = BBBPINN(input_dim=15, hidden_layers=[128, 256, 128])
    >>> print(f"Parameters: {model.count_parameters()}")
"""

__version__ = "1.0.0"
__author__ = "BBB-PINN Team"
__email__ = "contact@example.com"

from bbb_pinn.models.pinn import BBBPINN, PhysicsInformedLoss, create_model
from bbb_pinn.data.dataset import BBBDataProcessor, generate_synthetic_data

__all__ = [
    "BBBPINN",
    "PhysicsInformedLoss",
    "create_model",
    "BBBDataProcessor",
    "generate_synthetic_data"
]

#!/usr/bin/env python3
"""
Baseline Models Module
======================
Implements baseline machine learning models for comparison with BBB-PINN.

Models included:
- Random Forest
- XGBoost
- Standard Deep Neural Network (without physics constraints)
- Support Vector Regression
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from typing import Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# Try to import XGBoost
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    logger.warning("XGBoost not installed. XGBoost baseline will not be available.")


class StandardDNN(nn.Module):
    """
    Standard Deep Neural Network without physics constraints.
    Used as a baseline for comparison with BBB-PINN.
    """
    
    def __init__(
        self,
        input_dim: int = 15,
        hidden_layers: list = [128, 256, 128],
        output_dim: int = 1,
        dropout_rate: float = 0.2
    ):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_layers:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        layers.extend([
            nn.Linear(prev_dim, output_dim),
            nn.Sigmoid()
        ])
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class BaselineModels:
    """
    Collection of baseline models for comparison.
    """
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize baseline models.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict[str, float]] = {}
        
    def train_random_forest(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        **kwargs
    ) -> RandomForestRegressor:
        """
        Train Random Forest model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            n_estimators: Number of trees
            max_depth: Maximum tree depth
            
        Returns:
            Trained Random Forest model
        """
        logger.info("Training Random Forest...")
        
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=self.random_seed,
            n_jobs=-1,
            **kwargs
        )
        model.fit(X_train, y_train)
        
        self.models['random_forest'] = model
        logger.info("Random Forest training completed")
        
        return model
    
    def train_xgboost(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        **kwargs
    ):
        """
        Train XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            
        Returns:
            Trained XGBoost model
        """
        if not HAS_XGBOOST:
            logger.error("XGBoost not installed")
            return None
            
        logger.info("Training XGBoost...")
        
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=self.random_seed,
            n_jobs=-1,
            **kwargs
        )
        
        if X_val is not None and y_val is not None:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            model.fit(X_train, y_train)
        
        self.models['xgboost'] = model
        logger.info("XGBoost training completed")
        
        return model
    
    def train_svr(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        kernel: str = 'rbf',
        C: float = 1.0,
        epsilon: float = 0.1,
        **kwargs
    ) -> SVR:
        """
        Train Support Vector Regression model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            kernel: Kernel type
            C: Regularization parameter
            epsilon: Epsilon in epsilon-SVR model
            
        Returns:
            Trained SVR model
        """
        logger.info("Training SVR...")
        
        model = SVR(
            kernel=kernel,
            C=C,
            epsilon=epsilon,
            **kwargs
        )
        model.fit(X_train, y_train)
        
        self.models['svr'] = model
        logger.info("SVR training completed")
        
        return model
    
    def evaluate_model(
        self,
        model_name: str,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate a trained model.
        
        Args:
            model_name: Name of the model to evaluate
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary of evaluation metrics
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
            
        model = self.models[model_name]
        y_pred = model.predict(X_test)
        
        metrics = {
            'r2': r2_score(y_test, y_pred),
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred)
        }
        
        self.results[model_name] = metrics
        
        logger.info(f"{model_name} - R²: {metrics['r2']:.4f}, RMSE: {metrics['rmse']:.4f}")
        
        return metrics
    
    def evaluate_all(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate all trained models.
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary of model names to metrics
        """
        for model_name in self.models:
            self.evaluate_model(model_name, X_test, y_test)
            
        return self.results
    
    def get_feature_importance(
        self,
        model_name: str,
        feature_names: list
    ) -> Dict[str, float]:
        """
        Get feature importance from tree-based models.
        
        Args:
            model_name: Name of the model
            feature_names: List of feature names
            
        Returns:
            Dictionary of feature names to importance scores
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
            
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            return dict(zip(feature_names, importance))
        else:
            logger.warning(f"Model {model_name} does not have feature_importances_")
            return {}
    
    def compare_models(self) -> str:
        """
        Generate comparison table of all models.
        
        Returns:
            Formatted comparison string
        """
        if not self.results:
            return "No models evaluated yet"
            
        header = f"{'Model':<20} {'R²':>10} {'RMSE':>10} {'MAE':>10}"
        separator = "-" * 52
        
        lines = [header, separator]
        
        for model_name, metrics in sorted(self.results.items(), key=lambda x: -x[1]['r2']):
            line = f"{model_name:<20} {metrics['r2']:>10.4f} {metrics['rmse']:>10.4f} {metrics['mae']:>10.4f}"
            lines.append(line)
            
        return "\n".join(lines)


def train_dnn_baseline(
    model: StandardDNN,
    train_loader,
    val_loader,
    epochs: int = 100,
    learning_rate: float = 0.001,
    device: str = 'cpu'
) -> Tuple[StandardDNN, Dict[str, list]]:
    """
    Train standard DNN baseline.
    
    Args:
        model: StandardDNN model
        train_loader: Training data loader
        val_loader: Validation data loader
        epochs: Number of training epochs
        learning_rate: Learning rate
        device: Device to train on
        
    Returns:
        Tuple of (trained model, training history)
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    history = {'train_loss': [], 'val_loss': []}
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        if (epoch + 1) % 20 == 0:
            logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    return model, history


if __name__ == "__main__":
    # Test baseline models
    logging.basicConfig(level=logging.INFO)
    
    # Generate dummy data
    np.random.seed(42)
    X = np.random.randn(1000, 15)
    y = np.random.rand(1000)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    # Train and evaluate baselines
    baselines = BaselineModels()
    baselines.train_random_forest(X_train, y_train)
    if HAS_XGBOOST:
        baselines.train_xgboost(X_train, y_train)
    baselines.train_svr(X_train, y_train)
    
    baselines.evaluate_all(X_test, y_test)
    print("\n" + baselines.compare_models())

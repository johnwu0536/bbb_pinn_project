#!/usr/bin/env python3
"""
BBB-PINN Training Script
========================
Main training script for the BBB-PINN model.

Usage:
    python train.py --config configs/default_config.yaml
    python train.py --data data/nanoparticles.csv --epochs 500
"""

import os
import sys
import argparse
import yaml
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from bbb_pinn.models.pinn import BBBPINN, PhysicsInformedLoss, EarlyStopping, create_model
from bbb_pinn.data.dataset import BBBDataProcessor, generate_synthetic_data

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer class for BBB-PINN model.
    
    Handles training loop, validation, checkpointing, and logging.
    """
    
    def __init__(
        self,
        model: BBBPINN,
        config: Dict[str, Any],
        device: str = 'auto'
    ):
        """
        Initialize trainer.
        
        Args:
            model: BBB-PINN model
            config: Training configuration
            device: Device to train on ('auto', 'cpu', 'cuda')
        """
        self.config = config
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        self.model = model.to(self.device)
        
        # Training parameters
        train_config = config.get('training', {})
        physics_config = config.get('physics', {})
        
        # Loss function
        self.criterion = PhysicsInformedLoss(
            data_weight=1.0,
            physics_weight=physics_config.get('physics_loss_weight', 0.1),
            boundary_weight=physics_config.get('boundary_loss_weight', 0.05)
        )
        
        # Optimizer
        self.optimizer = Adam(
            model.parameters(),
            lr=train_config.get('learning_rate', 0.001),
            weight_decay=train_config.get('weight_decay', 1e-5)
        )
        
        # Learning rate scheduler
        scheduler_config = train_config.get('scheduler', {})
        scheduler_type = scheduler_config.get('type', 'cosine')
        
        if scheduler_type == 'cosine':
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=scheduler_config.get('T_max', 500),
                eta_min=scheduler_config.get('eta_min', 1e-6)
            )
        elif scheduler_type == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=20
            )
        else:
            self.scheduler = None
        
        # Early stopping
        es_config = train_config.get('early_stopping', {})
        self.early_stopping = EarlyStopping(
            patience=es_config.get('patience', 50),
            min_delta=es_config.get('min_delta', 1e-6)
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_r2': [],
            'val_r2': [],
            'learning_rate': [],
            'loss_components': []
        }
        
        # Best model state
        self.best_val_loss = float('inf')
        self.best_model_state = None
        
    def train_epoch(
        self,
        train_loader,
        compute_physics: bool = True
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            compute_physics: Whether to compute physics loss
            
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        
        total_loss = 0.0
        total_data_loss = 0.0
        total_physics_loss = 0.0
        all_preds = []
        all_targets = []
        
        for batch_idx, (X_batch, y_batch) in enumerate(train_loader):
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Compute loss
            loss, components = self.criterion(
                self.model, X_batch, y_batch,
                compute_physics=compute_physics
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += components['total']
            total_data_loss += components['data']
            total_physics_loss += components['physics']
            
            # Store predictions for R² calculation
            with torch.no_grad():
                preds = self.model(X_batch)
                all_preds.append(preds.cpu().numpy())
                all_targets.append(y_batch.cpu().numpy())
        
        # Calculate metrics
        n_batches = len(train_loader)
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        
        # R² score
        ss_res = np.sum((all_targets - all_preds) ** 2)
        ss_tot = np.sum((all_targets - np.mean(all_targets)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        return {
            'loss': total_loss / n_batches,
            'data_loss': total_data_loss / n_batches,
            'physics_loss': total_physics_loss / n_batches,
            'r2': r2
        }
    
    @torch.no_grad()
    def validate(self, val_loader) -> Dict[str, float]:
        """
        Validate model.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        all_preds = []
        all_targets = []
        
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            preds = self.model(X_batch)
            loss = nn.MSELoss()(preds, y_batch)
            
            total_loss += loss.item()
            all_preds.append(preds.cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())
        
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        
        # R² score
        ss_res = np.sum((all_targets - all_preds) ** 2)
        ss_tot = np.sum((all_targets - np.mean(all_targets)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        return {
            'loss': total_loss / len(val_loader),
            'r2': r2
        }
    
    def train(
        self,
        train_loader,
        val_loader,
        epochs: int = 500,
        save_dir: Optional[str] = None
    ) -> Dict[str, list]:
        """
        Full training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of training epochs
            save_dir: Directory to save checkpoints
            
        Returns:
            Training history
        """
        logger.info(f"Starting training for {epochs} epochs")
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        # Progress bar
        pbar = tqdm(range(epochs), desc="Training")
        
        for epoch in pbar:
            # Train
            train_metrics = self.train_epoch(train_loader)
            
            # Validate
            val_metrics = self.validate(val_loader)
            
            # Update learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_metrics['loss'])
            elif self.scheduler is not None:
                self.scheduler.step()
            
            # Record history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_r2'].append(train_metrics['r2'])
            self.history['val_r2'].append(val_metrics['r2'])
            self.history['learning_rate'].append(current_lr)
            
            # Update progress bar
            pbar.set_postfix({
                'train_loss': f"{train_metrics['loss']:.4f}",
                'val_loss': f"{val_metrics['loss']:.4f}",
                'val_r2': f"{val_metrics['r2']:.4f}"
            })
            
            # Save best model
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.best_model_state = self.model.state_dict().copy()
                
                if save_dir:
                    self.save_checkpoint(
                        os.path.join(save_dir, 'best_model.pt'),
                        epoch, val_metrics
                    )
            
            # Early stopping
            if self.early_stopping(val_metrics['loss']):
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break
            
            # Periodic checkpoint
            if save_dir and (epoch + 1) % 50 == 0:
                self.save_checkpoint(
                    os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pt'),
                    epoch, val_metrics
                )
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info(f"Loaded best model with val_loss: {self.best_val_loss:.4f}")
        
        return self.history
    
    def save_checkpoint(
        self,
        filepath: str,
        epoch: int,
        metrics: Dict[str, float]
    ):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'history': self.history
        }
        torch.save(checkpoint, filepath)
        logger.info(f"Saved checkpoint to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
        logger.info(f"Loaded checkpoint from {filepath}")
        return checkpoint


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train BBB-PINN model')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                        help='Path to configuration file')
    parser.add_argument('--data', type=str, default=None,
                        help='Path to data file (CSV)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (auto, cpu, cuda)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Load configuration
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        logger.warning(f"Config file not found: {args.config}. Using defaults.")
        config = {}
    
    # Override config with command line arguments
    if args.epochs:
        config.setdefault('training', {})['epochs'] = args.epochs
    if args.batch_size:
        config.setdefault('data', {})['batch_size'] = args.batch_size
    if args.lr:
        config.setdefault('training', {})['learning_rate'] = args.lr
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'run_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Save config
    with open(os.path.join(output_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)
    
    # Prepare data
    logger.info("Preparing data...")
    
    if args.data and os.path.exists(args.data):
        # Load from file
        import pandas as pd
        df = pd.read_csv(args.data)
    else:
        # Generate synthetic data
        logger.info("Generating synthetic data...")
        df = generate_synthetic_data(n_samples=2847, random_seed=args.seed)
        df.to_csv(os.path.join(output_dir, 'synthetic_data.csv'), index=False)
    
    # Get feature columns
    feature_columns = config.get('features', [
        'Size_nm', 'Zeta_Potential_mV', 'PEG_Density', 'Ligand_Density',
        'Drug_Loading_pct', 'PDI', 'Surface_Charge_Encoded', 'Hydrophobicity_LogP',
        'Molecular_Weight_kDa', 'LogP', 'H_Bond_Donors', 'H_Bond_Acceptors',
        'Polar_Surface_Area', 'Rotatable_Bonds', 'Core_Material_Encoded'
    ])
    
    # Filter to available columns
    available_features = [col for col in feature_columns if col in df.columns]
    logger.info(f"Using {len(available_features)} features: {available_features}")
    
    target_column = config.get('target', 'BBB_Penetration')
    
    # Process data
    processor = BBBDataProcessor(
        feature_columns=available_features,
        target_column=target_column,
        normalize=True,
        random_seed=args.seed
    )
    
    X, y = processor.preprocess(df, fit=True)
    
    # Split data
    data_config = config.get('data', {})
    X_train, X_val, X_test, y_train, y_val, y_test = processor.split_data(
        X, y,
        train_ratio=data_config.get('train_ratio', 0.7),
        val_ratio=data_config.get('val_ratio', 0.15),
        test_ratio=data_config.get('test_ratio', 0.15)
    )
    
    # Create data loaders
    batch_size = config.get('training', {}).get('batch_size', 64)
    train_loader, val_loader, test_loader = processor.create_dataloaders(
        X_train, X_val, X_test, y_train, y_val, y_test,
        batch_size=batch_size
    )
    
    # Create model
    logger.info("Creating model...")
    model_config = config.get('model', {})
    model_config['input_dim'] = len(available_features)
    config['model'] = model_config
    
    model = create_model(config)
    logger.info(f"Model parameters: {model.count_parameters()}")
    
    # Create trainer
    trainer = Trainer(model, config, device=args.device)
    
    # Train
    epochs = config.get('training', {}).get('epochs', 500)
    history = trainer.train(
        train_loader, val_loader,
        epochs=epochs,
        save_dir=os.path.join(output_dir, 'checkpoints')
    )
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    test_metrics = trainer.validate(test_loader)
    logger.info(f"Test R²: {test_metrics['r2']:.4f}, Test Loss: {test_metrics['loss']:.4f}")
    
    # Save results
    results = {
        'test_metrics': test_metrics,
        'best_val_loss': trainer.best_val_loss,
        'history': history
    }
    
    with open(os.path.join(output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    
    logger.info(f"Training completed. Results saved to {output_dir}")
    
    return trainer, results


if __name__ == "__main__":
    main()

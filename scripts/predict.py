#!/usr/bin/env python3
"""
BBB-PINN Prediction Script
==========================
Script for making predictions with trained BBB-PINN model.

Usage:
    python predict.py --model checkpoints/best_model.pt --input data/new_nanoparticles.csv
"""

import os
import sys
import argparse
import yaml
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd
import torch

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from bbb_pinn.models.pinn import BBBPINN, create_model
from bbb_pinn.data.dataset import BBBDataProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BBBPINNPredictor:
    """
    Predictor class for BBB-PINN model.
    
    Handles model loading and prediction on new data.
    """
    
    def __init__(
        self,
        model_path: str,
        config_path: Optional[str] = None,
        device: str = 'auto'
    ):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to trained model checkpoint
            config_path: Path to configuration file (optional)
            device: Device to run inference on
        """
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Load model
        self.model, self.config = self._load_model(model_path, config_path)
        self.model.eval()
        
        # Initialize data processor
        self.feature_columns = self.config.get('features', [])
        self.processor = BBBDataProcessor(
            feature_columns=self.feature_columns,
            target_column='BBB_Penetration',
            normalize=True
        )
        
    def _load_model(
        self,
        model_path: str,
        config_path: Optional[str] = None
    ) -> tuple:
        """Load model from checkpoint."""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Load config
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        elif 'config' in checkpoint:
            config = checkpoint['config']
        else:
            logger.warning("No config found, using defaults")
            config = {}
        
        # Create model
        model = create_model(config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        
        logger.info(f"Loaded model from {model_path}")
        
        return model, config
    
    @torch.no_grad()
    def predict(
        self,
        data: pd.DataFrame,
        return_uncertainty: bool = False
    ) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            data: DataFrame with nanoparticle features
            return_uncertainty: Whether to return uncertainty estimates
            
        Returns:
            Array of predictions
        """
        # Preprocess data
        X, _ = self.processor.preprocess(data, fit=False)
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        # Make predictions
        predictions = self.model(X_tensor).cpu().numpy()
        
        if return_uncertainty:
            # Monte Carlo dropout for uncertainty estimation
            self.model.train()  # Enable dropout
            mc_predictions = []
            
            for _ in range(100):
                pred = self.model(X_tensor).cpu().numpy()
                mc_predictions.append(pred)
            
            self.model.eval()
            
            mc_predictions = np.array(mc_predictions)
            mean_pred = np.mean(mc_predictions, axis=0)
            std_pred = np.std(mc_predictions, axis=0)
            
            return mean_pred, std_pred
        
        return predictions
    
    def predict_single(
        self,
        size_nm: float,
        zeta_potential_mv: float,
        peg_density: float,
        ligand_density: float,
        **kwargs
    ) -> Dict[str, float]:
        """
        Make prediction for a single nanoparticle.
        
        Args:
            size_nm: Nanoparticle size in nm
            zeta_potential_mv: Zeta potential in mV
            peg_density: PEG density (0-1)
            ligand_density: Ligand density (0-1)
            **kwargs: Additional features
            
        Returns:
            Dictionary with prediction and confidence
        """
        # Create DataFrame with single sample
        data = {
            'Size_nm': [size_nm],
            'Zeta_Potential_mV': [zeta_potential_mv],
            'PEG_Density': [peg_density],
            'Ligand_Density': [ligand_density]
        }
        
        # Add additional features with defaults
        defaults = {
            'Drug_Loading_pct': 10.0,
            'PDI': 0.2,
            'Surface_Charge_Encoded': 0,
            'Hydrophobicity_LogP': 2.0,
            'Molecular_Weight_kDa': 10.0,
            'LogP': 2.0,
            'H_Bond_Donors': 3,
            'H_Bond_Acceptors': 5,
            'Polar_Surface_Area': 80.0,
            'Rotatable_Bonds': 5,
            'Core_Material_Encoded': 0
        }
        
        for key, default_value in defaults.items():
            data[key] = [kwargs.get(key, default_value)]
        
        df = pd.DataFrame(data)
        
        # Predict with uncertainty
        mean_pred, std_pred = self.predict(df, return_uncertainty=True)
        
        return {
            'prediction': float(mean_pred[0, 0]),
            'uncertainty': float(std_pred[0, 0]),
            'confidence': float(1 - std_pred[0, 0])
        }
    
    def batch_predict(
        self,
        input_file: str,
        output_file: str
    ) -> pd.DataFrame:
        """
        Make predictions on batch data from file.
        
        Args:
            input_file: Path to input CSV file
            output_file: Path to save predictions
            
        Returns:
            DataFrame with predictions
        """
        # Load data
        df = pd.read_csv(input_file)
        logger.info(f"Loaded {len(df)} samples from {input_file}")
        
        # Make predictions
        predictions = self.predict(df)
        
        # Add predictions to DataFrame
        df['BBB_Penetration_Predicted'] = predictions
        
        # Save results
        df.to_csv(output_file, index=False)
        logger.info(f"Saved predictions to {output_file}")
        
        return df
    
    def get_feature_importance(self, n_samples: int = 1000) -> Dict[str, float]:
        """
        Estimate feature importance using permutation importance.
        
        Args:
            n_samples: Number of samples to use
            
        Returns:
            Dictionary of feature names to importance scores
        """
        # Generate random data
        np.random.seed(42)
        X = np.random.randn(n_samples, len(self.feature_columns))
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        # Baseline predictions
        with torch.no_grad():
            baseline = self.model(X_tensor).cpu().numpy()
        
        importance = {}
        
        for i, feature in enumerate(self.feature_columns):
            # Permute feature
            X_permuted = X.copy()
            np.random.shuffle(X_permuted[:, i])
            X_permuted_tensor = torch.FloatTensor(X_permuted).to(self.device)
            
            # Predictions with permuted feature
            with torch.no_grad():
                permuted_pred = self.model(X_permuted_tensor).cpu().numpy()
            
            # Importance = change in predictions
            importance[feature] = float(np.mean(np.abs(baseline - permuted_pred)))
        
        # Normalize
        total = sum(importance.values())
        importance = {k: v / total for k, v in importance.items()}
        
        return dict(sorted(importance.items(), key=lambda x: -x[1]))


def main():
    """Main prediction function."""
    parser = argparse.ArgumentParser(description='BBB-PINN Prediction')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to configuration file')
    parser.add_argument('--input', type=str, required=True,
                        help='Path to input CSV file')
    parser.add_argument('--output', type=str, default='predictions.csv',
                        help='Path to output CSV file')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (auto, cpu, cuda)')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = BBBPINNPredictor(
        model_path=args.model,
        config_path=args.config,
        device=args.device
    )
    
    # Make predictions
    results = predictor.batch_predict(args.input, args.output)
    
    # Print summary
    print("\nPrediction Summary:")
    print(f"  Total samples: {len(results)}")
    print(f"  Mean prediction: {results['BBB_Penetration_Predicted'].mean():.4f}")
    print(f"  Std prediction: {results['BBB_Penetration_Predicted'].std():.4f}")
    print(f"  Min prediction: {results['BBB_Penetration_Predicted'].min():.4f}")
    print(f"  Max prediction: {results['BBB_Penetration_Predicted'].max():.4f}")


if __name__ == "__main__":
    main()

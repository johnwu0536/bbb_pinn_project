#!/usr/bin/env python3
"""
BBB-PINN Dataset Module
=======================
Handles data loading, preprocessing, and PyTorch Dataset creation.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class BBBDataset(Dataset):
    """
    PyTorch Dataset for BBB penetration prediction.
    
    Attributes:
        features (torch.Tensor): Input features tensor
        targets (torch.Tensor): Target values tensor
        feature_names (List[str]): Names of input features
    """
    
    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        feature_names: Optional[List[str]] = None
    ):
        """
        Initialize BBB Dataset.
        
        Args:
            features: Input features array of shape (n_samples, n_features)
            targets: Target values array of shape (n_samples,)
            feature_names: Optional list of feature names
        """
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets).unsqueeze(1)
        self.feature_names = feature_names or [f"feature_{i}" for i in range(features.shape[1])]
        
    def __len__(self) -> int:
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.targets[idx]


class BBBDataProcessor:
    """
    Data processor for BBB penetration prediction.
    
    Handles data loading, preprocessing, feature engineering,
    and train/val/test splitting.
    """
    
    def __init__(
        self,
        feature_columns: List[str],
        target_column: str,
        categorical_columns: Optional[List[str]] = None,
        normalize: bool = True,
        random_seed: int = 42
    ):
        """
        Initialize data processor.
        
        Args:
            feature_columns: List of feature column names
            target_column: Name of target column
            categorical_columns: List of categorical column names to encode
            normalize: Whether to normalize features
            random_seed: Random seed for reproducibility
        """
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.categorical_columns = categorical_columns or []
        self.normalize = normalize
        self.random_seed = random_seed
        
        self.scaler = StandardScaler() if normalize else None
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self._is_fitted = False
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Args:
            filepath: Path to CSV file
            
        Returns:
            Loaded DataFrame
        """
        logger.info(f"Loading data from {filepath}")
        
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
        elif filepath.endswith('.xlsx'):
            df = pd.read_excel(filepath)
        else:
            raise ValueError(f"Unsupported file format: {filepath}")
            
        logger.info(f"Loaded {len(df)} samples with {len(df.columns)} columns")
        return df
    
    def preprocess(self, df: pd.DataFrame, fit: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess data: encode categorical variables and normalize features.
        
        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler and encoders (True for training data)
            
        Returns:
            Tuple of (features, targets) as numpy arrays
        """
        df = df.copy()
        
        # Encode categorical columns
        for col in self.categorical_columns:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        # Extract features and target
        X = df[self.feature_columns].values.astype(np.float32)
        y = df[self.target_column].values.astype(np.float32)
        
        # Handle missing values
        X = np.nan_to_num(X, nan=0.0)
        
        # Normalize features
        if self.normalize:
            if fit:
                X = self.scaler.fit_transform(X)
                self._is_fitted = True
            else:
                X = self.scaler.transform(X)
                
        return X, y
    
    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            X: Features array
            y: Targets array
            train_ratio: Proportion of training data
            val_ratio: Proportion of validation data
            test_ratio: Proportion of test data
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        # First split: train vs (val + test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, 
            test_size=(val_ratio + test_ratio),
            random_state=self.random_seed
        )
        
        # Second split: val vs test
        val_proportion = val_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=(1 - val_proportion),
            random_state=self.random_seed
        )
        
        logger.info(f"Data split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def create_dataloaders(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_val: np.ndarray,
        y_test: np.ndarray,
        batch_size: int = 64,
        num_workers: int = 0
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create PyTorch DataLoaders.
        
        Args:
            X_train, X_val, X_test: Feature arrays
            y_train, y_val, y_test: Target arrays
            batch_size: Batch size for training
            num_workers: Number of workers for data loading
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        train_dataset = BBBDataset(X_train, y_train, self.feature_columns)
        val_dataset = BBBDataset(X_val, y_val, self.feature_columns)
        test_dataset = BBBDataset(X_test, y_test, self.feature_columns)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        return train_loader, val_loader, test_loader
    
    def inverse_transform_target(self, y: np.ndarray) -> np.ndarray:
        """
        Inverse transform normalized target values.
        
        Args:
            y: Normalized target values
            
        Returns:
            Original scale target values
        """
        # For BBB penetration (0-1 range), no inverse transform needed
        return y
    
    def get_feature_statistics(self, X: np.ndarray) -> pd.DataFrame:
        """
        Get statistics of features.
        
        Args:
            X: Features array
            
        Returns:
            DataFrame with feature statistics
        """
        stats = pd.DataFrame({
            'feature': self.feature_columns,
            'mean': np.mean(X, axis=0),
            'std': np.std(X, axis=0),
            'min': np.min(X, axis=0),
            'max': np.max(X, axis=0)
        })
        return stats


def generate_synthetic_data(
    n_samples: int = 2847,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Generate synthetic nanoparticle BBB penetration data.
    
    Args:
        n_samples: Number of samples to generate
        random_seed: Random seed for reproducibility
        
    Returns:
        DataFrame with synthetic data
    """
    np.random.seed(random_seed)
    
    # Generate nanoparticle properties
    data = {
        'NP_ID': [f'NP_{i:04d}' for i in range(n_samples)],
        'Size_nm': np.random.lognormal(4.0, 0.5, n_samples).clip(20, 300),
        'Zeta_Potential_mV': np.random.normal(-15, 15, n_samples).clip(-50, 30),
        'PEG_Density': np.random.uniform(0, 1, n_samples),
        'Ligand_Density': np.random.uniform(0, 1, n_samples),
        'Drug_Loading_pct': np.random.uniform(1, 30, n_samples),
        'PDI': np.random.uniform(0.05, 0.4, n_samples),
        'Surface_Charge': np.random.choice(['positive', 'negative', 'neutral'], n_samples),
        'Hydrophobicity_LogP': np.random.normal(2, 2, n_samples).clip(-2, 8),
        'Molecular_Weight_kDa': np.random.lognormal(2, 1, n_samples).clip(1, 100),
        'LogP': np.random.normal(2, 2, n_samples).clip(-3, 7),
        'H_Bond_Donors': np.random.randint(0, 10, n_samples),
        'H_Bond_Acceptors': np.random.randint(0, 15, n_samples),
        'Polar_Surface_Area': np.random.uniform(20, 200, n_samples),
        'Rotatable_Bonds': np.random.randint(0, 15, n_samples),
        'Core_Material': np.random.choice(['PLGA', 'Lipid', 'Gold', 'Silica', 'Polymer'], n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Encode surface charge
    charge_map = {'positive': 1, 'negative': -1, 'neutral': 0}
    df['Surface_Charge_Encoded'] = df['Surface_Charge'].map(charge_map)
    
    # Encode core material
    material_encoder = LabelEncoder()
    df['Core_Material_Encoded'] = material_encoder.fit_transform(df['Core_Material'])
    
    # Generate BBB penetration based on physics-informed relationships
    # Smaller size, optimal charge, high PEG density, targeting ligands increase penetration
    size_factor = 1 - (df['Size_nm'] - 50) / 250  # Optimal around 50nm
    size_factor = size_factor.clip(0, 1)
    
    charge_factor = 1 - np.abs(df['Zeta_Potential_mV'] + 10) / 40  # Optimal around -10mV
    charge_factor = charge_factor.clip(0, 1)
    
    peg_factor = df['PEG_Density'] * 0.8 + 0.2
    ligand_factor = df['Ligand_Density'] * 1.5 + 0.5
    
    # Combine factors with physics-based weighting
    penetration = (
        0.3 * size_factor +
        0.2 * charge_factor +
        0.2 * peg_factor +
        0.3 * ligand_factor.clip(0, 1)
    )
    
    # Add noise
    noise = np.random.normal(0, 0.05, n_samples)
    df['BBB_Penetration'] = (penetration + noise).clip(0, 1)
    
    logger.info(f"Generated {n_samples} synthetic samples")
    
    return df


if __name__ == "__main__":
    # Test data generation
    logging.basicConfig(level=logging.INFO)
    
    df = generate_synthetic_data(1000)
    print(df.head())
    print(f"\nBBB Penetration statistics:")
    print(df['BBB_Penetration'].describe())

"""
Generic feature engineering for any diabetes dataset.
Works with actual column names from the competition.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Optional
import logging

from src.config import (
    RANDOM_SEED
)
from src.utils import setup_logging

logger = setup_logging()


class GenericFeatureEngineer:
    """Handle feature engineering for any dataset structure."""
    
    def __init__(self):
        self.scaler = None
        self.feature_names = None
        self.numeric_features = None
        self.categorical_features = None
        
    def identify_feature_types(self, df: pd.DataFrame) -> None:
        """Automatically identify numeric and categorical features."""
        # Exclude id and target
        feature_cols = [col for col in df.columns if col not in ['id', 'diagnosed_diabetes']]
        
        self.numeric_features = []
        self.categorical_features = []
        
        for col in feature_cols:
            if df[col].dtype in ['int64', 'float64']:
                # If few unique values, treat as categorical
                if df[col].nunique() <= 10:
                    self.categorical_features.append(col)
                else:
                    self.numeric_features.append(col)
            else:
                self.categorical_features.append(col)
        
        logger.info(f"Identified {len(self.numeric_features)} numeric and {len(self.categorical_features)} categorical features")
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between numeric variables."""
        df = df.copy()
        
        if len(self.numeric_features) >= 2:
            # Create interactions between first few numeric features
            for i in range(min(3, len(self.numeric_features))):
                for j in range(i+1, min(4, len(self.numeric_features))):
                    feat1 = self.numeric_features[i]
                    feat2 = self.numeric_features[j]
                    df[f'{feat1}_x_{feat2}'] = df[feat1] * df[feat2]
        
        return df
    
    def create_polynomial_features(self, df: pd.DataFrame, degree: int = 2) -> pd.DataFrame:
        """Create polynomial features for numeric variables."""
        df = df.copy()
        
        # Only for first few numeric features to avoid explosion
        for feat in self.numeric_features[:5]:
            df[f'{feat}_squared'] = df[feat] ** 2
        
        return df
    
    def fit_transform(self, df: pd.DataFrame, target_col: str = 'diagnosed_diabetes') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply all feature engineering steps.
        
        Args:
            df: Input dataframe
            target_col: Name of target column
            
        Returns:
            X: Engineered features
            y: Target variable
        """
        logger.info("Starting generic feature engineering...")
        
        # Separate features and target
        if target_col in df.columns:
            y = df[target_col]
            X = df.drop(columns=[target_col, 'id'], errors='ignore')
        else:
            y = None
            X = df.drop(columns=['id'], errors='ignore')
        
        # Store original feature names
        self.feature_names = X.columns.tolist()
        
        # Identify feature types
        self.identify_feature_types(df)
        
        # Handle categorical features - convert to numeric if needed
        for col in self.categorical_features:
            if X[col].dtype == 'object':
                # Simple label encoding for string categories
                X[col] = pd.Categorical(X[col]).codes
        
        # Create interaction features
        X = self.create_interaction_features(X)
        
        # Create polynomial features
        X = self.create_polynomial_features(X)
        
        # Handle any missing values
        if X.isnull().any().any():
            logger.warning("Filling missing values")
            X = X.fillna(X.median())
        
        logger.info(f"Feature engineering complete. Shape: {X.shape}")
        
        return X, y
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted feature engineering.
        
        Args:
            df: Input dataframe
            
        Returns:
            X: Engineered features
        """
        logger.info("Transforming new data...")
        
        X = df.drop(columns=['id', 'diagnosed_diabetes'], errors='ignore')
        
        # Handle categorical features
        for col in self.categorical_features:
            if col in X.columns and X[col].dtype == 'object':
                X[col] = pd.Categorical(X[col]).codes
        
        # Create same interaction features
        X = self.create_interaction_features(X)
        
        # Create same polynomial features
        X = self.create_polynomial_features(X)
        
        # Handle missing values
        if X.isnull().any().any():
            X = X.fillna(X.median())
        
        logger.info(f"Transform complete. Shape: {X.shape}")
        
        return X


# For backward compatibility
FeatureEngineer = GenericFeatureEngineer


if __name__ == "__main__":
    # Test feature engineering
    from src.data_loader import load_data
    
    train_df, test_df, _ = load_data(use_original=False)
    
    engineer = GenericFeatureEngineer()
    X_train, y_train = engineer.fit_transform(train_df)
    
    print("\n✅ Feature engineering successful!")
    print(f"Original features: {len(engineer.feature_names)}")
    print(f"Engineered features: {X_train.shape[1]}")

"""
Data loading and preprocessing utilities.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import logging

from src.config import (
    RAW_DATA_DIR, 
    EXTERNAL_DATA_DIR, 
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    USE_ORIGINAL_DATASET
)
from src.utils import setup_logging

logger = setup_logging()


class DataLoader:
    """Handle all data loading operations."""
    
    def __init__(self, raw_data_dir: Path = RAW_DATA_DIR, 
                 external_data_dir: Path = EXTERNAL_DATA_DIR):
        self.raw_data_dir = raw_data_dir
        self.external_data_dir = external_data_dir
        
    def load_competition_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load competition datasets.
        
        Returns:
            train_df: Training data
            test_df: Test data
            sample_submission: Sample submission format
        """
        logger.info("Loading competition data...")
        
        train_path = self.raw_data_dir / "train.csv"
        test_path = self.raw_data_dir / "test.csv"
        sample_path = self.raw_data_dir / "sample_submission.csv"
        
        if not train_path.exists():
            raise FileNotFoundError(
                f"Training data not found at {train_path}. "
                "Please download the data from Kaggle and place it in the data/raw directory."
            )
        
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        sample_submission = pd.read_csv(sample_path) if sample_path.exists() else None
        
        logger.info(f"Train shape: {train_df.shape}")
        logger.info(f"Test shape: {test_df.shape}")
        
        return train_df, test_df, sample_submission
    
    def load_original_dataset(self) -> Optional[pd.DataFrame]:
        """
        Load the original Diabetes Health Indicators Dataset.
        
        Returns:
            original_df: Original dataset or None if not available
        """
        logger.info("Looking for original Diabetes Health Indicators Dataset...")
        
        # Try common filenames
        possible_names = [
            "diabetes_012_health_indicators_BRFSS2015.csv",
            "diabetes_binary_health_indicators_BRFSS2015.csv",
            "diabetes_health_indicators.csv",
            "original_diabetes_data.csv"
        ]
        
        for filename in possible_names:
            file_path = self.external_data_dir / filename
            if file_path.exists():
                logger.info(f"Found original dataset: {filename}")
                original_df = pd.read_csv(file_path)
                logger.info(f"Original dataset shape: {original_df.shape}")
                return original_df
        
        logger.warning("Original dataset not found. Continuing with competition data only.")
        logger.info("To use the original dataset, download it from:")
        logger.info("https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset")
        logger.info(f"And place it in: {self.external_data_dir}")
        
        return None
    
    def validate_data(self, df: pd.DataFrame, dataset_name: str = "Dataset") -> None:
        """Validate dataset for common issues."""
        logger.info(f"\nValidating {dataset_name}...")
        
        # Check for missing values
        missing = df.isnull().sum()
        if missing.any():
            logger.warning(f"Missing values found:\n{missing[missing > 0]}")
        else:
            logger.info("✅ No missing values")
        
        # Check for duplicates
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            logger.warning(f"⚠️  Found {duplicates} duplicate rows")
        else:
            logger.info("✅ No duplicate rows")
        
        # Check data types
        logger.info(f"\nData types:\n{df.dtypes.value_counts()}")
        
        # Basic statistics
        logger.info(f"\nBasic statistics:\n{df.describe()}")
    
    def align_datasets(self, train_df: pd.DataFrame, original_df: pd.DataFrame) -> pd.DataFrame:
        """
        Align original dataset with competition dataset format.
        
        Args:
            train_df: Competition training data
            original_df: Original Diabetes Health Indicators Dataset
            
        Returns:
            aligned_df: Original dataset aligned to competition format
        """
        logger.info("Aligning original dataset with competition format...")
        
        # Get common columns (excluding id and target)
        train_features = [col for col in train_df.columns if col not in ['id', 'diagnosed_diabetes']]
        
        # Check if original dataset has similar columns
        # The original dataset might have different target column names
        possible_target_names = ['Diabetes_012', 'Diabetes_binary', 'diagnosed_diabetes', 'Diabetes']
        
        target_col = None
        for col in possible_target_names:
            if col in original_df.columns:
                target_col = col
                break
        
        if target_col is None:
            logger.warning("Could not identify target column in original dataset")
            return None
        
        # For binary classification, convert multi-class to binary if needed
        if original_df[target_col].nunique() > 2:
            logger.info("Converting multi-class target to binary (0 vs 1+)")
            original_df['diagnosed_diabetes'] = (original_df[target_col] > 0).astype(int)
        else:
            original_df['diagnosed_diabetes'] = original_df[target_col]
        
        # Select common features
        common_features = [col for col in train_features if col in original_df.columns]
        
        if len(common_features) < len(train_features) * 0.8:
            logger.warning(f"Only {len(common_features)}/{len(train_features)} features match")
        
        aligned_df = original_df[common_features + ['diagnosed_diabetes']].copy()
        
        logger.info(f"Aligned dataset shape: {aligned_df.shape}")
        
        return aligned_df
    
    def merge_datasets(self, train_df: pd.DataFrame, original_df: pd.DataFrame, 
                      weight: float = 0.3) -> pd.DataFrame:
        """
        Merge competition and original datasets.
        
        Args:
            train_df: Competition training data
            original_df: Original dataset (aligned)
            weight: Weight for original dataset (0.3 means 30% original, 70% competition)
            
        Returns:
            merged_df: Combined dataset
        """
        logger.info(f"Merging datasets with {weight*100:.0f}% original data...")
        
        # Remove id column from train_df for merging
        train_features = train_df.drop(columns=['id'], errors='ignore')
        
        # Sample from original dataset
        n_original_samples = int(len(train_features) * weight / (1 - weight))
        n_original_samples = min(n_original_samples, len(original_df))
        
        original_sample = original_df.sample(n=n_original_samples, random_state=RANDOM_SEED)
        
        # Combine datasets
        merged_df = pd.concat([train_features, original_sample], axis=0, ignore_index=True)
        
        logger.info(f"Merged dataset shape: {merged_df.shape}")
        logger.info(f"  - Competition data: {len(train_features)} rows")
        logger.info(f"  - Original data: {len(original_sample)} rows")
        
        return merged_df


def load_data(use_original: bool = USE_ORIGINAL_DATASET) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Main function to load all data.
    
    Args:
        use_original: Whether to incorporate original dataset
        
    Returns:
        train_df: Training data (possibly augmented)
        test_df: Test data
        sample_submission: Sample submission
    """
    loader = DataLoader()
    
    # Load competition data
    train_df, test_df, sample_submission = loader.load_competition_data()
    
    # Validate competition data
    loader.validate_data(train_df, "Training Data")
    loader.validate_data(test_df, "Test Data")
    
    # Optionally load and merge original dataset
    if use_original:
        original_df = loader.load_original_dataset()
        
        if original_df is not None:
            # Align original dataset
            aligned_df = loader.align_datasets(train_df, original_df)
            
            if aligned_df is not None:
                # Merge datasets
                from src.config import ORIGINAL_DATASET_WEIGHT
                train_df_merged = loader.merge_datasets(train_df, aligned_df, ORIGINAL_DATASET_WEIGHT)
                
                # Add back id column
                train_df_merged['id'] = range(len(train_df_merged))
                
                # Reorder columns to match original
                cols = ['id'] + [col for col in train_df_merged.columns if col != 'id']
                train_df = train_df_merged[cols]
    
    return train_df, test_df, sample_submission


if __name__ == "__main__":
    # Test data loading
    train, test, sample = load_data()
    print("\n✅ Data loading successful!")
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")

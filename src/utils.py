"""
Utility functions for the Diabetes Prediction project.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Any
import json

from src.config import LOG_FILE, VERBOSE


def setup_logging(log_file: Path = LOG_FILE, verbose: bool = VERBOSE):
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def set_random_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    try:
        import random
        random.seed(seed)
    except ImportError:
        pass
    
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate evaluation metrics."""
    auc_score = roc_auc_score(y_true, y_pred)
    
    return {
        'roc_auc': auc_score
    }


def plot_roc_curve(y_true: np.ndarray, y_pred: np.ndarray, title: str = "ROC Curve", save_path: Path = None):
    """Plot ROC curve."""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    auc_score = roc_auc_score(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_feature_importance(feature_importance: pd.DataFrame, top_n: int = 20, 
                           title: str = "Feature Importance", save_path: Path = None):
    """Plot feature importance."""
    top_features = feature_importance.nlargest(top_n, 'importance')
    
    plt.figure(figsize=(10, 8))
    sns.barplot(data=top_features, x='importance', y='feature')
    plt.title(title)
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def validate_submission(submission_path: Path, sample_submission_path: Path = None) -> bool:
    """Validate submission file format."""
    try:
        submission = pd.read_csv(submission_path)
        
        # Check required columns
        required_columns = ['id', 'diagnosed_diabetes']
        if not all(col in submission.columns for col in required_columns):
            print(f"❌ Missing required columns. Expected: {required_columns}")
            return False
        
        # Check for missing values
        if submission.isnull().any().any():
            print("❌ Submission contains missing values")
            return False
        
        # Check probability range
        if not ((submission['diagnosed_diabetes'] >= 0) & (submission['diagnosed_diabetes'] <= 1)).all():
            print("❌ Probabilities must be between 0 and 1")
            return False
        
        # Compare with sample submission if provided
        if sample_submission_path and sample_submission_path.exists():
            sample = pd.read_csv(sample_submission_path)
            if len(submission) != len(sample):
                print(f"❌ Wrong number of predictions. Expected: {len(sample)}, Got: {len(submission)}")
                return False
            
            if not submission['id'].equals(sample['id']):
                print("❌ IDs don't match sample submission")
                return False
        
        print("✅ Submission validation passed!")
        print(f"   - Number of predictions: {len(submission)}")
        print(f"   - Probability range: [{submission['diagnosed_diabetes'].min():.4f}, {submission['diagnosed_diabetes'].max():.4f}]")
        print(f"   - Mean probability: {submission['diagnosed_diabetes'].mean():.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Validation error: {str(e)}")
        return False


def save_model_info(model_name: str, metrics: Dict[str, float], params: Dict[str, Any], 
                   save_dir: Path):
    """Save model information to JSON."""
    info = {
        'model_name': model_name,
        'metrics': metrics,
        'parameters': params
    }
    
    save_path = save_dir / f"{model_name}_info.json"
    with open(save_path, 'w') as f:
        json.dump(info, f, indent=4)
    
    print(f"Model info saved to {save_path}")


def print_cv_results(cv_scores: List[float], model_name: str = "Model"):
    """Print cross-validation results."""
    print(f"\n{'='*60}")
    print(f"{model_name} Cross-Validation Results")
    print(f"{'='*60}")
    print(f"Fold scores: {[f'{score:.4f}' for score in cv_scores]}")
    print(f"Mean AUC: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")
    print(f"{'='*60}\n")


def create_submission_file(test_ids: np.ndarray, predictions: np.ndarray, 
                          save_path: Path, validate: bool = True):
    """Create submission file in the correct format."""
    submission = pd.DataFrame({
        'id': test_ids,
        'diagnosed_diabetes': predictions
    })
    
    submission.to_csv(save_path, index=False)
    print(f"✅ Submission saved to {save_path}")
    
    if validate:
        validate_submission(save_path)
    
    return submission


def compare_predictions(predictions_dict: Dict[str, np.ndarray], y_true: np.ndarray = None):
    """Compare predictions from different models."""
    df = pd.DataFrame(predictions_dict)
    
    print("\nPrediction Statistics:")
    print(df.describe())
    
    print("\nPrediction Correlations:")
    print(df.corr())
    
    if y_true is not None:
        print("\nModel Performance (ROC AUC):")
        for model_name, preds in predictions_dict.items():
            auc = roc_auc_score(y_true, preds)
            print(f"  {model_name}: {auc:.4f}")

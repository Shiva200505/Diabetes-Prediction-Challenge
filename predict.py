"""
Prediction script for Diabetes Prediction Challenge.

This script generates predictions on the test set using trained models.
"""

import numpy as np
import pandas as pd
import argparse
import sys
from pathlib import Path
import joblib

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, SUBMISSIONS_DIR, RAW_DATA_DIR
from src.utils import setup_logging, create_submission_file, validate_submission
from src.data_loader import load_data
from src.models import ModelTrainer

logger = setup_logging()


def load_trained_models():
    """Load all trained models."""
    logger.info("Loading trained models...")
    
    trainer = ModelTrainer()
    models = {}
    
    model_names = ['logistic_regression', 'random_forest', 'xgboost', 'lightgbm', 'catboost']
    
    for model_name in model_names:
        try:
            model = trainer.load_model(model_name)
            models[model_name] = model
            logger.info(f"  ✓ Loaded {model_name}")
        except FileNotFoundError:
            logger.warning(f"  ✗ Model {model_name} not found, skipping")
    
    return models


def generate_predictions(models: dict, X_test: pd.DataFrame) -> dict:
    """Generate predictions from all models."""
    logger.info("Generating predictions...")
    
    trainer = ModelTrainer()
    predictions = {}
    
    for model_name, model in models.items():
        logger.info(f"  Predicting with {model_name}...")
        
        if model_name == 'xgboost':
            preds = trainer.predict(model, X_test, model_type='xgboost')
        elif model_name == 'lightgbm':
            preds = trainer.predict(model, X_test, model_type='lightgbm')
        elif model_name == 'catboost':
            preds = trainer.predict(model, X_test, model_type='catboost')
        else:
            preds = trainer.predict(model, X_test, model_type='sklearn')
        
        predictions[model_name] = preds
    
    return predictions


def create_ensemble_submission(predictions: dict, test_ids: np.ndarray, 
                               method: str = 'optimized'):
    """Create ensemble submission."""
    from src.ensemble import EnsembleModel
    
    ensemble = EnsembleModel()
    
    if method == 'optimized':
        # Load optimized weights if available
        weights_file = MODELS_DIR / 'ensemble_weights.pkl'
        if weights_file.exists():
            weights = joblib.load(weights_file)
            logger.info(f"Loaded optimized weights: {weights}")
        else:
            logger.warning("Optimized weights not found, using equal weights")
            weights = {name: 1.0/len(predictions) for name in predictions.keys()}
        
        ensemble_preds = ensemble.weighted_average(predictions, weights)
    
    elif method == 'equal':
        weights = {name: 1.0/len(predictions) for name in predictions.keys()}
        ensemble_preds = ensemble.weighted_average(predictions, weights)
    
    elif method == 'rank':
        ensemble_preds = ensemble.rank_average(predictions)
    
    else:
        raise ValueError(f"Unknown ensemble method: {method}")
    
    return ensemble_preds


def main(ensemble_method: str = 'optimized', output_name: str = None):
    """
    Main prediction pipeline.
    
    Args:
        ensemble_method: Ensemble method to use ('optimized', 'equal', 'rank')
        output_name: Custom output filename
    """
    logger.info("="*80)
    logger.info("DIABETES PREDICTION CHALLENGE - PREDICTION PIPELINE")
    logger.info("="*80)
    
    # Load test data
    logger.info("\n[1/4] Loading test data...")
    _, test_df, sample_submission = load_data(use_original=False)
    
    # Load feature engineer
    logger.info("\n[2/4] Loading feature engineer...")
    engineer = joblib.load(MODELS_DIR / 'feature_engineer.pkl')
    X_test = engineer.transform(test_df)
    
    logger.info(f"Test set shape: {X_test.shape}")
    
    # Load models and generate predictions
    logger.info("\n[3/4] Loading models and generating predictions...")
    models = load_trained_models()
    
    if not models:
        logger.error("No models found! Please run train.py first.")
        sys.exit(1)
    
    predictions = generate_predictions(models, X_test)
    
    # Create ensemble
    logger.info(f"\n[4/4] Creating {ensemble_method} ensemble submission...")
    ensemble_preds = create_ensemble_submission(predictions, test_df['id'].values, ensemble_method)
    
    # Create submission file
    if output_name is None:
        output_name = f'submission_{ensemble_method}.csv'
    
    submission_path = SUBMISSIONS_DIR / output_name
    
    create_submission_file(
        test_df['id'].values,
        ensemble_preds,
        submission_path,
        validate=True
    )
    
    # Also save individual model predictions
    logger.info("\nSaving individual model predictions...")
    for model_name, preds in predictions.items():
        individual_path = SUBMISSIONS_DIR / f'submission_{model_name}.csv'
        create_submission_file(
            test_df['id'].values,
            preds,
            individual_path,
            validate=False
        )
    
    logger.info("\n" + "="*80)
    logger.info("PREDICTION COMPLETE!")
    logger.info("="*80)
    logger.info(f"\nMain submission: {submission_path}")
    logger.info(f"Individual submissions: {SUBMISSIONS_DIR}")
    logger.info("\n✅ Ready to submit to Kaggle!")
    logger.info("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate predictions for test set')
    parser.add_argument('--ensemble', type=str, default='optimized',
                       choices=['optimized', 'equal', 'rank'],
                       help='Ensemble method to use')
    parser.add_argument('--output', type=str, default=None,
                       help='Custom output filename')
    
    args = parser.parse_args()
    
    try:
        main(ensemble_method=args.ensemble, output_name=args.output)
        print("\n✅ Prediction completed successfully!")
        
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}", exc_info=True)
        sys.exit(1)

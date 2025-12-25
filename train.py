"""
Main training script for Diabetes Prediction Challenge.

This script orchestrates the entire training pipeline:
1. Load data
2. Feature engineering
3. Train multiple models
4. Create ensemble
5. Save models and predictions
"""

import numpy as np
import pandas as pd
import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED
from src.utils import setup_logging, set_random_seed, save_model_info
from src.data_loader import load_data
from src.features import FeatureEngineer
from src.models import train_all_models, ModelTrainer
from src.ensemble import create_ensemble_predictions

logger = setup_logging()


def main(use_original: bool = True, quick_test: bool = False):
    """
    Main training pipeline.
    
    Args:
        use_original: Whether to use original dataset
        quick_test: If True, use subset of data for quick testing
    """
    logger.info("="*80)
    logger.info("DIABETES PREDICTION CHALLENGE - TRAINING PIPELINE")
    logger.info("="*80)
    
    # Set random seed
    set_random_seed(RANDOM_SEED)
    
    # Step 1: Load data
    logger.info("\n[1/6] Loading data...")
    train_df, test_df, sample_submission = load_data(use_original=use_original)
    
    if quick_test:
        logger.info("Quick test mode: using 10% of data")
        train_df = train_df.sample(frac=0.1, random_state=RANDOM_SEED)
    
    # Step 2: Feature engineering
    logger.info("\n[2/6] Feature engineering...")
    engineer = FeatureEngineer()
    X_train, y_train = engineer.fit_transform(train_df)
    X_test = engineer.transform(test_df)
    
    logger.info(f"Training set: {X_train.shape}")
    logger.info(f"Test set: {X_test.shape}")
    
    # Save feature names
    feature_names = X_train.columns.tolist()
    pd.DataFrame({'feature': feature_names}).to_csv(
        PROCESSED_DATA_DIR / 'feature_names.csv', 
        index=False
    )
    
    # Step 3: Train all models
    logger.info("\n[3/6] Training models...")
    results = train_all_models(X_train, y_train)
    
    # Step 4: Generate test predictions
    logger.info("\n[4/6] Generating test predictions...")
    trainer = ModelTrainer()
    test_predictions = {}
    
    for model_name, model in results['models'].items():
        logger.info(f"Predicting with {model_name}...")
        
        if model_name == 'xgboost':
            preds = trainer.predict(model, X_test, model_type='xgboost')
        elif model_name == 'lightgbm':
            preds = trainer.predict(model, X_test, model_type='lightgbm')
        elif model_name == 'catboost':
            preds = trainer.predict(model, X_test, model_type='catboost')
        else:
            preds = trainer.predict(model, X_test, model_type='sklearn')
        
        test_predictions[model_name] = preds
    
    # Step 5: Create ensembles
    logger.info("\n[5/6] Creating ensembles...")
    
    ensemble_methods = ['optimized', 'stacking', 'equal', 'rank']
    ensemble_results = {}
    
    for method in ensemble_methods:
        logger.info(f"\nCreating {method} ensemble...")
        oof_ensemble, test_ensemble = create_ensemble_predictions(
            results['oof_predictions'],
            test_predictions,
            y_train,
            method=method
        )
        ensemble_results[method] = {
            'oof': oof_ensemble,
            'test': test_ensemble
        }
    
    # Step 6: Save models and results
    logger.info("\n[6/6] Saving models and results...")
    
    # Save individual models
    for model_name, model in results['models'].items():
        trainer.save_model(model, model_name)
        
        # Save model info
        save_model_info(
            model_name,
            {'cv_scores': results['cv_scores'][model_name],
             'mean_cv_score': np.mean(results['cv_scores'][model_name])},
            {},
            MODELS_DIR
        )
    
    # Save OOF predictions
    oof_df = pd.DataFrame(results['oof_predictions'])
    oof_df['y_true'] = y_train.values
    oof_df.to_csv(PROCESSED_DATA_DIR / 'oof_predictions.csv', index=False)
    
    # Save test predictions
    test_pred_df = pd.DataFrame(test_predictions)
    test_pred_df['id'] = test_df['id'].values
    test_pred_df.to_csv(PROCESSED_DATA_DIR / 'test_predictions.csv', index=False)
    
    # Save ensemble predictions
    for method, preds in ensemble_results.items():
        ensemble_df = pd.DataFrame({
            'id': test_df['id'].values,
            'diagnosed_diabetes': preds['test']
        })
        ensemble_df.to_csv(
            PROCESSED_DATA_DIR / f'ensemble_{method}_predictions.csv',
            index=False
        )
    
    # Save feature engineer
    import joblib
    joblib.dump(engineer, MODELS_DIR / 'feature_engineer.pkl')
    
    # Print final summary
    logger.info("\n" + "="*80)
    logger.info("TRAINING COMPLETE!")
    logger.info("="*80)
    logger.info("\nModel Performance Summary (CV AUC):")
    for model_name, scores in results['cv_scores'].items():
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        logger.info(f"  {model_name:20s}: {mean_score:.4f} (+/- {std_score:.4f})")
    
    logger.info("\nEnsemble Performance (OOF AUC):")
    from sklearn.metrics import roc_auc_score
    for method, preds in ensemble_results.items():
        auc = roc_auc_score(y_train, preds['oof'])
        logger.info(f"  {method:20s}: {auc:.4f}")
    
    logger.info("\nFiles saved:")
    logger.info(f"  - Models: {MODELS_DIR}")
    logger.info(f"  - Predictions: {PROCESSED_DATA_DIR}")
    logger.info("="*80)
    
    return results, ensemble_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Diabetes Prediction models')
    parser.add_argument('--no-original', action='store_true', 
                       help='Do not use original dataset')
    parser.add_argument('--quick-test', action='store_true',
                       help='Quick test mode with 10%% of data')
    
    args = parser.parse_args()
    
    try:
        results, ensemble_results = main(
            use_original=not args.no_original,
            quick_test=args.quick_test
        )
        print("\n✅ Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}", exc_info=True)
        sys.exit(1)

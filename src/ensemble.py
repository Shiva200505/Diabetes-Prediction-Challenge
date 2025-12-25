"""
Ensemble methods for combining multiple models.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Any
import logging

from src.config import ENSEMBLE_WEIGHTS, RANDOM_SEED
from src.utils import setup_logging

logger = setup_logging()


class EnsembleModel:
    """Create and optimize ensemble predictions."""
    
    def __init__(self, random_state: int = RANDOM_SEED):
        self.random_state = random_state
        self.weights = None
        self.meta_model = None
        
    def weighted_average(self, predictions: Dict[str, np.ndarray], 
                        weights: Dict[str, float] = None) -> np.ndarray:
        """
        Create weighted average of predictions.
        
        Args:
            predictions: Dictionary of model predictions
            weights: Dictionary of weights for each model
            
        Returns:
            ensemble_preds: Weighted average predictions
        """
        if weights is None:
            weights = ENSEMBLE_WEIGHTS
        
        # Normalize weights
        total_weight = sum(weights.values())
        normalized_weights = {k: v/total_weight for k, v in weights.items()}
        
        ensemble_preds = np.zeros(len(list(predictions.values())[0]))
        
        for model_name, preds in predictions.items():
            if model_name in normalized_weights:
                ensemble_preds += preds * normalized_weights[model_name]
        
        logger.info(f"Weighted average ensemble created with weights: {normalized_weights}")
        
        return ensemble_preds
    
    def optimize_weights(self, predictions: Dict[str, np.ndarray], 
                        y_true: np.ndarray) -> Dict[str, float]:
        """
        Optimize ensemble weights to maximize AUC.
        
        Args:
            predictions: Dictionary of model predictions
            y_true: True labels
            
        Returns:
            optimal_weights: Optimized weights dictionary
        """
        logger.info("Optimizing ensemble weights...")
        
        model_names = list(predictions.keys())
        n_models = len(model_names)
        
        # Objective function: negative AUC (for minimization)
        def objective(weights):
            ensemble_preds = np.zeros(len(y_true))
            for i, model_name in enumerate(model_names):
                ensemble_preds += predictions[model_name] * weights[i]
            return -roc_auc_score(y_true, ensemble_preds)
        
        # Constraints: weights sum to 1
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        
        # Bounds: each weight between 0 and 1
        bounds = [(0, 1) for _ in range(n_models)]
        
        # Initial weights: equal
        initial_weights = np.ones(n_models) / n_models
        
        # Optimize
        result = minimize(
            objective,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        optimal_weights = {model_names[i]: result.x[i] for i in range(n_models)}
        
        # Calculate AUC with optimized weights
        optimized_auc = -result.fun
        
        logger.info(f"Optimized weights: {optimal_weights}")
        logger.info(f"Optimized AUC: {optimized_auc:.4f}")
        
        self.weights = optimal_weights
        
        return optimal_weights
    
    def create_stacking_ensemble(self, oof_predictions: Dict[str, np.ndarray],
                                 y_train: np.ndarray,
                                 meta_model: Any = None) -> Any:
        """
        Create stacking ensemble with meta-learner.
        
        Args:
            oof_predictions: Out-of-fold predictions from base models
            y_train: Training labels
            meta_model: Meta-learner model (default: Logistic Regression)
            
        Returns:
            trained_meta_model: Trained meta-learner
        """
        logger.info("Creating stacking ensemble...")
        
        # Prepare meta-features (OOF predictions)
        meta_features = np.column_stack([oof_predictions[name] for name in sorted(oof_predictions.keys())])
        
        # Train meta-model
        if meta_model is None:
            meta_model = LogisticRegression(random_state=self.random_state, max_iter=1000)
        
        meta_model.fit(meta_features, y_train)
        
        # Evaluate meta-model
        meta_preds = meta_model.predict_proba(meta_features)[:, 1]
        meta_auc = roc_auc_score(y_train, meta_preds)
        
        logger.info(f"Stacking ensemble AUC: {meta_auc:.4f}")
        
        self.meta_model = meta_model
        
        return meta_model
    
    def predict_stacking(self, base_predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Generate predictions using stacking ensemble.
        
        Args:
            base_predictions: Predictions from base models
            
        Returns:
            stacking_preds: Stacking ensemble predictions
        """
        if self.meta_model is None:
            raise ValueError("Meta-model not trained. Call create_stacking_ensemble first.")
        
        # Prepare meta-features
        meta_features = np.column_stack([base_predictions[name] for name in sorted(base_predictions.keys())])
        
        # Generate predictions
        stacking_preds = self.meta_model.predict_proba(meta_features)[:, 1]
        
        return stacking_preds
    
    def blend_predictions(self, predictions_list: List[np.ndarray],
                         weights: List[float] = None) -> np.ndarray:
        """
        Blend predictions from multiple sources.
        
        Args:
            predictions_list: List of prediction arrays
            weights: List of weights (default: equal weights)
            
        Returns:
            blended_preds: Blended predictions
        """
        if weights is None:
            weights = [1.0 / len(predictions_list)] * len(predictions_list)
        
        # Normalize weights
        weights = np.array(weights) / np.sum(weights)
        
        blended_preds = np.zeros(len(predictions_list[0]))
        
        for preds, weight in zip(predictions_list, weights):
            blended_preds += preds * weight
        
        logger.info(f"Blended {len(predictions_list)} predictions with weights: {weights}")
        
        return blended_preds
    
    def rank_average(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Create rank average ensemble.
        
        Args:
            predictions: Dictionary of model predictions
            
        Returns:
            rank_avg_preds: Rank averaged predictions
        """
        logger.info("Creating rank average ensemble...")
        
        # Convert predictions to ranks
        ranked_preds = {}
        for model_name, preds in predictions.items():
            ranked_preds[model_name] = pd.Series(preds).rank(pct=True).values
        
        # Average ranks
        rank_avg = np.mean(list(ranked_preds.values()), axis=0)
        
        return rank_avg


def create_ensemble_predictions(oof_predictions: Dict[str, np.ndarray],
                               test_predictions: Dict[str, np.ndarray],
                               y_train: np.ndarray,
                               method: str = 'optimized') -> Tuple[np.ndarray, np.ndarray]:
    """
    Create ensemble predictions for both OOF and test sets.
    
    Args:
        oof_predictions: Out-of-fold predictions
        test_predictions: Test set predictions
        y_train: Training labels
        method: Ensemble method ('optimized', 'stacking', 'equal', 'rank')
        
    Returns:
        oof_ensemble: Ensemble OOF predictions
        test_ensemble: Ensemble test predictions
    """
    ensemble = EnsembleModel()
    
    if method == 'optimized':
        # Optimize weights on OOF predictions
        optimal_weights = ensemble.optimize_weights(oof_predictions, y_train)
        
        # Apply to both OOF and test
        oof_ensemble = ensemble.weighted_average(oof_predictions, optimal_weights)
        test_ensemble = ensemble.weighted_average(test_predictions, optimal_weights)
        
    elif method == 'stacking':
        # Train stacking ensemble
        meta_model = ensemble.create_stacking_ensemble(oof_predictions, y_train)
        
        # Predict on test
        oof_ensemble = ensemble.predict_stacking(oof_predictions)
        test_ensemble = ensemble.predict_stacking(test_predictions)
        
    elif method == 'equal':
        # Equal weights
        equal_weights = {name: 1.0/len(oof_predictions) for name in oof_predictions.keys()}
        
        oof_ensemble = ensemble.weighted_average(oof_predictions, equal_weights)
        test_ensemble = ensemble.weighted_average(test_predictions, equal_weights)
        
    elif method == 'rank':
        # Rank averaging
        oof_ensemble = ensemble.rank_average(oof_predictions)
        test_ensemble = ensemble.rank_average(test_predictions)
        
    else:
        raise ValueError(f"Unknown ensemble method: {method}")
    
    # Evaluate OOF ensemble
    oof_auc = roc_auc_score(y_train, oof_ensemble)
    logger.info(f"\n{'='*60}")
    logger.info(f"Ensemble Method: {method}")
    logger.info(f"OOF AUC: {oof_auc:.4f}")
    logger.info(f"{'='*60}\n")
    
    return oof_ensemble, test_ensemble


if __name__ == "__main__":
    # Test ensemble methods
    np.random.seed(42)
    
    # Simulate predictions
    n_samples = 1000
    y_true = np.random.randint(0, 2, n_samples)
    
    predictions = {
        'model1': np.random.rand(n_samples),
        'model2': np.random.rand(n_samples),
        'model3': np.random.rand(n_samples)
    }
    
    ensemble = EnsembleModel()
    
    # Test weighted average
    ensemble_preds = ensemble.weighted_average(predictions)
    print(f"Weighted average AUC: {roc_auc_score(y_true, ensemble_preds):.4f}")
    
    # Test weight optimization
    optimal_weights = ensemble.optimize_weights(predictions, y_true)
    optimized_preds = ensemble.weighted_average(predictions, optimal_weights)
    print(f"Optimized AUC: {roc_auc_score(y_true, optimized_preds):.4f}")
    
    print("\n✅ Ensemble methods test successful!")

"""
Model training and evaluation for Diabetes Prediction.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
from typing import Tuple, List, Dict, Any
import joblib
import logging

from src.config import (
    RANDOM_SEED,
    N_SPLITS,
    XGBOOST_PARAMS,
    LIGHTGBM_PARAMS,
    CATBOOST_PARAMS,
    NN_PARAMS,
    MODELS_DIR
)
from src.utils import setup_logging, print_cv_results

logger = setup_logging()


class ModelTrainer:
    """Handle model training and cross-validation."""
    
    def __init__(self, random_state: int = RANDOM_SEED):
        self.random_state = random_state
        self.models = {}
        self.oof_predictions = {}
        self.cv_scores = {}
        
    def train_logistic_regression(self, X: pd.DataFrame, y: pd.Series, 
                                  cv: int = N_SPLITS) -> Tuple[Any, np.ndarray, List[float]]:
        """Train Logistic Regression with cross-validation."""
        logger.info("Training Logistic Regression...")
        
        model = LogisticRegression(
            random_state=self.random_state,
            max_iter=1000,
            C=1.0,
            class_weight='balanced'
        )
        
        oof_preds, cv_scores = self._cross_validate(model, X, y, cv)
        
        # Train on full data
        model.fit(X, y)
        
        print_cv_results(cv_scores, "Logistic Regression")
        
        return model, oof_preds, cv_scores
    
    def train_random_forest(self, X: pd.DataFrame, y: pd.Series,
                           cv: int = N_SPLITS) -> Tuple[Any, np.ndarray, List[float]]:
        """Train Random Forest with cross-validation."""
        logger.info("Training Random Forest...")
        
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=self.random_state,
            n_jobs=-1,
            class_weight='balanced'
        )
        
        oof_preds, cv_scores = self._cross_validate(model, X, y, cv)
        
        # Train on full data
        model.fit(X, y)
        
        print_cv_results(cv_scores, "Random Forest")
        
        return model, oof_preds, cv_scores
    
    def train_xgboost(self, X: pd.DataFrame, y: pd.Series,
                     params: Dict = None, cv: int = N_SPLITS) -> Tuple[Any, np.ndarray, List[float]]:
        """Train XGBoost with cross-validation."""
        logger.info("Training XGBoost...")
        
        if params is None:
            params = XGBOOST_PARAMS.copy()
        
        oof_preds, cv_scores = self._cross_validate_xgboost(X, y, params, cv)
        
        # Train on full data
        early_stopping_rounds = params.pop('early_stopping_rounds', 100)
        
        dtrain = xgb.DMatrix(X, label=y)
        model = xgb.train(
            params,
            dtrain,
            num_boost_round=params.get('n_estimators', 2000)
        )
        
        print_cv_results(cv_scores, "XGBoost")
        
        return model, oof_preds, cv_scores
    
    def train_lightgbm(self, X: pd.DataFrame, y: pd.Series,
                      params: Dict = None, cv: int = N_SPLITS) -> Tuple[Any, np.ndarray, List[float]]:
        """Train LightGBM with cross-validation."""
        logger.info("Training LightGBM...")
        
        if params is None:
            params = LIGHTGBM_PARAMS.copy()
        
        oof_preds, cv_scores = self._cross_validate_lightgbm(X, y, params, cv)
        
        # Train on full data
        early_stopping_rounds = params.pop('early_stopping_rounds', 100)
        
        train_data = lgb.Dataset(X, label=y)
        model = lgb.train(
            params,
            train_data,
            num_boost_round=params.get('n_estimators', 2000)
        )
        
        print_cv_results(cv_scores, "LightGBM")
        
        return model, oof_preds, cv_scores
    
    def train_catboost(self, X: pd.DataFrame, y: pd.Series,
                      params: Dict = None, cv: int = N_SPLITS) -> Tuple[Any, np.ndarray, List[float]]:
        """Train CatBoost with cross-validation."""
        logger.info("Training CatBoost...")
        
        if params is None:
            params = CATBOOST_PARAMS.copy()
        
        oof_preds, cv_scores = self._cross_validate_catboost(X, y, params, cv)
        
        # Train on full data
        model = cb.CatBoostClassifier(**params)
        model.fit(X, y, verbose=False)
        
        print_cv_results(cv_scores, "CatBoost")
        
        return model, oof_preds, cv_scores
    
    def _cross_validate(self, model, X: pd.DataFrame, y: pd.Series, 
                       cv: int) -> Tuple[np.ndarray, List[float]]:
        """Generic cross-validation for sklearn models."""
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        oof_preds = np.zeros(len(X))
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Clone model for each fold
            from sklearn.base import clone
            fold_model = clone(model)
            
            fold_model.fit(X_train, y_train)
            
            val_preds = fold_model.predict_proba(X_val)[:, 1]
            oof_preds[val_idx] = val_preds
            
            fold_score = roc_auc_score(y_val, val_preds)
            cv_scores.append(fold_score)
            
            logger.info(f"Fold {fold} AUC: {fold_score:.4f}")
        
        return oof_preds, cv_scores
    
    def _cross_validate_xgboost(self, X: pd.DataFrame, y: pd.Series,
                                params: Dict, cv: int) -> Tuple[np.ndarray, List[float]]:
        """Cross-validation for XGBoost."""
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        oof_preds = np.zeros(len(X))
        cv_scores = []
        
        early_stopping_rounds = params.get('early_stopping_rounds', 100)
        n_estimators = params.get('n_estimators', 2000)
        
        # Remove sklearn-style params
        xgb_params = {k: v for k, v in params.items() 
                     if k not in ['n_estimators', 'early_stopping_rounds']}
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            dtrain = xgb.DMatrix(X_train, label=y_train)
            dval = xgb.DMatrix(X_val, label=y_val)
            
            model = xgb.train(
                xgb_params,
                dtrain,
                num_boost_round=n_estimators,
                evals=[(dval, 'eval')],
                early_stopping_rounds=early_stopping_rounds,
                verbose_eval=False
            )
            
            val_preds = model.predict(dval)
            oof_preds[val_idx] = val_preds
            
            fold_score = roc_auc_score(y_val, val_preds)
            cv_scores.append(fold_score)
            
            logger.info(f"Fold {fold} AUC: {fold_score:.4f}")
        
        return oof_preds, cv_scores
    
    def _cross_validate_lightgbm(self, X: pd.DataFrame, y: pd.Series,
                                 params: Dict, cv: int) -> Tuple[np.ndarray, List[float]]:
        """Cross-validation for LightGBM."""
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        oof_preds = np.zeros(len(X))
        cv_scores = []
        
        early_stopping_rounds = params.get('early_stopping_rounds', 100)
        n_estimators = params.get('n_estimators', 2000)
        
        # Remove sklearn-style params
        lgb_params = {k: v for k, v in params.items() 
                     if k not in ['n_estimators', 'early_stopping_rounds']}
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            model = lgb.train(
                lgb_params,
                train_data,
                num_boost_round=n_estimators,
                valid_sets=[val_data],
                callbacks=[
                    lgb.early_stopping(early_stopping_rounds),
                    lgb.log_evaluation(0)
                ]
            )
            
            val_preds = model.predict(X_val)
            oof_preds[val_idx] = val_preds
            
            fold_score = roc_auc_score(y_val, val_preds)
            cv_scores.append(fold_score)
            
            logger.info(f"Fold {fold} AUC: {fold_score:.4f}")
        
        return oof_preds, cv_scores
    
    def _cross_validate_catboost(self, X: pd.DataFrame, y: pd.Series,
                                 params: Dict, cv: int) -> Tuple[np.ndarray, List[float]]:
        """Cross-validation for CatBoost."""
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        oof_preds = np.zeros(len(X))
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            model = cb.CatBoostClassifier(**params)
            model.fit(
                X_train, y_train,
                eval_set=(X_val, y_val),
                verbose=False
            )
            
            val_preds = model.predict_proba(X_val)[:, 1]
            oof_preds[val_idx] = val_preds
            
            fold_score = roc_auc_score(y_val, val_preds)
            cv_scores.append(fold_score)
            
            logger.info(f"Fold {fold} AUC: {fold_score:.4f}")
        
        return oof_preds, cv_scores
    
    def save_model(self, model, model_name: str, save_dir: Path = MODELS_DIR):
        """Save trained model."""
        save_path = save_dir / f"{model_name}.pkl"
        joblib.dump(model, save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, model_name: str, load_dir: Path = MODELS_DIR):
        """Load trained model."""
        load_path = load_dir / f"{model_name}.pkl"
        model = joblib.load(load_path)
        logger.info(f"Model loaded from {load_path}")
        return model
    
    def predict(self, model, X: pd.DataFrame, model_type: str = 'sklearn') -> np.ndarray:
        """Generate predictions from a trained model."""
        if model_type == 'xgboost':
            dtest = xgb.DMatrix(X)
            return model.predict(dtest)
        elif model_type == 'lightgbm':
            return model.predict(X)
        elif model_type == 'catboost':
            return model.predict_proba(X)[:, 1]
        else:  # sklearn
            return model.predict_proba(X)[:, 1]


def train_all_models(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
    """
    Train all models and return results.
    
    Args:
        X_train: Training features
        y_train: Training target
        
    Returns:
        results: Dictionary containing models, OOF predictions, and CV scores
    """
    trainer = ModelTrainer()
    results = {
        'models': {},
        'oof_predictions': {},
        'cv_scores': {}
    }
    
    # Train Logistic Regression (baseline)
    logger.info("\n" + "="*60)
    logger.info("Training Baseline Models")
    logger.info("="*60)
    
    lr_model, lr_oof, lr_scores = trainer.train_logistic_regression(X_train, y_train)
    results['models']['logistic_regression'] = lr_model
    results['oof_predictions']['logistic_regression'] = lr_oof
    results['cv_scores']['logistic_regression'] = lr_scores
    
    # Train Random Forest
    rf_model, rf_oof, rf_scores = trainer.train_random_forest(X_train, y_train)
    results['models']['random_forest'] = rf_model
    results['oof_predictions']['random_forest'] = rf_oof
    results['cv_scores']['random_forest'] = rf_scores
    
    # Train Gradient Boosting Models
    logger.info("\n" + "="*60)
    logger.info("Training Gradient Boosting Models")
    logger.info("="*60)
    
    # XGBoost
    xgb_model, xgb_oof, xgb_scores = trainer.train_xgboost(X_train, y_train)
    results['models']['xgboost'] = xgb_model
    results['oof_predictions']['xgboost'] = xgb_oof
    results['cv_scores']['xgboost'] = xgb_scores
    
    # LightGBM
    lgb_model, lgb_oof, lgb_scores = trainer.train_lightgbm(X_train, y_train)
    results['models']['lightgbm'] = lgb_model
    results['oof_predictions']['lightgbm'] = lgb_oof
    results['cv_scores']['lightgbm'] = lgb_scores
    
    # CatBoost
    cb_model, cb_oof, cb_scores = trainer.train_catboost(X_train, y_train)
    results['models']['catboost'] = cb_model
    results['oof_predictions']['catboost'] = cb_oof
    results['cv_scores']['catboost'] = cb_scores
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("Model Performance Summary")
    logger.info("="*60)
    for model_name, scores in results['cv_scores'].items():
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        logger.info(f"{model_name:20s}: {mean_score:.4f} (+/- {std_score:.4f})")
    logger.info("="*60)
    
    return results


if __name__ == "__main__":
    # Test model training
    from src.data_loader import load_data
    from src.features import FeatureEngineer
    
    train_df, _, _ = load_data(use_original=False)
    
    engineer = FeatureEngineer()
    X_train, y_train = engineer.fit_transform(train_df)
    
    # Train a single model for testing
    trainer = ModelTrainer()
    model, oof, scores = trainer.train_lightgbm(X_train, y_train)
    
    print("\n✅ Model training test successful!")

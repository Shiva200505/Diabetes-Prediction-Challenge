"""
Configuration file for the Diabetes Prediction project.
Contains all paths, parameters, and hyperparameters.
"""

import os
from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).parent.parent

# Data directories
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

# Model and submission directories
MODELS_DIR = ROOT_DIR / "models"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, EXTERNAL_DATA_DIR, MODELS_DIR, SUBMISSIONS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Random seed for reproducibility
RANDOM_SEED = 42

# Cross-validation parameters
N_SPLITS = 5
SHUFFLE = True
STRATIFIED = True

# Feature engineering parameters
INTERACTION_FEATURES = True
POLYNOMIAL_DEGREE = 2
CREATE_BINNED_FEATURES = True
CREATE_COMPOSITE_SCORES = True

# XGBoost hyperparameters
XGBOOST_PARAMS = {
    'max_depth': 7,
    'learning_rate': 0.03,
    'n_estimators': 2000,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'random_state': RANDOM_SEED,
    'tree_method': 'hist',
    'early_stopping_rounds': 100,
    'verbosity': 1
}

# LightGBM hyperparameters
LIGHTGBM_PARAMS = {
    'num_leaves': 31,
    'learning_rate': 0.03,
    'n_estimators': 2000,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'objective': 'binary',
    'metric': 'auc',
    'random_state': RANDOM_SEED,
    'verbosity': -1,
    'early_stopping_rounds': 100
}

# CatBoost hyperparameters
CATBOOST_PARAMS = {
    'depth': 7,
    'learning_rate': 0.03,
    'iterations': 2000,
    'l2_leaf_reg': 3,
    'loss_function': 'Logloss',
    'eval_metric': 'AUC',
    'random_state': RANDOM_SEED,
    'verbose': 100,
    'early_stopping_rounds': 100
}

# Neural Network hyperparameters
NN_PARAMS = {
    'hidden_layers': [128, 64, 32],
    'dropout_rate': 0.3,
    'learning_rate': 0.001,
    'batch_size': 256,
    'epochs': 100,
    'patience': 15,
    'validation_split': 0.2
}

# Ensemble weights (will be optimized during training)
ENSEMBLE_WEIGHTS = {
    'xgboost': 0.3,
    'lightgbm': 0.3,
    'catboost': 0.3,
    'neural_network': 0.1
}

# Feature selection parameters
FEATURE_SELECTION_METHOD = 'mutual_info'  # Options: 'mutual_info', 'f_classif', 'chi2'
TOP_N_FEATURES = None  # None means use all features

# Data augmentation
USE_ORIGINAL_DATASET = True
ORIGINAL_DATASET_WEIGHT = 0.3  # Weight for original dataset vs synthetic

# Optuna hyperparameter tuning
OPTUNA_N_TRIALS = 50
OPTUNA_TIMEOUT = 3600  # 1 hour

# Logging
VERBOSE = True
LOG_FILE = ROOT_DIR / "training.log"

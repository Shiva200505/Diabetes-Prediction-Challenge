# Diabetes Prediction Challenge
## Kaggle Playground Series - Season 5, Episode 12

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end machine learning project for predicting diabetes diagnosis probability using health indicators.

## 🎯 Competition Overview

- **Objective:** Predict the probability of diabetes diagnosis based on health indicators
- **Evaluation Metric:** ROC AUC (Area Under the ROC Curve)
- **Dataset:** Synthetic data based on Diabetes Health Indicators Dataset (BRFSS 2015)

## 📁 Project Structure

```
Diabetes/
├── data/
│   ├── raw/              # Competition data (train.csv, test.csv)
│   ├── processed/        # Processed datasets and predictions
│   └── external/         # Original Diabetes Health Indicators Dataset
├── notebooks/
│   ├── 01_eda.ipynb     # Exploratory Data Analysis
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling.ipynb
├── src/
│   ├── config.py         # Configuration and hyperparameters
│   ├── data_loader.py    # Data loading utilities
│   ├── features.py       # Feature engineering
│   ├── models.py         # Model training
│   ├── ensemble.py       # Ensemble methods
│   └── utils.py          # Helper functions
├── models/               # Saved models
├── submissions/          # Submission files
├── train.py             # Main training script
├── predict.py           # Prediction script
└── requirements.txt     # Dependencies
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to project directory
cd Diabetes

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Data

Download the competition data from [Kaggle](https://www.kaggle.com/competitions/playground-series-s5e12/data) and place in `data/raw/`:
- `train.csv`
- `test.csv`
- `sample_submission.csv`

**Optional:** Download the [original Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) and place in `data/external/` for improved performance.

### 3. Train Models

```bash
# Train all models with default settings
python train.py

# Quick test with 10% of data
python train.py --quick-test

# Train without original dataset
python train.py --no-original
```

### 4. Generate Predictions

```bash
# Generate submission with optimized ensemble
python predict.py

# Use equal weights ensemble
python predict.py --ensemble equal

# Custom output filename
python predict.py --output my_submission.csv
```

### 5. Submit to Kaggle

Submit the file from `submissions/submission_optimized.csv` to Kaggle!

## 🔬 Methodology

### Feature Engineering

- **Interaction Features:** BMI × Age, Blood Pressure × Cholesterol, etc.
- **Polynomial Features:** Quadratic terms for continuous variables
- **Binned Features:** Age groups, BMI categories
- **Composite Scores:** Cardiovascular risk, lifestyle risk, total risk factors

### Models

1. **Baseline Models:**
   - Logistic Regression
   - Random Forest

2. **Gradient Boosting Models:**
   - XGBoost
   - LightGBM
   - CatBoost

3. **Ensemble Methods:**
   - Weighted averaging with optimized weights
   - Stacking with meta-learner
   - Rank averaging

### Cross-Validation

- Stratified K-Fold (k=5)
- Out-of-fold predictions for stacking
- Early stopping to prevent overfitting

## 📊 Expected Performance

- **Target CV AUC:** > 0.85
- **Leaderboard Goal:** Top 10%

## 🛠️ Configuration

Edit `src/config.py` to customize:
- Model hyperparameters
- Feature engineering settings
- Cross-validation parameters
- Ensemble weights

## 📓 Notebooks

Explore the analysis notebooks:
- `01_eda.ipynb` - Data exploration and visualization
- `02_feature_engineering.ipynb` - Feature creation experiments
- `03_modeling.ipynb` - Model tuning and evaluation

## 🤝 Contributing

This is a competition project. Feel free to fork and experiment!

## 📝 License

MIT License

## 🙏 Acknowledgments

- Kaggle for hosting the Playground Series
- Original Diabetes Health Indicators Dataset (BRFSS 2015)

---

**Good luck with the competition! 🏆**

# Quick Start Guide
## Diabetes Prediction Challenge

This guide will help you get started quickly with the project.

## Prerequisites

- Python 3.8 or higher
- pip package manager
- Kaggle account

## Step-by-Step Setup

### 1. Download Competition Data

1. Go to the [competition page](https://www.kaggle.com/competitions/playground-series-s5e12/data)
2. Download the following files:
   - `train.csv`
   - `test.csv`
   - `sample_submission.csv`
3. Place them in the `data/raw/` directory

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** This will install all required libraries including:
- pandas, numpy, scipy
- scikit-learn
- xgboost, lightgbm, catboost
- matplotlib, seaborn, plotly
- jupyter

### 3. (Optional) Download Original Dataset

For better performance, download the original dataset:

1. Go to [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
2. Download the CSV file
3. Place it in `data/external/` directory

### 4. Explore the Data (Optional)

Run the Jupyter notebooks to understand the data:

```bash
jupyter notebook notebooks/01_eda.ipynb
```

### 5. Train Models

Train all models with default settings:

```bash
python train.py
```

**Options:**
- `--quick-test`: Train on 10% of data for quick testing
- `--no-original`: Don't use the original dataset

**Expected time:** 2-4 hours on a standard laptop

### 6. Generate Predictions

Create submission file:

```bash
python predict.py
```

**Options:**
- `--ensemble optimized`: Use optimized weights (default)
- `--ensemble equal`: Use equal weights
- `--ensemble rank`: Use rank averaging
- `--output filename.csv`: Custom output filename

### 7. Submit to Kaggle

1. Go to the [competition submission page](https://www.kaggle.com/competitions/playground-series-s5e12/submit)
2. Upload `submissions/submission_optimized.csv`
3. Check your score!

## Project Structure

```
Diabetes/
├── data/
│   ├── raw/              # Place competition data here
│   ├── processed/        # Generated during training
│   └── external/         # Place original dataset here (optional)
├── notebooks/            # Jupyter notebooks for analysis
├── src/                  # Source code modules
├── models/               # Saved models (generated during training)
├── submissions/          # Submission files (generated during prediction)
├── train.py             # Main training script
└── predict.py           # Prediction script
```

## Troubleshooting

### Import Errors

If you get import errors, make sure you're in the project root directory:

```bash
cd c:\Users\acer\Documents\Diabetes
```

### Memory Issues

If you run out of memory during training:

1. Use `--quick-test` flag for testing
2. Reduce `n_estimators` in `src/config.py`
3. Train models individually instead of all at once

### Data Not Found

Make sure data files are in the correct location:
- `data/raw/train.csv`
- `data/raw/test.csv`
- `data/raw/sample_submission.csv`

## Tips for Better Performance

1. **Use the original dataset**: Set `USE_ORIGINAL_DATASET = True` in `src/config.py`
2. **Tune hyperparameters**: Modify parameters in `src/config.py`
3. **Feature engineering**: Experiment in `notebooks/02_feature_engineering.ipynb`
4. **Ensemble methods**: Try different ensemble strategies
5. **Cross-validation**: Monitor OOF scores to avoid overfitting

## Getting Help

- Check the [README.md](README.md) for detailed documentation
- Review the Jupyter notebooks for examples
- Check the competition discussion forum on Kaggle

## Good Luck! 🏆

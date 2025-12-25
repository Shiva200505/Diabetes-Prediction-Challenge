# Data Download Guide
## Kaggle Diabetes Prediction Challenge

This guide shows you exactly how to download the competition data.

## Option 1: Download via Web Browser (Recommended for Beginners)

### Step 1: Sign in to Kaggle

1. Go to [Kaggle.com](https://www.kaggle.com)
2. Sign in to your account (or create one if you don't have it)

### Step 2: Accept Competition Rules

1. Navigate to the [competition page](https://www.kaggle.com/competitions/playground-series-s5e12)
2. Click **"Join Competition"** button
3. Read and accept the competition rules

### Step 3: Download Data Files

![Kaggle Data Page](/C:/Users/acer/.gemini/antigravity/brain/ec63dff2-415b-4c7a-9757-cdca8fa7d660/kaggle_data_page_1766688955370.png)

1. Go to the [Data tab](https://www.kaggle.com/competitions/playground-series-s5e12/data)
2. You'll see three files in the Data Explorer:
   - `train.csv` - Training data
   - `test.csv` - Test data
   - `sample_submission.csv` - Submission template

3. Click **"Download All"** button at the bottom right
   - This downloads a zip file: `playground-series-s5e12.zip`

4. Extract the zip file to get the CSV files

### Step 4: Place Files in Project

Copy the three CSV files to your project's `data/raw/` directory:

```
Diabetes/
└── data/
    └── raw/
        ├── train.csv              ← Place here
        ├── test.csv               ← Place here
        └── sample_submission.csv  ← Place here
```

**Windows Path:** `c:\Users\acer\Documents\Diabetes\data\raw\`

---

## Option 2: Download via Kaggle API (Advanced)

### Prerequisites

1. Install Kaggle API:
   ```bash
   pip install kaggle
   ```

2. Set up API credentials:
   - Go to [Kaggle Account Settings](https://www.kaggle.com/settings)
   - Scroll to "API" section
   - Click "Create New API Token"
   - This downloads `kaggle.json`
   - Place it in: `C:\Users\acer\.kaggle\kaggle.json`

### Download Data

```bash
# Navigate to project directory
cd c:\Users\acer\Documents\Diabetes

# Download competition data
kaggle competitions download -c playground-series-s5e12

# Extract files
tar -xf playground-series-s5e12.zip -C data/raw/

# Or use PowerShell:
Expand-Archive playground-series-s5e12.zip -DestinationPath data/raw/
```

---

## Option 3: Download Original Dataset (Optional - For Better Performance)

The original Diabetes Health Indicators Dataset can improve model performance.

### Download Steps:

1. Go to [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
2. Click "Download" button
3. Extract the CSV file
4. Place it in `data/external/` directory

**Common filenames:**
- `diabetes_012_health_indicators_BRFSS2015.csv`
- `diabetes_binary_health_indicators_BRFSS2015.csv`

---

## Verify Data Download

After downloading, verify the files are in the correct location:

```bash
# Check if files exist
dir data\raw\train.csv
dir data\raw\test.csv
dir data\raw\sample_submission.csv
```

Or run this Python script:

```python
import os

files = [
    'data/raw/train.csv',
    'data/raw/test.csv',
    'data/raw/sample_submission.csv'
]

for file in files:
    if os.path.exists(file):
        print(f"✅ {file} - Found")
    else:
        print(f"❌ {file} - Missing")
```

---

## Expected File Sizes

- `train.csv`: ~50-100 MB
- `test.csv`: ~25-50 MB
- `sample_submission.csv`: ~1-2 MB

---

## Troubleshooting

### "Competition not found" error
- Make sure you've joined the competition first
- Accept the competition rules

### "403 Forbidden" error
- You need to accept the competition rules
- Make sure you're signed in to Kaggle

### Files not downloading
- Check your internet connection
- Try using a different browser
- Use the Kaggle API method instead

---

## Next Steps

Once you have the data files in `data/raw/`:

1. ✅ Install dependencies: `pip install -r requirements.txt`
2. ✅ Run training: `python train.py`
3. ✅ Generate predictions: `python predict.py`
4. ✅ Submit to Kaggle!

---

## Need Help?

- Check the [QUICKSTART.md](QUICKSTART.md) for full setup instructions
- Review the [README.md](README.md) for project documentation
- Visit the [competition discussion forum](https://www.kaggle.com/competitions/playground-series-s5e12/discussion)

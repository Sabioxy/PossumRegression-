# Regression training

This workspace contains a small regression training script at `scripts/regression_train.py`.

Quick usage

1. Download the dataset using your `kagglehub` snippet. It returns a path to the CSV files. Pass that path to the script.

Example (PowerShell):

```powershell
# Python snippet you had
# path = kagglehub.dataset_download("abrambeyer/openintro-possum")

# Then run the training script
python scripts/regression_train.py --data-path "C:\path\to\possum.csv" --target "your_target_column"
```

Notes and assumptions
- If `--target` isn't provided, the script uses the last column as target.
- Target must be numeric. If your dataset needs target transformation, do it before running.
- The script trains LinearRegression and RandomForest, runs a small grid search for RF, and saves the best model to `artifacts/best_model.joblib`.

Files added
- `scripts/regression_train.py`: training/evaluation pipeline.
- `requirements.txt`: required Python packages.

Next steps / tips
- If you want to use GPU-accelerated models (XGBoost/CatBoost), add them to `requirements.txt` and update the script.
- If the dataset is multiple CSVs in a folder, combine them into a single CSV before running or pass a combined path.

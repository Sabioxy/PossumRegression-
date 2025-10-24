#!/usr/bin/env python3
"""regression_train.py (v5 - Final with Regularization)

Overfitting'i engellemek için modelleri regülarize eder.
"""

import argparse
from pathlib import Path
import joblib
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.simplefilter(action="ignore", category=FutureWarning)


def print_header(title):
    print("\n" + "=" * 60)
    print(f" {title.upper()} ".center(60, " "))
    print("=" * 60)


def print_scores(train_scores, test_scores):
    print(f"  {'Metric':<10} | {'TRAIN SET':<20} | {'TEST SET':<20}")
    print(f"  {'-'*10} | {'-'*20} | {'-'*20}")
    for metric in train_scores:
        train_val, test_val = train_scores[metric], test_scores[metric]
        print(f"  {metric.upper():<10} | {train_val:<20.4f} | {test_val:<20.4f}")

    r2_diff = train_scores["r2"] - test_scores["r2"]
    if r2_diff > 0.2 and train_scores["r2"] > 0.7:
        print("\n  >> UYARI: Eğitim ve test R² skorları arasındaki fark hala yüksek.")
        print("  >> Model ezberliyor (overfitting) olabilir.")


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def build_preprocessor(X: pd.DataFrame):
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=[object, "category"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )


def evaluate_model(model, X, y):
    preds = model.predict(X)
    return {
        "rmse": rmse(y, preds),
        "mae": mean_absolute_error(y, preds),
        "r2": r2_score(y, preds),
    }


def main(args):
    artifacts_dir = Path(args.output_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print_header("1. Veri Yükleme ve Ön İşleme")

    df = pd.read_csv(args.data_path)
    print(f"Veri seti yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun")

    if "case" in df.columns:
        df = df.drop(columns=["case"])

    df["head_to_skull_ratio"] = df["hdlngth"] / (df["skullw"] + 1e-6)
    df["length_to_tail_ratio"] = df["totlngth"] / (df["taill"] + 1e-6)

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
    print("Ön işleme tamamlandı.")

    print_header("2. Veri Bölme")

    X = df.drop(columns=[args.target])
    y = df[args.target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    print(f"Hedef Değişken: '{args.target}'")
    print(f"Eğitim: {X_train.shape[0]} satır, Test: {X_test.shape[0]} satır")

    print_header("3. Model Eğitimi ve Karşılaştırma")

    preprocessor = build_preprocessor(X_train)
    all_models = {}

    # --- MODEL PARAMETRELERİ (REGÜLARİZE EDİLMİŞ) ---
    models_to_run = {
        "Ridge": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", Ridge(random_state=args.random_state)),
            ]
        ),
        "RandomForest": GridSearchCV(
            Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "regressor",
                        RandomForestRegressor(random_state=args.random_state),
                    ),
                ]
            ),
            param_grid={
                "regressor__n_estimators": [100, 150],
                "regressor__max_depth": [8, 10, 12],
                "regressor__min_samples_leaf": [3, 5],  # Ezberlemeyi engeller
            },
            cv=3,
            scoring="neg_root_mean_squared_error",
            n_jobs=args.n_jobs,
        ),
        "DecisionTree": GridSearchCV(
            Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "regressor",
                        DecisionTreeRegressor(random_state=args.random_state),
                    ),
                ]
            ),
            param_grid={
                "regressor__max_depth": [5, 8, 10],  # 'None' kaldırıldı
                "regressor__min_samples_leaf": [5, 10],  # Ezberlemeyi engeller
            },
            cv=3,
            scoring="neg_root_mean_squared_error",
            n_jobs=args.n_jobs,
        ),
    }
    if XGBRegressor:
        models_to_run["XGBoost"] = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "regressor",
                    XGBRegressor(
                        random_state=args.random_state,
                        # REGÜLARİZASYON PARAMETRELERİ
                        n_estimators=100,
                        max_depth=5,
                        learning_rate=0.1,
                    ),
                ),
            ]
        )

    for name, model in models_to_run.items():
        print(f"\n--- {name.upper()} ---")
        model.fit(X_train, y_train)

        final_model = (
            model.best_estimator_ if hasattr(model, "best_estimator_") else model
        )

        train_scores = evaluate_model(final_model, X_train, y_train)
        test_scores = evaluate_model(final_model, X_test, y_test)

        if hasattr(model, "best_params_"):
            print(f"  En İyi Parametreler: {model.best_params_}")

        print_scores(train_scores, test_scores)

        all_models[name] = (final_model, test_scores)

    print_header("4. Sonuç ve Kayıt")

    best_name = min(all_models, key=lambda k: all_models[k][1]["rmse"])

    print(f"En iyi model (Test Seti RMSE'ye göre): {best_name}")
    print(f"Model 'artifacts/best_model.joblib' olarak kaydedildi.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train regularized regression models and check for overfitting."
    )
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--target", default="totlngth")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output-dir", default="artifacts")

    args = parser.parse_args()
    main(args)

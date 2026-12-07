"""
Tennis Match Prediction — Multi-Model Training & Comparison
============================================================
Trains 6 classification models, compares performance, and
exports the best model to disk.

Usage:
    python src/train_models.py

Models trained:
    1. Logistic Regression
    2. Random Forest
    3. XGBoost
    4. Gradient Boosting
    5. Support Vector Machine (SVM)
    6. K-Nearest Neighbors (KNN)
"""

import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
CLEAN_DATA_PATH = os.getenv("CLEAN_DATA_PATH", "./data/clean_dataset.csv")
MODEL_DIR = os.getenv("MODEL_DIR", "./models")
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))
TEST_SIZE = float(os.getenv("TEST_SIZE", 0.2))


# ──────────────────────────────────────────────
# Model definitions
# ──────────────────────────────────────────────
def get_models():
    """Return a dict of model_name -> (model_instance, needs_scaling)."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_SEED, solver="lbfgs"),
            True,  # benefits from feature scaling
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=800,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_SEED,
                eval_metric="logloss",
                verbosity=0,
            ),
            False,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                random_state=RANDOM_SEED,
            ),
            False,
        ),
        "SVM (RBF)": (
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                random_state=RANDOM_SEED,
                probability=True,
                max_iter=5000,
            ),
            True,  # SVM requires scaling
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(
                n_neighbors=15,
                weights="distance",
                n_jobs=-1,
            ),
            True,  # KNN is distance-based, needs scaling
        ),
    }


# ──────────────────────────────────────────────
# Training pipeline
# ──────────────────────────────────────────────
def load_data():
    """Load the cleaned dataset."""
    if not os.path.exists(CLEAN_DATA_PATH):
        print(f"ERROR: Cleaned dataset not found at '{CLEAN_DATA_PATH}'")
        print("       Run 'python src/data_cleaning.py' first.")
        sys.exit(1)

    print(f"Loading dataset from '{CLEAN_DATA_PATH}' ...")
    df = pd.read_csv(CLEAN_DATA_PATH)
    print(f"  -> {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


def prepare_data(df):
    """Split into features/target and train/test."""
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    print(f"  -> Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    print(f"  -> Target balance: {y.mean():.3f} (class 1 ratio)")
    print()

    return X_train, X_test, y_train, y_test


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train all models and collect metrics."""
    models = get_models()
    results = []

    # Pre-fit scaler for models that need it
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save scaler for later use in predictions
    scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")
    joblib.dump(scaler, scaler_path)

    print("=" * 75)
    print(f"  {'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Time':>8}")
    print("=" * 75)

    best_accuracy = 0
    best_model_name = None

    for name, (model, needs_scaling) in models.items():
        # Select appropriate data
        X_tr = X_train_scaled if needs_scaling else X_train
        X_te = X_test_scaled if needs_scaling else X_test

        # Train with timing
        start = time.time()
        model.fit(X_tr, y_train)
        elapsed = time.time() - start

        # Predict
        y_pred = model.predict(X_te)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="binary", zero_division=0)
        rec = recall_score(y_test, y_pred, average="binary", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="binary", zero_division=0)

        train_acc = accuracy_score(y_train, model.predict(X_tr))

        results.append({
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1 Score": round(f1, 4),
            "Training Time (s)": round(elapsed, 2),
            "Needs Scaling": needs_scaling,
        })

        # Print row
        print(f"  {name:<25} {acc:>10.4f} {prec:>10.4f} {rec:>10.4f} {f1:>10.4f} {elapsed:>7.1f}s")

        # Save individual model
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        model_path = os.path.join(MODEL_DIR, f"{safe_name}.joblib")
        joblib.dump(model, model_path)

        # Track best
        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name

    print("=" * 75)
    print()

    return results, best_model_name


def save_results(results, best_model_name):
    """Save comparison table and export best model."""
    # Save comparison CSV
    results_df = pd.DataFrame(results)
    results_path = os.path.join(MODEL_DIR, "model_comparison.csv")
    results_df.to_csv(results_path, index=False)
    print(f"[RESULTS] Model comparison saved to '{results_path}'")
    print()

    # Print the comparison table
    print("─" * 75)
    print("  MODEL COMPARISON SUMMARY")
    print("─" * 75)
    print(results_df.to_string(index=False))
    print("─" * 75)
    print()

    # Copy best model
    safe_best = best_model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    src_path = os.path.join(MODEL_DIR, f"{safe_best}.joblib")
    dst_path = os.path.join(MODEL_DIR, "best_model.joblib")

    best_model = joblib.load(src_path)
    joblib.dump(best_model, dst_path)

    # Find the best result entry
    best_result = next(r for r in results if r["Model"] == best_model_name)

    print(f"** Best Model: {best_model_name} **")
    print(f"   Test Accuracy:  {best_result['Test Accuracy']:.4f}")
    print(f"   Train Accuracy: {best_result['Train Accuracy']:.4f}")
    print(f"   F1 Score:       {best_result['F1 Score']:.4f}")
    print(f"   Exported to:    '{dst_path}'")

    # Save metadata about best model
    metadata = {
        "best_model": best_model_name,
        "needs_scaling": best_result["Needs Scaling"],
        "test_accuracy": best_result["Test Accuracy"],
        "f1_score": best_result["F1 Score"],
    }
    metadata_path = os.path.join(MODEL_DIR, "best_model_metadata.json")
    import json
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return best_model_name


def print_best_report(X_test, y_test, best_model_name, results):
    """Print detailed classification report for the best model."""
    best_result = next(r for r in results if r["Model"] == best_model_name)

    # Reload model
    safe_name = best_model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    model = joblib.load(os.path.join(MODEL_DIR, f"{safe_name}.joblib"))

    # If model needs scaling, apply scaler
    if best_result["Needs Scaling"]:
        scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
        X_test = scaler.transform(X_test)

    y_pred = model.predict(X_test)

    print()
    print("=" * 50)
    print(f"  Classification Report — {best_model_name}")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=["Player 2 Wins", "Player 1 Wins"]))


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  ATP Tennis Match — Model Training Pipeline")
    print("=" * 60)
    print()

    df = load_data()
    X_train, X_test, y_train, y_test = prepare_data(df)
    results, best_model_name = train_and_evaluate(X_train, X_test, y_train, y_test)
    save_results(results, best_model_name)
    print_best_report(X_test, y_test, best_model_name, results)

    print()
    print("Done -- Training pipeline complete!")
    print(f"   All models saved in '{MODEL_DIR}/'")


if __name__ == "__main__":
    main()

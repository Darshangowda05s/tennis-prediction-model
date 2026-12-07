"""
Tennis Match Data Cleaning Pipeline
====================================
Loads raw ATP match CSV files, cleans and engineers features,
and outputs a model-ready dataset.

Usage:
    python src/data_cleaning.py
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; fall back to defaults


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
DATA_DIR = os.getenv("DATA_DIR", "./data/raw")
CLEAN_DATA_PATH = os.getenv("CLEAN_DATA_PATH", "./data/clean_dataset.csv")
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))

np.random.seed(RANDOM_SEED)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
COLUMNS_TO_KEEP = [
    "winner_rank", "loser_rank",
    "winner_rank_points", "loser_rank_points",
    "surface", "tourney_level", "round", "best_of",
    "winner_age", "loser_age",
    "winner_ht", "loser_ht",
    "winner_hand", "loser_hand",
    "tourney_date",
    "winner_seed", "loser_seed",
]

VALID_SURFACES = ["Clay", "Hard", "Grass", "Carpet"]
VALID_LEVELS = ["G", "M", "A", "C", "D", "S"]
VALID_ROUNDS = ["R128", "R64", "R32", "R16", "QF", "SF", "F", "Q1", "Q2", "Q3", "Q4", "RR"]

ROUND_MAPPING = {
    "Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3,
    "R128": 4, "R64": 5, "R32": 6, "R16": 7,
    "QF": 8, "SF": 9, "F": 10,
    "RR": 6,  # treat like mid-level round
}

COLS_NUMERIC = [
    "winner_rank", "loser_rank",
    "winner_rank_points", "loser_rank_points",
    "winner_age", "loser_age",
    "winner_ht", "loser_ht",
    "winner_seed", "loser_seed",
    "best_of",
]

SWAP_PAIRS = [
    ("winner_rank", "loser_rank"),
    ("winner_rank_points", "loser_rank_points"),
    ("winner_age", "loser_age"),
    ("winner_ht", "loser_ht"),
    ("winner_hand", "loser_hand"),
    ("winner_seed", "loser_seed"),
]


# ──────────────────────────────────────────────
# Pipeline functions
# ──────────────────────────────────────────────
def load_raw_data(data_dir: str) -> pd.DataFrame:
    """Load and concatenate all ATP match CSV files."""
    pattern = os.path.join(data_dir, "atp_matches_*.csv")
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"ERROR: No CSV files found matching '{pattern}'")
        sys.exit(1)

    print(f"[1/7] Loading {len(files)} CSV files from '{data_dir}' ...")
    df = pd.concat(
        [pd.read_csv(f, low_memory=False) for f in files],
        ignore_index=True,
    )
    print(f"       -> {df.shape[0]:,} rows, {df.shape[1]} columns loaded")
    return df


def select_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Select relevant columns and filter to valid categories."""
    print("[2/7] Selecting columns and filtering rows ...")
    df = df[COLUMNS_TO_KEEP].copy()

    # Filter valid surfaces, levels, rounds
    df = df[df["surface"].isin(VALID_SURFACES)]
    df = df[df["tourney_level"].isin(VALID_LEVELS)]
    df = df[df["round"].isin(VALID_ROUNDS)]

    print(f"       -> {df.shape[0]:,} rows remain after filtering")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode surface and tourney_level; ordinal encode round."""
    print("[3/7] Encoding categorical features ...")

    # One-hot encode surface
    df = pd.get_dummies(df, columns=["surface"], prefix="surface")

    # One-hot encode tourney_level
    df = pd.get_dummies(df, columns=["tourney_level"], prefix="level")

    # Ordinal encode round
    df["round"] = df["round"].map(ROUND_MAPPING)

    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values and create missingness indicators."""
    print("[4/7] Handling missing values ...")

    # Force numeric
    for col in COLS_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Rank — with missingness indicators
    df["winner_rank_missing"] = df["winner_rank"].isna().astype(int)
    df["loser_rank_missing"] = df["loser_rank"].isna().astype(int)
    df["winner_rank"] = df["winner_rank"].fillna(df["winner_rank"].median())
    df["loser_rank"] = df["loser_rank"].fillna(df["loser_rank"].median())

    # Rank points — with missingness indicators
    df["winner_rank_points_missing"] = df["winner_rank_points"].isna().astype(int)
    df["loser_rank_points_missing"] = df["loser_rank_points"].isna().astype(int)
    df["winner_rank_points"] = df["winner_rank_points"].fillna(df["winner_rank_points"].median())
    df["loser_rank_points"] = df["loser_rank_points"].fillna(df["loser_rank_points"].median())

    # Height — with missingness indicators
    df["winner_ht_missing"] = df["winner_ht"].isna().astype(int)
    df["loser_ht_missing"] = df["loser_ht"].isna().astype(int)
    df["winner_ht"] = df["winner_ht"].fillna(df["winner_ht"].median())
    df["loser_ht"] = df["loser_ht"].fillna(df["loser_ht"].median())

    # Age
    df["winner_age"] = df["winner_age"].fillna(df["winner_age"].median())
    df["loser_age"] = df["loser_age"].fillna(df["loser_age"].median())

    # Seed (NaN = unseeded → 100)
    df["winner_seed"] = df["winner_seed"].fillna(100)
    df["loser_seed"] = df["loser_seed"].fillna(100)

    # Best of
    df["best_of"] = df["best_of"].fillna(3).astype(int)

    # Hand
    df["winner_hand"] = df["winner_hand"].replace({"U": "R", "A": "R"})
    df["loser_hand"] = df["loser_hand"].replace({"U": "R", "A": "R"})
    df["winner_hand"] = df["winner_hand"].map({"R": 0, "L": 1})
    df["loser_hand"] = df["loser_hand"].map({"R": 0, "L": 1})
    df["winner_hand"] = pd.to_numeric(df["winner_hand"], errors="coerce").fillna(0)
    df["loser_hand"] = pd.to_numeric(df["loser_hand"], errors="coerce").fillna(0)

    # Extract year/month from tourney_date
    df["tourney_date"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d", errors="coerce")
    df["year"] = df["tourney_date"].dt.year
    df["month"] = df["tourney_date"].dt.month

    return df


def create_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create player-neutral diff features and target variable."""
    print("[5/7] Engineering features (player-neutral diffs) ...")

    df_model = df.copy()

    # Random swap to remove winner/loser positional bias
    swap_mask = np.random.rand(len(df_model)) > 0.5

    for w, l in SWAP_PAIRS:
        df_model.loc[swap_mask, [w, l]] = df_model.loc[swap_mask, [l, w]].values

    # Target: 1 = "player 1" (winner column) wins, 0 = "player 2" wins
    df_model["target"] = (~swap_mask).astype(int)

    # Difference features
    df_model["rank_diff"] = df_model["winner_rank"] - df_model["loser_rank"]
    df_model["rank_points_diff"] = df_model["winner_rank_points"] - df_model["loser_rank_points"]
    df_model["age_diff"] = df_model["winner_age"] - df_model["loser_age"]
    df_model["height_diff"] = df_model["winner_ht"] - df_model["loser_ht"]
    df_model["seed_diff"] = df_model["winner_seed"] - df_model["loser_seed"]
    df_model["hand_diff"] = df_model["winner_hand"] - df_model["loser_hand"]

    return df_model


def drop_raw_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop raw player-specific columns and any remaining NaN rows."""
    print("[6/7] Dropping raw columns and final cleanup ...")

    drop_cols = [
        "winner_rank", "loser_rank",
        "winner_rank_points", "loser_rank_points",
        "winner_age", "loser_age",
        "winner_ht", "loser_ht",
        "winner_hand", "loser_hand",
        "winner_seed", "loser_seed",
        "tourney_date",
    ]
    df = df.drop(columns=drop_cols, errors="ignore")
    df = df.dropna()

    # Ensure all boolean dummy columns are int
    bool_cols = df.select_dtypes(include=["bool"]).columns
    df[bool_cols] = df[bool_cols].astype(int)

    print(f"       -> Final dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


def save_dataset(df: pd.DataFrame, path: str) -> None:
    """Save cleaned dataset to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"[7/7] Saved cleaned dataset to '{path}' ({size_mb:.1f} MB)")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  ATP Tennis Match — Data Cleaning Pipeline")
    print("=" * 60)
    print()

    df = load_raw_data(DATA_DIR)
    df = select_and_filter(df)
    df = encode_categoricals(df)
    df = handle_missing_values(df)
    df = create_model_features(df)
    df = drop_raw_and_clean(df)
    save_dataset(df, CLEAN_DATA_PATH)

    print()
    print("Target distribution:")
    print(df["target"].value_counts().to_string())
    print()
    print("Columns:", list(df.columns))
    print()
    print("Done — Data cleaning complete!")


if __name__ == "__main__":
    main()

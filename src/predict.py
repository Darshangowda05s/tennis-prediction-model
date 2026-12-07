"""
Tennis Match Prediction — Inference Script
============================================
Load a trained model and predict match outcomes.

Usage:
    python src/predict.py                          # interactive demo
    python src/predict.py --rank-diff -15 --surface Clay --level A
"""

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
MODEL_DIR = os.getenv("MODEL_DIR", "./models")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
METADATA_PATH = os.path.join(MODEL_DIR, "best_model_metadata.json")


# ──────────────────────────────────────────────
# Feature template (must match training columns)
# ──────────────────────────────────────────────
FEATURE_TEMPLATE = {
    "round": 6,
    "best_of": 3,
    "surface_Carpet": 0,
    "surface_Clay": 0,
    "surface_Grass": 0,
    "surface_Hard": 0,
    "winner_rank_points_missing": 0,
    "loser_rank_points_missing": 0,
    "level_A": 0, "level_C": 0, "level_D": 0,
    "level_G": 0, "level_M": 0, "level_S": 0,
    "year": 2024,
    "month": 6,
    "winner_rank_missing": 0,
    "loser_rank_missing": 0,
    "winner_ht_missing": 0,
    "loser_ht_missing": 0,
    "target": 0,  # placeholder — will be dropped
    "rank_diff": 0,
    "rank_points_diff": 0,
    "age_diff": 0,
    "height_diff": 0,
    "seed_diff": 0,
    "hand_diff": 0,
}

SURFACE_MAP = {
    "hard": "surface_Hard",
    "clay": "surface_Clay",
    "grass": "surface_Grass",
    "carpet": "surface_Carpet",
}

LEVEL_MAP = {
    "G": "level_G", "M": "level_M", "A": "level_A",
    "C": "level_C", "D": "level_D", "S": "level_S",
}

ROUND_MAP = {
    "Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3,
    "R128": 4, "R64": 5, "R32": 6, "R16": 7,
    "QF": 8, "SF": 9, "F": 10,
}


# ──────────────────────────────────────────────
# Prediction functions
# ──────────────────────────────────────────────
def load_model():
    """Load the best trained model and optional scaler."""
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"ERROR: No model found at '{BEST_MODEL_PATH}'")
        print("       Run 'python src/train_models.py' first.")
        sys.exit(1)

    model = joblib.load(BEST_MODEL_PATH)

    # Check if the model needs scaling
    needs_scaling = False
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r") as f:
            metadata = json.load(f)
        needs_scaling = metadata.get("needs_scaling", False)
        print(f"Loaded model: {metadata.get('best_model', 'Unknown')}")
        print(f"  Test Accuracy: {metadata.get('test_accuracy', 'N/A')}")
        print(f"  F1 Score:      {metadata.get('f1_score', 'N/A')}")
    else:
        print("Loaded model (no metadata found)")

    scaler = None
    if needs_scaling and os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
        print("  Scaler loaded for feature scaling")

    print()
    return model, scaler


def build_feature_vector(
    rank_diff=0, rank_points_diff=0, age_diff=0, height_diff=0,
    seed_diff=0, hand_diff=0, surface="Hard", level="A",
    round_stage="R32", best_of=3, year=2024, month=6,
):
    """Build a single-row DataFrame matching the training feature set."""
    features = FEATURE_TEMPLATE.copy()

    # Set surface
    surface_key = SURFACE_MAP.get(surface.lower())
    if surface_key:
        features[surface_key] = 1

    # Set level
    level_key = LEVEL_MAP.get(level.upper())
    if level_key:
        features[level_key] = 1

    # Set round
    features["round"] = ROUND_MAP.get(round_stage, 6)

    # Set numeric features
    features["rank_diff"] = rank_diff
    features["rank_points_diff"] = rank_points_diff
    features["age_diff"] = age_diff
    features["height_diff"] = height_diff
    features["seed_diff"] = seed_diff
    features["hand_diff"] = hand_diff
    features["best_of"] = best_of
    features["year"] = year
    features["month"] = month

    df = pd.DataFrame([features])
    df = df.drop(columns=["target"], errors="ignore")
    return df


def predict_match(model, scaler, features_df):
    """Run prediction and return result."""
    X = features_df.values
    if scaler is not None:
        X = scaler.transform(X)

    prediction = model.predict(X)[0]

    # Try to get probability
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]

    return prediction, proba


def interactive_demo(model, scaler):
    """Run an interactive prediction demo."""
    print("=" * 55)
    print("  Tennis Match Prediction -- Interactive Demo")
    print("=" * 55)
    print()
    print("  Enter match details to predict the winner.")
    print("  Features are relative: Player 1 minus Player 2.")
    print("  (Negative rank_diff means Player 1 is ranked higher)")
    print()

    examples = [
        {
            "desc": "Top player vs lower-ranked on Clay (Grand Slam)",
            "params": dict(rank_diff=-50, rank_points_diff=3000, age_diff=-3,
                          height_diff=5, seed_diff=-10, surface="Clay",
                          level="G", round_stage="QF", best_of=5),
        },
        {
            "desc": "Close match between similar players on Hard",
            "params": dict(rank_diff=-5, rank_points_diff=100, age_diff=1,
                          height_diff=-2, seed_diff=-1, surface="Hard",
                          level="M", round_stage="SF", best_of=3),
        },
        {
            "desc": "Upset scenario: lower seed vs higher seed on Grass",
            "params": dict(rank_diff=30, rank_points_diff=-1500, age_diff=5,
                          height_diff=-3, seed_diff=15, surface="Grass",
                          level="G", round_stage="R16", best_of=5),
        },
    ]

    for i, ex in enumerate(examples, 1):
        print(f"─── Example {i}: {ex['desc']} ───")
        features_df = build_feature_vector(**ex["params"])
        prediction, proba = predict_match(model, scaler, features_df)

        winner = "Player 1" if prediction == 1 else "Player 2"
        print(f"  Prediction: {winner} wins!")
        if proba is not None:
            print(f"  Confidence: P1 = {proba[1]:.1%}, P2 = {proba[0]:.1%}")
        print()


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Predict ATP tennis match outcomes")
    parser.add_argument("--rank-diff", type=float, default=None, help="Rank difference (P1 - P2)")
    parser.add_argument("--rank-points-diff", type=float, default=0, help="Rank points difference")
    parser.add_argument("--age-diff", type=float, default=0, help="Age difference (years)")
    parser.add_argument("--height-diff", type=float, default=0, help="Height difference (cm)")
    parser.add_argument("--seed-diff", type=float, default=0, help="Seed difference")
    parser.add_argument("--hand-diff", type=float, default=0, help="Hand difference (0=same, 1/-1=different)")
    parser.add_argument("--surface", type=str, default="Hard", choices=["Hard", "Clay", "Grass", "Carpet"])
    parser.add_argument("--level", type=str, default="A", choices=["G", "M", "A", "C", "D", "S"])
    parser.add_argument("--round", type=str, default="R32", dest="round_stage")
    parser.add_argument("--best-of", type=int, default=3, choices=[3, 5])
    return parser.parse_args()


def main():
    model, scaler = load_model()
    args = parse_args()

    if args.rank_diff is None:
        # No arguments -> run interactive demo
        interactive_demo(model, scaler)
    else:
        # CLI mode
        features_df = build_feature_vector(
            rank_diff=args.rank_diff,
            rank_points_diff=args.rank_points_diff,
            age_diff=args.age_diff,
            height_diff=args.height_diff,
            seed_diff=args.seed_diff,
            hand_diff=args.hand_diff,
            surface=args.surface,
            level=args.level,
            round_stage=args.round_stage,
            best_of=args.best_of,
        )

        prediction, proba = predict_match(model, scaler, features_df)
        winner = "Player 1" if prediction == 1 else "Player 2"

        print(f"Prediction: {winner} wins!")
        if proba is not None:
            print(f"   P(Player 1 wins) = {proba[1]:.4f}")
            print(f"   P(Player 2 wins) = {proba[0]:.4f}")


if __name__ == "__main__":
    main()

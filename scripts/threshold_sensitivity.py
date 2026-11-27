"""Threshold sensitivity check: Improved on Amazon vocabulary drift with three
threshold pairs (0.25/0.60, 0.30/0.66, 0.35/0.70).

Usage (from the repository root):
    python -m scripts.threshold_sensitivity
"""
import gc
import os
import random
import time

import numpy as np
import pandas as pd

import src.pipelines as pipelines
from src.config import (RANDOM_SEED, WINDOW_SIZE, INITIAL_TRAIN_SIZE,
                        DRIFT_START_LARGE, INCREMENTAL_SPAN, NEW_VOCAB)
from src.data import load_and_prepare_dataset
from src.drift import create_windows, create_incremental_drift_windows

threshold_configs = [
    {"name": "Lower",   "low": 0.25, "high": 0.60},
    {"name": "Current", "low": 0.30, "high": 0.66},
    {"name": "Higher",  "low": 0.35, "high": 0.70},
]


def make_map_to_action(low, high):
    def map_to_action_custom(score):
        if score < low:
            return "No Action"
        elif score < high:
            return "Incremental Update"
        return "Full Retrain"
    return map_to_action_custom


def main():
    df = load_and_prepare_dataset("Amazon")
    df_train_initial = df.iloc[:INITIAL_TRAIN_SIZE].copy()
    windows = create_windows(df.iloc[INITIAL_TRAIN_SIZE:].copy(), WINDOW_SIZE)

    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    inc_windows = create_incremental_drift_windows(
        windows, DRIFT_START_LARGE, span=INCREMENTAL_SPAN, new_words=NEW_VOCAB)

    original = pipelines.map_to_action
    rows = []
    for config in threshold_configs:
        print(f"Run: {config['name']} (low={config['low']}, high={config['high']})")
        pipelines.map_to_action = make_map_to_action(config["low"], config["high"])
        np.random.seed(RANDOM_SEED)
        random.seed(RANDOM_SEED)
        start = time.time()
        res = pipelines.run_improved_pipeline(df_train_initial, inc_windows)
        rows.append({
            "Config": config["name"], "Low_Thresh": config["low"],
            "High_Thresh": config["high"],
            "Avg_Accuracy": round(res["accuracy"].mean(), 4),
            "Min_Accuracy": round(res["accuracy"].min(), 4),
            "Avg_F1": round(res["f1"].mean(), 4),
            "Full_Retrain": int((res["action"] == "Full Retrain").sum()),
            "Incremental": int((res["action"] == "Incremental Update").sum()),
            "No_Action": int((res["action"] == "No Action").sum()),
            "Runtime_min": round((time.time() - start) / 60, 2),
        })
        del res
        gc.collect()
    pipelines.map_to_action = original

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    os.makedirs("results", exist_ok=True)
    out.to_csv(os.path.join("results", "threshold_check_summary.csv"), index=False)


if __name__ == "__main__":
    main()

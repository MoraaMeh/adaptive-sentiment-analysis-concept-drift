"""Run the dissertation experiments and save per-window results to results/.

Usage (from the repository root):
    python -m scripts.run_experiments                 # everything
    python -m scripts.run_experiments --no-bert       # skip DistilBERT (no GPU)
    python -m scripts.run_experiments --only IMDB --no-bert --no-cross --no-baselines

Reproducibility: random calls happen in the same order as in the dissertation
notebook. Drift windows are always built for all datasets in order, even when
--only limits which datasets are run, so seed 42 gives the same drift masks.
"""
import argparse
import gc
import os
import random
import time
import tracemalloc

import numpy as np
import pandas as pd

from src.config import (RANDOM_SEED, WINDOW_SIZE, INITIAL_TRAIN_SIZE,
                        INCREMENTAL_SPAN, DRIFT_START_LARGE, DRIFT_START_SMALL,
                        NEW_VOCAB)
from src.data import load_and_prepare_dataset
from src.drift import (create_windows, get_dataset_drift_settings,
                       create_label_flip_windows, create_incremental_drift_windows,
                       create_context_switch_windows, create_mixed_stream_windows)
from src.pipelines import (run_static_pipeline, run_basic_self_tuning_pipeline,
                           run_improved_pipeline)

OUT_DIR = "results"

tfidf_methods = {
    "Static":   run_static_pipeline,
    "Basic":    run_basic_self_tuning_pipeline,
    "Improved": run_improved_pipeline,
}


def run_bert(df_train_initial, drift_wins):
    from src.distilbert import run_distilbert_improved_pipeline
    return run_distilbert_improved_pipeline(df_train_initial, drift_wins)


def phase1(selected, use_bert):
    """Per-dataset experiments: label flip and incremental vocabulary drift."""
    all_results, all_bert_results = [], []
    for name in ["Amazon", "IMDB", "Yelp"]:
        start_time = time.time()
        print(f"Dataset: {name}  [Phase 1]")
        df       = load_and_prepare_dataset(name)
        drift_start = get_dataset_drift_settings(name)["drift_start"]
        df_train_initial = df.iloc[:INITIAL_TRAIN_SIZE].copy()
        df_stream        = df.iloc[INITIAL_TRAIN_SIZE:].copy()
        windows          = create_windows(df_stream, WINDOW_SIZE)
        print(f"Total windows: {len(windows)}")

        # Always built, to keep the random sequence identical
        drift_windows = {
            "label_flip":  create_label_flip_windows(windows, drift_start),
            "incremental": create_incremental_drift_windows(
                               windows, drift_start,
                               span=INCREMENTAL_SPAN, new_words=NEW_VOCAB),
        }
        if name not in selected:
            print(f"Skipping runs for {name} (drift windows built only)")
            continue

        for method_name, method_func in tfidf_methods.items():
            for drift_type, drift_wins in drift_windows.items():
                print(f"\n{name} | TF-IDF | {method_name} | {drift_type}")
                res = method_func(df_train_initial, drift_wins)
                res["method"], res["drift_type"] = method_name, drift_type
                res["dataset"], res["feature"]   = name, "TF-IDF"
                all_results.append(res)

        if use_bert:
            for drift_type, drift_wins in drift_windows.items():
                print(f"\n{name} | DistilBERT | Improved | {drift_type}")
                res = run_bert(df_train_initial, drift_wins)
                res["method"], res["drift_type"] = "Improved", drift_type
                res["dataset"], res["feature"]   = name, "DistilBERT"
                all_bert_results.append(res)

        print(f"\nFinished {name} (Phase 1) in {(time.time() - start_time) / 60:.2f} minutes")
        del df, df_train_initial, df_stream, windows
        gc.collect()
    return all_results, all_bert_results


def phase2(run_streams, use_bert):
    """Cross-dataset experiments: context switch and mixed stream."""
    df_amazon = load_and_prepare_dataset("Amazon")
    df_imdb   = load_and_prepare_dataset("IMDB")
    df_yelp   = load_and_prepare_dataset("Yelp")
    df_train_initial = df_amazon.iloc[:INITIAL_TRAIN_SIZE].copy()
    windows_amazon = create_windows(df_amazon.iloc[INITIAL_TRAIN_SIZE:])
    windows_imdb   = create_windows(df_imdb.iloc[INITIAL_TRAIN_SIZE:])
    windows_yelp   = create_windows(df_yelp.iloc[INITIAL_TRAIN_SIZE:])

    cross_drift_windows = {
        "context_Amazon_Yelp": create_context_switch_windows(
                                   windows_amazon, windows_yelp, DRIFT_START_LARGE),
        "context_Amazon_IMDB": create_context_switch_windows(
                                   windows_amazon, windows_imdb, DRIFT_START_LARGE),
        "context_Yelp_IMDB":   create_context_switch_windows(
                                   windows_yelp, windows_imdb, DRIFT_START_LARGE),
        "mixed_stream":        create_mixed_stream_windows(
                                   windows_amazon, windows_imdb, windows_yelp,
                                   DRIFT_START_LARGE),
    }
    cross_results, cross_bert_results = [], []
    if not run_streams:
        print("Cross-dataset streams built only (keeps the random sequence for baselines)")
        return cross_results, cross_bert_results

    for drift_type, drift_wins in cross_drift_windows.items():
        start_time = time.time()
        print(f"Cross-dataset  {drift_type}")
        for method_name, method_func in tfidf_methods.items():
            print(f"\nCross | TF-IDF | {method_name} | {drift_type}")
            res = method_func(df_train_initial, drift_wins)
            res["method"], res["drift_type"] = method_name, drift_type
            res["dataset"], res["feature"]   = "Cross", "TF-IDF"
            cross_results.append(res)
        if use_bert:
            print(f"\nCross | DistilBERT | Improved | {drift_type}")
            res = run_bert(df_train_initial, drift_wins)
            res["method"], res["drift_type"] = "Improved", drift_type
            res["dataset"], res["feature"]   = "Cross", "DistilBERT"
            cross_bert_results.append(res)
        print(f"Finished {drift_type} in {(time.time() - start_time) / 60:.2f} minutes")
    return cross_results, cross_bert_results


def baselines():
    """Online LR + ADWIN / Page-Hinkley on IMDb (as in the dissertation)."""
    from src.baselines import run_online_lr_adwin, run_online_lr_ph
    baseline_results_c = []
    df_imdb          = load_and_prepare_dataset("IMDB")
    df_train_initial = df_imdb.iloc[:INITIAL_TRAIN_SIZE].copy()
    df_stream        = df_imdb.iloc[INITIAL_TRAIN_SIZE:].copy()
    windows_imdb     = create_windows(df_stream, WINDOW_SIZE)
    drift_windows_imdb = {
        "label_flip":  create_label_flip_windows(windows_imdb, DRIFT_START_SMALL),
        "incremental": create_incremental_drift_windows(
                           windows_imdb, DRIFT_START_SMALL,
                           span=INCREMENTAL_SPAN, new_words=NEW_VOCAB),
    }
    for drift_type, drift_wins in drift_windows_imdb.items():
        print(f"Drift type: {drift_type}")
        for func in (run_online_lr_adwin, run_online_lr_ph):
            tracemalloc.start()
            res = func(df_train_initial, drift_wins, "IMDB", drift_type)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            res["peak_memory_mb"] = round(peak / (1024 * 1024), 2)
            baseline_results_c.append(res)
    return baseline_results_c


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", default=["Amazon", "IMDB", "Yelp"],
                   help="Phase 1 datasets to run (drift windows are built for all)")
    p.add_argument("--no-bert", action="store_true", help="skip DistilBERT")
    p.add_argument("--no-cross", action="store_true", help="skip cross-dataset runs")
    p.add_argument("--no-baselines", action="store_true", help="skip ADWIN / Page-Hinkley")
    a = p.parse_args()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    all_results, all_bert_results = phase1(a.only, not a.no_bert)

    if not (a.no_cross and a.no_baselines):
        cross, cross_bert = phase2(not a.no_cross, not a.no_bert)
        all_results += cross
        all_bert_results += cross_bert

    if all_results:
        final_results = pd.concat(all_results, ignore_index=True)
        final_results.to_csv(os.path.join(OUT_DIR, "tfidf_results.csv"), index=False)
        print("\nMean accuracy (TF-IDF):")
        print(final_results.groupby(["dataset", "drift_type", "method"])["accuracy"]
              .mean().round(4).to_string())
    if all_bert_results:
        pd.concat(all_bert_results, ignore_index=True).to_csv(
            os.path.join(OUT_DIR, "bert_results.csv"), index=False)

    if not a.no_baselines:
        final_baseline_c = pd.concat(baselines(), ignore_index=True)
        final_baseline_c.to_csv(os.path.join(OUT_DIR, "baseline_results.csv"), index=False)
        print("\nMean accuracy (baselines):")
        print(final_baseline_c.groupby(["drift_type", "method"])["accuracy"]
              .mean().round(4).to_string())

    print(f"\nSaved results in {OUT_DIR}/")


if __name__ == "__main__":
    main()

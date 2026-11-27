"""Summary tables, statistical tests and figures from results/*.csv.

Usage (from the repository root, after run_experiments):
    python -m scripts.analyze
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import wilcoxon, friedmanchisquare

from src.config import DRIFT_START_SMALL

RES_DIR = "results"
FIG_DIR = os.path.join(RES_DIR, "figures")


def load(name):
    path = os.path.join(RES_DIR, name)
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def summaries(final_results, final_bert_results):
    """Per-condition summary tables (cell 25 of the notebook)."""
    tfidf_summary = final_results.groupby(
        ["dataset", "drift_type", "method"]
    ).agg(
        Average_Accuracy        = ("accuracy",  "mean"),
        Min_Accuracy            = ("accuracy",  "min"),
        Average_F1              = ("f1",        "mean"),
        Average_Precision       = ("precision", "mean"),
        Average_Recall          = ("recall",    "mean"),
        Average_Score           = ("score",     "mean"),
        No_Action_Count         = ("action", lambda x: (x == "No Action").sum()),
        Incremental_Update_Count= ("action", lambda x: (x == "Incremental Update").sum()),
        Full_Retrain_Count      = ("action", lambda x: (x == "Full Retrain").sum())
    ).reset_index()

    if final_bert_results.empty:
        bert_summary = pd.DataFrame(columns=["dataset", "drift_type", "Average_Accuracy"])
    else:
        bert_summary = final_bert_results.groupby(
            ["dataset", "drift_type"]
        ).agg(
            Average_Accuracy        = ("accuracy",  "mean"),
            Min_Accuracy            = ("accuracy",  "min"),
            Average_F1              = ("f1",        "mean"),
            Average_Precision       = ("precision", "mean"),
            Average_Recall          = ("recall",    "mean"),
            Average_Score           = ("score",     "mean"),
            No_Action_Count         = ("action", lambda x: (x == "No Action").sum()),
            Incremental_Update_Count= ("action", lambda x: (x == "Incremental Update").sum()),
            Full_Retrain_Count      = ("action", lambda x: (x == "Full Retrain").sum())
        ).reset_index()
    tfidf_summary.to_csv(os.path.join(RES_DIR, "tfidf_summary.csv"), index=False)
    bert_summary.to_csv(os.path.join(RES_DIR, "bert_summary.csv"), index=False)
    print("TF-IDF Summary:")
    print(tfidf_summary.to_string())
    return tfidf_summary, bert_summary


def wilcoxon_static_vs_improved(final_results):
    """Wilcoxon signed-rank test on per-window accuracy, Static vs Improved."""
    print("WILCOXON TEST: Static vs Improved (TF-IDF)")
    print("=" * 50)
    for dataset in ["Amazon", "IMDB", "Yelp"]:
        for drift in ["label_flip", "incremental"]:
            data = final_results[
                (final_results["dataset"]    == dataset) &
                (final_results["drift_type"] == drift)
            ]
            base     = data[data["method"] == "Static"].sort_values("window")["accuracy"].values
            improved = data[data["method"] == "Improved"].sort_values("window")["accuracy"].values

            if len(base) == len(improved) and not np.allclose(base, improved):
                stat, p = wilcoxon(base, improved)
                sig = "p < 0.001" if p < 0.001 else \
                      "p < 0.05"  if p < 0.05  else "not significant"
                print(f"{dataset} | {drift}: {sig}")


def friedman_nemenyi(phase1):
    """Friedman test and Nemenyi ranks over Phase 1 windows (each window = one case)."""
    print("NEMENYI TEST: Method Rankings")
    print("=" * 50)
    nemenyi_df = phase1[["dataset", "drift_type", "window",
                          "method", "accuracy"]].copy()
    nemenyi_df["case"] = (nemenyi_df["dataset"] + "_" +
                          nemenyi_df["drift_type"] + "_w" +
                          nemenyi_df["window"].astype(str))

    pivot_df = nemenyi_df.pivot_table(
        index="case", columns="method", values="accuracy"
    ).dropna()

    ranks     = pivot_df.rank(axis=1, ascending=False)
    avg_ranks = ranks.mean().sort_values()

    print(f"Cases evaluated: {len(pivot_df)}")
    print("\nAverage ranks (lower = better):")
    print(avg_ranks)

    nemenyi_result = sp.posthoc_nemenyi_friedman(pivot_df)
    print("\nNemenyi p-values:")
    print(nemenyi_result)

    friedman_stat, friedman_p = friedmanchisquare(
        pivot_df["Static"], pivot_df["Basic"], pivot_df["Improved"])
    print("\nFRIEDMAN TEST")
    print("=" * 50)
    print(f"Friedman statistic: {friedman_stat:.4f}")
    print(f"p-value: {friedman_p:.6f}")


def baseline_summary(final_baseline_c):
    summary_c = final_baseline_c.groupby(
        ["dataset", "drift_type", "method"]
    ).agg(
        Average_Accuracy       = ("accuracy",         "mean"),
        Min_Accuracy           = ("accuracy",         "min"),
        Average_F1             = ("f1",               "mean"),
        Average_Precision      = ("precision",        "mean"),
        Average_Recall         = ("recall",           "mean"),
        Average_Error_Rate     = ("error_rate",        "mean"),
        Total_Drift_Detections = ("drift_detections", "sum"),
        Peak_Memory_MB         = ("peak_memory_mb",   "max"),
    ).reset_index()
    print("BASELINE SUMMARY")
    print(summary_c.to_string())
    summary_c.to_csv(os.path.join(RES_DIR, "baseline_summary.csv"), index=False)


def fig_amazon_label_flip(final_results, final_bert_results):
    #Amazon Label Flip accuracy(figure1)
    plt.figure(figsize=(12, 6))

    for method in ["Static", "Basic", "Improved"]:
        subset = final_results[
            (final_results["dataset"]    == "Amazon") &
            (final_results["drift_type"] == "label_flip") &
            (final_results["method"]     == method)
        ].sort_values("window")
        plt.plot(subset["window"], subset["accuracy"], label=f"TF-IDF {method}")

    bert_subset = final_bert_results[
        (final_bert_results["dataset"]    == "Amazon") &
        (final_bert_results["drift_type"] == "label_flip")
    ].sort_values("window")
    plt.plot(bert_subset["window"], bert_subset["accuracy"],
             label="DistilBERT Improved", linestyle="--", linewidth=2)

    plt.axvline(x=150, color="black", linestyle=":", label="Drift Start")
    plt.title("Accuracy Comparison - Amazon Label Flip Drift")
    plt.xlabel("Window")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "accuracy_amazon_labelFlip.png"), dpi=300)
    plt.close()


def fig_phase1_bars(tfidf_summary, bert_summary):
    #avg accuracy phase 1 (Amazon, IMDB, Yelp)(figure2)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

    drift_types = ["label_flip", "incremental"]
    methods     = ["Static", "Basic", "Improved"]

    for idx, dataset in enumerate(["Amazon", "IMDB", "Yelp"]):
        ax = axes[idx]
        subset = tfidf_summary[tfidf_summary["dataset"] == dataset]
        x = np.arange(len(drift_types))
        width = 0.2

        for j, method in enumerate(methods):
            vals = []
            for dt in drift_types:
                row = subset[
                    (subset["drift_type"] == dt) &
                    (subset["method"]     == method)
                ]["Average_Accuracy"].values
                vals.append(row[0] if len(row) > 0 else 0)
            ax.bar(x + j * width, vals, width=width, label=f"TF-IDF {method}")

        bert_sub = bert_summary[bert_summary["dataset"] == dataset]
        bert_vals = []
        for dt in drift_types:
            row = bert_sub[bert_sub["drift_type"] == dt]["Average_Accuracy"].values
            bert_vals.append(row[0] if len(row) > 0 else 0)
        ax.bar(x + 3 * width, bert_vals, width=width,
               label="DistilBERT Improved", color="purple", alpha=0.7)

        ax.set_title(dataset)
        ax.set_xticks(x + 1.5 * width)
        ax.set_xticklabels(["Label Flip", "Incremental"], rotation=15)
        ax.set_ylabel("Average Accuracy")
        ax.grid(axis="y")
        if idx == 0:
            ax.legend(fontsize=8)

    plt.suptitle("Average accuracy: TF-IDF vs DistilBERT — Label Flip and Incremental Drift",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "avg_accuracy_phase1.png"), dpi=300)
    plt.close()


def fig_cross(tfidf_summary, bert_summary):
    methods = ["Static", "Basic", "Improved"]
    #cross-dataset accuracy (phase 2)
    cross_drift_types = [
        "context_Amazon_Yelp",
        "context_Amazon_IMDB",
        "context_Yelp_IMDB",
        "mixed_stream"
    ]
    cross_labels = ["Amazon→Yelp", "Amazon→IMDB", "Yelp→IMDB", "Mixed Stream"]

    fig, ax = plt.subplots(figsize=(14, 6))

    cross_tfidf = tfidf_summary[tfidf_summary["dataset"] == "Cross"]
    cross_bert  = bert_summary[bert_summary["dataset"]   == "Cross"]

    x = np.arange(len(cross_drift_types))
    width = 0.2

    for j, method in enumerate(methods):
        vals = []
        for dt in cross_drift_types:
            row = cross_tfidf[
                (cross_tfidf["drift_type"] == dt) &
                (cross_tfidf["method"]     == method)
            ]["Average_Accuracy"].values
            vals.append(row[0] if len(row) > 0 else 0)
        ax.bar(x + j * width, vals, width=width, label=f"TF-IDF {method}")

    bert_vals = []
    for dt in cross_drift_types:
        row = cross_bert[cross_bert["drift_type"] == dt]["Average_Accuracy"].values
        bert_vals.append(row[0] if len(row) > 0 else 0)
    ax.bar(x + 3 * width, bert_vals, width=width,
           label="DistilBERT Improved", color="purple", alpha=0.7)

    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(cross_labels, rotation=15)
    ax.set_ylabel("Average Accuracy")
    ax.set_title("Average Accuracy: Cross-Dataset Experiments (Phase 2)")
    ax.legend(fontsize=9)
    ax.grid(axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "avg_accuracy_phase2.png"), dpi=300)
    plt.close()


def fig_actions(phase1):
    #adaptation action distribution
    action_dist = phase1.groupby(["method", "action"]).size().unstack(fill_value=0)

    action_dist.plot(kind="bar", stacked=True, figsize=(10, 6))
    plt.title("Adaptation Action Distribution by Method (Phase 1)")
    plt.xlabel("Method")
    plt.ylabel("Number of Actions")
    plt.xticks(rotation=0)
    plt.legend(title="Action")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "action_distribution.png"), dpi=300)
    plt.close()


def fig_tfidf_vs_bert(final_results, final_bert_results):
    #TF-IDF vs DistilBERT (IMDB Label Flip)
    tfidf_imdb = final_results[
        (final_results["dataset"]    == "IMDB") &
        (final_results["drift_type"] == "label_flip") &
        (final_results["method"]     == "Improved")
    ].sort_values("window")

    bert_imdb = final_bert_results[
        (final_bert_results["dataset"]    == "IMDB") &
        (final_bert_results["drift_type"] == "label_flip")
    ].sort_values("window")

    plt.figure(figsize=(12, 6))
    plt.plot(tfidf_imdb["window"], tfidf_imdb["accuracy"],
             label="TF-IDF + Fuzzy Adaptive")
    plt.plot(bert_imdb["window"],  bert_imdb["accuracy"],
             label="DistilBERT + Fuzzy Adaptive", linestyle="--")
    plt.axvline(x=20, color="red", linestyle="--", label="Drift Start")
    plt.title("TF-IDF vs DistilBERT under Label Flip Drift (IMDB)")
    plt.xlabel("Window")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "tfidf_vs_distilbert_imdb_label_flip.png"), dpi=300)
    plt.close()


def fig_context(final_bert_results):
    #Figure 7: context switching (DistilBERT, 3 combos)
    plt.figure(figsize=(14, 6))

    context_types = [
        ("context_Amazon_Yelp", "Amazon → Yelp", 150),
        ("context_Amazon_IMDB", "Amazon → IMDB", 150),
        ("context_Yelp_IMDB",   "Yelp → IMDB",   150),
    ]

    for dt, label, drift_start in context_types:
        subset = final_bert_results[
            (final_bert_results["dataset"]    == "Cross") &
            (final_bert_results["drift_type"] == dt)
        ].sort_values("window")
        plt.plot(subset["window"], subset["accuracy"], label=label)

    plt.axvline(x=150, color="black", linestyle=":", label="Drift Start")
    plt.title("DistilBERT Accuracy under Context Switching")
    plt.xlabel("Window")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "context_switching.png"), dpi=300)
    plt.close()


def fig_mixed(final_results, final_bert_results):
    #mixed stream accuracy
    mixed_bert = final_bert_results[
        (final_bert_results["dataset"]    == "Cross") &
        (final_bert_results["drift_type"] == "mixed_stream")
    ].sort_values("window")

    mixed_tfidf = final_results[
        (final_results["dataset"]    == "Cross") &
        (final_results["drift_type"] == "mixed_stream") &
        (final_results["method"]     == "Improved")
    ].sort_values("window")

    plt.figure(figsize=(12, 6))
    plt.plot(mixed_tfidf["window"], mixed_tfidf["accuracy"],
             label="TF-IDF Improved")
    plt.plot(mixed_bert["window"], mixed_bert["accuracy"],
             label="DistilBERT Improved", linestyle="--")
    plt.axvline(x=150, color="black", linestyle=":", label="Drift Start")
    plt.title("Accuracy under Mixed Stream Drift")
    plt.xlabel("Window")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "mixed_stream.png"), dpi=300)
    plt.close()


def fig_baselines(final_results, final_baseline_c):
    #Figure

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for idx, drift_type in enumerate(["label_flip", "incremental"]):
        ax = axes[idx]

        fuzzy = final_results[
            (final_results["dataset"]    == "IMDB") &
            (final_results["drift_type"] == drift_type) &
            (final_results["method"]     == "Improved")
        ].sort_values("window")

        lr_adwin = final_baseline_c[
            (final_baseline_c["drift_type"] == drift_type) &
            (final_baseline_c["method"]     == "Online LR + ADWIN")
        ].sort_values("window")

        lr_ph = final_baseline_c[
            (final_baseline_c["drift_type"] == drift_type) &
            (final_baseline_c["method"]     == "Online LR + Page-Hinkley")
        ].sort_values("window")

        ax.plot(fuzzy["window"],    fuzzy["accuracy"],
                label="Fuzzy Improved", linewidth=2)
        ax.plot(lr_adwin["window"], lr_adwin["accuracy"],
                label="Online LR + ADWIN",        linestyle="--")
        ax.plot(lr_ph["window"],    lr_ph["accuracy"],
                label="Online LR + Page-Hinkley", linestyle="-.")
        ax.axvline(x=DRIFT_START_SMALL, color="black",
                   linestyle=":", label="Drift Start")

        title = "Label Flip" if drift_type == "label_flip" else "Incremental"
        ax.set_title(f"IMDB — {title}")
        ax.set_xlabel("Window")
        ax.set_ylabel("Accuracy")
        ax.legend(fontsize=8)
        ax.grid(axis="y")

    plt.suptitle(
        "Fuzzy Improved vs Online LR Baselines",
        fontsize=13
    )
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "baseline_comparison.png"), dpi=300)
    plt.close()


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    final_results      = load("tfidf_results.csv")
    final_bert_results = load("bert_results.csv")
    final_baseline_c   = load("baseline_results.csv")
    if final_results.empty:
        raise SystemExit("results/tfidf_results.csv not found. Run scripts.run_experiments first.")

    # Phase 1 = the three per-dataset streams (the notebook used this variable
    # without defining it in a saved cell; this is the intended definition).
    phase1 = final_results[final_results["dataset"] != "Cross"]

    tfidf_summary, bert_summary = summaries(final_results, final_bert_results)
    wilcoxon_static_vs_improved(final_results)
    friedman_nemenyi(phase1)
    if not final_baseline_c.empty:
        baseline_summary(final_baseline_c)

    figures = [
        (fig_phase1_bars, (tfidf_summary, bert_summary)),
        (fig_actions, (phase1,)),
        (fig_amazon_label_flip, (final_results, final_bert_results)),
        (fig_cross, (tfidf_summary, bert_summary)),
        (fig_tfidf_vs_bert, (final_results, final_bert_results)),
        (fig_context, (final_bert_results,)),
        (fig_mixed, (final_results, final_bert_results)),
        (fig_baselines, (final_results, final_baseline_c)),
    ]
    for func, args in figures:
        try:
            func(*args)
        except Exception as e:  # a figure needs results that were not run
            plt.close("all")
            print(f"Skipped {func.__name__}: {e!r}")
    print(f"\nFigures saved in {FIG_DIR}/")


if __name__ == "__main__":
    main()

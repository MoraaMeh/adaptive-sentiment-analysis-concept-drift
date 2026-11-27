"""Online logistic regression with ADWIN or Page-Hinkley (IMDb baselines).

Note: as in the dissertation, a detection is only counted. It does not change
the model, which keeps learning from every sample. See the journal-paper rerun
script for baselines that retrain on detection.
"""
import re

import pandas as pd
from river import linear_model, optim, drift as river_drift, metrics

#Text representation
STOPWORDS = {
    "the", "a", "an", "and", "or", "is", "are", "was", "were", "to", "of",
    "in", "on", "for", "with", "this", "that", "it", "as", "at", "by",
    "from", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "but", "if", "so", "than", "then", "very", "just"
}

MAX_FEATURES_PER_TEXT = 120

def text_to_bow(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = [w for w in text.split()
             if len(w) > 2 and w not in STOPWORDS]
    words = words[:MAX_FEATURES_PER_TEXT]
    return {w: 1 for w in set(words)}


#Online Logistic Regression + ADWIN 

def run_online_lr_adwin(df_train_initial, windows,
                        dataset_name, drift_type_name):
    print(f"  [Online LR + ADWIN] {dataset_name} | {drift_type_name}")

    model = linear_model.LogisticRegression(
        optimizer=optim.SGD(lr=0.01)
    )
    adwin = river_drift.ADWIN(delta=0.01)

    print("    Initial training on 5000 samples...")
    for _, row in df_train_initial.iterrows():
        x = text_to_bow(row["text"])
        y = int(row["label"])
        model.learn_one(x, y)

    results = []

    for i, window in enumerate(windows):
        acc_metric  = metrics.Accuracy()
        prec_metric = metrics.Precision()
        rec_metric  = metrics.Recall()
        f1_metric   = metrics.F1()
        drift_count = 0
        errors = []

        for _, row in window.iterrows():
            x = text_to_bow(row["text"])
            y = int(row["label"])

            y_hat = model.predict_one(x)
            if y_hat is None:
                y_hat = 0

            acc_metric.update(y, y_hat)
            prec_metric.update(y, y_hat)
            rec_metric.update(y, y_hat)
            f1_metric.update(y, y_hat)

            error = int(y_hat != y)
            errors.append(error)

            adwin.update(error)
            if getattr(adwin, "drift_detected", False) or \
               getattr(adwin, "change_detected", False):
                drift_count += 1
                adwin = river_drift.ADWIN(delta=0.01)

            model.learn_one(x, y)

        error_rate = sum(errors) / len(errors) if errors else 0

        results.append({
            "window":           i,
            "accuracy":         acc_metric.get() or 0,
            "precision":        prec_metric.get() or 0,
            "recall":           rec_metric.get() or 0,
            "f1":               f1_metric.get() or 0,
            "error_rate":       error_rate,
            "drift_detections": drift_count,
            "method":           "Online LR + ADWIN",
            "drift_type":       drift_type_name,
            "dataset":          dataset_name,
            "feature":          "Cleaned Binary BoW"
        })

        if i % 10 == 0:
            print(f"    Window {i}/{len(windows)}: "
                  f"acc={acc_metric.get():.3f}, "
                  f"detections={drift_count}")

    return pd.DataFrame(results)


#Online Logistic Regression + Page-Hinkley

def run_online_lr_ph(df_train_initial, windows,
                     dataset_name, drift_type_name):
    print(f"Online LR + Page-Hinkley {dataset_name} | {drift_type_name}")

    model = linear_model.LogisticRegression(
        optimizer=optim.SGD(lr=0.01)
    )
    ph = river_drift.PageHinkley(
        min_instances=30,
        delta=0.005,
        threshold=50,
        alpha=0.9999
    )

    print("    Initial training on 5000 samples...")
    for _, row in df_train_initial.iterrows():
        x = text_to_bow(row["text"])
        y = int(row["label"])
        model.learn_one(x, y)

    results = []

    for i, window in enumerate(windows):
        acc_metric  = metrics.Accuracy()
        prec_metric = metrics.Precision()
        rec_metric  = metrics.Recall()
        f1_metric   = metrics.F1()
        drift_count = 0
        errors = []

        for _, row in window.iterrows():
            x = text_to_bow(row["text"])
            y = int(row["label"])

            y_hat = model.predict_one(x)
            if y_hat is None:
                y_hat = 0

            acc_metric.update(y, y_hat)
            prec_metric.update(y, y_hat)
            rec_metric.update(y, y_hat)
            f1_metric.update(y, y_hat)

            error = int(y_hat != y)
            errors.append(error)

            ph.update(error)
            if getattr(ph, "drift_detected", False) or \
               getattr(ph, "change_detected", False):
                drift_count += 1
                ph = river_drift.PageHinkley(
                    min_instances=30,
                    delta=0.005,
                    threshold=50,
                    alpha=0.9999
                )

            model.learn_one(x, y)

        error_rate = sum(errors) / len(errors) if errors else 0

        results.append({
            "window":           i,
            "accuracy":         acc_metric.get() or 0,
            "precision":        prec_metric.get() or 0,
            "recall":           rec_metric.get() or 0,
            "f1":               f1_metric.get() or 0,
            "error_rate":       error_rate,
            "drift_detections": drift_count,
            "method":           "Online LR + Page-Hinkley",
            "drift_type":       drift_type_name,
            "dataset":          dataset_name,
            "feature":          "Cleaned Binary BoW"
        })

        if i % 10 == 0:
            print(f"    Window {i}/{len(windows)}: "
                  f"acc={acc_metric.get():.3f}, "
                  f"detections={drift_count}")

    return pd.DataFrame(results)

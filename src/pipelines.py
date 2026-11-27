"""The three fuzzy decision policies: Static, Basic and Improved (TF-IDF).

Note: as in the dissertation, Static logs its decisions but never applies them,
so its model is never updated.
"""
import numpy as np
import pandas as pd

from .config import (WINDOW_SIZE, HISTORY_WINDOW, INCREMENTAL_BUFFER_WINDOWS,
                     FULL_RETRAIN_BUFFER_WINDOWS, drift_fuzzy_sets,
                     confidence_fuzzy_sets, volume_fuzzy_sets, cost_fuzzy_sets,
                     output_fuzzy_sets, rules)
from .fuzzy import (fuzzify, apply_rules, aggregate, defuzzify, map_to_action,
                    build_adaptive_fuzzy_sets)
from .model import train_model_on_dataframe, get_recent_data
from .signals import (compute_indicators, compute_persistent_drift_signal,
                      count_recent_high_drift)


#V1: Static fuzzy system with fixed boundaries
def run_static_pipeline(df_train_initial, windows):
    
    prev_proba = None
    results = []
    current_vec, current_clf = train_model_on_dataframe(df_train_initial)

    for i, window in enumerate(windows):
        X = window["text"]
        y = window["label"]

        X_tfidf = current_vec.transform(X)
        y_pred  = current_clf.predict(X_tfidf)
        y_proba = current_clf.predict_proba(X_tfidf)[:, 1]

        drift, conf, acc, prec, rec, f1, fp_rate, fn_rate, cost_value = \
            compute_indicators(y_pred, y_proba, y, prev_proba)
        prev_proba = y_proba.copy()

        # Use fixed fuzzy sets throughout
        drift_m = fuzzify(drift, drift_fuzzy_sets)
        conf_m  = fuzzify((conf - 0.5) / 0.5, confidence_fuzzy_sets)
        vol_m   = fuzzify(len(window) / WINDOW_SIZE, volume_fuzzy_sets)
        cost_m  = fuzzify(cost_value, cost_fuzzy_sets)

        score  = defuzzify(aggregate(apply_rules(drift_m, conf_m, 
                                                  vol_m, cost_m, rules)),
                           output_fuzzy_sets)
        action = map_to_action(score)

        results.append({
            "window": i, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "drift": drift,
            "confidence": conf, "volume": len(window),
            "cost_value": cost_value, "fp_rate": fp_rate,
            "fn_rate": fn_rate, "score": score, "action": action
        })

    return pd.DataFrame(results)


#V2: Basic self-tuning
def run_basic_self_tuning_pipeline(df_train_initial, windows):

    prev_proba = None
    results = []
    drift_history = []
    confidence_history = []

    current_vec, current_clf = train_model_on_dataframe(df_train_initial)

    for i, window in enumerate(windows):
        X = window["text"]
        y = window["label"]

        X_tfidf = current_vec.transform(X)
        y_pred  = current_clf.predict(X_tfidf)
        y_proba = current_clf.predict_proba(X_tfidf)[:, 1]

        drift, conf, acc, prec, rec, f1, fp_rate, fn_rate, cost_value = \
            compute_indicators(y_pred, y_proba, y, prev_proba)
        prev_proba = y_proba.copy()

        # Update history and build adaptive fuzzy sets
        drift_history.append(drift)
        confidence_history.append((conf - 0.5) / 0.5)

        drift_sets, conf_sets = build_adaptive_fuzzy_sets(
            drift_history[-HISTORY_WINDOW:],
            confidence_history[-HISTORY_WINDOW:]
        )

        drift_m = fuzzify(drift, drift_sets)
        conf_m  = fuzzify((conf - 0.5) / 0.5, conf_sets)
        vol_m   = fuzzify(len(window) / WINDOW_SIZE, volume_fuzzy_sets)
        cost_m  = fuzzify(cost_value, cost_fuzzy_sets)

        score  = defuzzify(aggregate(apply_rules(drift_m, conf_m,
                                                  vol_m, cost_m, rules)),
                           output_fuzzy_sets)
        action = map_to_action(score)

        results.append({
            "window": i, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "drift": drift,
            "confidence": conf, "volume": len(window),
            "cost_value": cost_value, "fp_rate": fp_rate,
            "fn_rate": fn_rate, "score": score, "action": action
        })

        # Apply adaptation
        if action == "Incremental Update":
            recent_df = get_recent_data(windows, i, INCREMENTAL_BUFFER_WINDOWS)
            if recent_df is not None:
                current_vec, current_clf = train_model_on_dataframe(recent_df)

        elif action == "Full Retrain":
            recent_df = get_recent_data(windows, i, FULL_RETRAIN_BUFFER_WINDOWS)
            if recent_df is not None:
                full_df = pd.concat([df_train_initial, recent_df], 
                                    ignore_index=True)
                current_vec, current_clf = train_model_on_dataframe(full_df)

    return pd.DataFrame(results)


#V3: Improved self-tuning with trend-awareness and cost-sensitive and stabilization
def run_improved_pipeline(df_train_initial, windows):

    prev_proba = None
    prev_score = None
    results = []
    drift_history = []
    confidence_history = []
    drift_trend = []

    current_vec, current_clf = train_model_on_dataframe(df_train_initial)

    # Keep baseline probabilities for combined drift signal
    X_train_tfidf = current_vec.transform(df_train_initial["text"])
    y_train_proba = current_clf.predict_proba(X_train_tfidf)[:, 1]

    for i, window in enumerate(windows):
        X = window["text"]
        y = window["label"]

        X_tfidf = current_vec.transform(X)
        y_pred  = current_clf.predict(X_tfidf)
        y_proba = current_clf.predict_proba(X_tfidf)[:, 1]

        drift, conf, acc, prec, rec, f1, fp_rate, fn_rate, cost_value = \
            compute_indicators(y_pred, y_proba, y, prev_proba, y_train_proba)
        prev_proba = y_proba.copy()

        # Update history
        if conf > 0.60:
            drift_history.append(drift)
            confidence_history.append((conf - 0.5) / 0.5)

        drift_sets, conf_sets = build_adaptive_fuzzy_sets(
            drift_history[-HISTORY_WINDOW:],
            confidence_history[-HISTORY_WINDOW:]
        )

        drift_m = fuzzify(drift, drift_sets)
        conf_m  = fuzzify((conf - 0.5) / 0.5, conf_sets)
        vol_m   = fuzzify(len(window) / WINDOW_SIZE, volume_fuzzy_sets)
        cost_m  = fuzzify(cost_value, cost_fuzzy_sets)

        score = defuzzify(aggregate(apply_rules(drift_m, conf_m,
                                                 vol_m, cost_m, rules)),
                          output_fuzzy_sets)

        # Trend-aware score boosting
        drift_trend.append(drift)
        persistent_signal = compute_persistent_drift_signal(drift_trend)
        recent_high_count = count_recent_high_drift(drift_trend)

        # Absolute drift level boosters
        if drift > 0.07: score += 0.03
        if drift > 0.10: score += 0.05
        if drift > 0.15: score += 0.07

        # Short-term upward trend boost
        if len(drift_trend) >= 5:
            if np.mean(np.diff(drift_trend[-5:])) > 0:
                score += 0.06

        # Long-term upward trend boost
        if len(drift_trend) >= 10:
            if np.mean(np.diff(drift_trend[-10:])) > 0:
                score += 0.08

        # Persistent gradual drift boost
        if persistent_signal > 0.005: score += 0.03
        if persistent_signal > 0.010: score += 0.05
        if persistent_signal > 0.020: score += 0.04

        # Repeated high drift windows boost
        if recent_high_count >= 5: score += 0.06
        if recent_high_count >= 7: score += 0.10

        # Memory pressure boost
        if len(drift_trend) >= 15:
            if np.mean(drift_trend[-15:]) > 0.05:
                score += 0.10

        score = min(score, 1.0)
        base_action = map_to_action(score)

        # Stabilization: only allow Full Retrain if score was 
        # consistently high recently
        recent_scores = [r["score"] for r in results[-3:]]
        if base_action == "Full Retrain":
            if (prev_score is not None and prev_score >= 0.60) or \
               (len(recent_scores) == 3 and 
                np.mean(recent_scores) >= 0.58) or \
               (recent_high_count >= 7):
                action = "Full Retrain"
            else:
                action = "Incremental Update"
        else:
            action = base_action

        prev_score = score

        results.append({
            "window": i, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "drift": drift,
            "confidence": conf, "volume": len(window),
            "cost_value": cost_value, "fp_rate": fp_rate,
            "fn_rate": fn_rate, "score": score, "action": action
        })

        # Apply adaptation
        if action == "Incremental Update":
            recent_df = get_recent_data(windows, i, INCREMENTAL_BUFFER_WINDOWS)
            if recent_df is not None:
                current_vec, current_clf = train_model_on_dataframe(recent_df)

        elif action == "Full Retrain":
            recent_df = get_recent_data(windows, i, FULL_RETRAIN_BUFFER_WINDOWS)
            if recent_df is not None:
                full_df = pd.concat([df_train_initial, recent_df],
                                    ignore_index=True)
                current_vec, current_clf = train_model_on_dataframe(full_df)

    return pd.DataFrame(results)



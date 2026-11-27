"""Frozen DistilBERT + logistic regression with the Improved fuzzy controller.

The model is loaded on first use, so importing this module is cheap.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .config import (WINDOW_SIZE, HISTORY_WINDOW, LOGISTIC_MAX_ITER,
                     INCREMENTAL_BUFFER_WINDOWS, FULL_RETRAIN_BUFFER_WINDOWS,
                     volume_fuzzy_sets, cost_fuzzy_sets, output_fuzzy_sets,
                     rules, bert_drift_fuzzy_sets)
from .fuzzy import (fuzzify, apply_rules, aggregate, defuzzify, map_to_action,
                    build_adaptive_fuzzy_sets)
from .model import get_recent_data
from .signals import (compute_indicators, compute_persistent_drift_signal,
                      count_recent_high_drift)

bert_tokenizer = None
bert_model = None
device = None


def _load_bert():
    """Load DistilBERT once, on GPU if available."""
    global bert_tokenizer, bert_model, device
    if bert_model is not None:
        return
    import torch
    from transformers import DistilBertTokenizer, DistilBertModel
    bert_tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    bert_model = DistilBertModel.from_pretrained('distilbert-base-uncased')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bert_model = bert_model.to(device)
    bert_model.eval()
    print(f"DistilBERT loaded on {device}")


def get_distilbert_embeddings(texts, batch_size=32):
    # Convert texts to 768-dimensional vectors using DistilBERT CLS token
    _load_bert()
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        encoded = bert_tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        )
        input_ids      = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        with __import__("torch").no_grad():
            outputs = bert_model(input_ids=input_ids,
                                 attention_mask=attention_mask)
            embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        all_embeddings.append(embeddings)
    return np.vstack(all_embeddings)


def train_distilbert_model(df_train):
    # Generate DistilBERT embeddings and train Logistic Regression on top
    embeddings = get_distilbert_embeddings(df_train["text"].tolist())
    clf = LogisticRegression(max_iter=LOGISTIC_MAX_ITER)
    clf.fit(embeddings, df_train["label"].values)
    return clf


def evaluate_distilbert_window(window, clf):
    # Evaluate current window using DistilBERT embeddings
    embeddings = get_distilbert_embeddings(window["text"].tolist())
    y_pred  = clf.predict(embeddings)
    y_proba = clf.predict_proba(embeddings)[:, 1]
    return y_pred, y_proba


def run_distilbert_improved_pipeline(df_train_initial, windows):
    # DistilBERT + Improved Fuzzy pipeline

    prev_proba = None
    prev_score = None
    prev_acc   = None
    results    = []
    drift_history      = []
    confidence_history = []
    drift_trend        = []

    current_clf = train_distilbert_model(df_train_initial)

    for i, window in enumerate(windows):
        y = window["label"].values

        y_pred, y_proba = evaluate_distilbert_window(window, current_clf)

        drift, conf, acc, prec, rec, f1, fp_rate, fn_rate, cost_value = \
            compute_indicators(y_pred, y_proba, y, prev_proba)
        prev_proba = y_proba.copy()

        # Update history
        if conf > 0.60:
            drift_history.append(drift)
            confidence_history.append((conf - 0.5) / 0.5)

        drift_sets, conf_sets = build_adaptive_fuzzy_sets(
            drift_history[-HISTORY_WINDOW:],
            confidence_history[-HISTORY_WINDOW:]
        )

        # Use recalibrated drift sets for DistilBERT
        drift_m = fuzzify(drift, bert_drift_fuzzy_sets)
        conf_m  = fuzzify((conf - 0.5) / 0.5, conf_sets)
        vol_m   = fuzzify(len(window) / WINDOW_SIZE, volume_fuzzy_sets)
        cost_m  = fuzzify(cost_value, cost_fuzzy_sets)

        score = defuzzify(aggregate(apply_rules(drift_m, conf_m,
                                                 vol_m, cost_m, rules)),
                          output_fuzzy_sets)

        # Trend-aware boosting (same as Improved TF-IDF)
        drift_trend.append(drift)
        persistent_signal = compute_persistent_drift_signal(drift_trend)
        recent_high_count = count_recent_high_drift(drift_trend)

        if drift > 0.07: score += 0.03
        if drift > 0.10: score += 0.05
        if drift > 0.15: score += 0.07

        if len(drift_trend) >= 5:
            if np.mean(np.diff(drift_trend[-5:])) > 0:
                score += 0.06

        if len(drift_trend) >= 10:
            if np.mean(np.diff(drift_trend[-10:])) > 0:
                score += 0.08

        if persistent_signal > 0.005: score += 0.03
        if persistent_signal > 0.010: score += 0.05
        if persistent_signal > 0.020: score += 0.04

        if recent_high_count >= 5: score += 0.06
        if recent_high_count >= 7: score += 0.10

        if len(drift_trend) >= 15:
            if np.mean(drift_trend[-15:]) > 0.05:
                score += 0.10

        # Emergency trigger for DistilBERT
        # Forces Full Retrain when sudden accuracy drop or extreme drift
        if prev_acc is not None and (prev_acc - acc) > 0.15:
            score = 0.90
        if drift > 0.40:
            score = max(score, 0.85)

        score = min(score, 1.0)
        base_action = map_to_action(score)

        # Stabilization logic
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
        prev_acc   = acc

        results.append({
            "window": i, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "drift": drift,
            "confidence": conf, "volume": len(window),
            "cost_value": cost_value, "fp_rate": fp_rate,
            "fn_rate": fn_rate, "score": score, "action": action
        })

        if i % 10 == 0:
            print(f"  Window {i}/{len(windows)}: "
                  f"acc={acc:.3f} action={action}")

        # Apply adaptation using DistilBERT retraining
        if action == "Incremental Update":
            recent_df = get_recent_data(windows, i, INCREMENTAL_BUFFER_WINDOWS)
            if recent_df is not None:
                current_clf = train_distilbert_model(recent_df)

        elif action == "Full Retrain":
            recent_df = get_recent_data(windows, i, FULL_RETRAIN_BUFFER_WINDOWS)
            if recent_df is not None:
                full_df = pd.concat([df_train_initial, recent_df],
                                    ignore_index=True)
                current_clf = train_distilbert_model(full_df)

    return pd.DataFrame(results)

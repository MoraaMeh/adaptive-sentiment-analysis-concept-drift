"""The four fuzzy input signals and the trend helpers used by Improved."""
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from .config import COST_FN, COST_FP


def compute_indicators(y_pred, y_proba, y_true, prev_proba, 
                       y_train_proba=None):
    # Compute all four fuzzy input indicators for current window
    
    # 1. Drift magnitude using KS test
    if prev_proba is None:
        drift = 0.0
    elif y_train_proba is not None:
        # Improved method: combine window-to-window and baseline drift
        drift_window = ks_2samp(prev_proba, y_proba)[0]
        drift_base = ks_2samp(y_train_proba, y_proba)[0]
        drift = 0.5 * drift_window + 0.5 * drift_base
    else:
        drift = ks_2samp(prev_proba, y_proba)[0]

    # 2. Model confidence
    conf = float(np.mean(np.maximum(y_proba, 1 - y_proba)))

    # 3. Classification metrics
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)

    # 4. Cost-sensitive error signal
    # FN penalized more weight=2 than FP weight=1 in sentiment analysis
    fp_rate = 1 - prec
    fn_rate = 1 - rec
    cost_value = min((COST_FN * fn_rate + COST_FP * fp_rate) / 
                     (COST_FN + COST_FP), 1.0)

    return drift, conf, acc, prec, rec, f1, fp_rate, fn_rate, cost_value


def compute_persistent_drift_signal(drift_history, short_window=5, 
                                     long_window=15):
    # Detect if drift is building up gradually over time
    if len(drift_history) < long_window:
        return 0.0
    short_avg = np.mean(drift_history[-short_window:])
    long_avg  = np.mean(drift_history[-long_window:])
    return max(0.0, short_avg - long_avg)


def count_recent_high_drift(drift_history, threshold=0.04, window=10):
    # Count how many recent windows had high drift
    if len(drift_history) < window:
        return 0
    return sum(d >= threshold for d in drift_history[-window:])

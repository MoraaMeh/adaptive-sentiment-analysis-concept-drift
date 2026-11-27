"""Stream windowing and the four drift simulations.

The ADWIN calls inside the simulators do not change the windows. They are kept
so the code matches the dissertation exactly.
"""
import numpy as np
from river import drift as river_drift

from .config import (WINDOW_SIZE, DRIFT_START_SMALL, DRIFT_START_LARGE,
                     LABEL_FLIP_RATE)


def create_windows(df_stream, window_size=WINDOW_SIZE):
    """Split streaming data into fixed-size windows."""
    windows = []
    for start in range(0, len(df_stream), window_size):
        w = df_stream.iloc[start:start + window_size].copy()
        if len(w) == window_size:
            windows.append(w)
    return windows


def get_dataset_drift_settings(name):
    """Per-dataset drift start point."""
    return {"drift_start": DRIFT_START_SMALL if name == "IMDB" 
            else DRIFT_START_LARGE}


#Lable flip drift simulation
def create_label_flip_windows(windows, drift_start, flip_rate=LABEL_FLIP_RATE):
    adwin  = river_drift.ADWIN()
    result = []

    for i, window in enumerate(windows):
        w      = window.copy()
        labels = w["label"].values.copy()

        if i >= drift_start:
            n_flip   = int(len(labels) * flip_rate)
            flip_idx = np.random.choice(len(labels), n_flip, replace=False)
            labels[flip_idx] = 1 - labels[flip_idx]
            w["label"] = labels

        # Feed error-rate proxy to ADWIN
        error_rate = float(np.mean(labels != window["label"].values))
        adwin.update(error_rate)
        result.append(w)

    return result


# Context switch drift simulation
def create_context_switch_windows(windows_source, windows_target, drift_start):
    adwin  = river_drift.ADWIN()
    result = []
    n      = drift_start + len(windows_target)

    for i in range(n):
        if i < drift_start:
            if i < len(windows_source):
                result.append(windows_source[i].copy())
        else:
            target_i = i - drift_start
            if target_i < len(windows_target):
                adwin.update(1.0)   # signal: domain has changed
                result.append(windows_target[target_i].copy())

    return result


# mixed stream drift simulation
def create_mixed_stream_windows(windows_amazon, windows_imdb, windows_yelp,
                                drift_start, blend_span=50):
    adwin    = river_drift.ADWIN()
    result   = []
    imdb_idx = 0
    yelp_idx = 0
    total    = len(windows_amazon)

    for i in range(total):
        if i < drift_start:
            result.append(windows_amazon[i].copy())
        else:
            progress = min(1.0, (i - drift_start) / blend_span)
            roll     = np.random.random()

            if progress > 0.5 and (i % 5 == 0) and yelp_idx < len(windows_yelp):
                w = windows_yelp[yelp_idx].copy()
                yelp_idx += 1
            elif roll < progress and imdb_idx < len(windows_imdb):
                w = windows_imdb[imdb_idx].copy()
                imdb_idx += 1
            elif i < len(windows_amazon):
                w = windows_amazon[i].copy()
            else:
                break

            adwin.update(progress)
            result.append(w)

    return result


def inject_new_vocabulary(text, new_words, ratio=0.2):
    words = text.split()
    if len(words) == 0:
        return text
    n_change    = min(max(1, int(len(words) * ratio)), len(words))
    replace_idx = np.random.choice(len(words), n_change, replace=False)
    words       = words.copy()
    for idx, new_word in zip(replace_idx,
                              np.random.choice(new_words, n_change)):
        words[idx] = new_word
    return " ".join(words)

def create_incremental_drift_windows(windows, drift_start, span, new_words):
    result = []
    for i, window in enumerate(windows):
        w = window.copy()
        if i >= drift_start:
            progress      = min(1.0, (i - drift_start) / span)
            replace_ratio = max(0.02, progress * 0.30)
            w["text"]     = w["text"].apply(
                lambda x: inject_new_vocabulary(x, new_words, replace_ratio)
            )
        result.append(w)
    return result

"""TF-IDF + logistic regression learner and retraining buffer."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .config import MAX_FEATURES, NGRAM_RANGE, LOGISTIC_MAX_ITER


def train_model_on_dataframe(df_train):
    # Train a fresh TF-IDF + Logistic Regression model on given data
    X_text = df_train["text"]
    y = df_train["label"]
    vec = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=NGRAM_RANGE)
    X_tfidf = vec.fit_transform(X_text)
    clf = LogisticRegression(max_iter=LOGISTIC_MAX_ITER)
    clf.fit(X_tfidf, y)
    return vec, clf


def get_recent_data(windows, current_index, num_windows):
    # Collect recent windows to use for model retraining
    start = max(0, current_index - num_windows)
    selected = windows[start:current_index]
    if len(selected) == 0:
        return None
    return pd.concat(selected, ignore_index=True)

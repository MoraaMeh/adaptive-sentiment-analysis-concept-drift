"""Experiment settings, fuzzy sets and the 24-rule base.

All values are identical to the dissertation notebook.
Edit the dataset paths below to point at your local copies.
"""

RANDOM_SEED = 42

# dataset settings
SAMPLE_SIZE        = 500000
WINDOW_SIZE        = 1000
INITIAL_TRAIN_SIZE = 5000

# TF-IDF settings
MAX_FEATURES     = 5000
NGRAM_RANGE      = (1, 1)
LOGISTIC_MAX_ITER = 1000

# Drift settings
DRIFT_START_LARGE  = 150    # Amazon / Yelp
DRIFT_START_SMALL  = 20     # IMDB
LABEL_FLIP_RATE    = 0.30
INCREMENTAL_SPAN   = 50
GRADUAL_SPAN       = 50
# Cost weights
COST_FN = 2.0
COST_FP = 1.0
# Adaptation buffer sizes
INCREMENTAL_BUFFER_WINDOWS  = 10
FULL_RETRAIN_BUFFER_WINDOWS = 40
HISTORY_WINDOW              = 20
# Dataset paths
DS_AMAZON_PATH = "/mnt/d/University/Dissertation/Amazon reviews/train.csv"
DS_IMDB_PATH   = "/mnt/d/University/Dissertation/IMDB reviews/IMDB Dataset.csv"
DS_YELP_PATH   = "/mnt/d/University/Dissertation/Yelp reviews/train.csv"


# Membership function parameters/ empirically 
drift_fuzzy_sets = {
    "low":    (0.00, 0.00, 0.05),
    "medium": (0.04, 0.09, 0.14),
    "high":   (0.12, 0.18, 0.28)
}

confidence_fuzzy_sets = {
    "low":    (0.0, 0.0, 0.4),
    "medium": (0.3, 0.6, 0.8),
    "high":   (0.7, 1.0, 1.0)
}

volume_fuzzy_sets = {
    "low":    (0.0, 0.0, 0.5),
    "medium": (0.0, 0.5, 1.0),
    "high":   (0.5, 1.0, 1.0)
}

cost_fuzzy_sets = {
    "low":    (0.0, 0.0, 0.3),
    "medium": (0.2, 0.5, 0.8),
    "high":   (0.6, 1.0, 1.0)
}

output_fuzzy_sets = {
    "low":    (0.0, 0.0, 0.35),
    "medium": (0.25, 0.5, 0.7),
    "high":   (0.6, 1.0, 1.0)
}


# Rule base: (drift, confidence, volume, cost) -> output
# Each rule combines four indicators to determine adaptation strength
rules = [
    ("low",    "high",   "high",   "low",    "low"),
    ("low",    "medium", "high",   "low",    "low"),
    ("medium", "high",   "high",   "low",    "low"),
    ("medium", "medium", "high",   "low",    "medium"),
    ("medium", "low",    "high",   "medium", "medium"),
    ("high",   "high",   "high",   "low",    "medium"),
    ("high",   "medium", "high",   "medium", "medium"),
    ("medium", "medium", "medium", "medium", "medium"),
    ("high",   "low",    "high",   "medium", "high"),
    ("high",   "low",    "medium", "high",   "high"),
    ("high",   "medium", "medium", "medium", "high"),
    # cost-sensitive rules
    ("low",    "high",   "high",   "high",   "medium"),
    ("medium", "high",   "high",   "high",   "high"),
    ("medium", "medium", "high",   "high",   "high"),
    ("high",   "high",   "high",   "high",   "high"),
    ("high",   "medium", "high",   "high",   "high"),
    ("low",    "low",    "medium", "high",   "medium"),
    ("medium", "low",    "medium", "high",   "high"),
    # low drift with cost awareness
    ("low",    "medium", "high",   "medium", "medium"),
    ("low",    "medium", "high",   "high",   "medium"),
    ("low",    "medium", "medium", "medium", "medium"),
    ("low",    "medium", "medium", "high",   "medium"),
    ("low",    "low",    "high",   "medium", "medium"),
    ("low",    "low",    "high",   "high",   "high"),
]


# Words injected by the vocabulary drift simulation
NEW_VOCAB = [
    "awesome", "terrible", "boring", "fantastic",
    "worst",   "best",     "mediocre", "amazing",
    "awful",   "brilliant", "trash",  "superb"
]

# Recalibrated drift sets for DistilBERT (wider boundaries)
bert_drift_fuzzy_sets = {
    "low":    (0.00, 0.00, 0.08),
    "medium": (0.06, 0.12, 0.20),
    "high":   (0.15, 0.30, 0.50)
}

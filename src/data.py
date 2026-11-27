"""Dataset loading and text cleaning."""
import re

import pandas as pd

from .config import (SAMPLE_SIZE, RANDOM_SEED,
                     DS_AMAZON_PATH, DS_IMDB_PATH, DS_YELP_PATH)


def load_amazon_dataset(path, sample_size=SAMPLE_SIZE, random_state=RANDOM_SEED):
    df = pd.read_csv(path, header=None)
    df.columns = ["label", "title", "review"]
    df = df.dropna().copy()
    df["text"] = df["title"] + " " + df["review"]
    df["label"] = df["label"].map({1: 0, 2: 1})
    df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
    return df[["label", "text"]].copy()


def load_imdb_dataset(path, sample_size=None, random_state=RANDOM_SEED):
    df = pd.read_csv(path).dropna().copy()
    df["text"] = df["review"]
    df["label"] = df["sentiment"].map({"negative": 0, "positive": 1})
    df = df[["label", "text"]].copy()
    if sample_size is not None:
        df = df.sample(n=min(sample_size, len(df)), 
                      random_state=random_state)
    return df.reset_index(drop=True)


def load_yelp_dataset(path, sample_size=None, random_state=RANDOM_SEED):
    df = pd.read_csv(path).dropna().copy()
    df = df[["label", "text"]].copy()
    if sample_size is not None:
        df = df.sample(n=min(sample_size, len(df)), 
                      random_state=random_state)
    return df.reset_index(drop=True)

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def prepare_dataset(df):
    df = df.copy()
    df["text"] = df["text"].apply(preprocess_text)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    return df


def load_and_prepare_dataset(name):
    loaders = {
        "Amazon": lambda: load_amazon_dataset(DS_AMAZON_PATH, SAMPLE_SIZE),
        "IMDB":   lambda: load_imdb_dataset(DS_IMDB_PATH),
        "Yelp":   lambda: load_yelp_dataset(DS_YELP_PATH, SAMPLE_SIZE)
    }
    if name not in loaders:
        raise ValueError(f"Unknown dataset: {name}")
    df = loaders[name]()
    return prepare_dataset(df)

# Adaptive Sentiment Analysis under Concept Drift

This repository contains my MSc dissertation project on adaptive sentiment analysis under concept drift. The project investigates how sentiment classification models can respond to changing data distributions over time using a fuzzy logic decision layer.

## Project Overview

Traditional sentiment analysis models often assume that training and testing data come from the same distribution. However, in real-world streaming environments, language patterns, vocabulary, and user behaviour can change over time. This problem is known as concept drift.

This project proposes an adaptive framework that monitors incoming text data in windows and decides whether the model should take no action, perform an incremental update, or trigger a full retraining process.

## Main Features

* Sentiment analysis on streaming review datasets
* Concept drift simulation using label flip, incremental drift, cross-dataset drift, and mixed stream drift
* TF-IDF and frozen DistilBERT feature extraction
* Logistic Regression classifier
* Drift magnitude estimation using the Kolmogorov-Smirnov test
* Fuzzy logic decision layer using multiple signals
* Comparison against online learning baselines such as ADWIN and Page-Hinkley

## Datasets

The experiments use three review datasets:

* Amazon Reviews
* IMDb Reviews
* Yelp Reviews

Each dataset is transformed into a simulated data stream using fixed-size windows.

## Methodology

The framework processes data in windows. For each incoming window, it calculates several signals, including:

* Drift magnitude
* Model confidence
* Data volume
* Cost-sensitive error

These signals are passed into a fuzzy logic decision system. The fuzzy system then produces one of three possible actions:

1. No Action
2. Incremental Update
3. Full Retrain

## Key Findings

The improved fuzzy decision method showed better adaptive behaviour across several drift scenarios. The results suggest that separating drift detection from update decision-making can provide more flexible and cost-aware model adaptation.

The project also found that TF-IDF performed better than frozen DistilBERT under incremental vocabulary drift, while both approaches had limitations under label flip drift.

## Repository Structure

```text
src/          Main source code
notebooks/    Jupyter notebooks and experiments
figures/      Charts and visual results
results/      Result tables and evaluation outputs
report/       Dissertation report or related documents
```

## Technologies Used

* Python
* Scikit-learn
* PyTorch
* Transformers
* NumPy
* Pandas
* Matplotlib
* SciPy

## Author

Mehdi Moradi
MSc Artificial Intelligence
University of East London

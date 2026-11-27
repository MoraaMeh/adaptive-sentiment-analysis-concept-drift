# Adaptive Sentiment Analysis under Concept Drift

MSc dissertation code (University of East London, 2026): a fuzzy logic decision
layer that decides what to do after concept drift in a streaming sentiment
model: **No Action**, **Incremental Update**, or **Full Retrain**.

## How it works

Reviews arrive as a stream in windows of 1,000. For each window, a TF-IDF +
logistic regression model predicts sentiment, and four signals are measured:

| Signal | How it is measured | Needs true labels? |
|---|---|---|
| Drift magnitude | KS test on prediction probabilities, current vs previous window | No |
| Model confidence | Mean of max(p, 1 - p) | No |
| Data volume | Window size / 1,000 | No |
| Cost-sensitive error | Weighted error, false negatives count 2x | Yes |

A Mamdani fuzzy system (24 rules, centroid defuzzification) turns the signals
into an adaptation score between 0 and 1:
below 0.30 No Action, 0.30 to 0.66 Incremental Update, above 0.66 Full Retrain.

Three versions of the decision layer are compared:
**Static** (fixed fuzzy sets), **Basic** (fuzzy sets tuned from the last 20
windows) and **Improved** (Basic plus trend awareness and stabilisation).

## Repository layout

```
src/
  config.py       settings, fuzzy sets, the 24 rules, dataset paths
  data.py         loading and cleaning (Amazon, IMDb, Yelp)
  fuzzy.py        membership functions, inference, score to action
  drift.py        windows and the 4 drift simulations
  model.py        TF-IDF + logistic regression, retraining buffer
  signals.py      the 4 signals and trend helpers
  pipelines.py    Static, Basic and Improved
  distilbert.py   frozen DistilBERT version (optional, GPU recommended)
  baselines.py    online LR with ADWIN / Page-Hinkley (IMDb)
scripts/
  run_experiments.py       run everything, save per-window results
  analyze.py               summary tables, Wilcoxon, Friedman, Nemenyi, figures
  threshold_sensitivity.py three threshold pairs on Amazon vocabulary drift
tests/
  test_fuzzy.py   unit tests for the fuzzy layer
Notebooks/
  code.ipynb      the original notebook, unchanged
Figures/          dissertation figures
Reports/          dissertation summary tables (CSV)
```

## Running it

1. Install: `pip install -r requirements.txt`
2. Download the datasets (not included, too large for GitHub):
   Amazon reviews polarity, IMDb 50k reviews, Yelp review polarity.
3. Set the three paths in `src/config.py`.
4. From the repository root:

```bash
python -m scripts.run_experiments --no-bert   # TF-IDF experiments + baselines
python -m scripts.analyze                     # tables, tests, figures
pytest                                        # unit tests
```

Quick check on IMDb only (drift windows are still built for all datasets, so
the random sequence matches the dissertation):

```bash
python -m scripts.run_experiments --only IMDB --no-bert --no-cross --no-baselines
```

## Reproducibility

The code is a direct split of the original notebook, with no change to the
logic. All runs use seed 42, and random calls happen in the same order as in
the notebook, so the results match the dissertation.

## Known limitations

- Drift is simulated (label flip, vocabulary injection, context switch, mixed
  stream), not real-world drift.
- In the dissertation baselines, ADWIN and Page-Hinkley only count detections;
  the online model is not retrained on detection.
- The Static version logs its decisions but never applies them.
- Fuzzy rules and thresholds were set by hand and checked on the same data.
- The cost signal assumes true labels arrive right after each window.

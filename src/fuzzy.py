"""Mamdani fuzzy inference: membership, rules, aggregation, defuzzification."""
import numpy as np

from .config import drift_fuzzy_sets, confidence_fuzzy_sets


#Standard triangular membership function
def triangular_membership(x, a, b, c):
    # Left shoulder type (a == b means flat on left side)
    if a == b:
        if x <= b:
            return 1.0
        elif b < x < c:
            return (c - x) / (c - b)
        else:
            return 0.0
    # Right shoulder type (b == c means flat on right side)
    if b == c:
        if x >= b:
            return 1.0
        elif a < x < b:
            return (x - a) / (b - a)
        else:
            return 0.0
    # Standard triangular
    if x <= a or x >= c:
        return 0.0
    elif a < x <= b:
        return (x - a) / (b - a)
    else:
        return (c - x) / (c - b)


#mamdani fuzzy inference system implementation
def fuzzify(value, fuzzy_sets):
    # Convert a crisp value into membership degrees for each linguistic term
    return {
        label: triangular_membership(value, a, b, c)
        for label, (a, b, c) in fuzzy_sets.items()
    }


def apply_rules(drift_m, conf_m, vol_m, cost_m, rules):
    # Evaluate all rules using minimum operator (AND)
    outputs = []
    for d, c, v, cost_label, out in rules:
        strength = min(drift_m[d], conf_m[c], vol_m[v], cost_m[cost_label])
        outputs.append((out, strength))
    return outputs


def aggregate(rule_outputs):
    # Combine rule outputs using maximum operator for each linguistic term
    return {
        "low":    max((s for o, s in rule_outputs if o == "low"),    default=0),
        "medium": max((s for o, s in rule_outputs if o == "medium"), default=0),
        "high":   max((s for o, s in rule_outputs if o == "high"),   default=0)
    }


def defuzzify(output_strengths, output_fuzzy_sets, resolution=200):
    # Centroid defuzzification to get a crisp adaptation score
    x = np.linspace(0, 1, resolution)
    
    curves = np.maximum.reduce([
        np.array([min(output_strengths[label], 
                     triangular_membership(xi, *output_fuzzy_sets[label]))
                 for xi in x])
        for label in ["low", "medium", "high"]
    ])
    
    if curves.sum() == 0:
        return 0.5
    
    return np.sum(x * curves) / np.sum(curves)


def map_to_action(score):
    # Map adaptation score to discrete update strategy
    if score < 0.30:
        return "No Action"
    elif score < 0.66:
        return "Incremental Update"
    else:
        return "Full Retrain"


def build_adaptive_fuzzy_sets(drift_history, confidence_history):
    # Self-tuning: adjust fuzzy boundaries based on recent stream statistics
    if len(drift_history) < 10 or len(confidence_history) < 10:
        return drift_fuzzy_sets, confidence_fuzzy_sets

    drift_mu = np.mean(drift_history)
    drift_sigma = max(np.std(drift_history), 0.01)
    conf_mu = np.mean(confidence_history)
    conf_sigma = max(np.std(confidence_history), 0.05)

    adaptive_drift = {
        "low":    (0.0, 0.0, max(0.01, drift_mu)),
        "medium": (max(0.0, drift_mu - drift_sigma),
                   drift_mu,
                   min(1.0, drift_mu + drift_sigma)),
        "high":   (min(1.0, drift_mu),
                   min(1.0, drift_mu + drift_sigma),
                   min(1.0, drift_mu + 2 * drift_sigma))
    }

    adaptive_conf = {
        "low":    (0.0, 0.0, max(0.05, conf_mu - conf_sigma)),
        "medium": (max(0.0, conf_mu - conf_sigma),
                   conf_mu,
                   min(1.0, conf_mu + conf_sigma)),
        "high":   (max(0.0, conf_mu),
                   min(1.0, conf_mu + conf_sigma),
                   1.0)
    }

    return adaptive_drift, adaptive_conf

"""Unit tests for the fuzzy decision layer. Run with: pytest"""
import pytest

from src.config import output_fuzzy_sets, drift_fuzzy_sets
from src.fuzzy import (triangular_membership, fuzzify, aggregate, defuzzify,
                       map_to_action, build_adaptive_fuzzy_sets)


def test_triangle_peak_and_outside():
    assert triangular_membership(0.5, 0.0, 0.5, 1.0) == 1.0
    assert triangular_membership(-0.1, 0.0, 0.5, 1.0) == 0.0
    assert triangular_membership(1.1, 0.0, 0.5, 1.0) == 0.0
    assert triangular_membership(0.25, 0.0, 0.5, 1.0) == pytest.approx(0.5)


def test_left_and_right_shoulders():
    # left shoulder (a == b): full membership up to b
    assert triangular_membership(0.0, 0.0, 0.0, 0.4) == 1.0
    assert triangular_membership(0.2, 0.0, 0.0, 0.4) == pytest.approx(0.5)
    # right shoulder (b == c): full membership from b
    assert triangular_membership(1.0, 0.7, 1.0, 1.0) == 1.0
    assert triangular_membership(0.85, 0.7, 1.0, 1.0) == pytest.approx(0.5)


def test_fuzzify_returns_every_term():
    m = fuzzify(0.13, drift_fuzzy_sets)
    assert set(m) == {"low", "medium", "high"}
    assert all(0.0 <= v <= 1.0 for v in m.values())
    # 0.13 is partly medium and partly high
    assert m["medium"] > 0 and m["high"] > 0 and m["low"] == 0


@pytest.mark.parametrize("score, action", [
    (0.0, "No Action"), (0.29, "No Action"),
    (0.30, "Incremental Update"), (0.65, "Incremental Update"),
    (0.66, "Full Retrain"), (1.0, "Full Retrain"),
])
def test_map_to_action_thresholds(score, action):
    assert map_to_action(score) == action


def test_defuzzify_when_no_rule_fires():
    assert defuzzify({"low": 0, "medium": 0, "high": 0}, output_fuzzy_sets) == 0.5


def test_defuzzify_moves_with_strength():
    low = defuzzify({"low": 1, "medium": 0, "high": 0}, output_fuzzy_sets)
    high = defuzzify({"low": 0, "medium": 0, "high": 1}, output_fuzzy_sets)
    assert low < 0.30 and high > 0.66


def test_aggregate_takes_max_per_term():
    agg = aggregate([("low", 0.2), ("low", 0.7), ("high", 0.4)])
    assert agg == {"low": 0.7, "medium": 0, "high": 0.4}


def test_adaptive_sets_need_history():
    d, c = build_adaptive_fuzzy_sets([0.05] * 5, [0.8] * 5)
    assert d is drift_fuzzy_sets  # falls back to fixed sets with < 10 windows

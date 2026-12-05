"""E0 scorer: recall@k, nDCG@k and bootstrap confidence intervals.

Values are checked against hand calculations, so a regression in the
metrics shows up here before it can mislead an experiment.
"""

from __future__ import annotations

import math

import pytest

from grimoire.eval.metrics import (
    bootstrap_ci,
    ndcg_at_k,
    recall_at_k,
    score_run,
)


def test_recall_counts_relevant_found_in_top_k():
    # 2 of the 3 relevant units appear in the top 3.
    assert recall_at_k(["a", "x", "b", "c"], {"a": 2, "b": 1, "c": 3}, k=3) == pytest.approx(2 / 3)


def test_recall_ignores_grade_zero_labels():
    # A label of 0 means judged not relevant, so it isn't a target.
    assert recall_at_k(["a"], {"a": 1, "z": 0}, k=10) == 1.0


def test_recall_is_none_when_nothing_is_relevant():
    # A query with no relevant units is excluded, not scored as 0 or 1.
    assert recall_at_k(["a"], {"a": 0}, k=10) is None


def test_ndcg_matches_hand_calculation():
    ranked = ["a", "b", "c"]
    labels = {"a": 3, "c": 2, "d": 1}
    dcg = (2**3 - 1) / math.log2(2) + 0 + (2**2 - 1) / math.log2(4)
    idcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3) + (2**1 - 1) / math.log2(4)
    assert ndcg_at_k(ranked, labels, k=3) == pytest.approx(dcg / idcg)


def test_ndcg_is_one_for_ideal_ranking():
    assert ndcg_at_k(["a", "b"], {"a": 3, "b": 1}, k=10) == pytest.approx(1.0)


def test_unlabelled_results_count_as_not_relevant():
    # Pooling means a new system may return units nobody judged. They score 0,
    # and score_run reports how many there were so the gap is visible.
    assert ndcg_at_k(["new", "a"], {"a": 3}, k=2) < 1.0


def test_duplicate_results_count_once():
    assert recall_at_k(["a", "a", "a"], {"a": 1, "b": 1}, k=3) == 0.5


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    values = [0.0, 0.5, 1.0, 1.0, 0.25, 0.75, 0.5, 0.0, 1.0, 0.5]
    lo, hi = bootstrap_ci(values, n_resamples=2000, seed=7)
    mean = sum(values) / len(values)
    assert lo <= mean <= hi
    assert (lo, hi) == bootstrap_ci(values, n_resamples=2000, seed=7)


def test_score_run_aggregates_and_reports_unjudged():
    qrels = {
        "q1": {"a": 3, "b": 0},
        "q2": {"c": 1},
        "q3": {"d": 0},  # nothing relevant: excluded from the means
    }
    run = {
        "q1": ["a", "b"],
        "q2": ["x", "c"],  # x was never judged
        "q3": ["d"],
    }
    report = score_run(run, qrels, k=10, n_resamples=500, seed=1)
    assert report.n_queries == 2
    assert report.recall.mean == pytest.approx(1.0)
    assert report.unjudged_in_top_k == 1
    assert report.recall.ci_low <= report.recall.mean <= report.recall.ci_high


def test_score_run_rejects_queries_missing_from_the_run():
    # A run that silently skips queries would look better than it is.
    with pytest.raises(ValueError, match="q2"):
        score_run({"q1": ["a"]}, {"q1": {"a": 1}, "q2": {"b": 1}}, k=10)

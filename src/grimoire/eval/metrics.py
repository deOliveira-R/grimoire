"""Retrieval metrics for E0: recall@k, nDCG@k, bootstrap confidence intervals.

Conventions:
- Labels are graded 0-3 (UMBRELA-style). Grade 0 means judged not relevant.
- A result nobody judged counts as not relevant. `score_run` reports how many
  such results reached the top k, so a system that finds unjudged material
  shows up as a labelling gap rather than as silently worse.
- A query with no relevant unit is left out of the means: it can't be scored.
- Duplicate results count once, at their first position.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

Qrels = Mapping[str, Mapping[str, int]]  # query_id -> unit_id -> grade
Run = Mapping[str, Sequence[str]]  # query_id -> ranked unit_ids


def _dedupe(ranked: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for unit in ranked:
        if unit not in seen:
            seen.add(unit)
            out.append(unit)
    return out


def recall_at_k(ranked: Sequence[str], labels: Mapping[str, int], k: int) -> float | None:
    relevant = {u for u, g in labels.items() if g > 0}
    if not relevant:
        return None
    found = relevant.intersection(_dedupe(ranked)[:k])
    return len(found) / len(relevant)


def ndcg_at_k(ranked: Sequence[str], labels: Mapping[str, int], k: int) -> float | None:
    """nDCG with exponential gain (2^grade - 1), the usual choice for graded labels."""
    gains = sorted((g for g in labels.values() if g > 0), reverse=True)
    if not gains:
        return None
    dcg = sum(
        (2 ** labels.get(unit, 0) - 1) / math.log2(i + 2)
        for i, unit in enumerate(_dedupe(ranked)[:k])
    )
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))
    return dcg / idcg


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap over queries. Seeded, so reports are reproducible."""
    if not values:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    lo = means[int((alpha / 2) * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return (lo, hi)


@dataclass(frozen=True)
class MetricSummary:
    mean: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class RunReport:
    k: int
    n_queries: int
    recall: MetricSummary
    ndcg: MetricSummary
    unjudged_in_top_k: int
    per_query: dict[str, dict[str, float]]


def _summary(values: list[float], n_resamples: int, seed: int) -> MetricSummary:
    if not values:
        return MetricSummary(math.nan, math.nan, math.nan)
    lo, hi = bootstrap_ci(values, n_resamples=n_resamples, seed=seed)
    return MetricSummary(sum(values) / len(values), lo, hi)


def score_run(
    run: Run, qrels: Qrels, k: int = 10, n_resamples: int = 2000, seed: int = 0
) -> RunReport:
    missing = sorted(set(qrels) - set(run))
    if missing:
        raise ValueError(f"run has no results for queries: {', '.join(missing[:10])}")
    recalls, ndcgs, per_query = [], [], {}
    unjudged = 0
    for qid, labels in qrels.items():
        ranked = run[qid]
        unjudged += sum(1 for u in _dedupe(ranked)[:k] if u not in labels)
        r = recall_at_k(ranked, labels, k)
        if r is None:
            continue
        n = ndcg_at_k(ranked, labels, k)
        recalls.append(r)
        ndcgs.append(n)
        per_query[qid] = {"recall": r, "ndcg": n}
    return RunReport(
        k=k,
        n_queries=len(recalls),
        recall=_summary(recalls, n_resamples, seed),
        ndcg=_summary(ndcgs, n_resamples, seed),
        unjudged_in_top_k=unjudged,
        per_query=per_query,
    )

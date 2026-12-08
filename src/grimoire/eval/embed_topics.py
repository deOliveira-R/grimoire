"""Embedding-based topic seeds for E0, replacing title-keyword grouping.

The pilot showed keyword grouping makes uneven topics (one mixed nuclear-data
uncertainty with brachytherapy dosimetry). Here, paper titles are embedded, and
within each journal x decade stratum k-means groups them into coherent topics. Each
stratum still gets an equal share of seeds, so the older decades aren't starved.

A seed is the papers nearest a cluster centre: the cluster's most typical titles.
Plain numpy k-means, so no clustering library is needed. Deterministic for a seed.
"""

from __future__ import annotations

import json
import urllib.request
from collections import defaultdict

import numpy as np

from grimoire.eval.topics import Paper, TopicSeed


def embed_titles(
    titles: list[str],
    *,
    base_url: str,
    key: str,
    model: str,
    dimensions: int = 256,
    batch: int = 1000,
) -> np.ndarray:
    """Embed titles through an OpenAI-format gateway. Returns unit-norm rows."""
    out = []
    for i in range(0, len(titles), batch):
        body = {"model": model, "input": titles[i : i + batch], "dimensions": dimensions}
        req = urllib.request.Request(
            base_url.rstrip("/") + "/embeddings",
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.load(r)["data"]
        out.extend(d["embedding"] for d in sorted(data, key=lambda d: d["index"]))
    x = np.asarray(out, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def kmeans(x: np.ndarray, k: int, seed: int, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Cosine k-means (rows are unit vectors). Returns (labels, centres)."""
    rng = np.random.default_rng(seed)
    # k-means++ initialisation, for stable clusters on small strata
    centres = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d = 1 - np.max(x @ np.stack(centres).T, axis=1)
        p = np.clip(d, 0, None) ** 2
        centres.append(x[rng.choice(len(x), p=p / p.sum())] if p.sum() > 0 else x[0])
    c = np.stack(centres)
    labels = np.zeros(len(x), dtype=int)
    for _ in range(iters):
        new = np.argmax(x @ c.T, axis=1)
        if np.array_equal(new, labels) and _ > 0:
            break
        labels = new
        for j in range(k):
            members = x[labels == j]
            if len(members):
                v = members.mean(axis=0)
                c[j] = v / np.linalg.norm(v)
    return labels, c


def embedding_seeds(
    papers: list[Paper],
    vectors: np.ndarray,
    n_seeds: int,
    group_size: int = 5,
    seed: int = 0,
) -> list[TopicSeed]:
    """n_seeds topic seeds, an equal share per journal x decade stratum."""
    strata: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, p in enumerate(papers):
        strata[(p.journal_key, p.year // 10 * 10)].append(i)
    keys = sorted(k for k, v in strata.items() if len(v) >= group_size * 2)
    per = {
        k: n_seeds // len(keys) + (1 if j < n_seeds % len(keys) else 0) for j, k in enumerate(keys)
    }
    seeds: list[TopicSeed] = []
    for key in keys:
        idx = np.asarray(strata[key])
        x = vectors[idx]
        k = min(per[key], len(idx) // group_size)
        labels, centres = kmeans(x, k, seed=seed + len(seeds))
        for j in range(k):
            members = idx[labels == j]
            if len(members) < group_size:
                continue
            sims = vectors[members] @ centres[j]
            top = members[np.argsort(-sims)[:group_size]]
            seeds.append(
                TopicSeed(
                    seed_id=f"t{len(seeds):04d}",
                    journal_key=key[0],
                    decade=key[1],
                    titles=tuple(papers[i].title for i in top),
                    work_keys=tuple(papers[i].work_key for i in top),
                )
            )
    return seeds


def coherence(vectors: np.ndarray, papers: list[Paper], seeds: list[TopicSeed]) -> list[float]:
    """Mean pairwise cosine similarity of each seed's titles (higher is more coherent)."""
    pos = {p.work_key: i for i, p in enumerate(papers)}
    out = []
    for s in seeds:
        v = vectors[[pos[k] for k in s.work_keys]]
        sim = v @ v.T
        n = len(v)
        out.append(float((sim.sum() - n) / (n * (n - 1))))
    return out


__all__ = ["coherence", "embed_titles", "embedding_seeds", "kmeans"]

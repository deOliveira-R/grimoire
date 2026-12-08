"""Sample topic seeds for E0's persona questions, spread across journals and decades.

A topic seed is a small group of related paper titles from one journal and decade.
Personas see the seed, never the passages, so their questions come from what a
researcher in that area would ask rather than from the text that answers it (D57).

Sampling is stratified by journal x decade, with each stratum getting an equal share
of seeds rather than one proportional to its size: the corpus is dominated by the
2010s and 2020s, and proportional sampling would leave the 1990s almost unasked.

Grouping within a stratum is by shared title keywords: a paper picked at random is
the anchor, and the stratum's papers sharing the most content words with it join it.
Deterministic for a given seed.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass

STOP = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "based",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "using",
    "via",
    "with",
    "within",
    "analysis",
    "study",
    "investigation",
    "model",
    "modelling",
    "modeling",
    "method",
    "methods",
    "approach",
    "new",
    "effect",
    "effects",
    "application",
    "applications",
    "evaluation",
    "assessment",
    "numerical",
    "experimental",
    "simulation",
    "simulations",
    "case",
    "design",
    "performance",
    "development",
}
_WORD = re.compile(r"[a-z][a-z0-9\-]{2,}")


def content_words(title: str) -> set[str]:
    return {w for w in _WORD.findall(title.lower()) if w not in STOP}


@dataclass(frozen=True)
class Paper:
    work_key: str
    journal_key: str
    year: int
    title: str


@dataclass(frozen=True)
class TopicSeed:
    seed_id: str
    journal_key: str
    decade: int
    titles: tuple[str, ...]
    work_keys: tuple[str, ...]


def sample_seeds(
    papers: list[Paper], n_seeds: int, group_size: int = 5, seed: int = 0
) -> list[TopicSeed]:
    rng = random.Random(seed)
    strata: dict[tuple[str, int], list[Paper]] = defaultdict(list)
    for p in papers:
        if p.title and len(content_words(p.title)) >= 2:
            strata[(p.journal_key, p.year // 10 * 10)].append(p)
    keys = sorted(k for k, v in strata.items() if len(v) >= group_size)
    if not keys:
        return []
    used: set[str] = set()
    seeds: list[TopicSeed] = []
    i = 0
    while len(seeds) < n_seeds and i < n_seeds * 4:
        journal, decade = keys[i % len(keys)]
        i += 1
        pool = [p for p in strata[(journal, decade)] if p.work_key not in used]
        if len(pool) < group_size:
            continue
        anchor = rng.choice(pool)
        aw = content_words(anchor.title)
        others = sorted(
            (p for p in pool if p.work_key != anchor.work_key),
            key=lambda p: (-len(aw & content_words(p.title)), p.work_key),
        )
        group = [anchor, *others[: group_size - 1]]
        used.update(p.work_key for p in group)
        seeds.append(
            TopicSeed(
                seed_id=f"t{len(seeds):04d}",
                journal_key=journal,
                decade=decade,
                titles=tuple(p.title for p in group),
                work_keys=tuple(p.work_key for p in group),
            )
        )
    return seeds

"""Filter E0 persona questions before sampling (D57).

Three rules, all plain code:
1. **Title copying.** A question whose content words are mostly the topic seed's title
   words (over `max_title_share`) is too easy for keyword search; it's dropped.
2. **Near-duplicates.** Within one topic, a question sharing most of its content words
   (Jaccard over `max_dup_jaccard`) with one already kept is dropped. Across families
   is kept on purpose: three wordings of one need are the point.
3. **Rewordings.** A rewording is kept as a paraphrase only if it shares at most
   `max_reword_share` of the question's content words; otherwise it's set to None, and
   the question stays without a paraphrase.

Every drop is recorded with its reason, so the filter's effect can be reported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to",
    "what", "when", "where", "which", "who", "why", "with", "within", "would", "should",
    "could", "vs", "versus", "between", "there", "their", "than", "any", "about", "under",
    "over", "per", "whether", "has", "have", "been", "used", "use", "using",
}  # fmt: skip
_WORD = re.compile(r"[a-z][a-z0-9\-]+")


def content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in STOP and len(w) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


@dataclass
class FilterResult:
    kept: list[dict] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)  # each with a "drop_reason"


def filter_questions(
    questions: list[dict],
    seed_titles: dict[str, list[str]],
    max_title_share: float = 0.6,
    max_dup_jaccard: float = 0.6,
    max_reword_share: float = 0.2,
) -> FilterResult:
    """questions: dicts with seed_id, family, question, reworded. Order decides which
    of two duplicates is kept (the first), so pass them in a stable order."""
    title_words = {sid: set().union(*map(content_words, ts)) for sid, ts in seed_titles.items()}
    out = FilterResult()
    kept_by_topic_family: dict[tuple[str, str], list[set[str]]] = {}
    for q in questions:
        words = content_words(q["question"])
        if not words:
            out.dropped.append({**q, "drop_reason": "empty"})
            continue
        share = len(words & title_words.get(q["seed_id"], set())) / len(words)
        if share > max_title_share:
            out.dropped.append({**q, "drop_reason": "title_copy", "title_share": round(share, 2)})
            continue
        bucket = kept_by_topic_family.setdefault((q["seed_id"], q["family"]), [])
        if any(_jaccard(words, w) > max_dup_jaccard for w in bucket):
            out.dropped.append({**q, "drop_reason": "near_duplicate"})
            continue
        bucket.append(words)
        reword = q.get("reworded") or ""
        kept_share = len(words & content_words(reword)) / len(words) if reword else 1.0
        out.kept.append(
            {
                **q,
                "reworded": reword if kept_share <= max_reword_share else None,
                "reword_share": round(kept_share, 2),
                "title_share": round(share, 2),
            }
        )
    return out

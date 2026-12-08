"""E0 topic seeds: stratified by journal x decade, grouped by shared title words."""

from __future__ import annotations

from collections import Counter

from grimoire.eval.topics import Paper, content_words, sample_seeds


def corpus():
    papers = []
    # A big recent stratum and a small old one: sampling must not starve the old one.
    for i in range(200):
        papers.append(Paper(f"A{i}", "j1", 2021, f"Critical heat flux in rod bundle case {i}"))
    for i in range(10):
        papers.append(Paper(f"B{i}", "j1", 1995, f"Neutron flux Doppler resonance item {i}"))
    for i in range(10):
        papers.append(Paper(f"C{i}", "j2", 1995, f"Fatigue crack growth piping weld {i}"))
    return papers


def test_strata_get_equal_shares_not_proportional():
    seeds = sample_seeds(corpus(), n_seeds=6, group_size=3, seed=1)
    per = Counter((s.journal_key, s.decade) for s in seeds)
    assert per[("j1", 1990)] >= 1 and per[("j2", 1990)] >= 1
    assert max(per.values()) - min(per.values()) <= 1


def test_a_seed_groups_titles_sharing_words_with_its_anchor():
    papers = [
        Paper("1", "j", 2020, "Critical heat flux prediction in rod bundles"),
        Paper("2", "j", 2020, "Machine learning for critical heat flux"),
        Paper("3", "j", 2020, "Critical heat flux under rolling motion"),
        Paper("4", "j", 2020, "Fatigue of welded piping"),
        Paper("5", "j", 2020, "Irradiation creep of graphite"),
    ]
    # Whichever paper anchors, its group-mates share the most words with it.
    for seed in range(20):
        (s,) = sample_seeds(papers, n_seeds=1, group_size=3, seed=seed)
        _anchor, *mates = (content_words(t) for t in s.titles)
        if s.work_keys[0] in {"1", "2", "3"}:
            assert set(s.work_keys) == {"1", "2", "3"}, s.work_keys
            assert all({"critical", "heat", "flux"} <= m for m in mates)


def test_no_paper_is_reused_across_seeds():
    seeds = sample_seeds(corpus(), n_seeds=8, group_size=3, seed=2)
    keys = [k for s in seeds for k in s.work_keys]
    assert len(keys) == len(set(keys))


def test_deterministic_for_a_seed():
    assert sample_seeds(corpus(), 5, 3, seed=9) == sample_seeds(corpus(), 5, 3, seed=9)


def test_stopwords_and_generic_terms_are_ignored():
    assert content_words("A numerical study of the effect of flow") == {"flow"}

"""E0 question filter: title copying, near-duplicates, and paraphrase quality."""

from __future__ import annotations

from grimoire.eval.question_filter import filter_questions

TITLES = {"t1": ["Critical heat flux in rod bundles", "Spacer grid effects on boiling"]}


def q(text, family="gpt", reworded="something quite different entirely", seed="t1"):
    return {"seed_id": seed, "family": family, "question": text, "reworded": reworded}


def test_drops_a_question_that_copies_the_titles():
    r = filter_questions([q("critical heat flux rod bundles spacer grid boiling")], TITLES)
    assert r.kept == []
    assert r.dropped[0]["drop_reason"] == "title_copy"


def test_keeps_a_question_that_asks_beyond_the_titles():
    r = filter_questions([q("What CHF correlation holds at low mass flux near 2 MPa?")], TITLES)
    assert len(r.kept) == 1


def test_drops_near_duplicates_within_a_family_and_topic():
    a = q("Which correlations predict dryout under rolling motion at sea?")
    b = q("Which correlations predict dryout under rolling motion at sea conditions?")
    r = filter_questions([a, b], TITLES)
    assert len(r.kept) == 1
    assert r.dropped[0]["drop_reason"] == "near_duplicate"


def test_keeps_the_same_need_from_different_families():
    """Three wordings of one need are the point of three families (D57)."""
    a = q("Which correlations predict dryout under rolling motion at sea?", family="gpt")
    b = q("Which correlations predict dryout under rolling motion at sea?", family="grok")
    assert len(filter_questions([a, b], TITLES).kept) == 2


def test_rewording_kept_only_if_it_shares_few_words():
    good = q("dryout correlation under rolling motion", reworded="when liquid film vanishes at sea")
    bad = q("ultrasonic void fraction probe calibration", reworded="void fraction probe set-up")
    r = filter_questions([good, bad], TITLES)
    by_text = {x["question"]: x for x in r.kept}
    assert by_text["dryout correlation under rolling motion"]["reworded"] is not None
    assert by_text["ultrasonic void fraction probe calibration"]["reworded"] is None


def test_every_drop_has_a_reason():
    r = filter_questions([q(""), q("critical heat flux rod bundles boiling")], TITLES)
    assert {d["drop_reason"] for d in r.dropped} == {"empty", "title_copy"}

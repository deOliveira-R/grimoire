"""E0 citation linking: a reference -> the work it cites, by DOI or journal+volume+page."""

from __future__ import annotations

from grimoire.eval.citations import WorkIndex, normalize_journal
from grimoire.eval.elsevier_xml import Reference


def ref(**kw) -> Reference:
    base = {
        "ref_id": "b1",
        "doi": None,
        "journal": None,
        "volume": None,
        "first_page": None,
        "article_number": None,
        "year": None,
        "title": None,
        "raw_text": "",
    }
    base.update(kw)
    return Reference(**base)


INDEX = WorkIndex.from_rows(
    [
        # work_key, journal_key, doi, volume, first_page, article_number
        ("W1", "annals-of-nuclear-energy", "10.1016/j.anucene.2001.1", "28", "101", None),
        ("W2", "nuclear-engineering-and-design", None, "235", "50", None),
        # article-numbered issue: ScienceDirect repeats the number in first_page
        ("W3", "annals-of-nuclear-energy", None, "143", "107455", "107455"),
        ("W4", "progress-in-nuclear-energy", "10.1016/j.pnucene.2019.9", "117", "103090", None),
    ]
)


def test_doi_match_wins():
    assert INDEX.resolve(ref(doi="10.1016/j.anucene.2001.1")) == ("W1", "doi")


def test_doi_match_is_case_insensitive():
    assert INDEX.resolve(ref(doi="10.1016/J.ANUCENE.2001.1")) == ("W1", "doi")


def test_journal_volume_page_match_uses_abbreviations():
    r = ref(journal="Nucl. Eng. Des.", volume="235", first_page="50")
    assert INDEX.resolve(r) == ("W2", "journal_volume_page")


def test_article_number_matches_in_either_column():
    r = ref(journal="Ann. Nucl. Energy", volume="143", article_number="107455")
    assert INDEX.resolve(r) == ("W3", "journal_volume_page")


def test_unknown_journal_does_not_resolve():
    assert INDEX.resolve(ref(journal="J. Nucl. Mater.", volume="235", first_page="50")) is None


def test_missing_page_does_not_resolve():
    assert INDEX.resolve(ref(journal="Ann. Nucl. Energy", volume="28")) is None


def test_wrong_volume_does_not_resolve():
    assert INDEX.resolve(ref(journal="Ann. Nucl. Energy", volume="29", first_page="101")) is None


def test_unresolvable_doi_falls_back_to_fields():
    r = ref(
        doi="10.9999/elsewhere", journal="Prog. Nucl. Energy", volume="117", first_page="103090"
    )
    assert INDEX.resolve(r) == ("W4", "journal_volume_page")


def test_normalize_journal_handles_full_names_and_old_title():
    assert normalize_journal("Annals of Nuclear Energy") == "annals-of-nuclear-energy"
    assert normalize_journal("Prog. Nucl. Energ.") == "progress-in-nuclear-energy"
    assert normalize_journal("Nuclear Engineering & Design") == "nuclear-engineering-and-design"
    # Annals of Nuclear Energy was formerly Annals of Nuclear Science and Engineering
    assert normalize_journal("Ann. Nucl. Sci. Eng.") == "annals-of-nuclear-energy"
    assert normalize_journal("Nucl. Sci. Eng.") is None

"""E0 corpus builder: Elsevier article XML -> passages, citing sentences, references."""

from __future__ import annotations

from pathlib import Path

import pytest

from grimoire.eval.elsevier_xml import parse_article

FIXTURE = Path(__file__).parent / "fixtures" / "elsevier_article_synthetic.xml"


@pytest.fixture(scope="module")
def article():
    return parse_article(FIXTURE.read_bytes())


def test_reads_core_metadata(article):
    assert article.title == "A synthetic study of neutron flux in a test lattice"
    assert article.doi == "10.9999/test.2020.000001"
    assert "synthetic lattice" in article.abstract


def test_one_passage_per_paragraph_with_section_path(article):
    texts = [p.text for p in article.passages]
    assert len(article.passages) == 3
    assert article.passages[0].section_path == ("1 Introduction",)
    # nested sections keep their full path (D29: section is the main anchor)
    assert article.passages[2].section_path == ("2 Method", "2.1 Transport equation")
    assert "states the aim" in texts[1]


def test_passage_ids_are_stable_and_ordered(article):
    again = parse_article(FIXTURE.read_bytes())
    assert [p.passage_id for p in article.passages] == [p.passage_id for p in again.passages]
    assert [p.index for p in article.passages] == [0, 1, 2]


def test_math_survives_as_text(article):
    assert "k" in article.passages[2].text and "criticality" in article.passages[2].text


def test_citations_are_linked_to_their_reference_ids(article):
    first = article.passages[0]
    assert first.cited_refs == ("bib1", "bib2", "bib3")
    assert article.passages[1].cited_refs == ()


def test_citing_sentences_isolate_the_sentence_that_cites(article):
    sentences = article.citing_sentences
    by_ref = {}
    for s in sentences:
        for r in s.cited_refs:
            by_ref.setdefault(r, []).append(s.text)
    assert by_ref["bib1"] == ["Lattice codes have been compared before Doe et al., 2001."]
    assert by_ref["bib2"][0].startswith("A later benchmark extended this work")
    assert by_ref["bib2"] == by_ref["bib3"]


def test_structured_reference_fields(article):
    refs = {r.ref_id: r for r in article.references}
    assert refs["bib1"].journal == "Ann. Nucl. Energy"
    assert refs["bib1"].volume == "28"
    assert refs["bib1"].first_page == "101"
    assert refs["bib1"].year == "2001"
    assert refs["bib1"].title == "An earlier lattice comparison"


def test_reference_doi_is_lowercased(article):
    refs = {r.ref_id: r for r in article.references}
    assert refs["bib2"].doi == "10.9999/test.2005.000002"


def test_free_text_reference_keeps_its_text(article):
    refs = {r.ref_id: r for r in article.references}
    assert refs["bib3"].journal is None
    assert "free-text report" in refs["bib3"].raw_text


def test_raw_xml_without_sections_yields_no_passages():
    raw = (
        FIXTURE.read_bytes()
        .replace(b"<ce:sections>", b"<ce:nosections>")
        .replace(b"</ce:sections>", b"</ce:nosections>")
    )
    # Raw-body XML has no section structure: E0 leaves these out (plan R2).
    assert parse_article(raw).passages == []

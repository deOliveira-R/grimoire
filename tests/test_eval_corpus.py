"""E0 corpus build: parse structured works into a versioned, self-describing snapshot."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from grimoire.eval.citations import WorkIndex
from grimoire.eval.corpus import CorpusWork, build_corpus, load_corpus

FIXTURE = Path(__file__).parent / "fixtures" / "elsevier_article_synthetic.xml"


@pytest.fixture
def pool(tmp_path):
    from grimoire_contracts.pool import write_bytes

    root = tmp_path / "pool"
    stored = write_bytes(root, FIXTURE.read_bytes())
    return root, stored.sha256


def works(sha):
    return [
        CorpusWork("W0", "annals-of-nuclear-energy", "10.9999/test.2020.000001", 2020, sha),
        # a raw work: no structured XML, must be skipped and counted
        CorpusWork("W9", "annals-of-nuclear-energy", None, 1980, None),
    ]


INDEX = WorkIndex.from_rows(
    [
        ("W1", "annals-of-nuclear-energy", None, "28", "101", None),  # bib1 by fields
        ("W2", "nuclear-engineering-and-design", "10.9999/test.2005.000002", "235", "50", None),
    ]
)


def test_build_writes_passages_citations_and_a_manifest(pool, tmp_path):
    root, sha = pool
    out = tmp_path / "corpus"
    manifest = build_corpus(works(sha), root, INDEX, out, build_id="b1")
    assert manifest["counts"] == {
        "works_considered": 2,
        "works_parsed": 1,
        "works_skipped_no_xml": 1,
        "works_failed": 0,
        "passages": 3,
        "citing_sentences": 2,
        "citation_links": 3,  # one row per reference: bib1, bib2, bib3
    }
    assert (out / "b1" / "manifest.json").is_file()


def test_passages_carry_work_and_section(pool, tmp_path):
    root, sha = pool
    build_corpus(works(sha), root, INDEX, tmp_path / "c", build_id="b1")
    corpus = load_corpus(tmp_path / "c" / "b1")
    p = corpus.passages[2]
    assert p["work_key"] == "W0"
    assert p["section_path"] == ["2 Method", "2.1 Transport equation"]
    assert p["xml_sha256"] == sha


def test_citation_links_resolve_targets(pool, tmp_path):
    root, sha = pool
    build_corpus(works(sha), root, INDEX, tmp_path / "c", build_id="b1")
    links = load_corpus(tmp_path / "c" / "b1").citation_links
    targets = {(lk["ref_id"], lk["target_work_key"], lk["rule"]) for lk in links}
    assert ("bib1", "W1", "journal_volume_page") in targets
    assert ("bib2", "W2", "doi") in targets
    # bib3 is free text: present as a link row with no target, so coverage is measurable
    assert any(lk["ref_id"] == "bib3" and lk["target_work_key"] is None for lk in links)


def test_manifest_lists_every_input_by_hash(pool, tmp_path):
    """A build is reproducible: it names exactly which XML files went in."""
    root, sha = pool
    m = build_corpus(works(sha), root, INDEX, tmp_path / "c", build_id="b1")
    assert m["inputs"] == [{"work_key": "W0", "xml_sha256": sha}]
    assert m["parser"] == "grimoire.eval.elsevier_xml"


def test_build_refuses_to_overwrite(pool, tmp_path):
    root, sha = pool
    build_corpus(works(sha), root, INDEX, tmp_path / "c", build_id="b1")
    with pytest.raises(FileExistsError):
        build_corpus(works(sha), root, INDEX, tmp_path / "c", build_id="b1")


def test_a_bad_xml_file_is_counted_not_fatal(tmp_path):
    from grimoire_contracts.pool import write_bytes

    root = tmp_path / "pool"
    bad = write_bytes(root, b"<not-closed>")
    m = build_corpus(
        [CorpusWork("WX", "annals-of-nuclear-energy", None, 2020, bad.sha256)],
        root,
        INDEX,
        tmp_path / "c",
        build_id="b1",
    )
    assert m["counts"]["works_failed"] == 1
    assert m["failures"][0]["work_key"] == "WX"


def test_passages_file_is_one_json_object_per_line(pool, tmp_path):
    root, sha = pool
    build_corpus(works(sha), root, INDEX, tmp_path / "c", build_id="b1")
    lines = (tmp_path / "c" / "b1" / "passages.jsonl").read_text().splitlines()
    assert len(lines) == 3
    assert all(isinstance(json.loads(x), dict) for x in lines)

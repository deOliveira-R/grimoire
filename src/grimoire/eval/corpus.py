"""Build the E0 corpus: a versioned snapshot of passages, citing sentences and links.

A build reads every structured-XML work it's given from the shared pool (D52),
parses it (`grimoire.eval.elsevier_xml`), links its references to known works
(`grimoire.eval.citations`), and writes one directory:

    <out>/<build_id>/
        manifest.json         counts, inputs (work_key + XML sha256), parser, failures
        passages.jsonl        one passage per line, with work_key and section path
        citing_sentences.jsonl
        citation_links.jsonl  one row per reference; target_work_key null if unresolved

A build never overwrites: the frozen E0 names one build_id, and its manifest says
exactly which XML went in, so the eval can be rebuilt and checked.

The output holds publisher text, so it lives on the site's publisher volume, never
in the repo or anywhere outside the institution (D37).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from grimoire.eval.citations import WorkIndex
from grimoire.eval.elsevier_xml import parse_article

PARSER = "grimoire.eval.elsevier_xml"


@dataclass(frozen=True)
class CorpusWork:
    work_key: str
    journal_key: str
    doi: str | None
    publication_year: int | None
    xml_sha256: str | None  # None: no XML fetched (raw or not yet), so skipped


def works_from_c1(conninfo: str) -> list[CorpusWork]:
    """Structured works with XML, from Harvester's c1.works_v1 view (D51)."""
    import psycopg

    with psycopg.connect(conninfo) as conn:
        rows = conn.execute(
            "SELECT work_key, journal_key, doi, publication_year, fulltext_xml_sha256"
            " FROM c1.works_v1 WHERE xml_kind = 'structured' ORDER BY work_key"
        ).fetchall()
    return [CorpusWork(*r) for r in rows]


@dataclass
class Corpus:
    manifest: dict
    passages: list[dict]
    citing_sentences: list[dict]
    citation_links: list[dict]


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load_corpus(build_dir: Path) -> Corpus:
    return Corpus(
        manifest=json.loads((build_dir / "manifest.json").read_text()),
        passages=_jsonl(build_dir / "passages.jsonl"),
        citing_sentences=_jsonl(build_dir / "citing_sentences.jsonl"),
        citation_links=_jsonl(build_dir / "citation_links.jsonl"),
    )


def build_corpus(
    works: Iterable[CorpusWork],
    pool_root: Path,
    index: WorkIndex,
    out: Path,
    build_id: str,
    progress_every: int = 0,
) -> dict:
    from grimoire_contracts.pool import pool_path

    build_dir = out / build_id
    build_dir.mkdir(parents=True, exist_ok=False)  # FileExistsError: never overwrite
    counts = dict.fromkeys(
        (
            "works_considered",
            "works_parsed",
            "works_skipped_no_xml",
            "works_failed",
            "passages",
            "citing_sentences",
            "citation_links",
        ),
        0,
    )
    inputs, failures = [], []
    with (
        (build_dir / "passages.jsonl").open("w") as fp,
        (build_dir / "citing_sentences.jsonl").open("w") as fs,
        (build_dir / "citation_links.jsonl").open("w") as fl,
    ):
        for work in works:
            counts["works_considered"] += 1
            if not work.xml_sha256:
                counts["works_skipped_no_xml"] += 1
                continue
            try:
                article = parse_article(pool_path(pool_root, work.xml_sha256).read_bytes())
            except Exception as e:  # a bad file is counted, never fatal to the build
                counts["works_failed"] += 1
                failures.append({"work_key": work.work_key, "error": f"{type(e).__name__}: {e}"})
                continue
            counts["works_parsed"] += 1
            inputs.append({"work_key": work.work_key, "xml_sha256": work.xml_sha256})
            base = {"work_key": work.work_key, "journal_key": work.journal_key}
            for p in article.passages:
                fp.write(
                    json.dumps(
                        {
                            **base,
                            "passage_id": p.passage_id,
                            "index": p.index,
                            "section_path": list(p.section_path),
                            "text": p.text,
                            "cited_refs": list(p.cited_refs),
                            "xml_sha256": work.xml_sha256,
                        }
                    )
                    + "\n"
                )
                counts["passages"] += 1
            for s in article.citing_sentences:
                fs.write(json.dumps({**base, **asdict(s), "cited_refs": list(s.cited_refs)}) + "\n")
                counts["citing_sentences"] += 1
            for ref in article.references:
                hit = index.resolve(ref)
                fl.write(
                    json.dumps(
                        {
                            **base,
                            "ref_id": ref.ref_id,
                            "target_work_key": hit[0] if hit else None,
                            "rule": hit[1] if hit else None,
                        }
                    )
                    + "\n"
                )
                counts["citation_links"] += 1
            if progress_every and counts["works_parsed"] % progress_every == 0:
                print(f"  {counts['works_parsed']:,} works parsed", flush=True)

    manifest = {
        "build_id": build_id,
        "built_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parser": PARSER,
        "counts": counts,
        "inputs": inputs,
        "failures": failures,
    }
    (build_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest

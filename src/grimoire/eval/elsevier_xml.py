"""Parse Elsevier Article Retrieval XML into what E0 needs.

From one article: title, DOI, abstract, passages (one per paragraph, with
its section path), the sentences that cite something, and the reference list
with its structured fields.

This is an E0 tool. It reads only structured XML, the kind with
`ce:sections`. Raw-body XML yields no passages and waits for the extraction
service (D35). The production extractor will be its own task with its own
artifact versioning (plan R2, Processing pipeline).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from xml.etree import ElementTree as ET

CE = "http://www.elsevier.com/xml/common/dtd"
SB = "http://www.elsevier.com/xml/common/struct-bib/dtd"
DC = "http://purl.org/dc/elements/1.1/"
PRISM = "http://prismstandard.org/namespaces/basic/2.0/"

_WS = re.compile(r"\s+")
# A sentence ends at . ! ? followed by space and an upper-case letter or digit.
# Abbreviations like "et al." or "Fig." are usually followed by lower case or a
# year, so this keeps most citations intact without a full tokenizer.
_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_ABBREV = re.compile(r"(?:\bet al|\bFig|\bEq|\bRef|\bvs|\be\.g|\bi\.e|\bNo|\bVol|\bpp)\.$")


def _q(ns: str, name: str) -> str:
    return f"{{{ns}}}{name}"


def _text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return _WS.sub(" ", "".join(el.itertext())).strip()


@dataclass(frozen=True)
class Passage:
    passage_id: str
    index: int
    section_path: tuple[str, ...]
    text: str
    cited_refs: tuple[str, ...]


@dataclass(frozen=True)
class CitingSentence:
    passage_id: str
    text: str
    cited_refs: tuple[str, ...]


@dataclass(frozen=True)
class Reference:
    ref_id: str
    doi: str | None
    journal: str | None
    volume: str | None
    first_page: str | None
    article_number: str | None
    year: str | None
    title: str | None
    raw_text: str


@dataclass
class Article:
    title: str
    doi: str | None
    abstract: str
    passages: list[Passage] = field(default_factory=list)
    citing_sentences: list[CitingSentence] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)


def _section_heading(sec: ET.Element) -> str:
    label = _text(sec.find(_q(CE, "label")))
    title = _text(sec.find(_q(CE, "section-title")))
    return f"{label} {title}".strip()


def _refids(el: ET.Element) -> list[str]:
    out: list[str] = []
    for x in el.iter():
        if x.tag in (_q(CE, "cross-ref"), _q(CE, "cross-refs")):
            out.extend(x.get("refid", "").split())
    return out


def _split_sentences(text: str) -> list[str]:
    parts = _SENT_END.split(text)
    merged: list[str] = []
    for part in parts:
        if merged and _ABBREV.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return [p.strip() for p in merged if p.strip()]


def _citing_sentences(para: ET.Element, passage_id: str, bib_ids: set[str]) -> list[CitingSentence]:
    """Find which sentences of a paragraph carry which citations.

    Each citation's visible text (e.g. "Doe et al., 2001") is located in the
    paragraph text, and the sentence containing it gets that citation's refids.
    """
    text = _text(para)
    sentences = _split_sentences(text)
    spans, pos = [], 0
    for s in sentences:
        start = text.find(s, pos)
        spans.append((start, start + len(s)))
        pos = start + len(s)
    hits: dict[int, list[str]] = {}
    cursor = 0
    for x in para.iter():
        if x.tag not in (_q(CE, "cross-ref"), _q(CE, "cross-refs")):
            continue
        ids = [r for r in x.get("refid", "").split() if r in bib_ids]
        marker = _text(x)
        if not ids or not marker:
            continue
        at = text.find(marker, cursor)
        if at < 0:
            continue
        cursor = at + len(marker)
        for i, (a, b) in enumerate(spans):
            if a <= at < b:
                hits.setdefault(i, []).extend(r for r in ids if r not in hits.get(i, []))
                break
    return [CitingSentence(passage_id, sentences[i], tuple(ids)) for i, ids in sorted(hits.items())]


def _reference(br: ET.Element) -> Reference:
    def first(tag: str, ns: str = SB, within: ET.Element | None = None) -> str | None:
        root = within if within is not None else br
        el = next(root.iter(_q(ns, tag)), None)
        value = _text(el)
        return value or None

    series = next(br.iter(_q(SB, "series")), None)
    contribution = next(br.iter(_q(SB, "contribution")), None)
    doi = first("doi", CE)
    return Reference(
        ref_id=br.get("id", ""),
        doi=doi.lower() if doi else None,
        journal=first("maintitle", within=series) if series is not None else None,
        volume=first("volume-nr", within=series) if series is not None else None,
        first_page=first("first-page"),
        article_number=first("article-number"),
        year=first("date"),
        title=first("maintitle", within=contribution) if contribution is not None else None,
        raw_text=_text(br),
    )


def parse_article(xml: bytes) -> Article:
    root = ET.fromstring(xml)
    title = _text(next(root.iter(_q(DC, "title")), None))
    doi = _text(next(root.iter(_q(PRISM, "doi")), None)) or None
    abstract_el = next(root.iter(_q(CE, "abstract")), None)
    abstract = (
        " ".join(_text(s) for s in abstract_el.iter(_q(CE, "abstract-sec")))
        if abstract_el is not None
        else ""
    )

    article = Article(title=title, doi=doi.lower() if doi else None, abstract=abstract)
    article.references = [_reference(br) for br in root.iter(_q(CE, "bib-reference"))]
    bib_ids = {r.ref_id for r in article.references}

    sections = next(root.iter(_q(CE, "sections")), None)
    if sections is None:
        return article

    key = (article.doi or title).encode()

    def walk(el: ET.Element, path: tuple[str, ...]) -> None:
        for child in el:
            if child.tag == _q(CE, "section"):
                walk(child, (*path, _section_heading(child)))
            elif child.tag == _q(CE, "para"):
                text = _text(child)
                if not text:
                    continue
                index = len(article.passages)
                pid = hashlib.sha256(key + b"#" + str(index).encode()).hexdigest()[:16]
                refs = tuple(dict.fromkeys(r for r in _refids(child) if r in bib_ids))
                article.passages.append(Passage(pid, index, path, text, refs))
                article.citing_sentences.extend(_citing_sentences(child, pid, bib_ids))

    walk(sections, ())
    return article

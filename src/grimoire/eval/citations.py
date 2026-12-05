"""Link E0 references to the works they cite.

Two rules, in order:

1. DOI, when the reference carries one and it's a known work.
2. Journal + volume + first page (or article number), with the journal name
   normalized from the abbreviations authors use (e.g. "Nucl. Eng. Des.").

On the E0 sample (2,170 structured articles, 58,640 references), these
resolve 15.0% of all references and 95% of those naming one of the three
target journals. Most of the rest cite other journals, books or reports.
Parsing free-text references for a journal, volume and page was measured
and adds only ~0.07% of references (43 of 58,640), so it isn't done.

The index of known works comes from Harvester's `c1.works_v1` view (D51).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from grimoire.eval.elsevier_xml import Reference

# Normalized (lower-case, alphanumerics only) spellings seen in references.
_JOURNAL_ALIASES: dict[str, tuple[str, ...]] = {
    "progress-in-nuclear-energy": (
        "progressinnuclearenergy",
        "progressnuclenergy",
        "prognuclenergy",
        "prognuclenerg",
        "prognuclener",
        "prognuclearenergy",
    ),
    "annals-of-nuclear-energy": (
        "annalsofnuclearenergy",
        "annalsnuclenergy",
        "annnuclenergy",
        "annnuclenerg",
        "annnuclener",
        "annnuclearenergy",
        # former title: Annals of Nuclear Science and Engineering
        "annalsofnuclearscienceandengineering",
        "annnuclscieng",
        "annnuclsci",
    ),
    "nuclear-engineering-and-design": (
        "nuclearengineeringanddesign",
        "nuclearengineeringdesign",
        "nuclengdes",
        "nuclengdesign",
        "nuclengdesi",
        "nuclearengdes",
    ),
}
_ALIAS = {alias: key for key, aliases in _JOURNAL_ALIASES.items() for alias in aliases}
_NONALNUM = re.compile(r"[^a-z0-9]")


def normalize_journal(name: str | None) -> str | None:
    if not name:
        return None
    return _ALIAS.get(_NONALNUM.sub("", name.lower()))


@dataclass
class WorkIndex:
    by_doi: dict[str, str] = field(default_factory=dict)
    by_volume_page: dict[tuple[str, str, str], str] = field(default_factory=dict)

    @classmethod
    def from_rows(
        cls,
        rows: Iterable[tuple[str, str, str | None, str | None, str | None, str | None]],
    ) -> WorkIndex:
        """Rows of (work_key, journal_key, doi, volume, first_page, article_number)."""
        index = cls()
        for work_key, journal_key, doi, volume, first_page, article_number in rows:
            if doi:
                index.by_doi[doi.lower()] = work_key
            if volume:
                for page in {first_page, article_number} - {None, ""}:
                    index.by_volume_page[(journal_key, volume.strip(), page.strip())] = work_key
        return index

    @classmethod
    def from_c1(cls, conninfo: str) -> WorkIndex:
        import psycopg

        with psycopg.connect(conninfo) as conn:
            rows = conn.execute(
                "SELECT work_key, journal_key, doi, volume, first_page, article_number"
                " FROM c1.works_v1"
            ).fetchall()
        return cls.from_rows(rows)

    def resolve(self, ref: Reference) -> tuple[str, str] | None:
        """Return (work_key, rule) for the cited work, or None."""
        if ref.doi and ref.doi.lower() in self.by_doi:
            return (self.by_doi[ref.doi.lower()], "doi")
        journal = normalize_journal(ref.journal)
        page = (ref.first_page or ref.article_number or "").strip()
        if journal and ref.volume and page:
            key = (journal, ref.volume.strip(), page)
            if key in self.by_volume_page:
                return (self.by_volume_page[key], "journal_volume_page")
        return None

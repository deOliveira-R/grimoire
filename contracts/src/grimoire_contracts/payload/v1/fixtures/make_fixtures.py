"""Build the C1 v1 fixtures: synthetic files, payload manifests and expected outcomes.

Everything here is invented (D37: no publisher content in any repo). DOIs use the
10.5555 test prefix; titles, authors and the journal are made up. Re-run after editing
to regenerate; the output is deterministic:

    python contracts/src/grimoire_contracts/payload/v1/fixtures/make_fixtures.py [--check]

--check validates every payload against manifest.schema.json (needs `jsonschema`) and
fails if a payload meant to be valid is not, or one meant to be invalid is.
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = HERE / "files"
SCHEMA = HERE.parent / "manifest.schema.json"
BASE_URL = "https://harvester.example.org/files/"
CREATED = "2026-12-05T12:00:00Z"
JOURNAL = {"container-title": "Journal of Synthetic Reactor Studies", "ISSN": "0000-0019"}
SOURCE = {
    "publisher": "Example Publisher",
    "publisher_key": "example",
    "channel": "tdm-api",
    "license_id": "SITE-TDM-EXAMPLE",
    "harvester_version": "0.1.0",
}


def pdf(text: str) -> bytes:
    body = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
    return (
        "%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        "3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n"
        f"4 0 obj << /Length {len(body)} >> stream\n{body}\nendstream endobj\n"
        "trailer << /Root 1 0 R >>\n%%EOF\n"
    ).encode()


def article_xml(pii: str, doi: str, title: str, structured: bool) -> bytes:
    body = (
        "<ce:sections><ce:section><ce:section-title>Introduction</ce:section-title>"
        f"<ce:para>Synthetic paragraph about {title}.</ce:para></ce:section></ce:sections>"
        if structured
        else f"<originalText><rawtext>{title}. Synthetic scanned-era text, unsectioned.</rawtext></originalText>"
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<full-text-retrieval-response xmlns="http://www.elsevier.com/xml/svapi/article/dtd" '
        'xmlns:ce="http://www.elsevier.com/xml/common/dtd" xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:prism="http://prismstandard.org/namespaces/basic/2.0/">\n'
        f"<coredata><prism:doi>{doi}</prism:doi><pii>{pii}</pii><dc:title>{title}</dc:title></coredata>\n{body}\n"
        "</full-text-retrieval-response>\n"
    ).encode()


def store(data: bytes) -> dict:
    """Write a synthetic file under files/<sha256> and describe it."""
    sha = hashlib.sha256(data).hexdigest()
    FILES.mkdir(exist_ok=True)
    (FILES / sha).write_bytes(data)
    return {"sha256": sha, "size_bytes": len(data)}


def file_entry(data: bytes, role: str, scheme: str, **extra) -> dict:
    meta = store(data)
    media = {
        "fulltext_pdf": "application/pdf",
        "fulltext_xml": "application/xml",
        "supplement": "application/pdf",
    }[role]
    uri = "pool://" + meta["sha256"] if scheme == "pool" else BASE_URL + meta["sha256"]
    return {"role": role, "uri": uri, **meta, "media_type": media, **extra}


def work(
    n: int,
    scheme: str = "pool",
    xml: str = "structured",
    year: int = 2024,
    pages: str | None = None,
    pdf_text: str | None = None,
) -> dict:
    pii = f"S0000001924{n:06d}"
    doi = f"10.5555/jsrs.{year}.{n:06d}"
    title = f"Synthetic study {n} of coolant flow in a model reactor"
    files = [file_entry(pdf(pdf_text or title), "fulltext_pdf", scheme)]
    if xml in ("structured", "raw"):
        files.append(
            file_entry(
                article_xml(pii, doi, title, xml == "structured"),
                "fulltext_xml",
                scheme,
                xml_profile="elsevier-ja",
                structured=xml == "structured",
            )
        )
    metadata = {
        "type": "article-journal",
        "title": title,
        "author": [{"family": "Example", "given": "Ada"}, {"family": "Sample", "given": "Bo"}],
        "issued": {"date-parts": [[year, 3]]},
        **JOURNAL,
        "volume": str(100 + n % 50),
        "page": pages or str(110000 + n),
        "DOI": doi,
    }
    if not pages:
        metadata["number"] = str(110000 + n)
    return {
        "record_id": f"r{n}",
        "kind": "work",
        "identifiers": {"doi": doi, "pii": pii, "issn": JOURNAL["ISSN"]},
        "metadata": metadata,
        "xml_kind": xml,
        "publisher_type": "fla",
        "files": files,
    }


def notice(n: int, kind: str, target_doi: str) -> dict:
    pii = f"S0000001925{n:06d}"
    label = {
        "correction": "Corrigendum",
        "retraction": "Retraction notice",
        "withdrawal": "Withdrawal notice",
    }[kind]
    data = pdf(f"{label} for {target_doi}")
    return {
        "record_id": f"n{n}",
        "kind": kind,
        "identifiers": {"doi": f"10.5555/jsrs.2025.9{n:05d}", "pii": pii, "issn": JOURNAL["ISSN"]},
        "target": {"doi": target_doi},
        "metadata": {
            "type": "article-journal",
            "title": f'{label} to "Synthetic study"',
            "issued": {"date-parts": [[2025, 1]]},
            **JOURNAL,
            "volume": "160",
            "page": "1",
            "DOI": f"10.5555/jsrs.2025.9{n:05d}",
        },
        "publisher_type": {"correction": "err", "retraction": "ret", "withdrawal": "ret"}[kind],
        "files": [file_entry(data, "fulltext_pdf", "pool")],
    }


def payload(pid: str, records: list, **extra) -> dict:
    return {
        "manifest_version": 1,
        "payload_id": pid,
        "created_at": CREATED,
        "source": SOURCE,
        **extra,
        "records": records,
    }


def too_many(record: dict, n: int = 1001) -> dict:
    """The oversize payload: n copies of one record. Built on demand, not stored."""
    return payload("fixture-12", [dict(record, record_id=f"r{i}") for i in range(n)])


def build():
    """(name, manifest, expected) in the order the conformance suite sends them."""
    w1 = work(1)
    out = []
    out.append(
        (
            "01-single-work-pool",
            payload("fixture-01", [w1]),
            {"http": 202, "status": "stored", "records": {"r1": "created"}},
        )
    )
    out.append(
        (
            "02-multi-record-https",
            payload(
                "fixture-02",
                [work(2, "https"), work(3, "https"), work(4, "https", year=2023)],
                callback_url="https://harvester.example.org/api/callbacks/grimoire",
            ),
            {
                "http": 202,
                "status": "stored",
                "records": {"r2": "created", "r3": "created", "r4": "created"},
            },
        )
    )
    out.append(
        (
            "03-raw-body-xml",
            payload("fixture-03", [work(5, xml="raw", year=1987, pages="211-219")]),
            {"http": 202, "status": "stored", "records": {"r5": "created"}},
        )
    )
    out.append(
        (
            "04-pdf-only",
            payload("fixture-04", [work(6, xml="none", year=1972, pages="33-41")]),
            {"http": 202, "status": "stored", "records": {"r6": "created"}},
        )
    )
    dup = json.loads(json.dumps(w1))
    out.append(
        (
            "05-duplicate",
            payload("fixture-05", [dup]),
            {
                "http": 202,
                "status": "stored",
                "records": {"r1": "duplicate"},
                "after": ["01-single-work-pool"],
                "note": "Same files as fixture 01; no second pool ref (D53).",
            },
        )
    )
    v2 = work(1, pdf_text="Synthetic study 1, corrected typesetting")
    v2["files"] = v2["files"][:1]
    out.append(
        (
            "06-new-version",
            payload("fixture-06", [v2]),
            {
                "http": 202,
                "status": "stored",
                "records": {"r1": "new_version"},
                "after": ["01-single-work-pool"],
                "note": "Same identifiers as fixture 01, new PDF bytes only. Versions are per role: "
                "the item keeps 01's XML and gains a second PDF version; the old PDF stays stored.",
            },
        )
    )
    out.append(
        (
            "07-correction",
            payload("fixture-07", [notice(1, "correction", w1["identifiers"]["doi"])]),
            {
                "http": 202,
                "status": "stored",
                "records": {"n1": "attached"},
                "after": ["01-single-work-pool"],
                "note": "Notice attaches to the target work.",
            },
        )
    )
    out.append(
        (
            "08-retraction",
            payload("fixture-08", [notice(2, "retraction", "10.5555/jsrs.2024.000002")]),
            {
                "http": 202,
                "status": "stored",
                "records": {"n2": "attached"},
                "after": ["02-multi-record-https"],
                "note": "Target r2 is flagged retracted.",
            },
        )
    )
    out.append(
        (
            "09-notice-target-unknown",
            payload("fixture-09", [notice(3, "correction", "10.5555/jsrs.1999.999999")]),
            {
                "http": 202,
                "status": "rejected",
                "records": {"n3": ["rejected", "notice_target_unknown"]},
            },
        )
    )
    bad = work(7, "https")
    good = work(8, "https")
    bad["files"][0] = dict(bad["files"][0], sha256="0" * 64)
    out.append(
        (
            "10-hash-mismatch",
            payload("fixture-10", [bad, good]),
            {
                "http": 202,
                "status": "partially_stored",
                "records": {"r7": ["rejected", "hash_mismatch"], "r8": "created"},
                "note": "r7's declared sha256 is wrong; the served bytes are fine. The rest of the payload continues.",
            },
        )
    )
    unknown = payload("fixture-11", [work(9)])
    unknown["records"][0]["embargo_until"] = "2027-01-01"
    out.append(
        (
            "11-unknown-field",
            unknown,
            {"http": 422, "error": "manifest_invalid", "schema_valid": False},
        )
    )
    out.append(
        (
            "12-too-many-records",
            too_many(work(10)),
            {
                "http": 413,
                "error": "payload_too_large",
                "schema_valid": False,
                "generated": True,
                "note": "Not stored (1.4 MB): build it with too_many(). 1,001 records; the limit is "
                "1,000. Grimoire checks size before the schema; maxItems is Harvester's pre-send check.",
            },
        )
    )
    no_id = payload("fixture-13", [work(11)])
    no_id["records"][0]["identifiers"] = {"issn": JOURNAL["ISSN"]}
    out.append(
        (
            "13-identifier-missing",
            no_id,
            {
                "http": 422,
                "error": "manifest_invalid",
                "schema_valid": False,
                "note": "Only an ISSN: no identifier of the work.",
            },
        )
    )
    no_licence = payload("fixture-14", [work(12)])
    no_licence["source"] = {k: v for k, v in SOURCE.items() if k != "license_id"}
    out.append(
        (
            "14-licence-absent",
            no_licence,
            {
                "http": 202,
                "status": "stored",
                "records": {"r12": "created"},
                "note": "Channel tdm-api without source.license_id: stored, and flagged "
                "metadata-incomplete on Grimoire's side (D56). A licence never gates content.",
            },
        )
    )
    return out


def main() -> int:
    check = "--check" in sys.argv
    for old in HERE.glob("[0-9][0-9]-*.json"):
        old.unlink()
    for old in FILES.glob("*"):
        old.unlink()
    expected = {}
    built = build()
    for name, manifest, exp in built:
        exp.setdefault("schema_valid", True)
        if not exp.get("generated"):
            (HERE / (f"{name}.json")).write_text(
                json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
            )
        expected[name] = exp
    (HERE / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")
    print(f"Wrote {len(built)} payloads and {len(list(FILES.iterdir()))} files.")
    if not check:
        return 0
    import jsonschema

    validator = jsonschema.Draft202012Validator(
        json.loads(SCHEMA.read_text()), format_checker=jsonschema.FormatChecker()
    )
    failures = 0
    for name, manifest, exp in built:
        errors = list(validator.iter_errors(manifest))
        if bool(errors) == exp["schema_valid"]:
            failures += 1
            print(
                "FAIL {}: expected {}, got {}".format(
                    name,
                    "valid" if exp["schema_valid"] else "invalid",
                    errors[0].message if errors else "valid",
                )
            )
        else:
            print(
                "ok   {}{}".format(
                    name, "" if exp["schema_valid"] else f" (rejected: {errors[0].message[:80]})"
                )
            )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

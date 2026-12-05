# C1 v1 fixtures

Synthetic payloads for contract C1 (R1). Every file, title, author and identifier is invented
(D37: no publisher content in any repo); DOIs use the `10.5555` test prefix.

- `NN-*.json`: one manifest each, sent in numeric order by the conformance suite.
- `expected.json`: per fixture, the HTTP answer to `POST /payloads`, the terminal payload
  status and each record's outcome (or `[outcome, error code]`). `after` names fixtures that
  must have been stored first; `generated: true` means the manifest is built by
  `make_fixtures.too_many()` rather than stored (fixture 12 would be 1.4 MB).
- `files/<sha256>`: the bytes behind every file entry. A mock Harvester serves them at
  `https://harvester.example.org/files/<sha256>` and a mock pool at `{root}/{ab}/{cd}/<sha256>`.
- `make_fixtures.py`: regenerates all of the above deterministically; `--check` validates each
  manifest against `../manifest.schema.json` and checks valid and invalid ones come out as intended.

| Fixture | Covers |
| --- | --- |
| 01 single work, `pool://` | the common case inside an enclave (D53): structured XML + PDF |
| 02 three works, `https://`, callback | split deployments; `callback_url` |
| 03 raw-body XML | `xml_kind: raw`, `structured: false`, pages instead of an article number |
| 04 PDF only | `xml_kind: none` |
| 05 duplicate | 01 again: `duplicate`, no second pool ref |
| 06 new version | 01's identifiers with a new PDF: `new_version` |
| 07 correction, 08 retraction | notices with `target`, attaching to 01 and 02 |
| 09 unknown notice target | `rejected` / `notice_target_unknown` |
| 10 hash mismatch | one bad record, one good: `partially_stored` |
| 11 unknown field | `422 manifest_invalid` (v1 is closed: `additionalProperties: false`) |
| 12 too many records | `422`, 1,001 records |
| 13 no work identifier | `422`, only an ISSN |

## Rules the schema can't express

Grimoire enforces these and answers `422 manifest_invalid`:

- `record_id` is unique within a payload.
- The manifest JSON is at most 5 MB.
- For a `pool://` URI, the hash in the URI equals `sha256`.

Grimoire enforces these while fetching, per record:

- `size_bytes` and `sha256` match the bytes (`size_mismatch`, `hash_mismatch`).
- `media_type` matches the content (`unsupported_media_type`).

## Choices in this draft, for review

1. **Closed objects.** Unknown fields are rejected everywhere except inside `metadata`, where
   any CSL variable is allowed. R1 says "Grimoire rejects unknown required fields"; a closed
   schema is the strict reading. New optional fields arrive as a schema minor version that
   both sides adopt.
2. **`xml_kind` adds `none`** (D50): the publisher had no XML. R1's list lacks it.
3. **`publisher_type`** carries the publisher's own type code (Elsevier `fla`, `err`, `ret`, …)
   beside the normalised CSL `type`, for audit.
4. **Article numbers.** In CSL `page` when there are no pages, and also in `number`, so
   citation linking matches "vol. 143, 107455" either way.
5. **`identifiers.issn` and `eid`** are allowed but do not count as identifiers of the work.
6. **Notices** need `target`, and need no XML. A notice's own file is its PDF.
7. **`license_id`** is optional on `source`. Should it be required for `tdm-api`?
8. **`callback_url`** must be `https://`.

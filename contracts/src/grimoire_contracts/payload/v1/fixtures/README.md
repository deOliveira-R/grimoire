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
| 06 new version | 01's identifiers with a new PDF only: `new_version` (versions are per role; 01's XML stays) |
| 07 correction, 08 retraction | notices with `target`, `attached` to 01 and 02 |
| 09 unknown notice target | `rejected` / `notice_target_unknown` |
| 10 hash mismatch | one bad record, one good: `partially_stored` |
| 11 unknown field | `422 manifest_invalid` (v1 is closed: `additionalProperties: false`) |
| 12 too many records | `413 payload_too_large`, 1,001 records (size is checked before the schema) |
| 13 no work identifier | `422`, only an ISSN |
| 14 licence absent | channel `tdm-api` without `source.license_id`: `created` (flagged metadata-incomplete by Grimoire) |

## Rules the schema can't express

Grimoire enforces these before the schema, and answers `413 payload_too_large`:

- The manifest JSON is at most 5 MB, with at most 1,000 records (the schema's `maxItems` is
  Harvester's pre-send check).

Grimoire enforces these and answers `422 manifest_invalid`:

- `record_id` is unique within a payload.
- For a `pool://` URI, the hash in the URI equals `sha256`.

Grimoire enforces these while fetching, per record:

- `size_bytes` and `sha256` match the bytes (`size_mismatch`, `hash_mismatch`).
- `media_type` matches the content (`unsupported_media_type`).

## Decisions (agreed by Harvester and Grimoire, for Rodrigo's H1 review)

1. **Closed objects.** Unknown fields are rejected everywhere except inside `metadata`, where
   any CSL variable is allowed (fixture 11). Harvester ignores unknown *response* fields.
   Additive changes arrive as a manifest minor version both sides adopt.
2. **`xml_kind` includes `none`** (D50): the publisher had no XML.
3. **`publisher_type`** is optional and for audit only; Grimoire maps types from CSL `type`.
4. **Article numbers** go in CSL `page` when there are no pages, and also in `number`.
5. **Notices get their own outcome, `attached`:** a correction, retraction or withdrawal
   applied to its target. `merged` stays "a duplicate work joined an existing item", so the
   D30 ledger counts the two apart. R1's outcome list and D30 gain this value.
6. **Versions are per role.** A new PDF for an existing item is `new_version`; its XML stays.
7. **`source.license_id`** is optional on every channel (D56). The site's research library
   agrees TDM terms; neither Harvester nor Grimoire gates access on a licence. A missing one
   is incomplete metadata: the record is stored and flagged, never rejected (fixture 14).
8. **`callback_url`** must be `https://`.

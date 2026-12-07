"""Contract C1, the Payload API: Harvester -> Grimoire.

The files in `v1/` are the contract itself: `openapi.yaml`, `manifest.schema.json`
and `fixtures/`. This module exposes them, plus the enum values both sides use.
The enum values come from `v1/enums.json`, generated from `openapi.yaml`.
"""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from pathlib import Path

V1 = Path(str(files("grimoire_contracts") / "payload" / "v1"))
SCHEMA_PATH = V1 / "manifest.schema.json"
OPENAPI_PATH = V1 / "openapi.yaml"
FIXTURES_DIR = V1 / "fixtures"

MAX_RECORDS = 1000
MAX_MANIFEST_BYTES = 5 * 1024 * 1024


@cache
def manifest_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())


@cache
def _enums() -> dict:
    # Generated from openapi.yaml into enums.json, so this package needs no YAML
    # dependency. tests/test_package.py fails if the two ever disagree.
    return json.loads((V1 / "enums.json").read_text())


PAYLOAD_STATUSES: tuple[str, ...] = tuple(_enums()["PayloadStatus"])
TERMINAL_STATUSES = ("stored", "partially_stored", "rejected")
RECORD_OUTCOMES: tuple[str, ...] = tuple(_enums()["RecordOutcome"])
ERROR_CODES: tuple[str, ...] = tuple(_enums()["ErrorCode"])


class ManifestInvalid(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors[:5]))
        self.errors = errors


class PayloadTooLarge(Exception):
    pass


def check_size(manifest: dict, raw_bytes: int | None = None) -> None:
    """The size limits, which come before schema validation (D55)."""
    records = manifest.get("records")
    if isinstance(records, list) and len(records) > MAX_RECORDS:
        raise PayloadTooLarge(f"{len(records)} records; the limit is {MAX_RECORDS}")
    if raw_bytes is not None and raw_bytes > MAX_MANIFEST_BYTES:
        raise PayloadTooLarge(f"{raw_bytes} bytes; the limit is {MAX_MANIFEST_BYTES}")


def validate_manifest(manifest: dict, raw_bytes: int | None = None) -> None:
    """Raise PayloadTooLarge, then ManifestInvalid, in that order (D55)."""
    from jsonschema import Draft202012Validator

    check_size(manifest, raw_bytes)
    validator = Draft202012Validator(manifest_schema())
    errors = sorted(validator.iter_errors(manifest), key=lambda e: list(e.absolute_path))
    if errors:
        raise ManifestInvalid(
            [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in errors]
        )


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / f"{name}.json").read_text())


def load_expected() -> dict:
    return json.loads((FIXTURES_DIR / "expected.json").read_text())

"""grimoire-contracts' own tests: the package's API, kept honest against the spec."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import pytest
from grimoire_contracts import payload, pool

PACKAGE = Path(payload.__file__).resolve().parent.parent


def test_enums_json_matches_openapi():
    """enums.json is generated from openapi.yaml; regenerate it if this fails."""
    yaml = pytest.importorskip("yaml")
    api = yaml.safe_load(payload.OPENAPI_PATH.read_text())["components"]["schemas"]
    assert tuple(api["PayloadStatus"]["enum"]) == payload.PAYLOAD_STATUSES
    assert tuple(api["RecordOutcome"]["enum"]) == payload.RECORD_OUTCOMES
    assert tuple(api["ErrorCode"]["enum"]) == payload.ERROR_CODES


def test_enums_are_plain_codes():
    for value in (*payload.PAYLOAD_STATUSES, *payload.RECORD_OUTCOMES, *payload.ERROR_CODES):
        assert value.replace("_", "").isalpha() and value == value.lower(), value
    assert set(payload.TERMINAL_STATUSES) <= set(payload.PAYLOAD_STATUSES)
    assert "attached" in payload.RECORD_OUTCOMES


def test_package_never_imports_grimoire():
    """Harvester depends on this package alone (D33). It must not pull in Grimoire."""
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for name in names:
                assert name.split(".")[0] != "grimoire", f"{path.name} imports {name}"


def test_pool_path_is_v1_cas_layout(tmp_path):
    sha = "ab" + "cd" + "0" * 60
    assert pool.pool_path(tmp_path, sha) == tmp_path / "ab" / "cd" / sha


@pytest.mark.parametrize("bad", ["ABCD" + "0" * 60, "abc", "../" + "0" * 61, ""])
def test_pool_path_rejects_non_hashes(tmp_path, bad):
    with pytest.raises(pool.PoolError):
        pool.pool_path(tmp_path, bad)


def test_write_bytes_is_atomic_and_idempotent(tmp_path):
    sha, path = pool.write_bytes(tmp_path, b"hello pool")
    assert sha == hashlib.sha256(b"hello pool").hexdigest()
    assert path.read_bytes() == b"hello pool"
    assert pool.write_bytes(tmp_path, b"hello pool") == (sha, path)
    assert list((tmp_path / "tmp").iterdir()) == []


def test_verify_catches_size_and_hash(tmp_path):
    sha, path = pool.write_bytes(tmp_path, b"twelve bytes")
    assert pool.verify(tmp_path, sha, 12) == path
    with pytest.raises(pool.PoolError, match="size"):
        pool.verify(tmp_path, sha, 13)
    path.chmod(0o644)
    path.write_bytes(b"tampered ...")
    with pytest.raises(pool.PoolError, match="hash"):
        pool.verify(tmp_path, sha)
    with pytest.raises(pool.PoolError, match="not in pool"):
        pool.verify(tmp_path, "0" * 64)


def test_every_fixture_validates_as_expected():
    expected = payload.load_expected()
    for name, exp in expected.items():
        if exp.get("generated"):
            continue
        manifest = payload.load_fixture(name)
        if exp["schema_valid"]:
            payload.validate_manifest(manifest)
        else:
            with pytest.raises((payload.ManifestInvalid, payload.PayloadTooLarge)):
                payload.validate_manifest(manifest)


def test_size_limit_comes_before_schema():
    """D55: 1,001 records are 413 even if a record is also schema-invalid."""
    record = payload.load_fixture("01-single-work-pool")["records"][0]
    broken = dict(record, kind="not-a-kind")
    manifest = {"records": [broken] * (payload.MAX_RECORDS + 1)}
    with pytest.raises(payload.PayloadTooLarge):
        payload.validate_manifest(manifest)


def test_byte_limit():
    with pytest.raises(payload.PayloadTooLarge):
        payload.check_size({"records": []}, raw_bytes=payload.MAX_MANIFEST_BYTES + 1)


def test_fixture_files_are_named_by_their_hash():
    for f in (payload.FIXTURES_DIR / "files").iterdir():
        assert hashlib.sha256(f.read_bytes()).hexdigest() == f.name

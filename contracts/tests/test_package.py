"""grimoire-contracts' own tests: the package's API, kept honest against the spec."""

from __future__ import annotations

import ast
import hashlib
import os
import stat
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
    stored = pool.write_bytes(tmp_path, b"hello pool")
    assert stored.sha256 == hashlib.sha256(b"hello pool").hexdigest()
    assert stored.size_bytes == len(b"hello pool")
    assert stored.path.read_bytes() == b"hello pool"
    assert pool.write_bytes(tmp_path, b"hello pool") == stored
    assert list((tmp_path / "tmp").iterdir()) == []


def test_files_are_read_only_and_dirs_setgid(tmp_path):
    """D52: 0444 files, setgid 2775 directories, regardless of the umask."""
    old = os.umask(0o077)
    try:
        stored = pool.write_bytes(tmp_path, b"modes")
    finally:
        os.umask(old)
    assert stat.S_IMODE(stored.path.stat().st_mode) == 0o444
    for d in (stored.path.parent, stored.path.parent.parent, tmp_path / "tmp"):
        assert stat.S_IMODE(d.stat().st_mode) == 0o2775, d


def test_hash_is_of_the_bytes_on_disk(tmp_path, monkeypatch):
    """The name comes from what reached the disk, not from the bytes in memory."""
    real_open = Path.open

    def corrupting_open(self, mode="r", *a, **kw):
        fh = real_open(self, mode, *a, **kw)
        if "w" in mode and self.parent.name == "tmp":
            write = fh.write
            fh.write = lambda data: write(bytes(data).replace(b"good", b"evil"))
        return fh

    monkeypatch.setattr(Path, "open", corrupting_open)
    stored = pool.write_bytes(tmp_path, b"good bytes")
    assert stored.sha256 == hashlib.sha256(b"evil bytes").hexdigest()
    assert stored.path.read_bytes() == b"evil bytes"


def test_failed_write_leaves_no_temporary_file(tmp_path):
    def boom(fh):
        fh.write(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        pool._write(tmp_path, boom)
    assert list((tmp_path / "tmp").iterdir()) == []


def test_copy_in_streams_a_file_and_leaves_the_source(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"x" * (3 * 1024 * 1024 + 7))  # several read blocks
    stored = pool.copy_in(tmp_path / "pool", src)
    assert stored.sha256 == hashlib.sha256(src.read_bytes()).hexdigest()
    assert src.exists()
    assert stored == pool.write_bytes(tmp_path / "pool", src.read_bytes())


def test_verify_catches_size_and_hash(tmp_path):
    stored = pool.write_bytes(tmp_path, b"twelve bytes")
    assert pool.verify(tmp_path, stored.sha256, 12) == stored.path
    with pytest.raises(pool.PoolError, match="size"):
        pool.verify(tmp_path, stored.sha256, 13)
    stored.path.chmod(0o644)
    stored.path.write_bytes(b"tampered ...")
    with pytest.raises(pool.PoolError, match="hash"):
        pool.verify(tmp_path, stored.sha256)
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

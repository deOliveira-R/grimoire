"""The shared content-addressed pool (D52): its path rule and write rule.

Both Grimoire and Harvester write into one pool per enclave. Everyone who
computes a path or writes a file uses these functions, so the layout and the
write rule can't drift between the two codebases.

Layout: `{root}/{ab}/{cd}/{sha256}`, the same as Grimoire v1's CAS.

Write rule:
1. Write to `{root}/tmp/<uuid>` and fsync the file.
2. Hash the bytes **on disk**, not the bytes in memory.
3. If the target exists, its bytes are identical by definition: drop the
   temporary file. Otherwise set the file read-only (0444), rename it into
   place (atomic on one filesystem), and fsync the directory so the rename
   itself survives a power failure.
Directories are created setgid 2775, so files keep the pool's group when
Grimoire and Harvester run as separate service users.

Nothing here deletes a pool file: that is the GC worker's job (D52).
"""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

DIR_MODE = 0o2775  # setgid: service users share the pool's group
FILE_MODE = 0o444  # content-addressed files never change
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_BLOCK = 1 << 20


class PoolError(Exception):
    """A pool rule was violated (bad hash, or bytes that don't match their name)."""


@dataclass(frozen=True)
class StoredFile:
    sha256: str
    size_bytes: int
    path: Path


def pool_path(root: Path | str, sha256: str) -> Path:
    if not _SHA256.match(sha256):
        raise PoolError(f"not a lowercase sha256 hex digest: {sha256!r}")
    return Path(root) / sha256[:2] / sha256[2:4] / sha256


def sha256_of(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def _makedirs(path: Path) -> None:
    """Create missing directories with the setgid pool mode (not the umask's)."""
    missing = []
    while not path.exists():
        missing.append(path)
        path = path.parent
    for directory in reversed(missing):
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        directory.chmod(DIR_MODE)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _tmp_path(root: Path) -> Path:
    tmp_dir = root / "tmp"
    _makedirs(tmp_dir)
    return tmp_dir / uuid.uuid4().hex


def _place(root: Path, tmp: Path) -> StoredFile:
    """Hash a finished, fsynced temporary file and move it to its content address."""
    sha = sha256_of(tmp)  # what reached the disk, not what we meant to write
    size = tmp.stat().st_size
    target = pool_path(root, sha)
    if target.exists():
        tmp.unlink()
    else:
        _makedirs(target.parent)
        tmp.chmod(FILE_MODE)
        tmp.rename(target)
        _fsync_dir(target.parent)
    return StoredFile(sha, size, target)


def _write(root: Path, fill) -> StoredFile:
    tmp = _tmp_path(root)
    try:
        with tmp.open("wb") as fh:
            fill(fh)
            fh.flush()
            os.fsync(fh.fileno())
        return _place(root, tmp)
    finally:
        tmp.unlink(missing_ok=True)  # no-op once placed or dropped; cleans up on error


def write_bytes(root: Path | str, data: bytes) -> StoredFile:
    """Store bytes in the pool. Idempotent: the same bytes give the same file."""
    return _write(Path(root), lambda fh: fh.write(data))


def copy_in(root: Path | str, source: Path | str) -> StoredFile:
    """Copy a file already on disk into the pool, in blocks. The source is left alone."""

    def fill(fh):
        with Path(source).open("rb") as src:
            for block in iter(lambda: src.read(_BLOCK), b""):
                fh.write(block)

    return _write(Path(root), fill)


def verify(root: Path | str, sha256: str, size_bytes: int | None = None) -> Path:
    """Check a pool file exists with the right size and hash. Returns its path."""
    path = pool_path(root, sha256)
    if not path.is_file():
        raise PoolError(f"not in pool: {sha256}")
    if size_bytes is not None and path.stat().st_size != size_bytes:
        raise PoolError(f"size mismatch for {sha256}: {path.stat().st_size} != {size_bytes}")
    if sha256_of(path) != sha256:
        raise PoolError(f"hash mismatch for {sha256}")
    return path

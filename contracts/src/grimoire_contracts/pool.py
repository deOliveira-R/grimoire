"""The shared content-addressed pool (D52): its path rule and write rule.

Both Grimoire and Harvester write into one pool per enclave. Everyone who
computes a path or writes a file uses these two functions, so the layout
can't drift between the two codebases.

Layout: `{root}/{ab}/{cd}/{sha256}`, the same as Grimoire v1's CAS.
Write rule: write to `{root}/tmp/<uuid>`, fsync, hash, then rename into
place. Rename is atomic on one filesystem, and if the target already exists
its bytes are identical by definition, so a second writer of the same file
is harmless.
"""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from pathlib import Path

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class PoolError(Exception):
    """A pool rule was violated (bad hash, or bytes that don't match their name)."""


def pool_path(root: Path | str, sha256: str) -> Path:
    if not _SHA256.match(sha256):
        raise PoolError(f"not a lowercase sha256 hex digest: {sha256!r}")
    return Path(root) / sha256[:2] / sha256[2:4] / sha256


def write_bytes(root: Path | str, data: bytes) -> tuple[str, Path]:
    """Store bytes in the pool. Returns (sha256, path). Idempotent."""
    root = Path(root)
    sha = hashlib.sha256(data).hexdigest()
    dest = pool_path(root, sha)
    if dest.exists():
        return sha, dest
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / str(uuid.uuid4())
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return sha, dest


def verify(root: Path | str, sha256: str, size_bytes: int | None = None) -> Path:
    """Check a pool file exists with the right hash (and size). Returns its path."""
    path = pool_path(root, sha256)
    if not path.is_file():
        raise PoolError(f"not in pool: {sha256}")
    data = path.read_bytes()
    if size_bytes is not None and len(data) != size_bytes:
        raise PoolError(f"size mismatch for {sha256}: {len(data)} != {size_bytes}")
    if hashlib.sha256(data).hexdigest() != sha256:
        raise PoolError(f"hash mismatch for {sha256}")
    return path

"""C1 conformance suite: runs the v1 fixtures against a real Payload API.

    pytest contracts/payload/v1/conformance/ \
        --target https://grimoire.example.org/api/ingest/v1 --token "$C1_TOKEN" \
        --pool-root /path/to/the/targets/pool \
        [--files-base https://harvester.example.org/files/]

Run it against a **fresh** Grimoire: fixtures 05-08 build on earlier ones (see each
fixture's `after` in expected.json), so the suite sends them in numeric order to one
instance. Without --target every test is skipped, so a plain `pytest` stays green.

Files:
- `pool://` fixtures (most of them) need the target's pool to hold fixtures/files/*.
  With --pool-root, the suite copies them in using the D52 layout and write rule
  ({root}/{ab}/{cd}/{sha256}, written via {root}/tmp, then renamed) before the first
  test, and refuses to start if a file already there has different bytes.
- `https://` fixtures need the target to fetch from --files-base, which must serve
  fixtures/files/<sha256> (the mock file server does that in CI). Without it, those
  fixtures are skipped.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

import pytest

V1 = Path(__file__).resolve().parent.parent
FIXTURES = V1 / "fixtures"
FILES = FIXTURES / "files"
FIXTURE_FILES_BASE = "https://harvester.example.org/files/"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("c1 conformance")
    group.addoption("--target", default=None, help="Base URL of the Payload API under test.")
    group.addoption("--token", default=None, help="Bearer token for the target.")
    group.addoption(
        "--pool-root", default=None, help="The target's pool root; fixture files are seeded here."
    )
    group.addoption(
        "--files-base",
        default=None,
        help="Base URL serving fixtures/files/<sha256>, for the https:// fixtures.",
    )
    group.addoption(
        "--poll-timeout", type=float, default=120.0, help="Seconds to wait for a terminal status."
    )


@pytest.fixture(scope="session")
def target(request: pytest.FixtureRequest) -> str:
    url = request.config.getoption("--target")
    if not url:
        pytest.skip("no --target given: conformance suite not run")
    return url.rstrip("/")


def pool_path(root: Path, sha256: str) -> Path:
    """D52 layout. Same rule as Grimoire's CAS.path_for_hash."""
    return root / sha256[:2] / sha256[2:4] / sha256


def seed_pool(root: Path) -> int:
    """Copy fixture files into a pool with the D52 write rule. Returns files written."""
    written = 0
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(FILES.iterdir()):
        sha = src.name
        data = src.read_bytes()
        dest = pool_path(root, sha)
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
                raise RuntimeError(f"pool file {dest} exists with different bytes")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / str(uuid.uuid4())
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(dest)
        written += 1
    return written


@pytest.fixture(scope="session")
def pool_root(request: pytest.FixtureRequest, target: str) -> Path | None:
    root = request.config.getoption("--pool-root")
    if not root:
        return None
    root = Path(root)
    seed_pool(root)
    return root


@pytest.fixture(scope="session")
def files_base(request: pytest.FixtureRequest) -> str | None:
    base = request.config.getoption("--files-base")
    return base.rstrip("/") + "/" if base else None


@pytest.fixture(scope="session")
def client(target: str, request: pytest.FixtureRequest):
    import httpx

    headers = {}
    token = request.config.getoption("--token")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with httpx.Client(base_url=target, headers=headers, timeout=30.0) as c:
        yield c


@pytest.fixture(scope="session")
def poll_timeout(request: pytest.FixtureRequest) -> float:
    return request.config.getoption("--poll-timeout")


def load_expected() -> dict:
    return json.loads((FIXTURES / "expected.json").read_text())


def load_manifest(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def schemes(manifest: dict) -> set[str]:
    return {
        f["uri"].split("://", 1)[0] for r in manifest.get("records", []) for f in r.get("files", [])
    }


def rebase_https(manifest: dict, files_base: str) -> dict:
    """Point the fixture's https:// file URIs at the server given by --files-base."""
    out = json.loads(json.dumps(manifest))
    for r in out.get("records", []):
        for f in r.get("files", []):
            if f["uri"].startswith(FIXTURE_FILES_BASE):
                f["uri"] = files_base + f["uri"][len(FIXTURE_FILES_BASE) :]
    return out

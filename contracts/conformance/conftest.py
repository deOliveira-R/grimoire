"""C1 conformance suite: runs the v1 fixtures against a real Payload API.

    pytest contracts/conformance/ \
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
from pathlib import Path

import pytest
from grimoire_contracts.payload import FIXTURES_DIR, load_fixture
from grimoire_contracts.payload import load_expected as load_expected  # re-exported for the tests
from grimoire_contracts.pool import pool_path, write_bytes

FILES = FIXTURES_DIR / "files"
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


def seed_pool(root: Path) -> int:
    """Copy fixture files into a pool with the D52 write rule. Returns files written."""
    written = 0
    for src in sorted(FILES.iterdir()):
        dest = pool_path(root, src.name)
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != src.name:
                raise RuntimeError(f"pool file {dest} exists with different bytes")
            continue
        write_bytes(root, src.read_bytes())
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


def load_manifest(name: str) -> dict:
    return load_fixture(name)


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

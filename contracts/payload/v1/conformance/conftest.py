"""C1 conformance suite: runs the v1 fixtures against a real Payload API.

    pytest contracts/payload/v1/conformance/ --target https://grimoire.example.org/api/ingest/v1 \
        --token "$C1_TOKEN" [--files-base https://harvester.example.org/files/]

Run it against a **fresh** Grimoire: fixtures 05-08 build on earlier ones (see each
fixture's `after` in expected.json), so the suite sends them in numeric order to one
instance. Without --target every test is skipped, so a plain `pytest` stays green.

The suite serves nothing itself. For `https://` fixtures, the target must be able to
fetch the files from --files-base; the mock file server does that in CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

V1 = Path(__file__).resolve().parent.parent
FIXTURES = V1 / "fixtures"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("c1 conformance")
    group.addoption("--target", default=None, help="Base URL of the Payload API under test.")
    group.addoption("--token", default=None, help="Bearer token for the target.")
    group.addoption(
        "--poll-timeout", type=float, default=120.0, help="Seconds to wait for a terminal status."
    )


@pytest.fixture(scope="session")
def target(request: pytest.FixtureRequest) -> str:
    url = request.config.getoption("--target")
    if not url:
        pytest.skip("no --target given: conformance suite not run")
    return url.rstrip("/")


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

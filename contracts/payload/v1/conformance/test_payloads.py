"""Each fixture's expected HTTP answer, terminal status and record outcomes (expected.json).

Skeleton for H1: covers announce, poll, idempotent re-send and conflict. Retry, listing
and callbacks are added in H2 alongside the mocks.
"""

from __future__ import annotations

import copy
import time

import pytest

from .conftest import load_expected, load_manifest

EXPECTED = load_expected()
TERMINAL = {"stored", "partially_stored", "rejected"}
# Stored fixtures only. Generated ones (e.g. 12, 1,001 records) are built by
# make_fixtures.py and covered by its --check, not sent over the wire here.
ORDERED = sorted(name for name, exp in EXPECTED.items() if not exp.get("generated"))


def _outcome(expected: object) -> tuple[str, str | None]:
    """expected.json gives an outcome, or [outcome, error code]."""
    if isinstance(expected, list):
        return expected[0], expected[1]
    return str(expected), None


def _wait_terminal(client, payload_id: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        body = client.get(f"/payloads/{payload_id}").json()
        if body["status"] in TERMINAL:
            return body
        if time.monotonic() > deadline:
            pytest.fail(f"{payload_id} still {body['status']} after {timeout:.0f}s")
        time.sleep(1.0)


@pytest.mark.parametrize("name", ORDERED)
def test_fixture(name: str, client, poll_timeout: float) -> None:
    exp = EXPECTED[name]
    manifest = load_manifest(name)
    resp = client.post("/payloads", json=manifest)
    assert resp.status_code == exp["http"], resp.text

    if exp["http"] >= 400:
        assert resp.json()["error"]["code"] == exp["error"]
        return

    payload_id = manifest["payload_id"]
    body = _wait_terminal(client, payload_id, poll_timeout)
    assert body["status"] == exp["status"]
    got = {r["record_id"]: r for r in body["records"]}
    assert set(got) == set(exp["records"])
    for record_id, want in exp["records"].items():
        outcome, code = _outcome(want)
        assert got[record_id]["outcome"] == outcome, record_id
        if code:
            assert got[record_id]["error"]["code"] == code, record_id
        else:
            assert "item_id" in got[record_id], record_id


@pytest.mark.parametrize("name", [n for n in ORDERED if EXPECTED[n]["http"] == 202])
def test_resend_identical_is_idempotent(name: str, client, poll_timeout: float) -> None:
    """Re-sending an identical manifest returns 200 and the original status (R1)."""
    manifest = load_manifest(name)
    before = _wait_terminal(client, manifest["payload_id"], poll_timeout)
    resp = client.post("/payloads", json=manifest)
    assert resp.status_code == 200, resp.text
    after = client.get(f"/payloads/{manifest['payload_id']}").json()
    assert after["records"] == before["records"]


def test_same_id_different_manifest_conflicts(client) -> None:
    manifest = copy.deepcopy(load_manifest(ORDERED[0]))
    manifest["created_at"] = "2000-01-01T00:00:00Z"
    resp = client.post("/payloads", json=manifest)
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "payload_conflict"


def test_unknown_payload_is_404(client) -> None:
    resp = client.get("/payloads/does-not-exist-c1-conformance")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"

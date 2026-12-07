"""Each fixture's expected HTTP answer, terminal status and record outcomes (expected.json).

Covers announce, poll, idempotent re-send, conflict, 404 and the size limit. Retry,
listing and callbacks are added in H2 alongside the mocks.
"""

from __future__ import annotations

import copy
import time

import pytest

from .conftest import load_expected, load_manifest, rebase_https, schemes

EXPECTED = load_expected()
TERMINAL = {"stored", "partially_stored", "rejected"}
# Stored fixtures, in the numeric order the suite must send them.
ORDERED = sorted(name for name, exp in EXPECTED.items() if not exp.get("generated"))
_done: set[str] = set()  # fixtures that reached their expected result in this session
_sent: dict[str, dict] = {}  # the exact manifest sent for each fixture, for re-sends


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


def _prepare(name: str, pool_root, files_base) -> dict:
    """The manifest to send, or skip when this run can't serve its files."""
    exp = EXPECTED[name]
    for dep in exp.get("after", []):
        if dep not in _done:
            pytest.skip(f"needs {dep}, which didn't run or didn't pass")
    manifest = load_manifest(name)
    used = schemes(manifest)
    # Invalid manifests are rejected before any file is touched, so they always run.
    if exp["http"] == 202:
        if "pool" in used and pool_root is None:
            pytest.skip("pool:// fixture: pass --pool-root")
        if "https" in used:
            if files_base is None:
                pytest.skip("https:// fixture: pass --files-base")
            manifest = rebase_https(manifest, files_base)
    return manifest


@pytest.mark.parametrize("name", ORDERED)
def test_fixture(name: str, client, pool_root, files_base, poll_timeout: float) -> None:
    exp = EXPECTED[name]
    manifest = _prepare(name, pool_root, files_base)
    _sent[name] = manifest
    resp = client.post("/payloads", json=manifest)
    assert resp.status_code == exp["http"], resp.text

    if exp["http"] >= 400:
        assert resp.json()["error"]["code"] == exp["error"]
        _done.add(name)
        return

    body = _wait_terminal(client, manifest["payload_id"], poll_timeout)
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
    _done.add(name)


@pytest.mark.parametrize("name", [n for n in ORDERED if EXPECTED[n]["http"] == 202])
def test_resend_identical_is_idempotent(name: str, client, poll_timeout: float) -> None:
    """Re-sending an identical manifest returns 200 and the original result (R1).

    The re-send repeats the exact manifest sent, as Harvester must: a fixture whose
    https URIs were rebased is re-sent rebased.
    """
    if name not in _done:
        pytest.skip(f"{name} didn't run or didn't pass")
    manifest = _sent[name]
    before = _wait_terminal(client, manifest["payload_id"], poll_timeout)
    resend = client.post("/payloads", json=manifest)
    # A re-send with different key order is still identical (equal as JSON values).
    reordered = client.post("/payloads", json=dict(reversed(list(manifest.items()))))
    assert resend.status_code == 200, resend.text
    assert reordered.status_code == 200, reordered.text
    after = client.get(f"/payloads/{manifest['payload_id']}").json()
    assert after["records"] == before["records"]


def test_same_id_different_manifest_conflicts(client) -> None:
    first = ORDERED[0]
    if first not in _done:
        pytest.skip(f"{first} didn't run or didn't pass")
    manifest = copy.deepcopy(load_manifest(first))
    manifest["created_at"] = "2000-01-01T00:00:00Z"
    resp = client.post("/payloads", json=manifest)
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "payload_conflict"


def test_unknown_payload_is_404(client) -> None:
    resp = client.get("/payloads/does-not-exist-c1-conformance")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"


def test_too_many_records_is_413_before_schema(client) -> None:
    """Fixture 12: 1,001 records. The size limit is checked before the schema (D55)."""
    exp = EXPECTED["12-too-many-records"]
    one = load_manifest("01-single-work-pool")
    record = one["records"][0]
    manifest = dict(one, payload_id="fixture-12")
    manifest["records"] = [dict(record, record_id=f"r{i}") for i in range(1001)]
    resp = client.post("/payloads", json=manifest)
    assert resp.status_code == exp["http"], resp.text
    assert resp.json()["error"]["code"] == exp["error"]

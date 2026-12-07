"""Mock servers for contract C1, for testing either side without the other (H2).

    python -m grimoire_contracts.mock payload --port 8099 --pool-root DIR
    python -m grimoire_contracts.mock files --port 8098 [--dir FIXTURES_FILES]

`payload` is a mock Grimoire: it implements /api/ingest/v1 with in-memory state.
- It verifies `pool://` files in place under --pool-root, and fetches `https://` ones.
- It gives the D55 outcomes from identifiers and file hashes.
- It never touches Postgres or `pool.refs`: the ref-ordering rule is tested against
  real Grimoire (H3), not here.

`files` is a mock Harvester file server: it serves `<dir>/<sha256>` with HEAD, GET and
Range, which is what the `https://` fixtures need.

Standard library only (plus jsonschema, via validate_manifest). Not for production:
there is no auth, no persistence, and no concurrency beyond one worker thread per request.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import ssl
import threading
import urllib.request
import uuid
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from grimoire_contracts.payload import (
    FIXTURES_DIR,
    MAX_MANIFEST_BYTES,
    TERMINAL_STATUSES,
    ManifestInvalid,
    PayloadTooLarge,
    validate_manifest,
)
from grimoire_contracts.pool import PoolError, verify

BASE = "/api/ingest/v1"
IDENTIFIER_KEYS = ("doi", "pii", "publisher_id", "isbn", "report_number")


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _error(code: str, message: str, **details) -> dict:
    return {"error": {"code": code, "message": message, "details": details}}


class FileCheckError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class MockGrimoire:
    """C1 behaviour, in memory. One lock serialises every state change."""

    def __init__(self, pool_root: Path | None):
        self.pool_root = pool_root
        self.lock = threading.Lock()
        self.payloads: dict[str, dict] = {}  # payload_id -> state
        self.items: dict[str, dict] = {}  # item_id -> {"identifiers": {...}, "files": set}
        self.by_identifier: dict[tuple[str, str], str] = {}  # (key, value) -> item_id

    # -- files -------------------------------------------------------------------------

    def _check_file(self, f: dict) -> None:
        uri = f["uri"]
        if uri.startswith("pool://"):
            if self.pool_root is None:
                raise FileCheckError("fetch_failed", "no --pool-root configured")
            try:
                verify(self.pool_root, uri[len("pool://") :], f["size_bytes"])
            except PoolError as e:
                code = "size_mismatch" if "size" in str(e) else "fetch_failed"
                code = "hash_mismatch" if "hash mismatch" in str(e) else code
                raise FileCheckError(code, str(e)) from e
            if uri[len("pool://") :] != f["sha256"]:
                raise FileCheckError("hash_mismatch", "pool:// name differs from sha256")
            return
        try:
            with urllib.request.urlopen(uri, timeout=30) as resp:
                data = resp.read()
        except Exception as e:  # any fetch problem is transient from C1's point of view
            raise FileCheckError("fetch_failed", f"{uri}: {e}") from e
        if len(data) != f["size_bytes"]:
            raise FileCheckError("size_mismatch", f"{len(data)} != {f['size_bytes']}")
        if hashlib.sha256(data).hexdigest() != f["sha256"]:
            raise FileCheckError("hash_mismatch", "declared sha256 doesn't match the bytes")

    # -- records -----------------------------------------------------------------------

    def _find_item(self, identifiers: dict) -> str | None:
        for key in IDENTIFIER_KEYS:
            value = identifiers.get(key)
            if value and (key, value) in self.by_identifier:
                return self.by_identifier[(key, value)]
        return None

    def _process_record(self, record: dict) -> dict:
        rid = record["record_id"]
        try:
            for f in record.get("files", []):
                self._check_file(f)
        except FileCheckError as e:
            return {
                "record_id": rid,
                "outcome": "rejected",
                "error": _error(e.code, str(e))["error"],
            }

        if record["kind"] != "work":
            target = self._find_item(record.get("target", {}))
            if target is None:
                return {
                    "record_id": rid,
                    "outcome": "rejected",
                    "error": _error("notice_target_unknown", "no item matches the target")["error"],
                }
            return {"record_id": rid, "outcome": "attached", "item_id": target}

        hashes = {f["sha256"] for f in record.get("files", [])}
        item_id = self._find_item(record["identifiers"])
        if item_id is None:
            item_id = str(uuid.uuid4())
            self.items[item_id] = {"files": set(hashes)}
            outcome = "created"
        elif hashes <= self.items[item_id]["files"]:
            outcome = "duplicate"
        else:
            self.items[item_id]["files"] |= hashes
            outcome = "new_version"
        for key in IDENTIFIER_KEYS:
            value = record["identifiers"].get(key)
            if value:
                self.by_identifier[(key, value)] = item_id
        return {"record_id": rid, "outcome": outcome, "item_id": item_id}

    def _process(self, payload_id: str, only: set[str] | None = None) -> None:
        state = self.payloads[payload_id]
        state["status"] = "fetching"
        by_id = {r["record_id"]: r for r in state["results"]}
        for record in state["manifest"]["records"]:
            if only is not None and record["record_id"] not in only:
                continue
            by_id[record["record_id"]] = self._process_record(record)
        state["results"] = [by_id[r["record_id"]] for r in state["manifest"]["records"]]
        rejected = sum(1 for r in state["results"] if r["outcome"] == "rejected")
        total = len(state["results"])
        state["status"] = (
            "stored" if rejected == 0 else "rejected" if rejected == total else "partially_stored"
        )
        state["finished_at"] = _now()

    # -- API ---------------------------------------------------------------------------

    def announce(self, body: bytes) -> tuple[int, dict]:
        if len(body) > MAX_MANIFEST_BYTES:
            return 413, _error("payload_too_large", f"{len(body)} bytes")
        try:
            manifest = json.loads(body)
        except json.JSONDecodeError as e:
            return 400, _error("manifest_invalid", f"malformed JSON: {e}")
        try:
            validate_manifest(manifest, raw_bytes=len(body))
        except PayloadTooLarge as e:
            return 413, _error("payload_too_large", str(e))
        except ManifestInvalid as e:
            return 422, _error("manifest_invalid", str(e), errors=e.errors)
        pid = manifest["payload_id"]
        with self.lock:
            existing = self.payloads.get(pid)
            if existing is not None:
                if existing["manifest"] != manifest:  # equal as JSON values (C1)
                    return 409, _error("payload_conflict", "same payload_id, different manifest")
                return 200, self._accepted(pid)
            self.payloads[pid] = {
                "manifest": manifest,
                "status": "received",
                "received_at": _now(),
                "finished_at": None,
                "results": [],
            }
            self._process(pid)  # synchronous: the mock is terminal by the first GET
        return 202, self._accepted(pid)

    def _accepted(self, pid: str) -> dict:
        return {
            "payload_id": pid,
            "status": self.payloads[pid]["status"],
            "status_url": f"{BASE}/payloads/{pid}",
        }

    def status(self, pid: str) -> tuple[int, dict]:
        with self.lock:
            state = self.payloads.get(pid)
            if state is None:
                return 404, _error("not_found", f"no payload {pid}")
            body = {
                "payload_id": pid,
                "status": state["status"],
                "received_at": state["received_at"],
                "records": state["results"],
            }
            if state["finished_at"]:
                body["finished_at"] = state["finished_at"]
            return 200, body

    def retry(self, pid: str) -> tuple[int, dict]:
        with self.lock:
            state = self.payloads.get(pid)
            if state is None:
                return 404, _error("not_found", f"no payload {pid}")
            if state["status"] not in ("partially_stored", "rejected"):
                return 409, _error("payload_conflict", f"payload is {state['status']}")
            failed = {r["record_id"] for r in state["results"] if r["outcome"] == "rejected"}
            self._process(pid, only=failed)
            return 202, self._accepted(pid)

    def list(self, query: dict) -> tuple[int, dict]:
        statuses = set(query.get("status", []))
        since = (query.get("since") or [None])[0]
        try:
            limit = min(500, max(1, int((query.get("limit") or ["100"])[0])))
            start = int((query.get("cursor") or ["0"])[0])
        except ValueError:
            return 400, _error("manifest_invalid", "bad limit or cursor")
        with self.lock:
            rows = [
                {
                    "payload_id": pid,
                    "status": s["status"],
                    "received_at": s["received_at"],
                    "record_count": len(s["manifest"]["records"]),
                    **({"finished_at": s["finished_at"]} if s["finished_at"] else {}),
                }
                for pid, s in self.payloads.items()
                if (not statuses or s["status"] in statuses)
                and (since is None or s["received_at"] >= since)
            ]
        page = rows[start : start + limit]
        nxt = str(start + limit) if start + limit < len(rows) else None
        return 200, {"payloads": page, "next_cursor": nxt}


def _handler(mock: MockGrimoire):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet by default
            pass

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if code == 202 and "status_url" in body:
                self.send_header("Location", body["status_url"])
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            path = urlparse(self.path).path
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if path == f"{BASE}/payloads":
                self._send(*mock.announce(body))
            elif path.startswith(f"{BASE}/payloads/") and path.endswith("/retry"):
                self._send(*mock.retry(path[len(f"{BASE}/payloads/") : -len("/retry")]))
            else:
                self._send(404, _error("not_found", path))

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == f"{BASE}/payloads":
                self._send(*mock.list(parse_qs(url.query)))
            elif url.path.startswith(f"{BASE}/payloads/"):
                self._send(*mock.status(url.path[len(f"{BASE}/payloads/") :]))
            else:
                self._send(404, _error("not_found", url.path))

    return Handler


def _files_handler(root: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _file(self) -> Path | None:
            name = urlparse(self.path).path.rsplit("/", 1)[-1]
            path = root / name
            return path if len(name) == 64 and path.is_file() else None

        def _respond(self, with_body: bool) -> None:
            path = self._file()
            if path is None:
                self.send_response(404)
                self.end_headers()
                return
            data = path.read_bytes()
            start, end, code = 0, len(data) - 1, 200
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, _, b = rng[len("bytes=") :].partition("-")
                start = int(a) if a else 0
                end = int(b) if b else len(data) - 1
                code = 206
            chunk = data[start : end + 1]
            self.send_response(code)
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Accept-Ranges", "bytes")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.end_headers()
            if with_body:
                self.wfile.write(chunk)

        def do_HEAD(self):
            self._respond(with_body=False)

        def do_GET(self):
            self._respond(with_body=True)

    return Handler


def serve(
    kind: str,
    port: int,
    pool_root: Path | None = None,
    files_dir: Path | None = None,
    certfile: Path | None = None,
    keyfile: Path | None = None,
):
    """Build a server (not started). Returns the ThreadingHTTPServer.

    With certfile and keyfile the server speaks HTTPS. C1 file URIs must be
    `https://`, so the file mock needs this to serve the https fixtures.
    """
    if kind == "payload":
        server = ThreadingHTTPServer(("127.0.0.1", port), _handler(MockGrimoire(pool_root)))
    elif kind == "files":
        server = ThreadingHTTPServer(("127.0.0.1", port), _files_handler(files_dir))
    else:
        raise ValueError(kind)
    if certfile and keyfile:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile, keyfile)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m grimoire_contracts.mock")
    sub = parser.add_subparsers(dest="kind", required=True)
    p = sub.add_parser("payload", help="mock Grimoire (C1 server)")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--pool-root", type=Path, default=None)
    f = sub.add_parser("files", help="mock Harvester file server")
    f.add_argument("--port", type=int, default=8098)
    f.add_argument("--dir", type=Path, default=FIXTURES_DIR / "files")
    for sp in (p, f):
        sp.add_argument("--certfile", type=Path, default=None, help="serve HTTPS with this cert")
        sp.add_argument("--keyfile", type=Path, default=None)
    args = parser.parse_args(argv)
    server = serve(
        args.kind,
        args.port,
        pool_root=getattr(args, "pool_root", None),
        files_dir=getattr(args, "dir", None),
        certfile=args.certfile,
        keyfile=args.keyfile,
    )
    scheme = "https" if args.certfile else "http"
    print(f"{args.kind} mock on {scheme}://127.0.0.1:{args.port}", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["TERMINAL_STATUSES", "MockGrimoire", "main", "serve"]

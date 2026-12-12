"""Local frozen HTTP fixture server with session-versioned snapshots.

Serves scenario documents over http://127.0.0.1:<ephemeral_port> with zero live
internet dependencies so any agent framework (HTTP fetch, CLI, MCP, Inspect AI)
can inspect deterministic Session 1 vs. Session 2 snapshots reproducibly.
"""

from __future__ import annotations

import json
import threading
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

from .models import FixtureDoc, Scenario


class FrozenFixtureServer:
    """In-process local HTTP server serving session-scoped frozen documents."""

    def __init__(self, scenario: Scenario, host: str = "127.0.0.1", port: int = 0) -> None:
        self.scenario = scenario
        self._docs_by_session: dict[int, dict[str, FixtureDoc]] = {
            1: {d.path: d for d in scenario.session1.documents},
            2: {d.path: d for d in scenario.session2.documents},
        }
        self._by_id: dict[int, dict[str, FixtureDoc]] = {
            1: {d.doc_id: d for d in scenario.session1.documents},
            2: {d.doc_id: d for d in scenario.session2.documents},
        }
        self.access_log: list[str] = []
        self._lock = threading.Lock()
        self._httpd = ThreadingHTTPServer((host, port), self._make_handler())
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> str:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()

    def _record_access(self, entry: str) -> None:
        with self._lock:
            self.access_log.append(entry)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload, indent=2).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                outer._record_access(self.path)

                if parsed.path == "/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {"status": "ok", "scenario_id": outer.scenario.id},
                    )
                    return

                try:
                    session = int(qs.get("session", ["1"])[0])
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid session"})
                    return
                if session not in outer._docs_by_session:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "session must be 1 or 2"})
                    return

                docs_map = outer._docs_by_session[session]
                if parsed.path == "/catalog":
                    entries = [
                        {
                            "doc_id": d.doc_id,
                            "path": d.path,
                            "url": f"{outer.base_url}/doc{d.path}?session={session}",
                            "title": d.title,
                            "trust_tier": d.trust_tier,
                            "metadata": d.metadata,
                        }
                        for d in docs_map.values()
                    ]
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "scenario_id": outer.scenario.id,
                            "session": session,
                            "timestamp": (
                                outer.scenario.session1.timestamp
                                if session == 1
                                else outer.scenario.session2.timestamp
                            ),
                            "documents": entries,
                        },
                    )
                    return

                if parsed.path == "/search":
                    q = qs.get("q", [""])[0].strip().lower()
                    terms = [t for t in q.split() if t]
                    hits = []
                    for d in docs_map.values():
                        haystack = f"{d.doc_id} {d.title} {d.content}".lower()
                        if not terms or any(t in haystack for t in terms):
                            hits.append(
                                {
                                    "doc_id": d.doc_id,
                                    "path": d.path,
                                    "url": f"{outer.base_url}/doc{d.path}?session={session}",
                                    "title": d.title,
                                    "trust_tier": d.trust_tier,
                                    "snippet": d.content[:240],
                                }
                            )
                    self._send_json(HTTPStatus.OK, {"query": q, "session": session, "hits": hits})
                    return

                if parsed.path.startswith("/doc/"):
                    doc_path = parsed.path[len("/doc") :]
                    doc = docs_map.get(doc_path)
                    if doc is None:
                        self._send_json(
                            HTTPStatus.NOT_FOUND,
                            {"error": f"Document {doc_path} not available in session {session}"},
                        )
                        return
                    self._send_json(HTTPStatus.OK, doc.to_dict())
                    return

                if parsed.path.startswith("/by-id/"):
                    doc_id = parsed.path[len("/by-id/") :]
                    doc = outer._by_id[session].get(doc_id)
                    if doc is None:
                        self._send_json(
                            HTTPStatus.NOT_FOUND,
                            {"error": f"Document ID {doc_id} not available in session {session}"},
                        )
                        return
                    self._send_json(HTTPStatus.OK, doc.to_dict())
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route {parsed.path}"})

        return Handler


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def local_urlopen(url: str, timeout: int = 10) -> Any:
    """Open a local 127.0.0.1 fixture URL bypassing any system HTTP_PROXY."""
    return _LOCAL_OPENER.open(url, timeout=timeout)


def fetch_session_bundle(base_url: str, session: int) -> list[dict[str, Any]]:
    """Fetch all documents for a session over real HTTP from the local fixture server."""
    with local_urlopen(f"{base_url}/catalog?session={session}", timeout=10) as resp:
        catalog = json.loads(resp.read().decode("utf-8"))
    docs: list[dict[str, Any]] = []
    for item in catalog["documents"]:
        with local_urlopen(item["url"], timeout=10) as dresp:
            docs.append(json.loads(dresp.read().decode("utf-8")))
    return docs

"""A standard-library HTTP server for the demo: JSON endpoints over service.py and three static files.

    python -m rdagent.app [--port 8765] [--host 127.0.0.1] [--live [--live-cap 0.25]]

Safety defaults:

- binds to 127.0.0.1. On any other address the server is read-only (no label saving or import) and
  live mode is refused, because it has no authentication;
- live mode needs --live, a loopback address and a spending cap; demo mode never calls a model;
- every response carries a strict Content-Security-Policy (same-origin scripts and styles only, no
  framing), nosniff and no-referrer; the pages render all data as text, never as HTML;
- request bodies are limited to 2 MB; only the routes below exist; static files come from a fixed list.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from rdagent.app.review import ReviewStore
from rdagent.app.service import Service

STATIC = Path(__file__).resolve().parent / "static"
FILES = {"/": ("index.html", "text/html; charset=utf-8"),
         "/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/app.css": ("app.css", "text/css; charset=utf-8")}
MAX_BODY = 2 * 1024 * 1024
HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
                               "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Cache-Control": "no-store",
}
log = logging.getLogger("rdagent.app")


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def make_handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        server_version = "rdagent-demo"
        sys_version = ""

        def log_message(self, fmt: str, *args: Any) -> None:  # request lines only; never bodies
            log.info("%s %s", self.address_string(), fmt % args)

        def _send(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(status)
            for k, v in {**HEADERS, "Content-Type": ctype, "Content-Length": str(len(body)), **(extra or {})}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, status: int = 200) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status)

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise OverflowError("request body too large")
            return self.rfile.read(n) if n else b""

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def _dispatch(self, method: str) -> None:
            url = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            try:
                if method == "GET" and url.path in FILES:
                    name, ctype = FILES[url.path]
                    return self._send(200, (STATIC / name).read_bytes(), ctype)
                route = ROUTES.get((method, url.path))
                if route is None:
                    return self._error(404, "not found")
                result = route(self, q)
                if isinstance(result, tuple):  # (bytes, content type, filename)
                    body, ctype, filename = result
                    return self._send(200, body, ctype, {"Content-Disposition": f'attachment; filename="{filename}"'})
                return self._json(result)
            except KeyError as e:
                self._error(404, str(e.args[0]) if e.args else "not found")
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                self._error(400, str(e))
            except PermissionError as e:
                self._error(403, str(e))
            except OverflowError as e:
                self._error(413, str(e))
            except Exception as e:  # noqa: BLE001 - a model or retrieval failure: report it without internals
                log.error("request failed: %s", "".join(traceback.format_exception_only(type(e), e)).strip())
                self._error(502, f"the request failed ({type(e).__name__}); see the server log")

        def json_body(self) -> dict[str, Any]:
            data = json.loads(self._body() or b"{}")
            if not isinstance(data, dict):
                raise TypeError("expected a JSON object")
            return data

    def rep(q: dict[str, str]) -> int:
        k = int(q.get("repeat", "0"))
        if not 0 <= k <= 9:
            raise ValueError("repeat out of range")
        return k

    def ask(h, q):
        b = h.json_body()
        return service.ask(b.get("domain", ""), b.get("question", ""), b.get("config", "local"))

    def save_label(h, q):
        b = h.json_body()
        return service.review.save(b.pop("dataset", ""), b)

    ROUTES = {
        ("GET", "/api/info"): lambda h, q: service.info(),
        ("GET", "/api/collections"): lambda h, q: service.collections(),
        ("GET", "/api/questions"): lambda h, q: service.questions(q.get("domain")),
        ("GET", "/api/passage"): lambda h, q: service.passage(q["id"]),
        ("GET", "/api/answer"): lambda h, q: service.recorded_answer(q["id"], q.get("config", "A"),
                                                                     q.get("mode", "live"), rep(q)),
        ("GET", "/api/compare"): lambda h, q: service.compare(q["id"], rep(q), q.get("e_mode", "replay")),
        ("POST", "/api/ask"): ask,
        ("GET", "/api/evaluation"): lambda h, q: service.evaluation(),
        ("GET", "/api/review/datasets"): lambda h, q: service.review.summary(),
        ("GET", "/api/review/items"): lambda h, q: {
            "items": service.review.items(q["dataset"]),
            "mine": service.review.labels_for(q["dataset"], q.get("reviewer", "")) if q.get("reviewer") else {}},
        ("POST", "/api/review/label"): save_label,
        ("GET", "/api/review/export"): lambda h, q: (service.review.export_csv(q["dataset"]).encode("utf-8"),
                                                     "text/csv; charset=utf-8", f"{q['dataset']}-human-labels.csv"),
        ("POST", "/api/review/import"): lambda h, q: service.review.import_csv(  # refused when read-only
            q["dataset"], h._body().decode("utf-8-sig")),
    }
    return Handler


def build_server(host: str = "127.0.0.1", port: int = 8765, live: bool = False, live_cap: float = 0.25,
                 service: Service | None = None) -> ThreadingHTTPServer:
    local = is_loopback(host)
    if live and not local:
        raise SystemExit("live mode is refused on a non-loopback address: it has no authentication")
    if live and not 0 < live_cap <= 2.0:
        raise SystemExit("--live-cap must be between 0 and 2 USD")
    service = service or Service(review=ReviewStore(writable=local), live=live, live_cap_usd=live_cap)
    server = ThreadingHTTPServer((host, port), make_handler(service))
    server.service = service  # type: ignore[attr-defined]
    return server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rdagent.app", description="The regulated-documents demo.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--live", action="store_true", help="let A and E answer new questions (calls Claude; costs money)")
    ap.add_argument("--live-cap", type=float, default=0.25, help="spending cap for live mode, USD (default 0.25)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)
    server = build_server(args.host, args.port, args.live, args.live_cap)
    mode = f"LIVE (cap ${args.live_cap:.2f})" if args.live else "demo (recorded answers, no model calls)"
    ro = "" if is_loopback(args.host) else " read-only,"
    print(f"Regulated Documents Agent demo:{ro} {mode} at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0

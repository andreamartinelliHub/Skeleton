"""A minimal web server, standard library only: `python3 backend/server.py [port]`.

- /api/...  → computed by api.py, answered as JSON (dynamic)
- any other → a file from frontend/, sent as it is (static)
Every request is printed and logged in logs/requests.jsonl with its time and size.
"""

import json
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import api

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
LOG = ROOT / "logs" / "requests.jsonl"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND), **kwargs)

    def do_GET(self):
        self._dispatch("GET") if self.path.startswith("/api/") else self._timed(super().do_GET)

    def do_POST(self):
        self._dispatch("POST")

    def _dispatch(self, method: str):
        def answer():
            url = urlparse(self.path)
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
            status, data = api.ROUTES.get((method, url.path), api.missing)(parse_qs(url.query), body)
            payload = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Handled-By", "backend/api.py")
            self.end_headers()
            self.wfile.write(payload)
        self._timed(answer)

    def _timed(self, fn):
        t0 = time.perf_counter()
        fn()
        ms = (time.perf_counter() - t0) * 1000
        rec = {"time": time.strftime("%H:%M:%S"), "method": self.command, "path": self.path,
               "status": getattr(self, "_status", None), "ms": round(ms, 1), "bytes": getattr(self, "_bytes", 0)}
        LOG.parent.mkdir(exist_ok=True)
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{rec['time']}  {rec['method']:4} {rec['path']:<28} {rec['status']}  {rec['ms']:7.1f} ms  {rec['bytes']} B", flush=True)

    def send_response(self, code, message=None):
        self._status = code
        super().send_response(code, message)

    def send_header(self, keyword, value):
        if keyword == "Content-Length":
            self._bytes = int(value)
        super().send_header(keyword, value)

    def log_message(self, *args):        # the standard log is replaced by _timed
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"http://localhost:{port}  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

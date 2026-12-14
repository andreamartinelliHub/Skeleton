"""The backend's answers. Each function gets the request data and returns (status, JSON-able body).

The state (the visit counter) lives here, on the server: every browser sees the same number.
"""

import time
from datetime import datetime

STATE = {"visits": 0}


def now(query: dict, body: dict) -> tuple[int, dict]:
    """GET /api/time: something only the server knows, computed at each request."""
    t = datetime.now().astimezone()
    return 200, {"server_time": t.isoformat(timespec="seconds"), "timezone": str(t.tzinfo)}


def echo(query: dict, body: dict) -> tuple[int, dict]:
    """POST /api/echo: the browser sends data, the server reads it and answers."""
    text = str(body.get("text", ""))
    return 200, {"you_sent": text, "characters": len(text), "uppercase": text.upper()}


def visits(query: dict, body: dict, method: str = "GET") -> tuple[int, dict]:
    """GET reads the counter, POST increments it: state shared by everyone."""
    if method == "POST":
        STATE["visits"] += 1
    return 200, {"visits": STATE["visits"]}


def slow(query: dict, body: dict) -> tuple[int, dict]:
    """GET /api/slow?ms=800: an answer that takes time, like a heavy query."""
    ms = min(int(query.get("ms", ["800"])[0]), 5000)
    time.sleep(ms / 1000)
    return 200, {"waited_ms": ms}


def missing(query: dict, body: dict) -> tuple[int, dict]:
    """Any other /api/ path: the 404 status code."""
    return 404, {"error": "this address does not exist"}


ROUTES = {("GET", "/api/time"): now, ("POST", "/api/echo"): echo, ("GET", "/api/slow"): slow,
          ("GET", "/api/visits"): lambda q, b: visits(q, b, "GET"),
          ("POST", "/api/visits"): lambda q, b: visits(q, b, "POST")}

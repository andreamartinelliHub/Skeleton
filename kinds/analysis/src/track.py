"""Time and space of every step: one JSON line per step in a log file.

    with step("train", log="runs/steps.jsonl", writes=["runs/model.ckpt"]):
        ...

Fields: step, parent, wall_s, cpu_s, mem_peak_mb (resident memory above the start), disk_mb, status.
"""

import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import psutil

_stack: list[str] = []


class _Sampler(threading.Thread):
    """Reads the memory of the process (and its children) every 50 ms."""

    def __init__(self):
        super().__init__(daemon=True)
        self.p = psutil.Process()
        self.series: list[tuple[float, float]] = []

    def run(self):
        while True:
            rss = self.p.memory_info().rss + sum(c.memory_info().rss for c in self.p.children(recursive=True))
            self.series.append((time.perf_counter(), rss / 1e6))
            time.sleep(0.05)

    def peak(self, t0: float, t1: float) -> float:
        return max((m for t, m in self.series if t0 <= t <= t1), default=self.p.memory_info().rss / 1e6)


_SAMPLER = _Sampler()
_SAMPLER.start()


def _size_mb(paths) -> float:
    total = 0
    for p in map(Path, paths):
        files = [p] if p.is_file() else (p.rglob("*") if p.is_dir() else [])
        total += sum(f.stat().st_size for f in files if f.is_file())
    return total / 1e6


@contextmanager
def step(name: str, log: str | Path = "runs/steps.jsonl", writes=(), **info):
    """Measure a block; nested steps record their parent. A failed step is logged too."""
    rec = {"step": name, "parent": _stack[-1] if _stack else None, **info}
    disk0, m0 = _size_mb(writes), psutil.Process().memory_info().rss / 1e6
    t0, c0 = time.perf_counter(), time.process_time()
    _stack.append(name)
    try:
        yield rec
        rec["status"] = "ok"
    except BaseException as e:
        rec["status"] = f"error: {type(e).__name__}"
        raise
    finally:
        _stack.pop()
        t1 = time.perf_counter()
        rec |= {"wall_s": round(t1 - t0, 3), "cpu_s": round(time.process_time() - c0, 3),
                "mem_peak_mb": round(max(_SAMPLER.peak(t0, t1) - m0, 0), 1),
                "disk_mb": round(_size_mb(writes) - disk0, 3)}
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")

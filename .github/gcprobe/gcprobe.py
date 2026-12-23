"""Diagnostic only (draft PR, not for merge).

Records every garbage collector pass inside
tests/agui/test_review_fixes.py::test_closing_a_cut_100kb_array_is_fast on the
CI runner, then stops the session. It wraps that one test at collection time and
adds no per-test hook, so the allocation history before the test stays as close
as possible to a normal run. Inside the window it writes only floats (not
tracked by the collector) into a preallocated list.
"""
import gc
import os
import time

TARGET = "tests/agui/test_review_fixes.py::test_closing_a_cut_100kb_array_is_fast"
OUT = os.environ.get("GCPROBE_OUT", "/tmp/gcprobe.txt")

_buf = [0.0] * 3000  # (generation, start, stop) triples
_n = [0]
_on = [False]


def _cb(phase, info):
    if not _on[0]:
        return
    i = _n[0]
    if i + 3 > len(_buf):
        return
    if phase == "start":
        _buf[i] = float(info["generation"])
        _buf[i + 1] = time.perf_counter()
    else:
        _buf[i + 2] = time.perf_counter()
        _n[0] = i + 3


def _passes():
    return [(int(_buf[i]), (_buf[i + 2] - _buf[i + 1]) * 1000) for i in range(0, _n[0], 3)]


def _write(lines):
    with open(OUT, "a") as fh:
        fh.write("\n".join(lines) + "\n")


def pytest_collection_modifyitems(session, config, items):
    for item in items:
        if item.nodeid == TARGET:
            _wrap(item)
            return
    _write([f"target not collected: {TARGET}"])


def _wrap(item):
    original = item.runtest

    def runtest():
        count_before = gc.get_count()
        stats_before = [s["collections"] for s in gc.get_stats()]
        gc.callbacks.append(_cb)
        _on[0] = True
        started = time.perf_counter()
        failed = None
        try:
            original()
        except BaseException as exc:  # recorded, then re-raised
            failed = exc
        finally:
            total = (time.perf_counter() - started) * 1000
            _on[0] = False
            gc.callbacks.remove(_cb)
            _report(item, count_before, stats_before, total, failed)
            item.session.shouldstop = "gcprobe done"
        if failed is not None:
            raise failed

    item.runtest = runtest


def _report(item, count_before, stats_before, total, failed):
    passes = _passes()
    gen2 = [round(ms, 1) for gen, ms in passes if gen == 2]
    lines = [
        "== in the test (same allocation history as a normal CI run)",
        f"gc.get_count() before: {count_before}  threshold: {gc.get_threshold()}",
        f"collections per generation before: {stats_before}",
        f"test call: {total:.1f} ms  failed: {failed!r}",
        f"GC passes in the test: {len(passes)}  "
        f"gen0={sum(g == 0 for g, _ in passes)} gen1={sum(g == 1 for g, _ in passes)} "
        f"gen2={len(gen2)}  gen2 ms={gen2}",
        f"time inside GC passes: {sum(ms for _, ms in passes):.1f} ms",
    ]
    # After the test: the runner's own costs, for scale.
    import json

    from src.services.agui.adapter import close_json_prefix

    lines.append("== after the test (runner costs, for scale)")
    lines.append(f"tracked objects: {len(gc.get_objects())}")
    t = time.perf_counter()
    gc.collect(2)
    lines.append(f"one full gc.collect(2): {(time.perf_counter() - t) * 1000:.1f} ms")
    doc = json.dumps([{"id": i, "name": f"scene-{i}"} for i in range(5000)])
    cut = doc[: len(doc) - 7]
    runs = []
    for _ in range(5):
        t = time.perf_counter()
        close_json_prefix(cut)
        runs.append(round((time.perf_counter() - t) * 1000, 1))
    lines.append(f"close_json_prefix x5, GC on: {runs} ms")
    gc.disable()
    try:
        t = time.perf_counter()
        close_json_prefix(cut)
        off = (time.perf_counter() - t) * 1000
    finally:
        gc.enable()
    lines.append(f"close_json_prefix, GC off: {off:.1f} ms")
    _write(lines)

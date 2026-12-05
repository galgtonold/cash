"""Where a hit of a million parsed records spends its time, against the build.

The perf test ``test_a_rerun_of_a_million_records_is_faster_than_building_them``
(tests/test_notebook_integration/mutations/) times a build cash does not store
against the first hit of the same build. This runs the pieces of both in one
process, without a kernel, so the ratio can be compared across machines and
Python versions::

    python tools/measure_million_rerun.py              # 3 rounds, 1,000,000 records
    python tools/measure_million_rerun.py -n 200000 --rounds 5

Per round it prints, in seconds:

``build``         the list comprehension the test's first cell runs, and of it
                  the time the cyclic collector took (``gc``), by generation
``loads``         cash's read of the stored bytes (`marshal_loads`, collector
                  held off)
``young gc``      the one collection that follows, over the objects just read
``arm``           the watchers armed on the copy (`value_watch.arm_value`): the
                  walk a RAM hit makes so the next hit can reuse or clone it
``free old``      dropping the previous copy, as rebinding the name does
``hit``           the sum of the four, and ``hit/build``

Measured on Linux in a kernel: 3.13.18 and 3.14.6 collect by generations
(gen0/gen1/gen2 in the gc column) and the build pays 1.4-2.4 s of full
collections; 3.14.3 collects incrementally (gen1 increments only) and pays
about 0.9 s, while ``arm`` stays at about 1.1 s on all three. Send the whole
output.
"""

from __future__ import annotations

import argparse
import gc
import marshal
import platform
import sys
import threading
import time
from collections import defaultdict


class _GcClock:
    def __init__(self) -> None:
        self.spent: dict[str, float] = defaultdict(float)
        self.count: dict[str, int] = defaultdict(int)
        self._start: dict[int, float] = {}

    def __call__(self, phase: str, info: dict) -> None:
        tid = threading.get_ident()
        if phase == "start":
            self._start[tid] = time.perf_counter()
            return
        began = self._start.pop(tid, None)
        if began is None:
            return
        gen = f"gen{info.get('generation')}"
        self.spent[gen] += time.perf_counter() - began
        self.count[gen] += 1

    def take(self) -> tuple[float, str]:
        total = sum(self.spent.values())
        parts = ", ".join(f"{g} {self.spent[g]:.2f}s/{self.count[g]}x" for g in sorted(self.spent))
        self.spent.clear()
        self.count.clear()
        return total, parts


def _timed(fn):
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-n", type=int, default=1_000_000, help="records (default 1,000,000)")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args(argv)

    from cash import _native, value_watch
    from cash._plain_data import marshal_loads

    print(f"python {sys.version.split()[0]} ({platform.python_implementation()}) on {platform.platform()}")
    print(f"cash C extension: {'on' if _native.cwatch is not None else 'OFF'}; gc thresholds {gc.get_threshold()}")
    if _native.cwatch is None:
        print("without the C extension a hit arms nothing; the test is about the C path")

    clock = _GcClock()
    gc.callbacks.append(clock)
    n = args.n
    held = {}
    try:
        for r in range(1, args.rounds + 1):
            gc.collect()
            clock.take()
            plain, build = _timed(lambda: [{"id": i, "tags": ["a", "b"], "meta": {"k": i}} for i in range(n)])
            build_gc, build_parts = clock.take()
            data = marshal.dumps(plain)
            del plain
            gc.collect()
            clock.take()

            copy, loads = _timed(lambda: marshal_loads(data))
            clock.take()
            # The collection the objects just read set off, as the next
            # allocation would.
            _, young = _timed(lambda: gc.collect(0))
            # A list is watched only while a namespace holds it by name.
            old = held.pop("records", None)
            held["records"] = copy
            globals()["records"] = copy
            del copy
            started = time.perf_counter()
            if old is not None:
                old.clear()
            free_old = time.perf_counter() - started
            del old
            status, arm = _timed(lambda: value_watch.arm_value(globals()["records"]))
            if _native.cwatch is not None:
                _native.cwatch.forget(globals()["records"])
            hit = loads + young + arm + free_old
            print(
                f"round {r}: build {build:.2f} (gc {build_gc:.2f}: {build_parts})  "
                f"loads {loads:.2f}  young gc {young:.2f}  arm {arm:.2f} (status {status})  "
                f"free old {free_old:.2f}  hit {hit:.2f}  hit/build {hit / build:.2f}"
            )
    finally:
        gc.callbacks.remove(clock)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""A cell run alone runs first the library calls above it that change
what they are handed, as Restart and Run All does.

``import heapq``, ``heap = [5]``, ``heapq.heappush(heap, 3)``, ``out =
sorted(heap)``: Run All gives ``[3, 5]``. Run alone in a fresh kernel, the
last cell had cash make ``heap`` and leave the push out: with no run of
the call to go by, an argument of a library function was taken as left
alone, and ``out`` came out ``[5]``. The same through ``put =
functools.partial(heapq.heappush, heap)`` and ``put(3)``, also after a
restart. The functions documented to change an argument (heapq's, bisect's
``insort``, ``random.shuffle``, numpy's ``copyto``, ``list.sort(xs)``) now
count as changing it, and a library call whose effect on what it is handed
nothing decides (``struct.pack_into('>I', buf, 0, 7)``) runs too.

In the running kernel as well: ``x = heapq.heappop(heap)`` or ``put(3)``
edited and run with the cells below gave ``heap`` as the earlier run had
left it, changed once more, where Run All makes it afresh; the call's
change to ``heap`` was not seen, as its text names no method of ``heap``.

A call that only reads what it is handed (``m = heapq.nsmallest(1,
heap)``, ``heapq.nsmallest(1, heap)``) is still left out.

The expected value of each case is what plain Python gives running every
cell from the top.
"""

from __future__ import annotations

import logging

import pytest

from cash.backends.file_backend import FileBackend
from tests._cell_driver import run_cash_cell

CHANGED = {
    "heapq.heappush": ["import heapq", "heap = [5]", "heapq.heappush(heap, 3)", "out = sorted(heap)"],
    "heappush through a partial": [
        "import heapq, functools",
        "heap = [5]",
        "put = functools.partial(heapq.heappush, heap)",
        "put(3)",
        "out = sorted(heap)",
    ],
    "heappush under an alias": ["import heapq as hq", "heap = [5]", "hq.heappush(heap, 3)", "out = sorted(heap)"],
    "heappush imported by name": ["from heapq import heappush", "heap = [5]", "heappush(heap, 3)", "out = sorted(heap)"],
    "heappop with its result kept": ["import heapq", "heap = [1, 3, 5]", "x = heapq.heappop(heap)", "out = sorted(heap)"],
    "heappush into a list a dict holds": [
        "import heapq",
        "st = {'h': [5]}",
        "heapq.heappush(st['h'], 3)",
        "out = sorted(st['h'])",
    ],
    "bisect.insort": ["import bisect", "xs = [5]", "bisect.insort(xs, 3)", "out = list(xs)"],
    "random.shuffle": ["import random", "random.seed(1)", "xs = list(range(8))", "random.shuffle(xs)", "out = list(xs)"],
    "list.sort through the class": ["xs = [5, 3]", "list.sort(xs)", "out = list(xs)"],
    "np.copyto": ["import numpy as np", "a = np.zeros(2)", "np.copyto(a, np.ones(2))", "out = a.tolist()"],
    "np.random.shuffle": ["import numpy as np", "np.random.seed(1)", "a = np.arange(8)", "np.random.shuffle(a)", "out = a.tolist()"],
    "a library call nothing decides": [
        "import struct",
        "buf = bytearray(4)",
        "struct.pack_into('>I', buf, 0, 7)",
        "out = list(buf)",
    ],
}  # fmt: skip

#: Calls that only read what they are handed, each with the statement the
#: cell run alone leaves out.
READ_ONLY = {
    "nsmallest kept": ["import heapq", "heap = [5, 3]", "m = heapq.nsmallest(1, heap)", "out = sorted(heap)"],
    "nsmallest dropped": ["import heapq", "heap = [5, 3]", "heapq.nsmallest(1, heap)", "out = sorted(heap)"],
}


def _run_all_plain(cells: list[str]) -> object:
    ns: dict = {}
    for cell in cells:
        exec(cell, ns)
    return ns["out"]


def _restart(magics, cells: list[str]) -> None:
    """What a kernel restart leaves: no session state, none of the variables."""
    magics.tracking_state.reset_session_state()
    magics._upstream_checker.simulator.cache.reset()
    ns: dict = {}
    for cell in cells:
        exec(cell, ns)
    for name in ns:
        if name != "__builtins__":
            magics.shell.user_ns.pop(name, None)


@pytest.fixture
def clean_backend(tmp_path):
    """A file backend: what a later kernel reads is what the disk tier kept."""
    backend = FileBackend(cache_dir=str(tmp_path / "cache"))
    yield backend
    backend.clear()


@pytest.fixture(params=["quick", "stored"])
def stored(request, monkeypatch):
    """Quick statements are kept in memory only; with no floor, each is stored."""
    if request.param == "stored":
        monkeypatch.setenv("CASH_MIN_EXECUTION_TIME_TO_CACHE_SECONDS", "0")
    return request.param


@pytest.mark.parametrize("case", list(CHANGED))
def test_the_cell_run_alone_in_a_fresh_kernel_sees_the_change(cash_magics, case):
    cells = CHANGED[case]

    run_cash_cell(cash_magics, cells[-1], cells=cells)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells)


@pytest.mark.parametrize("case", list(CHANGED))
def test_the_cell_run_alone_after_a_restart_sees_the_change(cash_magics, stored, case):
    cells = CHANGED[case]
    for cell in cells:
        run_cash_cell(cash_magics, cell, cells=cells)
    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells), "control: Run All"
    _restart(cash_magics, cells)

    run_cash_cell(cash_magics, cells[-1], cells=cells)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells)


@pytest.mark.parametrize("case", list(CHANGED))
def test_run_all_after_a_restart_gives_the_value_plain_python_gives(cash_magics, stored, case):
    cells = CHANGED[case]
    for cell in cells:
        run_cash_cell(cash_magics, cell, cells=cells)
    _restart(cash_magics, cells)

    for cell in cells:
        run_cash_cell(cash_magics, cell, cells=cells)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells)


@pytest.mark.parametrize("case", list(READ_ONLY))
def test_a_call_that_only_reads_is_left_out(cash_magics, caplog, case):
    cells = READ_ONLY[case]
    caplog.set_level(logging.DEBUG, logger="cash")

    run_cash_cell(cash_magics, cells[-1], cells=cells)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells)
    assert "m" not in cash_magics.shell.user_ns
    ran = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Cash: Auto-executing upstream")]
    assert ran, "control: the cells above ran"
    assert not any("nsmallest" in line for line in ran), ran


#: A case of `CHANGED`, with the index of its changing call and that call edited.
EDITED = {
    "heapq.heappush": (2, "heapq.heappush(heap, 4)"),
    "heappush through a partial": (3, "put(4)"),
    "heappop with its result kept": (2, "x = heapq.heappop(heap) + 0"),
    "bisect.insort": (2, "bisect.insort(xs, 4)"),
}


@pytest.mark.parametrize("case", list(EDITED))
def test_the_edited_call_run_with_the_cells_below_gives_what_run_all_gives(cash_magics, stored, case):
    cells = CHANGED[case]
    for cell in cells:
        run_cash_cell(cash_magics, cell, cells=cells)
    at, edit = EDITED[case]
    edited = [*cells[:at], edit, *cells[at + 1 :]]

    for cell in edited[at:]:
        run_cash_cell(cash_magics, cell, cells=edited)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(edited)

"""A cell run alone runs first the statements above it that change what it
reads inside a function, method or lambda the notebook defines, as Restart
and Run All does.

``lib.note(x)`` appends to ``lib.CONFIG["seen"]`` and returns its length.
``import lib`` and ``def f(x): return lib.note(x)`` in one cell, then ``a =
f(8)``, ``b = f(1)``: Run All gives ``b`` 2. Run alone in a fresh kernel,
``print(b)`` had cash import ``lib``, define ``f`` and run ``b = f(1)``:
``a = f(8)`` was left out, since nothing reads ``a`` and its text does not
name ``lib``, and ``b`` came out 1. The same through a method of a class the
notebook defines, and through a lambda; and a memo filled (``a =
outer(2)``, ``outer`` calling an ``lru_cache`` function) or a stream drawn
from (``a = take()``, ``take`` calling ``next(stream)``) inside a function
the call above names.

A stream the cache gives back stands where it was made, as one made again
does: the draws above the cell run again on it.

A draw left to run only if what it draws from turns out a stream now has
what else it reads made too: ``a = [next(stream) for _ in range(k)]`` below
``k = 2`` ran without ``k`` and stopped the cell on a NameError.

The expected value of each case is what plain Python gives running every
cell from the top.
"""

from __future__ import annotations

import sys

import pytest

from tests._cell_driver import run_cash_cell

MODULE = "lib_note_through"
LIB = 'CONFIG = {"seen": []}\ndef note(x):\n    CONFIG["seen"].append(x)\n    return len(CONFIG["seen"])\n'
IMPORT = f"import {MODULE} as lib"

CASES = {
    "a call above of a notebook function changing the module": (
        [f"{IMPORT}\ndef f(x):\n    return lib.note(x)", "a = f(8)", "b = f(1)"],
        "out = b",
    ),
    "a call above of a notebook function defined in its own cell": (
        [IMPORT, "def f(x):\n    return lib.note(x)", "a = f(8)", "b = f(1)"],
        "out = b",
    ),
    "a bare call above of a notebook function": (
        [f"{IMPORT}\ndef f(x):\n    return lib.note(x)", "f(8)", "b = f(1)"],
        "out = b",
    ),
    "a call above of a notebook function, the module read below": (
        [f"{IMPORT}\ndef f(x):\n    return lib.note(x)", "a = f(8)", "b = lib.note(1)"],
        "out = b",
    ),
    "a call above of a method of a notebook class": (
        [
            f"{IMPORT}\nclass Noter:\n    def add(self, x):\n        return lib.note(x)",
            "n = Noter()",
            "a = n.add(8)",
            "b = n.add(1)",
        ],
        "out = b",
    ),
    "a call above of a method of a notebook class, the module read below": (
        [
            f"{IMPORT}\nclass Noter:\n    def add(self, x):\n        return lib.note(x)",
            "n = Noter()",
            "a = n.add(8)",
            "b = lib.note(1)",
        ],
        "out = b",
    ),
    "calls above of a function, a lambda and a method": (
        [
            f"{IMPORT}\ndef f(x):\n    return lib.note(x)\ng = lambda x: lib.note(x)\n"
            "class Noter:\n    def add(self, x):\n        return lib.note(x)",
            "a = f(8)",
            "a2 = g(8)",
            "n = Noter()",
            "a3 = n.add(2)",
            "b = f(1)",
        ],
        "out = b",
    ),
    "a call above of a lambda, the module read below": (
        [f"{IMPORT}\ng = lambda x: lib.note(x)", "a = g(8)", "b = lib.note(1)"],
        "out = b",
    ),
    "a call above of a lambda": (
        [f"{IMPORT}\nf = lambda x: lib.note(x)", "a = f(8)", "b = f(1)"],
        "out = b",
    ),
}

#: Draws from a stream the kernel lacks that read another name too.
DRAWS = {
    "a draw above that reads another name": (
        ["stream = iter(range(10))", "k = 2", "a = [next(stream) for _ in range(k)]"],
        "out = next(stream)",
    ),
    "a draw above that reads a name bound above the stream": (
        ["k = 3", "stream = iter(range(10))", "a = [next(stream) for _ in range(k)]"],
        "out = next(stream)",
    ),
}

#: A memo filled, or a stream drawn from, inside a function the call above
#: names (no module of the user's).
THROUGH = {
    "a call above of a function calling a memo": (
        [
            "import functools\nBASE = 6\n@functools.lru_cache\ndef memo(x):\n    return x + BASE",
            "def outer(x):\n    return memo(x) * 10",
            "a = outer(2)",
            "BASE = 1",
            "b = memo(2)",
        ],
        "out = b",
    ),
    "a call above of a function drawing from a stream": (
        ["stream = iter(range(5, 40))\ndef take():\n    return next(stream)", "a = take()", "b = take()"],
        "out = b",
    ),
    "a call above of a function drawing from a stream, the stream read below": (
        ["stream = iter(range(5, 40))\ndef take():\n    return next(stream)", "a = take()", "b = next(stream)"],
        "out = b",
    ),
}

#: A stream made by a statement slow enough to be stored, so that after a
#: restart with the cache still holding it (the in-memory tier this
#: process keeps) it comes back from the cache rather than run again: what
#: made the cases above with a stream fail on a loaded machine.
STORED = {
    "a draw above from a stream that was stored": (
        ["import time\nstream = (time.sleep(0.6), iter(range(5, 40)))[1]", "a = next(stream)", "b = next(stream)"],
        "out = b",
    ),
    "a call above of a function drawing from a stream that was stored": (
        [
            "import time\nstream = (time.sleep(0.6), iter(range(5, 40)))[1]",
            "def take():\n    return next(stream)",
            "a = take()",
            "b = next(stream)",
        ],
        "out = b",
    ),
}

#: Positive control, right before the fix too: a notebook function above
#: that reads the module and changes nothing.
CONTROLS = {
    "a call above of a notebook function that only reads the module": (
        [f"{IMPORT}\ndef f(x):\n    return len(lib.CONFIG['seen']) + x", "a = f(8)", "b = lib.note(1)"],
        "out = b",
    ),
}


@pytest.fixture
def lib_module(tmp_path, monkeypatch):
    (tmp_path / f"{MODULE}.py").write_text(LIB, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(MODULE, None)
    yield
    sys.modules.pop(MODULE, None)


def _run_all_plain(cells: list[str]):
    """What ``out`` holds after every cell runs from the top in plain Python,
    on the module as a fresh import of it starts."""
    sys.modules.pop(MODULE, None)
    namespace: dict = {}
    for cell in cells:
        exec(compile(cell, "<cell>", "exec"), namespace)
    sys.modules.pop(MODULE, None)
    return namespace["out"]


def _restart(magics) -> None:
    """What a kernel restart leaves: no session state, none of the notebook's
    names, no module the notebook imported."""
    magics.tracking_state.reset_session_state()
    magics._upstream_checker.simulator.cache.reset()
    user_ns = magics.shell.user_ns
    for name in [n for n in user_ns if not n.startswith("_") and n not in ("In", "Out", "get_ipython", "exit", "quit")]:
        del user_ns[name]
    sys.modules.pop(MODULE, None)


def _fresh_kernel(magics, cells: list[str]) -> None:
    run_cash_cell(magics, cells[-1], cells=cells)


def _after_a_restart(magics, cells: list[str]) -> None:
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)
    expected = magics.shell.user_ns["out"]
    _restart(magics)
    assert expected == _run_all_plain(cells), "control: the top-to-bottom run"
    run_cash_cell(magics, cells[-1], cells=cells)


STARTS = pytest.mark.parametrize("start", [_fresh_kernel, _after_a_restart], ids=["fresh kernel", "after a restart"])


@STARTS
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_gives_what_run_all_gives(cash_magics, lib_module, case, start):
    above, reader = CASES[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@STARTS
@pytest.mark.parametrize("case", sorted(DRAWS))
def test_a_draw_above_that_reads_another_name_runs_with_that_name_made(cash_magics, case, start):
    above, reader = DRAWS[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@STARTS
@pytest.mark.parametrize("case", sorted(THROUGH))
def test_a_memo_filled_or_a_stream_drawn_through_a_function_above_gives_what_run_all_gives(cash_magics, case, start):
    above, reader = THROUGH[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@pytest.mark.parametrize("case", sorted(STORED))
def test_a_draw_above_from_a_stream_the_cache_gives_back_runs_again(cash_magics, case):
    above, reader = STORED[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    _after_a_restart(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@STARTS
@pytest.mark.parametrize("case", sorted(CONTROLS))
def test_a_notebook_function_that_only_reads_the_module_still_gives_what_run_all_gives(
    cash_magics, lib_module, case, start
):
    above, reader = CONTROLS[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@STARTS
def test_a_draw_above_from_what_turns_out_no_stream_brings_in_nothing_else_it_reads(cash_magics, start):
    cells = ["src = range(10)", "k = 2", "a = [next(iter(src)) for _ in range(k)]", "out = list(src)"]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected
    assert "k" not in cash_magics.shell.user_ns

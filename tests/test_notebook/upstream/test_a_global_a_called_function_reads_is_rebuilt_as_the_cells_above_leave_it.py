"""A cell run alone calls a function with the globals it reads as the cells
above the cell leave them, as Restart and Run All does.

``K = 3`` and ``def scaled(x): return x * K`` in one cell, ``K = 6`` in the
next, then ``print(scaled(2))``: Run All prints 12. Run alone in a fresh
kernel, the last cell had cash rebuild ``scaled`` and, from the ``def``, the
``K`` it reads -- found by looking up from the ``def``, which is the
``K = 3`` beside it. The ``K = 6`` below the ``def`` never ran, and the cell
printed 6. A function reads its globals when it is called, so they are
rebuilt as they stand where it is called.

A function under ``@functools.lru_cache`` is the same: the name holds the
wrapper, which calls the ``def``. Until the kernel held it again cash did
not look into a decorated ``def`` at all, so a call of one, in the cell run
or in a cell above it, read the global as it stood at the ``def``.

The expected value of each case is what plain Python gives running every
cell from the top.
"""

from __future__ import annotations

import pytest

from tests._cell_driver import run_cash_cell

LRU = "import functools\nBASE = 2\n@functools.lru_cache(maxsize=3)\ndef memo(x):\n    return x + BASE"
PLAIN = "BASE = 2\ndef memo(x):\n    return x + BASE"
SCALED = "K = 3\ndef scaled(x):\n    return x * K"

CASES = {
    "a global set again in a cell below its function": ([SCALED, "K = 6"], "out = scaled(2)"),
    "a global a helper of the function reads": (
        ["K = 3\ndef inner(x):\n    return x * K\ndef outer(x):\n    return inner(x) + 1", "K = 6"],
        "out = outer(2)",
    ),
    "a call above the rebinding keeps the value it had there": (
        [SCALED, "y = scaled(1)", "K = 6"],
        "out = (y, scaled(2))",
    ),
    "an lru_cache function called in the cell run": ([LRU, "BASE = 5"], "out = memo(1)"),
    "an lru_cache function called in a cell above": ([LRU, "BASE = 5\ni3 = memo(1)"], "out = i3"),
}

#: Positive controls, right before the fix too: a call in a cell above
#: reads the global there, not where the cell run is.
CONTROLS = {
    "an lru_cache function called above the rebinding": ([LRU, "i3 = memo(1)", "BASE = 5"], "out = i3"),
    "a plain function called in a cell above": ([PLAIN, "BASE = 5\ni3 = memo(1)"], "out = i3"),
    "a plain function called above the rebinding": ([PLAIN, "i3 = memo(1)", "BASE = 5"], "out = i3"),
}


def _run_all_plain(cells: list[str]):
    """What ``out`` holds after every cell runs from the top in plain Python."""
    namespace: dict = {}
    for cell in cells:
        exec(compile(cell, "<cell>", "exec"), namespace)
    return namespace["out"]


def _restart(magics) -> None:
    """What a kernel restart leaves: no session state, none of the notebook's names."""
    magics.tracking_state.reset_session_state()
    magics._upstream_checker.simulator.cache.reset()
    user_ns = magics.shell.user_ns
    for name in [n for n in user_ns if not n.startswith("_") and n not in ("In", "Out", "get_ipython", "exit", "quit")]:
        del user_ns[name]


def _fresh_kernel(magics, cells: list[str]) -> None:
    run_cash_cell(magics, cells[-1], cells=cells)


def _after_a_restart(magics, cells: list[str]) -> None:
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)
    assert magics.shell.user_ns["out"] == _run_all_plain(cells), "control: the top-to-bottom run"
    _restart(magics)
    run_cash_cell(magics, cells[-1], cells=cells)


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_in_a_fresh_kernel_gives_what_run_all_gives(cash_magics, case):
    above, reader = CASES[case]
    cells = [*above, reader]

    _fresh_kernel(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells)


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_after_a_restart_gives_what_run_all_gives(cash_magics, case):
    above, reader = CASES[case]
    cells = [*above, reader]

    _after_a_restart(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells)


@pytest.mark.parametrize("start", [_fresh_kernel, _after_a_restart], ids=["fresh kernel", "after a restart"])
@pytest.mark.parametrize("case", sorted(CONTROLS))
def test_a_call_in_a_cell_above_still_reads_the_global_there(cash_magics, case, start):
    above, reader = CONTROLS[case]
    cells = [*above, reader]

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells)

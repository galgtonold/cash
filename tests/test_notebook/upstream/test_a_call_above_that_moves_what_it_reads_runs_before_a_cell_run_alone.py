"""A cell run alone runs first the calls above it that change what they
call or draw from, as Restart and Run All does.

``@functools.lru_cache`` on ``def memo(x): return x + BASE`` with ``BASE =
6``, then ``a = memo(2)``, ``BASE = 1`` and ``b = memo(2)``: Run All gives
``b`` 8, the answer ``a``'s call left in the memo. Run alone in a fresh
kernel, ``print(b)`` had cash make ``memo`` again, run ``BASE = 1`` and
``b = memo(2)``, and leave ``a = memo(2)`` out, since nothing reads ``a``:
the memo was empty, and ``b`` came out 3. An iterator is the same:
``stream = iter(range(5, 40))``, ``a = next(stream)``, ``b = next(stream)``
gives ``b`` 6 from the top, and 5 when the draw for ``a`` is left out.

The expected value of each case is what plain Python gives running every
cell from the top.
"""

from __future__ import annotations

import pytest

from tests._cell_driver import run_cash_cell

LRU = "import functools\nBASE = 6\n@functools.lru_cache\ndef memo(x):\n    return x + BASE"
PLAIN = "BASE = 6\ndef memo(x):\n    return x + BASE"
STREAM = "stream = iter(range(5, 40))"

CASES = {
    "an lru_cache call above a rebinding of the global it reads": (
        [LRU, "a = memo(2)", "BASE = 1", "b = memo(2)"],
        "out = b",
    ),
    "an lru_cache call above, called again in the cell run": ([LRU, "a = memo(2)", "BASE = 1"], "out = memo(2)"),
    "an lru_cache call on a name a cell above it sets": (
        [LRU, "k = 2", "a = memo(k)", "BASE = 1", "b = memo(2)"],
        "out = b",
    ),
    "an lru_cache with a size, called above": (
        [LRU.replace("lru_cache", "lru_cache(maxsize=3)"), "a = memo(2)", "BASE = 1", "b = memo(2)"],
        "out = b",
    ),
    "a draw from an iterator in a cell above": ([STREAM, "a = next(stream)", "b = next(stream)"], "out = b"),
    "two draws from an iterator in one cell": ([STREAM, "a = next(stream)\nb = next(stream)"], "out = b"),
}

#: Positive controls, right before the fix too: a plain function's call
#: above changes nothing a later call reads, and a generator was already
#: taken for a stream.
CONTROLS = {
    "a plain function called above a rebinding of its global": (
        [PLAIN, "a = memo(2)", "BASE = 1", "b = memo(2)"],
        "out = b",
    ),
    "a draw from a generator in a cell above": (
        ["def g():\n    yield from range(5, 40)\nstream = g()", "a = next(stream)", "b = next(stream)"],
        "out = b",
    ),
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


@pytest.mark.parametrize("start", [_fresh_kernel, _after_a_restart], ids=["fresh kernel", "after a restart"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_gives_what_run_all_gives(cash_magics, case, start):
    above, reader = CASES[case]
    cells = [*above, reader]

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells)


@pytest.mark.parametrize("start", [_fresh_kernel, _after_a_restart], ids=["fresh kernel", "after a restart"])
@pytest.mark.parametrize("case", sorted(CONTROLS))
def test_a_case_cash_already_ran_right_still_gives_what_run_all_gives(cash_magics, case, start):
    above, reader = CONTROLS[case]
    cells = [*above, reader]

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells)

"""After a restart, a cell run alone calls a ``@cash.cache`` function with
the globals its body reads as the cells above the cell leave them, as
Restart and Run All does.

``RATE = 3`` and ``@cash.cache def priced(x): return x * RATE`` in one cell,
``RATE = 1`` and ``s = {1, priced(5)}`` in the next, then ``print(sorted(s))``:
Run All prints ``[1, 5]``. After a restart the last cell run alone printed
``[1, 15]``, silently, and the same function without the decorator was
right. A call of a ``@cash.cache`` function changes what its wrapper holds,
so a run records the statement as changing ``priced`` and the simulation
moves the name's lineage on. The rebuild looked up the ``def`` the name
holds under that new lineage, found none, did not see that the call reads
``RATE``, and ran ``s = ...`` without the ``RATE = 1`` above it. A plain
function an attribute was set on (``priced.tag = 1``) moved the same way.

The record of what a run changed is metadata a later kernel reads, which
only a file tier keeps; the expected value of each case is what plain
Python gives running every cell from the top.
"""

from __future__ import annotations

import pytest

from cash.backends.file_backend import FileBackend
from tests._cell_driver import run_cash_cell

CACHED = "import cash\nRATE = 3\n@cash.cache\ndef priced(x):\n    return x * RATE"
LRU = "import functools\nRATE = 3\n@functools.lru_cache\ndef priced(x):\n    return x * RATE"

CASES = {
    "a call in a cell below the rebinding": ([CACHED, "RATE = 1\ns = {1, priced(5)}"], "out = sorted(s)"),
    "a call before and after the rebinding": (
        [CACHED, "a = priced(1)", "RATE = 1\nb = priced(5)"],
        "out = (a, b)",
    ),
    "a call in the cell run": ([CACHED, "a = priced(1)", "RATE = 1"], "out = priced(5)"),
    "a plain function an attribute was set on": (
        ["RATE = 3\ndef priced(x):\n    return x * RATE", "priced.tag = 1", "RATE = 1\ns = priced(5)"],
        "out = s",
    ),
}

#: Right before the fix too: ``functools.lru_cache``'s wrapper is no
#: function of Python's, so no call of it moves the name.
CONTROLS = {
    "an lru_cache function": ([LRU, "RATE = 1\ns = {1, priced(5)}"], "out = sorted(s)"),
    "a call above the rebinding keeps the value it had there": (
        [CACHED, "a = priced(1)", "RATE = 1"],
        "out = a",
    ),
}


@pytest.fixture
def clean_backend(tmp_path):
    """A file backend: what a run changed is kept for a later kernel as
    metadata alone, which only a file tier keeps."""
    backend = FileBackend(cache_dir=str(tmp_path / "cache"))
    yield backend
    backend.clear()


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
    magics._upstream_checker.simulator.probe.reset()
    user_ns = magics.shell.user_ns
    for name in [n for n in user_ns if not n.startswith("_") and n not in ("In", "Out", "get_ipython", "exit", "quit")]:
        del user_ns[name]


def _after_a_restart(magics, cells: list[str]) -> None:
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)
    assert magics.shell.user_ns["out"] == _run_all_plain(cells), "control: the top-to-bottom run"
    _restart(magics)
    run_cash_cell(magics, cells[-1], cells=cells)


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_after_a_restart_gives_what_run_all_gives(cash_magics, case):
    above, reader = CASES[case]
    cells = [*above, reader]

    _after_a_restart(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells)
    assert cash_magics.shell.user_ns["RATE"] == 1


@pytest.mark.parametrize("case", sorted(CONTROLS))
def test_a_control_run_alone_after_a_restart_gives_what_run_all_gives(cash_magics, case):
    above, reader = CONTROLS[case]
    cells = [*above, reader]

    _after_a_restart(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == _run_all_plain(cells)

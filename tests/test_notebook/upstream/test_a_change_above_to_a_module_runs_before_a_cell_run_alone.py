"""A cell run alone runs first the statements above it that change a module
of the user's the plan imports again, as Restart and Run All does.

``lib.note(x)`` appends to ``lib.CONFIG["seen"]`` and returns its length.
``import lib``, ``a = lib.note(8)``, ``b = lib.note(1)``: Run All gives
``b`` 2. Run alone in a fresh kernel, ``print(b)`` had cash import ``lib``
and run ``b = lib.note(1)`` on the module as its import left it: ``a =
lib.note(8)`` was left out, since nothing reads ``a``, and ``b`` came out
1. The kernel had no ``lib`` to tell that the call changes it; once the
plan has imported it, it can.

The expected value of each case is what plain Python gives running every
cell from the top.
"""

from __future__ import annotations

import sys

import pytest

from tests._cell_driver import run_cash_cell

MODULE = "lib_note_alone"
LIB = 'CONFIG = {"seen": []}\ndef note(x):\n    CONFIG["seen"].append(x)\n    return len(CONFIG["seen"])\n'
IMPORT = f"import {MODULE} as lib"

CASES = {
    "a call above of a function changing the module": ([IMPORT, "a = lib.note(8)", "b = lib.note(1)"], "out = b"),
    "a call above changing the module, read where nothing is bound": (
        [IMPORT, "lib.note(8)", "b = lib.note(1)"],
        "out = b",
    ),
    "an append above to data the module holds": (
        [IMPORT, "lib.CONFIG['seen'].append(3)", "b = len(lib.CONFIG['seen'])"],
        "out = b",
    ),
    "a call above of a function taken from the module": (
        [f"from {MODULE} import note", "a = note(8)", "b = note(1)"],
        "out = b",
    ),
}

#: Positive control, right before the fix too: a call above that reads the
#: module and changes nothing.
CONTROLS = {
    "a call above that only reads the module": (
        [IMPORT, "a = len(lib.CONFIG['seen'])", "b = lib.note(1)"],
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


@pytest.mark.parametrize("start", [_fresh_kernel, _after_a_restart], ids=["fresh kernel", "after a restart"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_gives_what_run_all_gives(cash_magics, lib_module, case, start):
    above, reader = CASES[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@pytest.mark.parametrize("start", [_fresh_kernel, _after_a_restart], ids=["fresh kernel", "after a restart"])
@pytest.mark.parametrize("case", sorted(CONTROLS))
def test_a_call_above_that_only_reads_the_module_still_gives_what_run_all_gives(cash_magics, lib_module, case, start):
    above, reader = CONTROLS[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected

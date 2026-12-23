"""A cell holding the same change as a cell above it does not take its first
run for a re-run of that cell.

``i = lib.note([1])`` (which appends to a list in ``lib``), then two cells
``lib.FACTOR = i``. The second's statement has the text of the one that
last changed ``lib``, which consumed ``lib`` before it: cash took the
second cell for that statement run again on its own output and rebuilt
``lib`` from the top, calling ``note`` a second time, so ``i`` was 2 where
plain Python has 1. The lineage the cells above leave ``lib`` with is the
one it holds: the cell starts from it, as on a run from the top.
"""

from __future__ import annotations

import sys

import pytest

from tests._cell_driver import run_cash_cell

LIB = 'CONFIG = {"seen": []}\ndef note(x):\n    CONFIG["seen"].append(x)\n    return len(CONFIG["seen"])\n'
CELLS = ["import lib_note_twice as lib", "i = lib.note([1])", "lib.FACTOR = i", "lib.FACTOR = i", "print('got', i)"]


@pytest.fixture
def lib_module(tmp_path, monkeypatch):
    (tmp_path / "lib_note_twice.py").write_text(LIB, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield
    sys.modules.pop("lib_note_twice", None)


def test_the_call_above_runs_once(cash_magics, capsys, lib_module):
    ids = [f"c{n}" for n in range(len(CELLS))]

    for n, cell in enumerate(CELLS):
        run_cash_cell(cash_magics, cell, cells=CELLS, cell_ids=ids, cell_id=ids[n])

    assert "got 1" in capsys.readouterr().out
    assert cash_magics.shell.user_ns["lib"].CONFIG["seen"] == [[1]]

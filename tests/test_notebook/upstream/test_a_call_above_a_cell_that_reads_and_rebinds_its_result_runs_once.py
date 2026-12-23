"""A call above a cell that reads its result and then binds the name again
runs once on a run from the top.

``i = logged(1)``, then a cell ``print(i)`` / ``i = 5``: reading ``i`` and
binding it again is what a swap does (``a, b = b, a``), and a swap cell run
again holds its own output, so cash rebuilt ``i`` before the cell ran. On
the cell's first run ``i`` is what the cell above left: the call ran a
second time, ``LOG`` held ``[1, 1]`` and the cell printed 2 where plain
Python prints 1. A file the call appends to was written twice, and a call
reading a list a cell between changed (``CFG.append(i)``) answered
differently. The cell run again still gets ``i`` as the cells above leave
it.
"""

from __future__ import annotations

from tests._cell_driver import run_cash_cell

LOGGED = "LOG = []\ndef logged(x):\n    LOG.append(x)\n    return len(LOG)"


def _run_all(magics, cells: list[str]) -> None:
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)


def test_a_call_with_an_effect_runs_once(cash_magics, capsys):
    cells = [LOGGED, "i = logged(1)", "print('got', i)\ni = 5", "print('log', LOG)"]

    _run_all(cash_magics, cells)

    out = capsys.readouterr().out
    assert "got 1" in out
    assert "log [1]" in out
    assert cash_magics.shell.user_ns["LOG"] == [1]


def test_a_call_writing_a_file_writes_it_once(cash_magics, tmp_path):
    path = tmp_path / "n.txt"
    cells = [f"i = open({str(path)!r}, 'a').write('x')", "j = [i]\ni = 1"]

    _run_all(cash_magics, cells)

    assert path.read_text(encoding="utf-8") == "x"
    assert cash_magics.shell.user_ns["j"] == [1]


def test_a_call_reading_a_list_changed_between_keeps_its_answer(cash_magics):
    cells = [
        "CFG = [1]\ndef rated(x):\n    return x + len(CFG)",
        "i = rated(2)",
        "CFG.append(i)",
        "j = i\ni = 1",
    ]

    _run_all(cash_magics, cells)

    assert cash_magics.shell.user_ns["j"] == 3


def test_the_cell_run_again_reads_what_the_cells_above_leave(cash_magics, capsys):
    """Positive control: run again, the cell holds its own ``i = 5``, and
    gets ``i`` back as the cells above leave it, as Run All gives it."""
    cells = ["x = 3", "i = x * 2", "print('got', i)\ni = 5"]
    _run_all(cash_magics, cells)
    capsys.readouterr()

    run_cash_cell(cash_magics, cells[2], cells=cells)

    assert "got 6" in capsys.readouterr().out
    assert cash_magics.shell.user_ns["i"] == 5

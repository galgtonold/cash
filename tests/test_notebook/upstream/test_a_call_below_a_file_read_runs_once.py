"""A call with an effect below a cell that reads a file runs once on a run
from the top.

``n = len(open(p).read())``, then ``r = keep(n)`` with ``keep`` appending to
a list: on the first run from the top the call ran twice and the list held
``[4, 4]`` where plain Python gives ``[4]``. The upstream check keyed the
call with ``K`` as the call had left it, not as the run keyed it before the
call, so it found nothing the run recorded under that key and took the file
``n`` was read from for one the statement read itself: the lineage it gave
``r`` was not the run's, and the call ran again before ``print(r)``.
"""

from __future__ import annotations

from tests._cell_driver import run_cash_cell

KEEP = "K = []\ndef keep(x):\n    K.append(x)\n    return 1"


def _run_all(magics, cells: list[str]) -> None:
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)


def test_a_call_on_a_value_read_from_a_file_runs_once(cash_magics, tmp_path):
    path = tmp_path / "o.txt"
    cells = [
        f"with open({str(path)!r}, 'w') as f:\n    f.write('abcd')",
        KEEP,
        f"n = len(open({str(path)!r}).read())",
        "r = keep(n)",
        "print(r)",
        "print(K)",
    ]

    _run_all(cash_magics, cells)

    assert cash_magics.shell.user_ns["K"] == [4]


def test_a_call_on_a_plain_value_runs_once(cash_magics):
    """Positive control: with no file read above, the call ran once already."""
    cells = [KEEP, "n = len('abcd')", "r = keep(n)", "print(r)", "print(K)"]

    _run_all(cash_magics, cells)

    assert cash_magics.shell.user_ns["K"] == [4]

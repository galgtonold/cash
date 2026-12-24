"""A change a loop makes through one name is no re-run of a cell below that
changes another name for the same object.

``n = [l]`` and ``m = [l]``, then ``for i in range(2): l.append(i)``,
then ``n.append(5)``. The loop changes ``n`` through ``l``, but the
content ``n`` was last recorded with stayed the one it was made with, so
the append's first run looked like a re-run on its own earlier output.
``l`` and ``n`` were rebuilt from the top, which left ``m`` on the old
list, and the next cell's rebuild ran ``n.append(5)`` again: plain Python
prints ``[[1, 0, 1]] [[1, 0, 1], 5]``. The same happens to a list read
from a file with a second name (``l1 = l3``): the file written again
below was read again, and ``l3`` held the new file's length.
"""

from __future__ import annotations

from tests._cell_driver import run_cash_cell

ALIASES = ["l = [1]\nn = [l]", "m = [l]", "for i in range(2):\n    l.append(i)", "n.append(5)", "print(m, n)"]

FILE_READ = [
    "def save(items):\n    with open('out.txt', 'w') as f:\n        f.write('\\n'.join(map(str, items)))\nsave([4])",
    "l3 = [len(open('out.txt').read()), 2]\nl1 = l3",
    "r = save(l3)",
    "for i in range(3):\n    l1.append(i)",
    "l3.append(5)\nprint(l3)",
]


def _run_all(cash_magics, cells: list[str]) -> list[str]:
    ids = [f"c{n}" for n in range(len(cells))]
    for n, cell in enumerate(cells):
        run_cash_cell(cash_magics, cell, cells=cells, cell_ids=ids, cell_id=ids[n])
    return ids


def test_the_append_below_the_loop_runs_once(cash_magics, capsys):
    _run_all(cash_magics, ALIASES)

    assert "[[1, 0, 1]] [[1, 0, 1], 5]\n" in capsys.readouterr().out
    ns = cash_magics.shell.user_ns
    assert ns["m"][0] is ns["l"]
    assert ns["n"][0] is ns["l"]


def test_a_rerun_of_the_append_still_starts_from_the_cells_above(cash_magics, capsys):
    ids = _run_all(cash_magics, ALIASES)
    capsys.readouterr()

    run_cash_cell(cash_magics, ALIASES[3], cells=ALIASES, cell_ids=ids, cell_id=ids[3])

    assert cash_magics.shell.user_ns["n"] == [[1, 0, 1], 5]


def test_a_list_read_from_a_file_keeps_the_value_it_was_read_with(cash_magics, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    _run_all(cash_magics, FILE_READ)

    assert "[1, 2, 0, 1, 2, 5]\n" in capsys.readouterr().out
    ns = cash_magics.shell.user_ns
    assert ns["l1"] is ns["l3"]

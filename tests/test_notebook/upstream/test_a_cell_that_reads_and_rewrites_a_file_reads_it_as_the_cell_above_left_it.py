"""A cell that reads a file and then writes it again, run a second time,
reads the file as the cell above it left it.

``l = [2]`` and a write of ``'5'`` to ``o.txt``; then a cell
``i = len(open('o.txt').read())``, ``l.append(i)``,
``n = open('o.txt', 'w').write('abcde')``, ``print(l)``. Run again after
Run All, the cell rebuilds ``l`` from the cell above, and the read ran on
the file the cell's own write had left: it printed ``[2, 5]`` where
running the cells from the top prints ``[2, 1]``.
"""

from __future__ import annotations

from tests._cell_driver import run_cash_cell

CELLS = [
    "l = [2]\nwith open('o.txt', 'w') as f:\n    f.write('5')",
    "i = len(open('o.txt').read())\nl.append(i)\nn = open('o.txt', 'w').write('abcde')\nprint(l)",
]

IDS = [f"c{n}" for n in range(len(CELLS))]


def _printed(capsys) -> list[str]:
    return [line for line in capsys.readouterr().out.splitlines() if line.startswith("[")]


def _run(cash_magics, n: int, cells: list[str] = CELLS) -> None:
    run_cash_cell(cash_magics, cells[n], cells=cells, cell_ids=IDS, cell_id=IDS[n])


def test_the_cell_run_again_reads_the_file_the_cell_above_left(cash_magics, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for n in range(len(CELLS)):
        _run(cash_magics, n)
    assert _printed(capsys) == ["[2, 1]"]

    _run(cash_magics, 1)

    assert _printed(capsys) == ["[2, 1]"]
    assert cash_magics.shell.user_ns["l"] == [2, 1]
    # The cell's own write runs again after the read, as from the top.
    assert (tmp_path / "o.txt").read_text(encoding="utf-8") == "abcde"


def test_a_cell_that_rebuilds_nothing_reads_the_file_as_it_is(cash_magics, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cells = [CELLS[0], "i = len(open('o.txt').read())\nm = [i]\nn = open('o.txt', 'w').write('abcde')\nprint(m)"]
    for n in range(len(cells)):
        _run(cash_magics, n, cells)
    assert _printed(capsys) == ["[1]"]

    _run(cash_magics, 1, cells)

    # As plain Python runs it again: the file the cell's last run wrote.
    assert _printed(capsys) == ["[5]"]
    assert (tmp_path / "o.txt").read_text(encoding="utf-8") == "abcde"


def test_a_list_restored_from_the_cache_reads_the_file_as_the_cell_above_left_it(
    cash_magics, cash_instance, capsys, tmp_path, monkeypatch
):
    # Every statement cached: the repair restores ``l`` instead of running
    # the cell above again.
    cash_instance.config.min_execution_time_to_cache_seconds = 0.0
    monkeypatch.chdir(tmp_path)
    for n in range(len(CELLS)):
        _run(cash_magics, n)
    assert _printed(capsys) == ["[2, 1]"]

    _run(cash_magics, 1)

    assert _printed(capsys) == ["[2, 1]"]
    assert (tmp_path / "o.txt").read_text(encoding="utf-8") == "abcde"

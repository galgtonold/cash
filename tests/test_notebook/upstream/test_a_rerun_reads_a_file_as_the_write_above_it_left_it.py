"""A statement the repair runs again reads a file as the write above it left
it, not as a write below it left it.

``open('o.txt', 'w').write('abcd')``, then ``l = [len(open('o.txt').read()),
2]``, then ``n = [open('o.txt', 'w').write('xy'), [l]]``, then a cell
``l.append(9)`` and ``print(sum(l))``. Run again after Run All, the last
cell rebuilds ``l`` from the cells above, and the read ran on the file the
write below it had left: ``l`` held 2 where running the cells from the top
gives 4, and the cell printed 13 where plain Python prints 15.
"""

from __future__ import annotations

from tests._cell_driver import run_cash_cell

CELLS = [
    "with open('o.txt', 'w') as f:\n    f.write('abcd')",
    "l = [len(open('o.txt').read()), 2]",
    "n = [open('o.txt', 'w').write('xy'), [l]]",
    "l.append(9)\ni = sum(l)\nprint(i)",
]

IDS = [f"c{n}" for n in range(len(CELLS))]


def _printed(capsys) -> list[str]:
    return [line for line in capsys.readouterr().out.splitlines() if line.isdigit()]


def _run(cash_magics, n: int, cells: list[str] = CELLS) -> None:
    run_cash_cell(cash_magics, cells[n], cells=cells, cell_ids=IDS, cell_id=IDS[n])


def test_the_last_cell_run_again_reads_the_file_the_write_above_left(cash_magics, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for n in range(len(CELLS)):
        _run(cash_magics, n)
    assert _printed(capsys) == ["15"]

    _run(cash_magics, 3)

    assert _printed(capsys) == ["15"]
    ns = cash_magics.shell.user_ns
    assert ns["l"] == [4, 2, 9]
    assert ns["n"][1][0] is ns["l"]
    # The write below the read runs again after it, as from the top.
    assert (tmp_path / "o.txt").read_text(encoding="utf-8") == "xy"


def test_a_file_no_write_below_changes_is_read_as_it_is(cash_magics, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cells = [CELLS[0], CELLS[1], "n = [l]", CELLS[3]]
    for n in range(len(cells)):
        _run(cash_magics, n, cells)
    capsys.readouterr()

    _run(cash_magics, 3, cells)

    assert _printed(capsys) == ["15"]
    assert (tmp_path / "o.txt").read_text(encoding="utf-8") == "abcd"

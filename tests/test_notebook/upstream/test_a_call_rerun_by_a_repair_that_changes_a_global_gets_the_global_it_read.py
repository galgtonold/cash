"""A statement a repair runs again, whose call changes a global in place,
runs on that global as the cells above it left it.

``l = [keep(1)]`` with ``keep`` appending to ``K``, and a cell below that
reads ``l`` and appends to it. Run alone a second time, the repair re-ran
``l = [keep(1)]`` to undo the append, on the ``K`` its first run had left:
``keep`` returned 2 and the cell printed ``{2}``, where plain Python
prints ``{1}``.
"""

from __future__ import annotations

from tests._cell_driver import run_cash_cell

CELLS = [
    "K = []\ndef keep(x):\n    K.append(x)\n    return len(K)",
    "l = [keep(1)]",
    "s = set(l)\nl.append(5)",
]


def test_the_cell_below_run_alone_twice_sees_the_first_call(cash_magics, mock_shell):
    ns = mock_shell.user_ns
    for _ in range(3):
        run_cash_cell(cash_magics, CELLS[2], cells=CELLS)
        assert ns["s"] == {1}
        assert ns["l"] == [1, 5]
        assert ns["K"] == [1]


def test_a_global_the_call_only_reads_is_not_rebuilt(cash_magics, mock_shell):
    """Positive control: a callee that only reads ``K`` needs no ``K = []``
    run again, and ``K`` stays the object the cells above left."""
    cells = [
        "K = [7]\ndef peek(x):\n    return len(K) + x",
        "l = [peek(1)]",
        "s = set(l)\nl.append(5)",
    ]
    ns = mock_shell.user_ns
    run_cash_cell(cash_magics, cells[2], cells=cells)
    before = ns["K"]
    run_cash_cell(cash_magics, cells[2], cells=cells)
    assert ns["s"] == {2}
    assert ns["K"] is before

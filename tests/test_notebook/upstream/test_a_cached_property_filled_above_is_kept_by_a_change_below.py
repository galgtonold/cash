"""A ``functools.cached_property`` a cell fills keeps its value when a cell
below changes the object in place.

``lazy = Lazy([1])``, ``s4 = {lazy.total}``, ``lazy.items.append(6)``,
``n6 = [lazy.total]``: a plain kernel gives ``{10}`` and ``[10]``, the
property computed once. On the first Run All cash gave ``[16]``. Reading
``lazy.total`` stores the answer on the object, so before the append the
object's content no longer matched what it was when ``lazy`` was bound,
and the check that catches a cell run again over its own last change took
the append to have run already. It rebuilt ``lazy`` without the stored
total, and the next read computed it again over ``[1, 6]``.

That check now leaves a value alone when the last statement that wrote it
is in a cell above: this cell has not changed it since. Run on its own
again, the cell still starts from what the cells above give.
"""

from tests._cell_driver import run_cash_cell

LAZY = (
    "import functools\n"
    "class Lazy:\n"
    "    def __init__(self, items):\n"
    "        self.items = items\n"
    "    @functools.cached_property\n"
    "    def total(self):\n"
    "        return sum(self.items) + 9\n"
    "lazy = Lazy([1])"
)
CELLS = [LAZY, "s4 = {lazy.total}", "lazy.items.append(6)", "n6 = [lazy.total]"]


def _run_all(magics):
    for cell in CELLS:
        run_cash_cell(magics, cell, cells=CELLS)


def test_every_run_all_keeps_the_first_total(cash_magics, mock_shell):
    for _ in range(3):
        _run_all(cash_magics)
        assert mock_shell.user_ns["s4"] == {10}
        assert mock_shell.user_ns["n6"] == [10]
        assert mock_shell.user_ns["lazy"].items == [1, 6]


def test_the_change_run_on_its_own_again_starts_from_the_cells_above(cash_magics, mock_shell):
    """The check still does its work: the append runs once over what the
    cells above leave, not over its own last run."""
    _run_all(cash_magics)
    run_cash_cell(cash_magics, CELLS[2], cells=CELLS)
    assert mock_shell.user_ns["lazy"].items == [1, 6]

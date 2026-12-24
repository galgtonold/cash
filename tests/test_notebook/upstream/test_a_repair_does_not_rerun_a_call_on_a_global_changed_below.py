"""A repair does not re-run a statement whose called function reads a
global that a statement below it changed in place.

``CFG = {'k': 6}`` with ``def add(x): return x + CFG['k']``, then ``t =
{'a': add(6)}``, then ``CFG['k'] = 0``, a cell printing ``t`` and ``t['b'] =
1``: Run All, then the print cell alone. Every plain run has ``t['a'] ==
12``. The last cell changed ``t`` in place, so the print cell's check
rebuilt ``t`` by running ``t = {'a': add(6)}`` again, and ``add`` read the
``0`` set below it: the cell printed ``{'a': 6}``. Bound anew below (``CFG =
...``), the global's producers are re-run around the reader; changed in
place, no re-run gives what a run from the top gives, so the repair is
refused and the cell runs on the values in memory (``NOTEBOOK-REPAIR-GAP``).

The same reader drawing from an iterator in the cell that changes the
global (``t = [add(6), next(stream)]`` then ``CFG['k'] = 0``) needs no
repair at all: the simulation moved the iterator on by a key that read
``CFG`` as the kernel holds it now, not as the run read it, so the iterator
came out at another lineage than the run left it at, and the next cell's
check ran the reader again, with ``0``: ``[6, 1]`` where plain Python
prints ``[12, 1]``.

With every statement stored, that cell run again had its check take the
entry of the change below the reader as what the global holds, so the
reader's function ran on the changed value.

Each statement takes under a millisecond, below the store floor; but for
the test that stores every step, the floor is pinned out of reach so that a
stall on a busy machine cannot store one and turn the repair into a
restore.
"""

import pytest

from cash.notebook.upstream.replay import UpstreamRepairGap
from tests._cell_driver import run_cash_cell

SETUP = "CFG = {'k': 6}\ndef add(x):\n    return x + CFG['k']"


@pytest.fixture(autouse=True)
def _nothing_stored(cash_instance):
    """No statement gets an entry, however long a stall makes it measure,
    so a repair has to re-run the reader."""
    cash_instance.config.min_execution_time_to_cache_seconds = 3600.0


def _run_all(magics, cells):
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)


def test_a_reader_above_an_in_place_change_is_not_run_again(cash_magics, mock_shell):
    cells = [SETUP, "t = {'a': add(6)}", "CFG['k'] = 0", "u = repr(t)", "t['b'] = 1"]
    _run_all(cash_magics, cells)
    assert mock_shell.user_ns["u"] == "{'a': 12}"
    with pytest.raises(UpstreamRepairGap, match="CFG"):
        run_cash_cell(cash_magics, cells[3], cells=cells)
    # Nothing re-ran: ``t`` is what the cells left in memory.
    assert mock_shell.user_ns["t"] == {"a": 12, "b": 1}


def test_a_reader_drawing_from_an_iterator_in_the_changing_cell_is_left_as_it_ran(cash_magics, mock_shell):
    cells = [
        "stream = iter(range(1, 40))",
        SETUP,
        "t = [add(6), next(stream)]\nCFG['k'] = 0",
        "u = repr(t)",
    ]
    _run_all(cash_magics, cells)
    assert mock_shell.user_ns["u"] == "[12, 1]"
    assert next(mock_shell.user_ns["stream"]) == 2


def test_a_global_bound_anew_below_still_lets_the_reader_run_again(cash_magics, mock_shell):
    """The positive control: ``K = 0`` below rebinds the global, so the
    repair runs its producers around the reader and rebuilds ``t`` as the
    cells above leave it."""
    cells = ["K = 6\ndef add(x):\n    return x + K", "t = {'a': add(6)}", "K = 0", "u = repr(t)", "t['b'] = 1"]
    _run_all(cash_magics, cells)
    run_cash_cell(cash_magics, cells[3], cells=cells)
    assert mock_shell.user_ns["u"] == "{'a': 12}"
    assert mock_shell.user_ns["K"] == 0


def test_without_the_change_below_the_reader_is_run_again(cash_magics, mock_shell):
    """The same cells with nothing below the reader changing what its
    function reads rebuild ``t`` as before."""
    cells = [SETUP, "t = {'a': add(6)}", "zz = 0", "u = repr(t)", "t['b'] = 1"]
    _run_all(cash_magics, cells)
    run_cash_cell(cash_magics, cells[3], cells=cells)
    assert mock_shell.user_ns["u"] == "{'a': 12}"


def test_a_change_below_to_a_part_the_function_does_not_read_lets_the_reader_run_again(cash_magics, mock_shell):
    """``CFG['n'] = 0`` below, and ``add`` reads only ``CFG['k']``: a re-run
    reads what a run from the top reads there, so the repair runs."""
    cells = [
        "CFG = {'k': 6, 'n': 1}\ndef add(x):\n    return x + CFG['k']",
        "t = {'a': add(6)}",
        "CFG['n'] = 0",
        "u = repr(t)",
        "t['b'] = 1",
    ]
    _run_all(cash_magics, cells)
    run_cash_cell(cash_magics, cells[3], cells=cells)
    assert mock_shell.user_ns["u"] == "{'a': 12}"


def test_a_change_below_through_a_method_of_the_global_is_refused(cash_magics, mock_shell):
    """``CFG.update(k=0)`` may change any part, so the repair is refused as
    for ``CFG['k'] = 0``."""
    cells = [SETUP, "t = {'a': add(6)}", "CFG.update(k=0)", "u = repr(t)", "t['b'] = 1"]
    _run_all(cash_magics, cells)
    with pytest.raises(UpstreamRepairGap, match="CFG"):
        run_cash_cell(cash_magics, cells[3], cells=cells)
    assert mock_shell.user_ns["t"] == {"a": 12, "b": 1}


def test_a_cell_run_again_does_not_take_a_later_statement_s_entry_for_what_its_function_reads(
    cash_magics, cash_instance, monkeypatch, mock_shell
):
    """Every step stored (as on a loaded machine), the cell holding the
    reader and the change run again: the check found the entry of
    ``OPS['inc'] = ...``, below the reader in the cell, and took ``OPS`` as
    restored by it, so ``apply_op`` ran on the changed ``OPS``: ``{'k1': 0,
    ...}`` where a run from the top gives 12. The reader's function reads
    ``OPS`` first, so it is rebuilt before the cell runs."""
    from cash.backends.persistence_policy import PersistencePolicy

    monkeypatch.setattr(PersistencePolicy, "too_cheap_to_store", lambda self, compute_s: False)
    cash_instance.config.min_execution_time_to_cache_seconds = 0.0
    cells = [
        "stream = iter([1])",
        "OPS = {'inc': 6}\ndef apply_op(name, x):\n    return x + OPS[name]",
        "t = repr({'k1': apply_op('inc', 6), 'k2': next(stream)})\nOPS['inc'] = -6",
    ]
    _run_all(cash_magics, cells)
    assert mock_shell.user_ns["t"] == "{'k1': 12, 'k2': 1}"
    run_cash_cell(cash_magics, cells[2], cells=cells)
    assert mock_shell.user_ns["t"] == "{'k1': 12, 'k2': 1}"
    assert mock_shell.user_ns["OPS"] == {"inc": -6}


def test_a_log_the_class_keeps_itself_does_not_stop_the_repair(cash_magics, mock_shell):
    """``C``'s method appends to ``CALLS``, and a cell below calls it: what
    ``CALLS`` holds is what the methods did, not a setting ``c = C(a=1)``
    computes from, so rebuilding ``c`` re-runs it."""
    cells = [
        "CALLS = []\nclass C(dict):\n    def get(self, k):\n        CALLS.append(k)\n        return dict.get(self, k)",
        "c = C(a=1)",
        "v = c.get('a')",
        "u = repr(c)",
        "c['b'] = 2",
    ]
    _run_all(cash_magics, cells)
    run_cash_cell(cash_magics, cells[3], cells=cells)
    assert mock_shell.user_ns["u"] == "{'a': 1}"


def test_a_change_below_made_through_a_helper_is_refused(cash_magics, mock_shell):
    """``set_k(0)`` below does ``CFG['k'] = 0`` in its body: the cell's text
    never spells ``CFG``, yet the kernel holds the changed ``CFG``, and the
    re-run of ``t = {'a': add(6)}`` read it: ``{'a': 6}`` where plain
    Python has 12. Refused as for the change spelled in the cell."""
    cells = [
        SETUP + "\ndef set_k(v):\n    CFG['k'] = v",
        "t = {'a': add(6)}",
        "set_k(0)",
        "u = repr(t)",
        "t['b'] = 1",
    ]
    _run_all(cash_magics, cells)
    assert mock_shell.user_ns["u"] == "{'a': 12}"
    with pytest.raises(UpstreamRepairGap, match="CFG"):
        run_cash_cell(cash_magics, cells[3], cells=cells)
    assert mock_shell.user_ns["t"] == {"a": 12, "b": 1}

"""A global that a cell's function reads, changed in place below the
reader, does not reach the reader when cash runs it again.

``add(x)`` returns ``x + CFG['k']`` with ``CFG = {'k': 6}``. A cell holding
``t = [add(6), next(stream)]`` and then ``CFG['k'] = 0`` printed ``[6, 1]``
in the cell below on a first Run All, where plain Python prints ``[12,
1]``: the check before that cell moved ``stream`` on by a key that read
``CFG`` as the kernel holds it after the cell, found the iterator elsewhere
than the run left it, and ran the reader again with ``0``. With the change
in its own cell and ``t`` changed in place below the print, running the
print cell alone after Run All rebuilt ``t`` the same way and printed
``{'a': 6}``. Now the first needs no repair, and the second refuses it
(``NOTEBOOK-REPAIR-GAP``) and prints ``t`` as memory holds it.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240)]

SETUP = "CFG = {'k': 6}\ndef add(x):\n    return x + CFG['k']"


def test_a_reader_drawing_from_an_iterator_in_the_changing_cell(nb_runner):
    cells = [
        "stream = iter(range(1, 40))",
        SETUP,
        "t = [add(6), next(stream)]\nCFG['k'] = 0",
        "print('T', t)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "T [12, 1]" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    assert "NOTEBOOK-REPAIR-GAP" not in nb_runner.get_raw_output(4)
    nb_runner.run_all()
    assert "T [12, 1]" in nb_runner.get_output(4), nb_runner.get_raw_output(4)


def test_a_reader_above_a_change_in_place_run_alone_after_run_all(nb_runner):
    cells = [SETUP, "t = {'a': add(6)}", "CFG['k'] = 0", "print('T', t)", "t['b'] = 1"]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "T {'a': 12}" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    nb_runner.run_cell(4)
    assert "T {'a': 12, 'b': 1}" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    assert "NOTEBOOK-REPAIR-GAP" in nb_runner.get_raw_output(4), nb_runner.get_raw_output(4)[-600:]


def test_the_changing_cell_run_again_with_every_step_stored(nb_runner):
    """With every statement stored, the cell itself run again after Run All:
    its check took the entry of ``OPS['inc'] = ...``, below the reader, as
    what ``OPS`` should hold, and ``apply_op`` ran on it: ``{'k1': 0, ...}``.
    The functions the reader calls read ``OPS`` first, so the check puts back
    the ``OPS`` the cells above leave before the cell runs."""
    cells = [
        "import cash, cash.notebook.call_unit as _unit  # @cash:no-cache\n"
        "_unit._COST_FLOOR_S = 0\n"
        "cash.configure(call_cost_floor_seconds=0.0, min_execution_time_to_cache_seconds=0.0)\n"
        "%cash_persist on",
        "stream = iter([1])",
        "OPS = {'inc': lambda x: x + 6, 'dbl': lambda x: x * 2}\ndef apply_op(name, x):\n    return OPS[name](x)",
        "t = repr({'k1': apply_op('inc', 6), 'k2': next(stream)})\nOPS['inc'] = lambda x: x - 6",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert nb_runner.peek("t") == "\"{'k1': 12, 'k2': 1}\""
    nb_runner.run_cell(4)
    assert nb_runner.peek("t") == "\"{'k1': 12, 'k2': 1}\"", nb_runner.get_raw_output(4)


def test_a_change_below_made_through_a_helper_run_alone_after_run_all(nb_runner):
    """``set_k(0)`` changes ``CFG['k']`` in its body, so no cell spells the
    change; the print cell run alone rebuilt ``t`` with ``add`` reading the
    ``0`` and printed ``{'a': 6}``. Plain Python prints 12."""
    cells = [
        SETUP + "\ndef set_k(v):\n    CFG['k'] = v",
        "t = {'a': add(6)}",
        "set_k(0)",
        "print('T', t)",
        "t['b'] = 1",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "T {'a': 12}" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    nb_runner.run_cell(4)
    assert "T {'a': 12, 'b': 1}" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    assert "NOTEBOOK-REPAIR-GAP" in nb_runner.get_raw_output(4), nb_runner.get_raw_output(4)[-600:]

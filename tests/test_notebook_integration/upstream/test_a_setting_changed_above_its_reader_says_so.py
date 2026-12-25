"""A cell that builds on a statement which read a setting a cell above it
changed after it ran says so (NOTEBOOK-SETTING-ABOVE).

``os.environ['M'] = '9'`` with ``def mode()``, ``os.environ['M'] = '1'``,
``x = [mode()]``, ``x.append(5)``, run in the order 1, 3, 2, 4: the reader
read ``'9'``, a run from the top reads ``'1'``. What a later run of the
last cell gives depends on whether the reader's result was stored ([1, 5]
re-run, [9, 5] restored); either way the cell says so. A Run All is quiet.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

VAR = "CASH_IT_SET_ABOVE"
CELLS = [
    "import cash\n%cash_on",
    f"import os\nos.environ['{VAR}'] = '9'\ndef mode():\n    return int(os.environ['{VAR}'])",
    f"os.environ['{VAR}'] = '1'",
    "x = [mode()]",
    "x.append(5)\nprint('X', x)",
]
CODE = "NOTEBOOK-SETTING-ABOVE"


def test_the_reader_run_before_the_setting_above_it_warns(nb_runner):
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_cells([1, 2, 4, 3, 5])
    out = nb_runner.get_raw_output(5)
    assert "X [9, 5]" in out, out
    assert CODE in out and "'x = [mode()]' in cell 4" in out and VAR in out, out


def test_run_all_is_quiet(nb_runner):
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    nb_runner.run_all()
    outputs = [nb_runner.get_raw_output(n) for n in range(1, 6)]
    assert "X [1, 5]" in outputs[-1], outputs[-1]
    assert not any(CODE in text for text in outputs), outputs

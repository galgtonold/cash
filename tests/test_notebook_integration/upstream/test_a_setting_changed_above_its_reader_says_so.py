"""A cell that builds on a statement which read a setting a cell above it
changed after it ran gets the Run All answer, and says so
(NOTEBOOK-SETTING-ABOVE).

``os.environ['M'] = '9'`` with ``def mode()``, ``os.environ['M'] = '1'``,
``x = [mode()]``, ``x.append(5)``, clicked 1, 2, 4, 3, 5: the reader read
``'9'``, a run from the top reads ``'1'``. cash re-runs the reader for the
last cell, which gives ``[1, 5]`` as Run All does, whether the reader's
result was stored or not, and again on every later click of the cell. A
Run All is quiet.

A setting changed BELOW the reader is the other case: the reader keeps what
it read, as a run from the top reads it there, and the last cell run alone
again is refused a repair (NOTEBOOK-REPAIR-GAP) rather than re-run the
reader under the setting below it.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(240), pytest.mark.fresh_kernel]

VAR = "CASH_IT_SET_ABOVE"
#: A quick reader (under the store floor, so it is re-run) and a slow one
#: (stored, so the repair could restore what it read on the old value).
READERS = {
    "quick": f"def mode():\n    return int(os.environ['{VAR}'])",
    "slow": f"import time\ndef mode():\n    time.sleep(0.3)\n    return int(os.environ['{VAR}'])",
}
CODE = "NOTEBOOK-SETTING-ABOVE"
CLICKS = [1, 2, 4, 3, 5]


def _cells(reader):
    return [
        "import cash\n%cash_on",
        f"import os\nos.environ['{VAR}'] = '9'\n" + READERS[reader],
        f"os.environ['{VAR}'] = '1'",
        "x = [mode()]",
        "x.append(5)\nprint('X', x)",
    ]


@pytest.mark.parametrize("reader", sorted(READERS))
def test_the_reader_run_before_the_setting_above_it_gives_the_run_all_answer(nb_runner, reader):
    nb_runner.create_notebook(_cells(reader))
    nb_runner.start_kernel()
    nb_runner.run_cells(CLICKS)
    out = nb_runner.get_raw_output(5)
    assert "X [1, 5]" in out, out
    assert CODE in out and "'x = [mode()]' in cell 4" in out and VAR in out and "re-ran it" in out, out
    # The same cell clicked again gives the same answer.
    for _ in range(2):
        nb_runner.run_cell(5)
        out = nb_runner.get_raw_output(5)
        assert "X [1, 5]" in out, out


@pytest.mark.parametrize("reader", sorted(READERS))
def test_after_a_restart_the_same_clicks_give_the_run_all_answer(nb_runner, reader):
    """The second kernel finds what the first stored: the reader on ``'9'``
    (cell 4 clicked before cell 3) and on ``'1'`` (its re-run). The last
    cell builds on the second, as Run All does."""
    nb_runner.create_notebook(_cells(reader))
    nb_runner.start_kernel()
    nb_runner.run_cells(CLICKS)
    nb_runner.settle_writes()
    nb_runner.restart()
    nb_runner.run_cells(CLICKS)
    out = nb_runner.get_raw_output(5)
    assert "X [1, 5]" in out, out
    nb_runner.run_cell(5)
    assert "X [1, 5]" in nb_runner.get_raw_output(5), nb_runner.get_raw_output(5)


def test_run_all_is_quiet(nb_runner):
    nb_runner.create_notebook(_cells("quick"))
    nb_runner.start_kernel()
    nb_runner.run_all()
    nb_runner.run_all()
    outputs = [nb_runner.get_raw_output(n) for n in range(1, 6)]
    assert "X [1, 5]" in outputs[-1], outputs[-1]
    assert not any(CODE in text for text in outputs), outputs


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_setting_below_the_reader_is_still_not_read_by_it(nb_runner, reader):
    """The control: the setting below the reader. Run All gives ``[9, 5]``;
    the last cell run alone again is not repaired by re-running the reader
    under ``'1'`` (quick reader: NOTEBOOK-REPAIR-GAP, and the cell runs on
    the value in memory, as a plain kernel does), and never gives a 1."""
    cells = [
        "import cash\n%cash_on",
        f"import os\nos.environ['{VAR}'] = '9'\n" + READERS[reader],
        "x = [mode()]",
        f"os.environ['{VAR}'] = '1'",
        "x.append(5)\nprint('X', x)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "X [9, 5]" in nb_runner.get_output(5), nb_runner.get_raw_output(5)
    nb_runner.run_cell(5)
    out = nb_runner.get_raw_output(5)
    assert "X [9, 5" in out and "X [1" not in out, out
    assert CODE not in out, out
    if reader == "quick":
        assert "NOTEBOOK-REPAIR-GAP" in out, out

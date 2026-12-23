"""A cell run alone after an edit gets the globals a call the repair runs
again reads as the cells above the call leave them.

``RATE = 5`` beside ``def priced`` edited to 8, ``d = priced(1)``, and
``RATE = [1]`` in a cell below: ``print(d)`` run alone printed ``[1]``,
where Run All prints 8.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180)]


def test_an_edited_global_reaches_the_call_rerun_for_a_cell_alone(nb_runner):
    cells = [
        "import cash\n%cash_on",
        "RATE = 5\ndef priced(x):\n    return x * RATE",
        "d = priced(1)",
        "RATE = [1]",
        "print('got', d)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()

    nb_runner.set_cell_source(2, cells[1].replace("RATE = 5", "RATE = 8"))
    nb_runner.run_cell(5)

    assert "got 8" in nb_runner.get_output(5), nb_runner.get_raw_output(5)
    assert nb_runner.peek("RATE") == "[1]"

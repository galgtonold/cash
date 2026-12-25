"""A cell run alone twice, below a call that changes a global in place,
sees what that call made the first time.

``l = [keep(1)]`` with ``keep`` appending to ``K``; the last cell reads
``l`` and appends to it. Run alone twice, it printed ``{2}``: the repair
re-ran ``keep`` on the ``K`` its first run had left. Plain Python prints
``{1}``.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180)]


def test_a_cell_run_alone_twice_prints_what_the_cells_above_make(nb_runner):
    cells = [
        "import cash\n%cash_on",
        "K = []\ndef keep(x):\n    K.append(x)\n    return len(K)",
        "l = [keep(1)]",
        "s = set(l)\nl.append(5)\nprint('got', s)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_cell(1)
    nb_runner.run_cell(4)
    assert "got {1}" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    nb_runner.run_cell(4)
    assert "got {1}" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    assert nb_runner.peek("K") == "[1]"

"""Run All runs a call with an effect once when the value it is handed was
built from a file read above it.

``n = len(open('o.txt').read())`` above ``r = keep(n)``, ``keep`` appending
to a list: on the first Run All the call ran a second time before the cell
below it, and ``K`` was ``[4, 4]`` where plain Python gives ``[4]``.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180)]

KEEP = "K = []\ndef keep(x):\n    K.append(x)\n    return 1"


def test_a_call_on_a_value_read_from_a_file_runs_once(nb_runner):
    cells = [
        "import cash\n%cash_on",
        "with open('o.txt', 'w') as f:\n    f.write('abcd')",
        KEEP,
        "n = len(open('o.txt').read())",
        "r = keep(n)",
        "print(r)",
        "print(K)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_all()

    assert "1" in nb_runner.get_output(6), nb_runner.get_raw_output(6)
    assert "[4]" in nb_runner.get_output(7), nb_runner.get_raw_output(7)
    assert nb_runner.peek("K") == "[4]"


@pytest.mark.fresh_kernel
def test_a_restart_and_run_all_runs_it_once_again(nb_runner):
    cells = [
        "import cash\n%cash_on",
        "with open('o.txt', 'w') as f:\n    f.write('abcd')",
        KEEP,
        "n = len(open('o.txt').read())",
        "r = keep(n)",
        "print(K)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    nb_runner.settle_writes()

    nb_runner.restart()
    nb_runner.run_all()

    assert "[4]" in nb_runner.get_output(6), nb_runner.get_raw_output(6)
    assert nb_runner.peek("K") == "[4]"

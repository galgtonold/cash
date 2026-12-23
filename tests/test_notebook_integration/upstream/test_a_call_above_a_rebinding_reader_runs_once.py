"""Run All runs a call once when a cell below reads its result and then binds
the name again.

``i = logged(1)`` above ``print(i)`` / ``i = 5``: the reader was taken for a
swap cell run again, and the call ran a second time on the first Run All
(``LOG`` was ``[1, 1]``, a file it appends to was written twice). Two cells
``lib.FACTOR = i`` did the same through the second one's statement.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180)]

LOGGED = "LOG = []\ndef logged(x):\n    LOG.append(x)\n    return len(LOG)"
LIB = 'CONFIG = {"seen": []}\ndef note(x):\n    CONFIG["seen"].append(x)\n    return len(CONFIG["seen"])\n'


def test_a_call_with_an_effect_runs_once(nb_runner):
    cells = ["import cash\n%cash_on", LOGGED, "i = logged(1)", "print('got', i)\ni = 5", "print('log', LOG)"]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_all()

    assert "got 1" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    assert "log [1]" in nb_runner.get_output(5), nb_runner.get_raw_output(5)


def test_a_file_the_call_writes_is_written_once(nb_runner, tmp_path):
    path = tmp_path / "n.txt"
    cells = ["import cash\n%cash_on", f"i = open({str(path)!r}, 'a').write('x')", "j = [i]\ni = 1"]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_all()

    assert path.read_text(encoding="utf-8") == "x"


def test_two_cells_making_the_same_change_run_the_call_once(nb_runner):
    (nb_runner.work_dir / "lib_note_once.py").write_text(LIB, encoding="utf-8")
    cells = [
        "import cash\n%cash_on",
        "import lib_note_once as lib",
        "i = lib.note([1])",
        "lib.FACTOR = i",
        # The harness sends no cell id: a comment tells the cells apart, and
        # the statement is the same.
        "lib.FACTOR = i\n# again",
        "print('got', i)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_all()

    assert "got 1" in nb_runner.get_output(6), nb_runner.get_raw_output(6)

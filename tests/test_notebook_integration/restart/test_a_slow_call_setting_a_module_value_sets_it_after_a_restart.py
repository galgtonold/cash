"""A slow call that sets a value on a module sets it again when a cell
below is run alone after a restart.

``import mylib`` and ``def f(v): mylib.FACTOR = v; return v``, then ``a =
mylib.scale(3)``, ``r = f(5)``, ``b = mylib.scale(3)``: Restart and Run All
gives ``(6, 15)``. The call ``f(5)`` was stored once it took longer than
the call floor (a slow ``f``, or a quick one on a loaded machine): after a
restart the last cell run alone ran the cells above, the call was served,
``FACTOR`` stayed 2 and ``b`` came out 6.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

LIB = "FACTOR = 2\ndef scale(x):\n    return FACTOR * x\n"
CELLS = [
    "import cash\n%cash_on",
    "import time\nimport mylib\ndef f(v):\n    time.sleep(0.3)\n    mylib.FACTOR = v\n    return v",
    "a = mylib.scale(3)",
    "r = f(5)",
    "b = mylib.scale(3)",
    "print('OUT', (a, b))",
]


def test_the_cell_run_alone_after_a_restart_gives_what_run_all_gives(nb_runner):
    (nb_runner.work_dir / "mylib.py").write_text(LIB, encoding="utf-8")
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "OUT (6, 15)" in nb_runner.get_output(len(CELLS)), nb_runner.get_raw_output(len(CELLS))

    nb_runner.restart()
    nb_runner._inject_notebook_path()
    nb_runner.run_cell(1)
    nb_runner.run_cell(len(CELLS))

    assert "OUT (6, 15)" in nb_runner.get_output(len(CELLS)), nb_runner.get_raw_output(len(CELLS))

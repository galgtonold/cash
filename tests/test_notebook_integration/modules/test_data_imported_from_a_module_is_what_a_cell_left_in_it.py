"""A name imported from a module is what the module holds, which a cell below may have changed.

``from lib import CONFIG``, ``i = CONFIG['k'] + 1``, ``f = slow(i)``,
``CONFIG['k'] = i``: a plain kernel's second Run All imports the dict the
first left at ``k = 8`` and prints ``[9] 9``. cash printed ``[8] 9``, with
no warning: ``f`` was served the first run's entry though ``i`` was 9.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240)]

LIB = "CONFIG = {'k': 7}\n"
SLOW = "import time\ndef slow(v):\n    time.sleep(0.3)\n    return [v]"
CELLS = ["from lib import CONFIG", SLOW, "i = CONFIG['k'] + 1", "f = slow(i)", "CONFIG['k'] = i", "print('OUT', f, i)"]
#: Every statement stored however quick, so ``i`` is served too when its key
#: says nothing changed: the outcome does not hang on timing.
PIN = "import cash\ncash.configure(call_cost_floor_seconds=0.0, min_execution_time_to_cache_seconds=0.0)"


@pytest.mark.parametrize("pinned", [False, True], ids=["default_settings", "every_statement_stored"])
def test_a_second_run_all_reads_the_setting_the_first_left(nb_runner, tmp_path, pinned):
    (tmp_path / "lib.py").write_text(LIB, encoding="utf-8")
    nb_runner.create_notebook([*([PIN] if pinned else []), *CELLS])
    nb_runner.start_kernel()
    out = len(CELLS) + int(pinned)

    nb_runner.run_all()
    assert "OUT [8] 8" in nb_runner.get_output(out), nb_runner.get_raw_output(out)

    nb_runner.run_all()
    assert "OUT [9] 9" in nb_runner.get_output(out), nb_runner.get_raw_output(out)
    assert nb_runner.peek("f") == "[9]"

    nb_runner.run_all()
    assert nb_runner.peek("(f, i)") == "([10], 10)"


def test_a_restart_serves_the_first_run_again(nb_runner, tmp_path):
    """Read from its file again after a restart, ``CONFIG`` holds what the
    first run imported: ``f`` is served from the entry that run stored."""
    (tmp_path / "lib.py").write_text(LIB, encoding="utf-8")
    nb_runner.create_notebook(["%cash_badge print", *CELLS])
    nb_runner.start_kernel()
    nb_runner.run_all()

    nb_runner.restart()
    nb_runner._init_cash()
    nb_runner.run_all()

    raw = nb_runner.get_raw_output(5)
    assert "CACHED: f = slow(i)" in raw, raw
    assert "OUT [8] 8" in nb_runner.get_output(7), nb_runner.get_raw_output(7)

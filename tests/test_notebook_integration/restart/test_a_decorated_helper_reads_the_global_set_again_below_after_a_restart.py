"""A ``@cash.cache`` function reads a global that a cell below binds again:
after a restart, the last cell run alone prints what a run from the top
prints.

``RATE = 3`` and ``@cash.cache def priced(x): return x * RATE``, then
``RATE = 1`` and ``s = {1, priced(5)}``, then ``print(sorted(s))``. Restart,
run only the last cell: it printed ``[1, 15]``, silently, where a run from
the top prints ``[1, 5]``. The rebuild of the cells above ran
``s = {1, priced(5)}`` without the ``RATE = 1`` before it: a call of the
cached function moves its name's lineage, and the rebuild then found no
``def`` behind the name to say the call reads ``RATE``. The same function
without the decorator was right, and is the control here.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300), pytest.mark.fresh_kernel]

SETUP = "import cash"
CACHED = "import cash\nRATE = 3\n@cash.cache\ndef priced(x):\n    return x * RATE"
PLAIN = "import cash\nRATE = 3\ndef priced(x):\n    return x * RATE"
BELOW = ["RATE = 1\ns = {1, priced(5)}", "print('S', sorted(s))"]


@pytest.mark.parametrize("helper", [CACHED, PLAIN], ids=["cash_cache", "plain_control"])
def test_the_last_cell_alone_after_a_restart_prints_what_a_run_from_the_top_prints(nb_runner, helper):
    nb_runner.create_notebook([SETUP, helper, *BELOW])
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "S [1, 5]" in nb_runner.get_output(4), "control: the top-to-bottom run"

    nb_runner.restart()
    nb_runner._init_cash()
    nb_runner.run_cell(4)

    assert "S [1, 5]" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    assert nb_runner.peek("RATE") == "1"

"""A warnings filter one test sets is not in force when the next test starts.

The filters list is the process's. A warm kernel is that process for every
test on the worker, so a cell's ``warnings.simplefilter('error',
CashImpurityWarning)``
(decorator/test_decorator_restart_and_filedep.py::test_no_spurious_impurity_warnings_in_kernel)
turned the impurity warning a later test expects into an exception: the
``[outside-the-block]`` case of
directives/test_assume_safe_block_in_a_notebook.py failed with a
CellExecutionError on every nightly shard that ran both on one worker. A
fresh kernel starts with the filters it boots with, so the warm one puts
them back between tests.

The second ``start_kernel()`` is what the next test on the worker does.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(120)]

_ERRORS_ON_IMPURITY = (
    "any(f[0] == 'error' and f[2] is __import__('cash').CashImpurityWarning for f in __import__('warnings').filters)"
)


def test_a_warning_filter_set_by_one_test_is_not_in_force_for_the_next(nb_runner):
    nb_runner.create_notebook(
        ["import cash\n%cash_on", "import warnings\nwarnings.simplefilter('error', cash.CashImpurityWarning)"]
    )
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert nb_runner.peek(_ERRORS_ON_IMPURITY) == "True", "control: the cell set the filter"

    nb_runner.start_kernel()  # what the next test's start does

    assert nb_runner.peek(_ERRORS_ON_IMPURITY) == "False"

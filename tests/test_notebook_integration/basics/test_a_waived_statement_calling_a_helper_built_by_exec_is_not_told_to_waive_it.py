"""A waived statement calling a helper built by ``exec`` is not told to waive it.

``r3 = slow_mode("2")  # @cash:assume-safe`` on a helper whose text cash
cannot read runs every time, waiver or not. Its NOTEBOOK-UNSEEN-WRITES
warning offered the waiver it already carries; it now says a waiver cannot
cover a function whose code cash cannot read. The unwaived statement in the
same cell keeps the waiver in its fix, and each statement is told once.
"""

import re

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(120)]

CELLS = [
    "import os, time\nns = {'time': time}\n"
    "exec(\"def slow_mode(m):\\n    time.sleep(0.3)\\n    return m + 'b'\\n\", ns)\nslow_mode = ns['slow_mode']",
    'r1 = slow_mode("1")\nr3 = slow_mode("2")  # @cash:assume-safe',
]


def test_the_waived_statement_is_told_why_the_waiver_cannot_help(nb_runner):
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    fixes = re.findall(r"\[NOTEBOOK-UNSEEN-WRITES\][^\n]*?Fix: ([^\n]*)", nb_runner.get_raw_output(2))
    assert len(fixes) == 2, nb_runner.get_raw_output(2)
    plain, waived = fixes
    assert "or put '# @cash:assume-safe' on the statement" in plain
    assert "or put '# @cash:assume-safe'" not in waived
    assert "a waiver cannot cover a function whose code cash cannot read" in waived
    assert nb_runner.peek("(r1, r3)") == "('1b', '2b')"

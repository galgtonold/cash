"""``# @cash:assume-safe`` on the lines that read or change a module global
covers that global's ``mutable_global`` finding.

``RUNS.append(x)  # @cash:assume-safe`` waived the ``impure_call`` on its line,
yet ``[mutable_global] reads module global 'RUNS'`` stayed: the finding carried
no line, so only a waiver on the ``def`` line reached it, while the fix text
told the user to waive each line. The finding now names each line that reads
or changes the global, one finding per line, so a waiver on a line covers
that line and the global is reported until every such line is waived. The
``def`` line still waives them all, and no waiver changes the key.
"""

from __future__ import annotations

import inspect
import textwrap
import warnings

import pytest

from cash import Cash
from cash.analysis.purity_analyzer import PurityAnalyzer
from cash.analysis.purity_report import ISSUE_MUTABLE_GLOBAL
from cash.exceptions import CashImpurityWarning
from tests._scripts import run_python

RUNS: list = []


def waived(x):
    RUNS.append(x)  # @cash:assume-safe
    return x * 2


def waived_on_one_of_two(x):
    RUNS.append(x)  # @cash:assume-safe
    n = len(RUNS)
    return x * n


def unwaived(x):
    RUNS.append(x)
    n = len(RUNS)
    return x * n


def waived_on_the_opening_line(x):
    n = max(  # @cash:assume-safe
        len(RUNS),
        x,
    )
    return n


def waived_on_the_def_line(x):  # @cash:assume-safe
    n = len(RUNS)
    return x * n


def _line_of(fn, text: str) -> int:
    lines, first = inspect.getsourcelines(fn)
    return first + next(i for i, line in enumerate(lines) if text in line)


def _global_lines(fn) -> list[int]:
    return [i.line for i in PurityAnalyzer().analyze(fn).issues if i.kind == ISSUE_MUTABLE_GLOBAL]


def test_waiving_every_line_that_names_it_covers_the_global():
    assert _global_lines(waived) == []


def test_each_line_is_reported_by_its_file_line_number():
    """Control: unwaived, the finding names both lines, not the body."""
    assert _global_lines(unwaived) == [_line_of(unwaived, "RUNS.append"), _line_of(unwaived, "len(RUNS)")]


def test_a_line_left_unwaived_keeps_the_global_reported():
    assert _global_lines(waived_on_one_of_two) == [_line_of(waived_on_one_of_two, "len(RUNS)")]


def test_a_read_on_a_later_line_of_a_statement_is_waived_from_its_opening_line():
    assert _global_lines(waived_on_the_opening_line) == []


def test_the_def_line_still_waives_it():
    assert _global_lines(waived_on_the_def_line) == []


def _warned(fn, tmp_path) -> list[str]:
    c = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        c.cache(fn)(3)
    return [str(w.message) for w in rec if issubclass(type(w.message), CashImpurityWarning)]


def test_the_waived_function_is_not_warned(tmp_path):
    assert _warned(waived, tmp_path) == []


def test_the_warning_names_the_line_left(tmp_path):
    (said,) = _warned(waived_on_one_of_two, tmp_path)
    assert f"line {_line_of(waived_on_one_of_two, 'len(RUNS)')}: [mutable_global]" in said


SCRIPT = textwrap.dedent("""
    import cash
    RUNS = []

    @cash.cache
    def paid_call(x):
        RUNS.append(x){WAIVER}
        return x * 2

    print(paid_call.explain(1).cache_key)
""")


@pytest.mark.timeout(120)
def test_the_waiver_does_not_change_the_key(tmp_path):
    keys = []
    for waiver in ("  # @cash:assume-safe", ""):
        (tmp_path / "job.py").write_text(SCRIPT.replace("{WAIVER}", waiver), encoding="utf-8")
        keys.append(run_python("job.py", cwd=tmp_path, env={"PYTHONWARNINGS": "ignore"}).stdout.strip())
    assert keys[0] and keys[0] != "None", keys
    assert keys[0] == keys[1]

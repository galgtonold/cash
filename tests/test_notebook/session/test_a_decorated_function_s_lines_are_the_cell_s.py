"""A ``def`` or ``class`` under a decorator stands at its lines in the cell.

Each statement is compiled at its line in the cell, but a decorated one was
placed by its ``def`` line, which ``ast`` gives as its ``lineno``, while its
text starts at the decorator above: every line of the function came out one
past the cell's. IMPURE-SIDE-EFFECTS said ``line 6`` for ``LOG.append(x)``
on line 5, and IMPURE-SCOPE-MUTATION said ``line 6 of /<cash-f614df8c5d31>``,
a name the reader sees nowhere else. Both now name the cell's line, and the
place as cash's notebook warnings name a cell (``<cash>``).
"""

from __future__ import annotations

import traceback
import warnings

import pytest

from tests._cell_driver import run_cash_cell

CELL = (
    "LOG = []\n"  # 1
    "\n"  # 2
    "@cash_instance.cache\n"  # 3
    "def log_len(x):\n"  # 4
    "    LOG.append(x)\n"  # 5
    "    return len(LOG)\n"  # 6
    "\n"  # 7
    "G = 1\n"  # 8
    "\n"  # 9
    "@cash_instance.cache\n"  # 10
    "def bump(x):\n"  # 11
    "    global G\n"  # 12
    "    G = G + 1\n"  # 13
    "    return x + G\n"  # 14
)


def _warnings_of(cash_magics, code: str) -> dict[str, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_cash_cell(cash_magics, code)
    found: dict[str, list[str]] = {}
    for w in caught:
        found.setdefault(getattr(w.message, "code", ""), []).append(str(w.message))
    return found


def test_the_scope_warnings_name_the_cell_s_lines(cash_magics, cash_instance, mock_shell):
    mock_shell.user_ns["cash_instance"] = cash_instance
    run_cash_cell(cash_magics, CELL)
    found = _warnings_of(cash_magics, "print([log_len(1) for _ in range(3)], [bump(1) for _ in range(3)])\n")
    scope = " ".join(found.get("IMPURE-SCOPE-MUTATION", []))
    effects = " ".join(found.get("IMPURE-SIDE-EFFECTS", []))
    assert "global LOG (line 5 of <cash>)" in scope, found
    assert "global G (line 13 of <cash>)" in scope, found
    assert "line 5: [impure_call] LOG.append()" in effects, found
    assert "line 12: [scope_mutation] global G" in effects, found
    assert "/<cash-" not in scope + effects, found


def test_a_traceback_through_a_decorated_function_points_at_its_line(cash_magics, mock_shell):
    run_cash_cell(cash_magics, "def keep(f):\n    return f\n\n@keep\ndef boom():\n    x = 1\n    return x / 0\n")
    fn = mock_shell.user_ns["boom"]
    assert fn.__code__.co_firstlineno == 4
    with pytest.raises(ZeroDivisionError) as raised:
        fn()
    last = traceback.extract_tb(raised.value.__traceback__)[-1]
    assert (last.lineno, last.line) == (7, "return x / 0")


def test_an_undecorated_function_keeps_its_lines(cash_magics, mock_shell):
    """Positive control: a plain ``def`` was placed right before."""
    run_cash_cell(cash_magics, "import math\n\ndef boom():\n    x = 1\n    return x / 0\n")
    assert mock_shell.user_ns["boom"].__code__.co_firstlineno == 3


def test_only_a_statement_cash_compiled_is_named_as_the_cell():
    from cash.diagnostics import CELL_LOCATION, shown_filename
    from cash.notebook.compiled_source import register_cell_source

    assert shown_filename(register_cell_source("x = 1")) == CELL_LOCATION
    assert shown_filename("/home/u/job.py") == "/home/u/job.py"
    assert shown_filename("<string>") == "<string>"

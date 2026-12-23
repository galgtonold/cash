"""In a notebook statement, a file read inside ``cash.untracked()`` is not
checked before the statement is served, as in a cached function."""

from __future__ import annotations

import pytest

from tests._cell_driver import run_cash_cell

pytestmark = [pytest.mark.notebook]


def test_a_file_read_in_the_block_changing_serves_the_statement(cash_magics, mock_shell, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_cash_cell(cash_magics, 'import cash\nopen("untracked-cfg.ini", "w").write("v=0\\n")')
    statement = "# @cash:persist\nwith cash.untracked():\n    n = len(open('untracked-cfg.ini').read())"
    run_cash_cell(cash_magics, statement)
    assert mock_shell.user_ns["n"] == 4
    run_cash_cell(cash_magics, 'open("untracked-cfg.ini", "w").write("v=1, and longer\\n")')
    run_cash_cell(cash_magics, statement)
    assert mock_shell.user_ns["n"] == 4  # served: the file is no input

"""A hit that skips the body, and with it the call that would fill a
``functools`` memo the body calls, says so (CACHE-MEMO-UNFILLED).

``memo`` is an ``lru_cache`` reading the global ``BASE``; ``outer`` is
cached and calls it. In a second process ``outer(2)`` is a hit, so ``memo``
is not filled for 2. ``BASE = 1`` and then ``memo(2)`` computes 3 where
plain Python returns the 8 its memo kept from ``BASE = 6``. cash keeps
that behaviour (the stored result is right, and the memo's answer is the
one the globals give now) and warns, so the difference is not silent.
"""

from __future__ import annotations

import textwrap

import pytest

from tests._scripts import run_python

pytestmark = [pytest.mark.core]

SCRIPT = textwrap.dedent(
    """
    import functools
    import cash

    BASE = 6

    @functools.lru_cache
    def memo(x):
        return {body}

    @cash.cache
    def outer(x):
        return {call} * 10

    print("outer", outer(2))
    BASE = 1
    print("memo", memo(2))
    """
)


def _runs(tmp_path, body="x + BASE", call="memo(x)"):
    (tmp_path / "main.py").write_text(SCRIPT.format(body=body, call=call), encoding="utf-8")
    first = run_python("main.py", cwd=tmp_path)
    second = run_python("main.py", cwd=tmp_path)
    return first, second


def test_the_hit_that_leaves_the_memo_unfilled_warns(tmp_path):
    first, second = _runs(tmp_path)
    assert "CACHE-MEMO-UNFILLED" not in first.stderr, first.stderr
    assert "memo 8" in first.stdout
    assert "CACHE-MEMO-UNFILLED" in second.stderr, second.stderr
    assert "'memo'" in second.stderr
    # The behaviour is kept: the memo computes from the globals as they are.
    assert "outer 80" in second.stdout and "memo 3" in second.stdout


def test_a_memo_that_reads_no_global_is_not_warned_about(tmp_path):
    """Filled or not, a memo of its arguments alone gives the same answer."""
    first, second = _runs(tmp_path, body="x * x")
    assert "outer 40" in second.stdout
    assert "CACHE-MEMO-UNFILLED" not in second.stderr, second.stderr


def test_a_hit_on_a_function_that_calls_no_memo_is_quiet(tmp_path):
    first, second = _runs(tmp_path, call="(x + BASE)")
    assert "outer 80" in second.stdout
    assert "CACHE-MEMO-UNFILLED" not in second.stderr, second.stderr


def test_a_hit_after_the_body_ran_in_the_process_is_quiet(tmp_path):
    """The body ran here first and filled the memo, as a run does: a later
    hit in the same process leaves nothing unfilled that a run fills."""
    script = textwrap.dedent(
        """
        import functools
        import cash

        BASE = 6

        @functools.lru_cache
        def memo(x):
            return x + BASE

        @cash.cache
        def outer(x):
            return memo(x) * 10

        print(outer(2), outer(2))
        """
    )
    (tmp_path / "main.py").write_text(script, encoding="utf-8")
    run = run_python("main.py", cwd=tmp_path)
    assert "80 80" in run.stdout
    assert "CACHE-MEMO-UNFILLED" not in run.stderr, run.stderr

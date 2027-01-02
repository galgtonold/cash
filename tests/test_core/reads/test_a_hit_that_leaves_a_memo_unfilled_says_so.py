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


SHORT_NOTE = "this matters only if a global 'memo' reads changes later in this run"


def test_the_short_text_says_when_it_matters(tmp_path):
    """The one-line form says the difference needs a global the memo reads
    to change later in the run: without one, filled or empty, it answers
    the same."""
    first, second = _runs(tmp_path)
    assert SHORT_NOTE in second.stderr, second.stderr


HEADERS = textwrap.dedent(
    """
    import functools
    from math import sqrt
    import cash

    SCALE = 3

    def helper(x):
        return x + 1

    def reads_scale(x):
        return x * SCALE

    class Point:
        def __init__(self, x):
            self.x = x

    double = functools.partial(int.__mul__, 2)

    @functools.lru_cache
    def memo(x):
        return {body}

    @cash.cache
    def outer(x):
        return memo(x) * 10

    print("outer", outer(4))
    """
)


def _hit_of(tmp_path, body):
    (tmp_path / "main.py").write_text(HEADERS.format(body=body), encoding="utf-8")
    first = run_python("main.py", cwd=tmp_path)
    second = run_python("main.py", cwd=tmp_path)
    assert first.returncode == 0 and second.returncode == 0, first.stderr + second.stderr
    return second


@pytest.mark.parametrize(
    "body",
    ["int(sqrt(x))", "helper(x)", "Point(x).x", "double(x)", "functools.reduce(int.__add__, [x, x])"],
    ids=["imported_function", "helper", "class", "other_callable", "module"],
)
def test_a_memo_reading_only_code_is_not_warned_about(tmp_path, body):
    """A memo that calls ``sqrt`` (``from math import sqrt``), a helper of
    its module reading no global, a class, a ``partial`` or a module's
    function reads no data: filled or empty it gives the same answer."""
    second = _hit_of(tmp_path, body)
    assert "CACHE-MEMO-UNFILLED" not in second.stderr, second.stderr


@pytest.mark.parametrize("body", ["x * SCALE", "reads_scale(x)"], ids=["direct", "through_a_helper"])
def test_a_memo_reading_a_data_global_is_warned_about(tmp_path, body):
    """A data global, read by the memo or by a helper of its module it
    calls, is what a later rebinding changes. Whether it will be rebound
    is not known at the hit: ``SCALE`` never is here, and the warning says
    it matters only if one changes."""
    second = _hit_of(tmp_path, body)
    assert "CACHE-MEMO-UNFILLED" in second.stderr, second.stderr
    assert SHORT_NOTE in second.stderr, second.stderr


class _Point:
    pass


def test_reads_a_global_counts_data_and_not_code():
    """`_reads_a_global` itself: names bound to functions, classes,
    callables and modules are left out; a data global, directly or through
    a helper of the same module, is counted."""
    import functools
    import math

    from cash.decorator.file_deps import _reads_a_global

    ns: dict = {"math": math, "sqrt": math.sqrt, "Point": _Point, "BASE": 6, "double": functools.partial(int, base=10)}
    exec(
        textwrap.dedent(
            """
            import functools

            def helper(x):
                return x + 1

            def reads_base(x):
                return x + BASE

            @functools.lru_cache
            def on_sqrt(x):
                return sqrt(x) + math.floor(x)

            @functools.lru_cache
            def on_helper(x):
                return helper(x)

            @functools.lru_cache
            def on_class(x):
                return Point()

            @functools.lru_cache
            def on_partial(x):
                return double(str(x))

            @functools.lru_cache
            def on_base(x):
                return x + BASE

            @functools.lru_cache
            def on_base_through_helper(x):
                return reads_base(x)

            @functools.lru_cache
            def on_itself(x):
                return on_itself(x - 1) if x else 0
            """
        ),
        ns,
    )
    assert not _reads_a_global(ns["on_sqrt"])
    assert not _reads_a_global(ns["on_helper"])
    assert not _reads_a_global(ns["on_class"])
    assert not _reads_a_global(ns["on_partial"])
    assert not _reads_a_global(ns["on_itself"])
    assert _reads_a_global(ns["on_base"])
    assert _reads_a_global(ns["on_base_through_helper"])

"""A table kept as holding no stream passes the self-check when a stream is
set on a function it holds.

A lookup table or a list of records that holds functions is kept as
holding no stream with the functions it met, and each reuse reads those
again (``helper.it = iter(...)`` is set where the watchers do not look).
``CASH_VERIFY=1`` compared that kept verdict with a fresh walk of the whole
table, which goes into the functions too, and called every such reuse a
stale digest; its fresh walk also left the iterator's type known to the
walk, and the functions read again after it then found nothing. The
check now compares what the two answer, and still fails a kept verdict
that answers otherwise.
"""

from __future__ import annotations

import functools

import pytest

from cash import value_watch
from cash.notebook import call_key
from cash.notebook.call_key import holds_a_stream
from tests._cell_driver import run_cash_cell

HELPER = "def helper():\n    return next(helper.it) if hasattr(helper, 'it') else 0\n"

TABLES = {
    "a dict holding the function": (
        HELPER + "table = {i: {'id': i} for i in range(20_000)}\ntable['f'] = helper\n"
        "def look(k, table=table):\n    return table['f']()"
    ),
    "a list of objects holding it": (
        HELPER + "class Q:\n    def __init__(self, i):\n        self.i = i\n        self.f = helper\n"
        "rows = [Q(i) for i in range(20_000)]\n"
        "def look(i, rows=rows):\n    return rows[i].f()"
    ),
}


@pytest.fixture
def checked(monkeypatch):
    if not value_watch.WATCHING:
        pytest.skip("the watchers are off in this build")
    monkeypatch.setattr(value_watch, "VERIFY", True)


@pytest.mark.parametrize("cell", TABLES.values(), ids=list(TABLES))
def test_a_stream_set_on_a_held_function_is_found_with_the_check_on(cash_magics, checked, cell):
    run_cash_cell(cash_magics, cell)
    ns = cash_magics.shell.user_ns
    for _ in range(3):  # kept from the second time asked
        assert not holds_a_stream(ns["look"])
    checked_before = value_watch.VERIFIED[0]
    exec("helper.it = iter(range(100, 200))", ns)
    assert holds_a_stream(ns["look"])
    assert value_watch.VERIFIED[0] > checked_before, "control: the kept verdict was reused and checked"


def test_the_check_still_fails_a_kept_verdict_that_answers_otherwise(cash_magics):
    """Positive control: a verdict kept as clean for a table that now holds
    an iterator is reported, as is one whose functions, read again, hold
    none while the table itself holds one."""
    run_cash_cell(cash_magics, TABLES["a dict holding the function"])
    ns = cash_magics.shell.user_ns
    table, look, helper = ns["table"], ns["look"], ns["helper"]
    table["it"] = iter(range(3))
    agree = functools.partial(call_key._same_answer, look)

    def fresh(value):
        return call_key._StreamWalk(look).part(value)

    for kept in (call_key._CLEAN, call_key._HoldersMet((helper,))):
        with pytest.raises(value_watch.WatchMismatch):
            value_watch._verify(table, fresh, kept, agree)
    del table["it"]
    value_watch._verify(table, fresh, call_key._HoldersMet((helper,)), agree)


def test_a_walk_that_found_a_stream_finds_it_again():
    """The walk keeps how it reads each type for the parts after; a stream
    type met once is reported on every later part that holds one, not
    only where the type was first met."""
    it = iter(range(3))

    def helper():
        return next(it)

    def fn():
        return helper()

    walk = call_key._StreamWalk(fn)
    assert walk.part([it], walk.fresh_seen()) is call_key._HOLDS
    assert walk.part([it], walk.fresh_seen()) is call_key._HOLDS
    assert walk.holders_now((helper,)) is call_key._HOLDS

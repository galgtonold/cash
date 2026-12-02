"""The work of checking objects a cached body finds by a lookup is shared,
and what it shares cannot serve a changed object.

Each logger a body finds (``logging.getLogger(name)``) is checked on every
hit by digesting its state, which holds its parent's and the root logger's
handlers: the digests of one lookup's loggers are taken in one keying
(`kept_state.state_digests_together`), so what each object leaves out is
told once. A keying answers about each object alone, so the digests are
those taken one by one; a new keying is started before any code runs that
may change one of them, which a lookup of a logger that does not exist yet
is (`reference_states.finds_without_change`).

A body that finds the same logger again and again notes it once per
collector (`lookups_seen._note_now`): an equal reduce has the same recipe.
A collector opened since (a cached call inside) still notes it.
"""

from __future__ import annotations

import base64
import io
import logging
import pickle
import warnings

import pytest

from cash import Cash, kept_state
from cash.tracking import lookups_seen, reference_states

pytestmark = pytest.mark.filterwarnings("ignore::cash.exceptions.CashImpurityWarning")

PREFIX = "cash_ut_shared_check"


def _key(rebuild, args):
    return base64.b64encode(pickle.dumps((rebuild, args), protocol=4)).decode("ascii")


@pytest.fixture
def tree():
    """A small tree of loggers with handlers, formatters and filters, taken
    down after."""
    names = [PREFIX, f"{PREFIX}.a", f"{PREFIX}.a.b", f"{PREFIX}.c"]
    made = [logging.getLogger(name) for name in names]
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(name)s %(message)s"))
    handler.addFilter(logging.Filter(PREFIX))
    made[0].addHandler(handler)
    made[1].setLevel(15)
    made[2].addFilter(logging.Filter(f"{PREFIX}.a"))
    made[3].propagate = False
    yield made
    for logger in made:
        logger.handlers.clear()
        logger.filters.clear()
        logger.setLevel(logging.NOTSET)
        logger.propagate = True
    for name in list(logging.Logger.manager.loggerDict):
        if name.startswith(PREFIX):
            del logging.Logger.manager.loggerDict[name]


def test_digests_taken_together_are_those_taken_alone(tree):
    alone = [kept_state.state_digest(logger) for logger in [*tree, logging.root]]
    with kept_state.state_digests_together():
        together = [kept_state.state_digest(logger) for logger in [*tree, logging.root]]
    assert together == alone
    assert len(set(alone)) == len(alone)


def test_a_change_between_two_fresh_keyings_is_seen(tree):
    """What a keying told is not carried past `fresh`: a handler's
    formatter changed between two digests of loggers holding it shows in
    the second."""
    before = kept_state.state_digest(tree[2])
    with kept_state.state_digests_together() as fresh:
        kept_state.state_digest(tree[1])
        tree[0].handlers[0].setFormatter(logging.Formatter("%(message)s"))
        fresh()
        after = kept_state.state_digest(tree[2])
    assert after != before
    assert after == kept_state.state_digest(tree[2])


def test_only_a_lookup_of_a_logger_that_exists_changes_nothing(tree, monkeypatch):
    get = logging.getLogger
    assert reference_states.finds_without_change(_key(get, (f"{PREFIX}.a",)))
    assert reference_states.finds_without_change(_key(get, ()))
    # Not made yet: a lookup would make it, and move the parent of
    # ``.a.b``'s children; telling so makes nothing.
    unused = f"{PREFIX}.a.b.unused"
    assert not reference_states.finds_without_change(_key(get, (unused,)))
    assert unused not in logging.Logger.manager.loggerDict
    # Only a placeholder so far (a child exists): a lookup makes the logger.
    logging.getLogger(f"{PREFIX}.x.y")
    assert type(logging.Logger.manager.loggerDict[f"{PREFIX}.x"]) is logging.PlaceHolder
    assert not reference_states.finds_without_change(_key(get, (f"{PREFIX}.x",)))
    assert not reference_states.finds_without_change(_key(pickle.loads, (b"",)))
    assert not reference_states.finds_without_change(reference_states.UNFINDABLE)
    monkeypatch.setattr(logging.Manager, "getLogger", lambda self, name: None)
    assert not reference_states.finds_without_change(_key(get, (f"{PREFIX}.a",)))


def _levels():
    return [logging.getLogger(f"{PREFIX}.{n}").getEffectiveLevel() for n in ("a.b", "a", "c", "a.b.new")]


def test_a_hit_checking_many_loggers_sees_each_change(tree):
    """A hit checks four loggers sharing parents and handlers in one
    keying; each change made after a hit, to a child, a parent or a handler
    they all hold, makes the next call run, and it returns what a plain
    call does."""
    c = Cash(backend="memory", register_magic=False)
    cached = c.cache(_levels)
    changes = [
        lambda: tree[2].setLevel(12),
        lambda: tree[1].setLevel(25),
        lambda: tree[0].handlers[0].setLevel(40),
        lambda: tree[0].handlers[0].setFormatter(logging.Formatter("%(levelname)s")),
        lambda: logging.getLogger(f"{PREFIX}.a.b.new").setLevel(33),
        lambda: setattr(tree[3], "propagate", True),
    ]
    assert cached() == _levels()
    for change in changes:
        assert cached() == _levels()
        misses = cached.cache_info()["misses"]
        change()
        assert cached() == _levels()
        assert cached.cache_info()["misses"] == misses + 1


def _found_again(n):
    for _ in range(n):
        logging.getLogger(f"{PREFIX}.loop")
    return logging.getLogger(f"{PREFIX}.loop").level


def test_a_logger_found_many_times_is_noted_and_checked(tree):
    c = Cash(backend="memory", register_magic=False)
    cached = c.cache(_found_again)
    logger = logging.getLogger(f"{PREFIX}.loop")
    logger.setLevel(11)
    assert cached(50) == 11
    assert cached(50) == 11
    assert cached.cache_info()["hits"] == 1
    logger.setLevel(13)
    assert cached(50) == 13


def test_a_cached_call_inside_still_notes_a_logger_found_before(tree):
    """The outer call found the logger before the inner one began: the
    inner call's collector has not noted it, so it is noted there, and the
    inner entry is checked against it on its own."""
    c = Cash(backend="memory", register_magic=False)
    name = f"{PREFIX}.nested"

    def inner():
        return logging.getLogger(name).level

    cached_inner = c.cache(inner)

    def outer():
        for _ in range(3):
            logging.getLogger(name)
        return cached_inner() + 1

    cached_outer = c.cache(outer)
    logging.getLogger(name).setLevel(17)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert cached_outer() == 18
        assert cached_inner() == 17
        logging.getLogger(name).setLevel(19)
        assert cached_inner() == 19
        assert cached_outer() == 20


def test_an_object_whose_reduce_moved_is_noted_again(tree):
    """The memo is by the reduce found now, not by the object: a logger
    renamed between two finds reduces to another recipe, noted beside the
    first."""
    logger = logging.getLogger(f"{PREFIX}.renamed")
    with lookups_seen.watching(budget=60.0) as found:
        if found is None:
            pytest.skip("lookups cannot be watched here")
        lookups_seen._note_object(logger)
        first = set(found)
        lookups_seen._note_object(logger)
        assert set(found) == first
        logging.Logger.manager.loggerDict[f"{PREFIX}.renamed2"] = logger
        logger.name = f"{PREFIX}.renamed2"
        lookups_seen._note_object(logger)
        assert len(set(found) - first) == 1

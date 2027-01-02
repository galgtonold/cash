"""An object a cached body finds by a lookup is checked on every lookup.

``logging.getLogger('app').level`` reads a logger no argument and no global
holds: the body looks it up by its name as it runs, reads it and returns an
int. The key said nothing of it, so after ``setLevel`` elsewhere the call
was served the level of the run that stored it. Now what a call of the
body's code returns, and a module's attribute it reads (``logging.root``),
when it pickles by reference to a lookup (a logger pickles as
``getLogger(name)``), is kept with the entry with its state as found, and
a lookup serves the entry only while the lookup finds it in that state:
on the ordinary path, through the state memo, on the fast path and in
another process.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import sys
import warnings

import pytest

from cash import Cash
from cash.decorator import hit_memo, library_reads, state_memo
from cash.tracking import lookups_seen
from tests._scripts import run_python

pytestmark = [
    pytest.mark.core,
    pytest.mark.filterwarnings("ignore::cash.exceptions.CashImpurityWarning"),
]

NAME = "cash_ut_found_by_lookup"


def level_now():
    return logging.getLogger(NAME).level


def effective_level():
    return logging.getLogger(NAME).getEffectiveLevel()


def _logger():
    return logging.getLogger(NAME)


def through_a_helper():
    return _logger().level * 10


def root_level():
    return logging.root.level


def held_in_a_local():
    found = logging.getLogger(NAME)
    return [found.level, found.propagate]


READERS = (level_now, effective_level, through_a_helper, root_level, held_in_a_local)


@pytest.fixture(params=["ordinary", "state memo", "fast"])
def path(request, monkeypatch):
    if request.param == "ordinary":
        monkeypatch.setattr(hit_memo, "ENABLED", False)
        monkeypatch.setattr(state_memo, "ENABLED", False)
    elif request.param == "state memo":
        if not state_memo.ENABLED:
            pytest.skip("the state memo needs the C extension")
        monkeypatch.setattr(hit_memo, "ENABLED", False)
    elif not hit_memo.ENABLED:
        pytest.skip("the fast hit path needs the C extension")
    return request.param


@pytest.fixture
def levels():
    """The logger's and the root logger's levels, put back after."""
    logger = logging.getLogger(NAME)
    saved = (logger.level, logging.root.level, logger.propagate)
    yield logger
    logger.setLevel(saved[0])
    logging.root.setLevel(saved[1])
    logger.propagate = saved[2]


def _settle(cached, plain, path):
    """Call until served; on the fast path until served from the memo, and
    check that it is."""
    for _ in range(3):
        assert cached() == plain()
    if path != "fast":
        return
    for _ in range(200):
        before = hit_memo.status()["fast_hits"]
        assert cached() == plain()
        if hit_memo.status()["fast_hits"] > before:
            return
    pytest.fail(f"not served from the fast path: the test proves nothing {hit_memo.status()}")


@pytest.mark.parametrize("plain", READERS, ids=lambda f: f.__name__)
def test_a_logger_changed_after_the_call_is_read_again(plain, levels, path):
    c = Cash(backend="memory", register_magic=False)
    cached = c.cache(plain)
    levels.setLevel(10)
    logging.root.setLevel(30)
    _settle(cached, plain, path)

    levels.setLevel(7)
    logging.root.setLevel(5)
    levels.propagate = not levels.propagate

    assert cached() == plain()
    assert cached() == plain()
    assert cached.cache_info()["hits"] > 0


def test_the_miss_names_the_logger(levels):
    c = Cash(backend="memory", register_magic=False)
    cached = c.cache(level_now)
    levels.setLevel(10)
    cached()
    levels.setLevel(20)
    assert NAME in str(cached.explain())
    assert cached() == 20


def plain_code():
    return int(sum(range(4))) + len(logging.__name__)


def test_code_read_through_a_module_adds_no_check(monkeypatch):
    """A function or a class read through a module (``np.sum``,
    ``logging.Logger``) stands by reference too, but holds no state: no
    check is kept for it, and a call reaching none of this keeps the plan
    it had."""
    np = pytest.importorskip("numpy")
    kept: list = []
    build = library_reads.with_looked_up

    def spy(lib_reads, looked_up):
        out = build(lib_reads, looked_up)
        kept.append(out)
        return out

    monkeypatch.setattr(library_reads, "with_looked_up", spy)

    def reads_code():
        return int(np.sum(np.arange(4))) + len(logging.Logger.__name__)

    c = Cash(backend="memory", register_magic=False)
    for fn in (reads_code, plain_code):
        assert c.cache(fn)() == fn()
    assert len(kept) == 2
    assert all(why is None and not any(item[0] == "r" for item in items or ()) for items, why in kept)


def test_an_object_that_cannot_be_read_runs_uncached_with_a_warning(levels, monkeypatch):
    """What the body found could not be read (`lookups_seen.UNSEEN`): the
    call is not stored, and says why, rather than be served on what was not
    seen."""
    real = library_reads.with_looked_up
    monkeypatch.setattr(
        library_reads,
        "with_looked_up",
        lambda lib_reads, looked_up: real(lib_reads, {**(looked_up or {}), lookups_seen.UNSEEN: lookups_seen.UNSEEN}),
    )
    c = Cash(backend="memory", register_magic=False)
    cached = c.cache(level_now)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert cached() == level_now()
        assert cached() == level_now()
    assert cached.cache_info()["hits"] == 0
    said = [str(w.message) for w in seen if "KEY-LIBRARY-STATE-UNREAD" in str(w.message)]
    assert said
    # Found by a lookup, not held in a context variable: the fix is a lookup's.
    assert "context variable" not in said[0], said[0]
    assert "look the object up outside the function" in said[0], said[0]


def test_noting_past_the_budget_leaves_that_call_unstored_and_the_next_one_stored(levels, monkeypatch):
    """Noting the logger the body found took more of the thread's processor
    time than the budget (a collection of a big heap landing in it): that
    call is not stored, and says why; the next call, noted in time, is
    stored and served, and follows the logger once it changes."""
    real = lookups_seen._note_now
    left = [1]

    def spent(obj):
        if left[0]:
            left[0] = 0
            watch = lookups_seen._ACTIVE
            if watch is not None:
                watch.noting = watch.budget + 1.0  # spent before it notes
        return real(obj)

    monkeypatch.setattr(lookups_seen, "_note_now", spent)
    c = Cash(backend="memory", register_magic=False)
    cached = c.cache(level_now)
    levels.setLevel(10)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert cached() == 10
        assert cached() == 10
        assert cached() == 10
    info = cached.cache_info()
    assert (info["hits"], info["misses"]) == (1, 2)
    said = [str(w.message) for w in seen if getattr(w.message, "code", None) == "KEY-LIBRARY-STATE-UNREAD"]
    assert len(said) == 1, said
    # Only that call went unstored, and the next was checked again: the
    # message says so, and names no context variable (a logger was found).
    assert "so this call's result was not stored" in said[0], said[0]
    assert "the next call is checked again" in said[0], said[0]
    assert "calls like this run uncached" not in said[0], said[0]
    assert "context variable" not in said[0], said[0]
    assert "Fix: nothing, if this is rare" in said[0], said[0]
    levels.setLevel(30)
    assert cached() == 30
    assert cached() == 30
    assert cached.cache_info()["hits"] == 2


def test_a_call_refused_for_time_is_told_apart_from_one_unread():
    """`with_looked_up` answers the time case with its own reason, and
    `refusal_text` gives it its own message and fix; a context variable
    keeps the fix that names one."""
    assert library_reads.with_looked_up(
        ([], None), {lookups_seen.UNSEEN: lookups_seen.UNSEEN, lookups_seen.PAST_BUDGET: lookups_seen.PAST_BUDGET}
    ) == (None, library_reads.LOOKUPS_PAST_BUDGET)
    assert library_reads.with_looked_up(([], None), {lookups_seen.UNSEEN: lookups_seen.UNSEEN}) == (
        None,
        library_reads.LOOKUP_UNREAD,
    )
    what, fix = library_reads.refusal_text("f", library_reads.LOOKUPS_PAST_BUDGET)
    assert "so this call's result was not stored; the next call is checked again" in what
    assert "context variable" not in what + fix and fix.startswith("nothing, if this is rare")
    what, fix = library_reads.refusal_text("f", "the context variable 'v' (m.v) it read holds a Thing, which ...")
    assert "calls like this run uncached" in what and "in the context variable" in fix
    for why in (library_reads.LOOKUP_UNREAD, "it read the umask, which cash cannot read here to check on a lookup"):
        assert "context variable" not in library_reads.refusal_text("f", why)[1]


def test_where_lookups_cannot_be_watched_it_is_said(levels, monkeypatch):
    """Another tool holds the monitoring ids: the call is stored as before,
    and says once that what it finds by a lookup is not checked."""
    monkeypatch.setattr(lookups_seen, "available", lambda: False)
    c = Cash(backend="memory", register_magic=False)
    cached = c.cache(level_now)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert cached() == level_now()
        assert cached() == level_now()
    assert sum("KEY-LIBRARY-STATE-UNSEEN" in str(w.message) for w in seen) == 1


@contextlib.contextmanager
def _around():
    yield logging.getLogger(NAME)


def _with_statement(inner, x):
    with _around():
        return inner([range(3)] * 100_001) + x


def _enter_called(inner, x):
    held = _around()
    held.__enter__()
    try:
        return inner([range(3)] * 100_001) + x
    finally:
        held.__exit__(None, None, None)


@pytest.mark.parametrize("around", [_with_statement, _enter_called], ids=["with", "enter_called"])
def test_a_context_manager_around_a_nested_call_keeps_both_cached(levels, around):
    """A body enters a ``contextlib`` context manager (a ``with`` statement
    calls ``__enter__`` from Python 3.14 on) and calls another cached
    function in it, with an argument holding many items. ``__enter__`` is
    watched for what it returns, and cash's own ``__enter__`` for the
    nested call runs through the same code: what it hands cash (the call's
    run state, holding the argument) is not what the body found. Taken for
    it, it was too big to read, and the outer call and every cached call
    made after it ran uncached. Both are served the second time, with no
    warning that something found could not be read."""
    c = Cash(backend="memory", register_magic=False)
    inner = c.cache(len)
    outer = c.cache(lambda x: around(inner, x))
    after = c.cache(lambda x: x - 1)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for _ in range(2):
            assert outer(3) == 100_004
            assert after(3) == 2
    assert not [str(w.message) for w in seen if "KEY-LIBRARY-STATE-UNREAD" in str(w.message)]
    assert outer.cache_info()["hits"] == 1
    assert after.cache_info()["hits"] == 1


LIBRARY = f"""
import logging

def lvl(n):
    return logging.getLogger({NAME!r}).level + n
"""


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A module cash takes for a library's (it lives in ``site-packages``)
    reading the logger, imported under a name of its own."""
    folder = tmp_path / "site-packages"
    folder.mkdir()
    (folder / "cash_ut_lookup_lib.py").write_text(LIBRARY, encoding="utf-8")
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.delitem(sys.modules, "cash_ut_lookup_lib", raising=False)
    module = importlib.import_module("cash_ut_lookup_lib")
    yield module
    sys.modules.pop("cash_ut_lookup_lib", None)


def test_a_library_function_cached_as_it_is_reads_the_logger_again(levels, library):
    """``cash.cache(lib.f)``: the body is a library's, so the first caller
    of ``getLogger`` that is cash's or the user's was cash's own wrapper,
    and what the body found was taken for what cash asked for. After
    ``setLevel`` the call was served the old level."""
    c = Cash(backend="memory", register_magic=False)
    cached = c.cache(library.lvl)
    levels.setLevel(10)
    assert cached(1) == 11
    assert cached(1) == 11
    levels.setLevel(30)
    assert cached(1) == 31
    assert cached.cache_info()["hits"] == 1


def test_a_cached_library_function_inside_a_cached_call_reads_the_logger_again(levels, library):
    c = Cash(backend="memory", register_magic=False)
    inner = c.cache(library.lvl)
    outer = c.cache(lambda n: inner(n) * 2)
    levels.setLevel(10)
    assert outer(2) == 24
    assert outer(2) == 24
    levels.setLevel(40)
    assert outer(2) == 84
    assert inner(2) == 42


SCRIPT = """
import logging, sys
from cash import Cash
logging.getLogger("app").setLevel(int(sys.argv[1]))
c = Cash(cache_dir={cache!r}, register_magic=False)

@c.cache
def level(x):
    return logging.getLogger("app").getEffectiveLevel() + x

print(level(1), level.cache_info()["hits"])
"""


def test_the_logger_is_checked_in_another_process(tmp_path):
    script = tmp_path / "run.py"
    script.write_text(SCRIPT.format(cache=str(tmp_path / "cache")), encoding="utf-8")

    def run(level):
        return run_python(script, str(level), cwd=tmp_path).stdout.split()

    assert run(20) == ["21", "0"]
    assert run(20) == ["21", "1"]
    assert run(30) == ["31", "0"]

"""A name some cached code reads moves only the memos that read it.

``warnings.catch_warnings`` sets ``warnings.filters`` (and the display
hooks) and puts them back on exit; ``contextlib.redirect_stderr`` does the
same to ``sys.stderr``. pandas runs a ``catch_warnings`` in
``DataFrame.to_string`` and many other calls. Once any code cash scanned in
the process named ``filters`` or ``stderr`` (a field of a user's own
object is enough), each of those writes moved the whole world, and no
cached function of the process was served from its fast path again: a hit
cost a scan instead of a microsecond. A change to such a name now moves the
memos whose own code names it, and putting back the very object it replaced
brings them back; a rebinding that stays still moves the key.
"""

from __future__ import annotations

import contextlib
import io
import time
import warnings

import pytest

from cash import Cash
from cash.decorator import hit_memo

pytestmark = [
    pytest.mark.core,
    pytest.mark.filterwarnings("ignore::cash.exceptions.CashImpurityWarning"),
    pytest.mark.skipif(not hit_memo.ENABLED, reason="the fast hit path needs the C extension"),
]

cw = hit_memo._cw

# Names a library sets and puts back, read here by user code of its own.
filters = ("a",)
stderr = "plain"


def unrelated(x):
    return x + 1


def reads_filters(x):
    return (x, len(filters))


def reads_stderr(x):
    return (x, stderr)


@pytest.fixture
def c():
    return Cash(backend="memory", register_magic=False)


@pytest.fixture(autouse=True)
def _names_kept():
    global filters, stderr
    saved = filters, stderr
    # As after any code that named them: the worst case, always.
    cw.world_add_names(("filters", "stderr", "showwarning", "_showwarnmsg_impl"))
    yield
    filters, stderr = saved


def _fast(cached, *args):
    """Call *cached*; was the call served from the fast path?"""
    before = hit_memo.status()["fast_hits"]
    result = cached(*args)
    return result, hit_memo.status()["fast_hits"] > before


#: How long the watched world must stand still, with the memo still not
#: serving, before the wait gives up: a rescan is due at most
#: `HitMemo.RESCAN_AFTER_S` after the last, and two calls arm it.
STILL_FOR = 5 * hit_memo.HitMemo.RESCAN_AFTER_S + 1.0
#: ... and how many calls it must have made in that still world. A worker
#: late in an xdist run holds ~2M objects, and one full collection of them
#: stops it for most of a second: time passes, no call is made.
STILL_CALLS = 20
#: How long the wait goes on while the world keeps moving: three waits a
#: test, under the 30 s per-test timeout.
MOVING_FOR = 8.0


def _settle(cached, *args):
    """Call until a call is served from the fast path.

    The memo arms only in a world that holds still across a few calls. In
    an xdist worker the world moves now and then (a collection freeing a
    class an earlier test's scan watched moves it), and the memo then waits
    before it looks again (`HitMemo.RESCAN_AFTER_S`); and the worker stalls
    now and then (a full collection of its heap). So the wait counts the
    calls and the time since the world last moved, not the time since it
    began: a memo that does not arm in a world standing still fails, a
    world that never stands still fails too, each saying so."""
    start = still_since = time.monotonic()
    epochs = hit_memo.world_epochs()
    calls = still_calls = moved = 0
    while not _fast(cached, *args)[1]:
        calls += 1
        now = time.monotonic()
        if hit_memo.world_epochs() != epochs:
            epochs = hit_memo.world_epochs()
            moved += 1
            still_since, still_calls = now, 0
        else:
            still_calls += 1
        assert now - still_since < STILL_FOR or still_calls < STILL_CALLS, (
            f"not served from the fast path in a world that stood still {now - still_since:.2f} s "
            f"over {still_calls} calls ({calls} calls, {moved} with a move): the test proves nothing: "
            f"{hit_memo.status()}"
        )
        assert now - start < MOVING_FOR, (
            f"the world moved around {moved} of {calls} calls for {now - start:.1f} s: no still world "
            f"to arm the memo in: the test proves nothing: {hit_memo.status()}"
        )
        time.sleep(0.01)


def _library_round_trip():
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("ignore")
    with warnings.catch_warnings():
        pass
    with contextlib.redirect_stderr(io.StringIO()):
        pass


def test_a_library_setting_and_putting_back_keeps_every_fast_path(c):
    f, g, h = c.cache(unrelated), c.cache(reads_filters), c.cache(reads_stderr)
    for cached in (f, g, h):
        _settle(cached, 1)
    for _ in range(5):
        _library_round_trip()
        assert _fast(f, 1) == (2, True)
        # Put back as it was: the names these read are too.
        assert _fast(g, 1) == ((1, 1), True)
        assert _fast(h, 1) == ((1, "plain"), True)


def test_pandas_to_string_keeps_an_unrelated_fast_path(c):
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"a": range(5), "b": range(5)})
    df.to_string()  # its first call imports and defines what it uses
    f = c.cache(unrelated)
    _settle(f, 1)
    for _ in range(5):
        df.to_string()
        assert _fast(f, 1) == (2, True)


def test_a_name_left_changed_moves_only_the_memos_that_read_it(c):
    global filters, stderr
    f, g, h = c.cache(unrelated), c.cache(reads_filters), c.cache(reads_stderr)
    for cached in (f, g, h):
        _settle(cached, 1)
    saved = filters
    filters = ("a", "b", "c")
    with warnings.catch_warnings():  # in between: undone, not the change above
        pass
    assert _fast(f, 1) == (2, True)
    assert _fast(h, 1) == ((1, "plain"), True)
    assert g(1) == (1, 3)
    _settle(g, 1)
    assert _fast(g, 1) == ((1, 3), True)
    # The very object it held before: the old entry stands again.
    filters = saved
    assert g(1) == (1, 1)
    stderr = "rebound"
    assert h(1) == (1, "rebound")
    assert _fast(f, 1) == (2, True)
    stderr = "plain"
    assert h(1) == (1, "plain")


def test_a_put_back_after_another_change_is_a_new_state():
    d1, d2 = {"filters": 1}, {"filters": 2}
    cw.world_watch_dict(d1, False)
    cw.world_watch_dict(d2, False)
    names = {"filters"}
    a, b = object(), object()
    d1["filters"] = a
    start = cw.scoped_cells(names)
    d1["filters"] = b
    moved = cw.scoped_cells(names)
    assert moved != start
    d1["filters"] = a  # undone, last in first out
    assert cw.scoped_cells(names) == start
    # Changed in one dict, then in another, then put back in the first:
    # not as it was, so a new epoch, never an earlier one.
    d1["filters"] = b
    d2["filters"] = b
    d1["filters"] = a
    now = cw.scoped_cells(names)
    assert now not in (start, moved)
    d2["filters"] = 2
    assert cw.scoped_cells(names) not in (start, moved, now)

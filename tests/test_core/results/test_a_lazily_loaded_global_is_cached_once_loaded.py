"""A call whose code loads a module global lazily is cached once the global
holds its value, and runs uncached while it is unset, so every call and
every later reader of the global sees what plain Python leaves.

``global W; if W is None: W = load(); return W``, reached from a cached
function, ran uncached on every call (IMPURE-SCOPE-MUTATION), since a hit
that skipped the load would leave ``W`` unset. Now, when every write of the
global is behind such a test and the value it holds fails it, no write can
run: the call is keyed by that value and a hit leaves the global as plain
Python does. Unset, or with a test cash cannot read, the call runs uncached
and loads it. The adversarial cases are where a looser rule goes wrong: a
second process that hits and never loads, a value set from outside, a test
that rewrites a loaded value, a load that returns an object equal to the
unset one, a rebinding cash does not read.
"""

from __future__ import annotations

import operator
import os
import sys
import threading
import warnings

import pytest

from cash import Cash
from cash.exceptions import CashImpurityWarning

MODULE = sys.modules[__name__]
NS = vars(MODULE)

LOG = ""
SOURCE = ("a", "b")
_UNSET = object()
_LOCK = threading.Lock()
_EMPTY: list = []

W_NONE = None
W_FALSY: frozenset = frozenset()
W_EQ: tuple = ()
W_SENTINEL: object = _UNSET
W_EARLY = None
W_OR: frozenset = frozenset()
W_LOCKED = None
W_AND = None
W = None


def _load():
    fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT)  # @cash:assume-safe
    os.write(fd, b"x")  # @cash:assume-safe
    os.close(fd)
    return frozenset(SOURCE)


def _loads() -> int:
    try:
        with open(LOG, "rb") as f:
            return len(f.read())
    except FileNotFoundError:
        return 0


def by_none():
    global W_NONE
    if W_NONE is None:
        W_NONE = _load()
    return W_NONE


def by_falsy():
    global W_FALSY
    if not W_FALSY:
        W_FALSY = _load()
    return W_FALSY


def by_eq():
    global W_EQ
    if W_EQ == ():
        W_EQ = _load()
    return W_EQ


def by_sentinel():
    global W_SENTINEL
    if W_SENTINEL is _UNSET:
        W_SENTINEL = _load()
    return W_SENTINEL


def by_early_return():
    global W_EARLY
    if W_EARLY is not None:
        return W_EARLY
    W_EARLY = _load()
    return W_EARLY


def by_or():
    global W_OR
    W_OR = W_OR or _load()
    return W_OR


def by_lock():
    global W_LOCKED
    if W_LOCKED is None:
        with _LOCK:
            if W_LOCKED is None:
                W_LOCKED = _load()
    return W_LOCKED


def by_and(lang="th"):
    global W_AND
    if lang == "th" and W_AND is None:
        W_AND = _load()
    return W_AND


W_CLASS = None


def by_none_beside_a_class():
    """A class defined in the body (joblib's ``set_loky_pickler`` holds
    one) is a statement with no arguments: reading its header must not
    fail the whole analysis."""
    global W_CLASS

    class Holder(tuple, metaclass=type):
        pass

    if W_CLASS is None:
        W_CLASS = _load()
    return Holder(W_CLASS)


FORMS = {
    "is None": (by_none, "W_NONE", None),
    "not G": (by_falsy, "W_FALSY", frozenset()),
    "G == ()": (by_eq, "W_EQ", ()),
    "G is _UNSET": (by_sentinel, "W_SENTINEL", _UNSET),
    "early return": (by_early_return, "W_EARLY", None),
    "G = G or load()": (by_or, "W_OR", frozenset()),
    "double-checked lock": (by_lock, "W_LOCKED", None),
    "and another test": (by_and, "W_AND", None),
    "beside a class": (by_none_beside_a_class, "W_CLASS", None),
}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(MODULE, "LOG", str(tmp_path / "loads.log"))
    monkeypatch.setattr(MODULE, "SOURCE", ("a", "b"))
    for _fn, name, unset in FORMS.values():
        monkeypatch.setattr(MODULE, name, unset)
    monkeypatch.setattr(MODULE, "W", None)


def _cached(cache, loader):
    def words():
        return sorted(loader())

    words.__qualname__ = words.__name__ = f"words_{loader.__name__}"
    return cache.cache(words)


@pytest.mark.parametrize("form", list(FORMS))
def test_it_is_loaded_once_and_then_served(disk_cash, form):
    loader, name, unset = FORMS[form]
    words = _cached(disk_cash, loader)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = [words() for _ in range(4)]
    assert out == [["a", "b"]] * 4
    assert NS[name] == frozenset({"a", "b"})
    assert _loads() == 1
    info = words.cache_info()
    assert info["hits"] == 2


@pytest.mark.parametrize("form", list(FORMS))
def test_a_new_process_loads_it_before_any_hit(tmp_path, form):
    """A hit in a process that has not loaded the global would leave it
    unset for every reader after the call."""
    loader, name, unset = FORMS[form]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = _cached(Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False), loader)
        assert [first() for _ in range(3)] == [["a", "b"]] * 3
        NS[name] = unset
        second = _cached(Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False), loader)
        assert second() == ["a", "b"]
        assert NS[name] == frozenset({"a", "b"})
        assert _loads() == 2
        assert second() == ["a", "b"]
    assert second.cache_info()["hits"] == 1


@pytest.mark.parametrize("form", list(FORMS))
def test_a_value_set_from_outside_is_what_the_call_reads(disk_cash, form):
    loader, name, unset = FORMS[form]
    words = _cached(disk_cash, loader)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [words() for _ in range(3)] == [["a", "b"]] * 3
        setattr(MODULE, name, frozenset({"z"}))
        assert [words() for _ in range(2)] == [["z"]] * 2
        setattr(MODULE, name, frozenset({"a", "b"}))
        assert words() == ["a", "b"]
    assert _loads() == 1


@pytest.mark.parametrize("form", list(FORMS))
def test_set_back_to_unset_it_is_loaded_again_from_what_it_reads_now(disk_cash, form):
    loader, name, unset = FORMS[form]
    words = _cached(disk_cash, loader)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [words() for _ in range(3)] == [["a", "b"]] * 3
        MODULE.SOURCE = ("c",)
        assert words() == ["a", "b"]  # loaded already: plain Python keeps it
        NS[name] = unset
        assert words() == ["c"]
        assert NS[name] == frozenset({"c"})
        assert words() == ["c"]
    assert _loads() == 2


def by_wrong_polarity():
    global W
    if W is not None:
        W = _load()
    return W


def test_a_test_that_reloads_a_loaded_value_runs_each_such_call(disk_cash):
    """``if W is not None: W = load()`` writes while it is set: those calls
    run, and the unset ones, which never write, are cached."""
    words = disk_cash.cache(lambda: by_wrong_polarity())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [words() for _ in range(2)] == [None, None]
        MODULE.W = frozenset({"q"})
        first = [words() for _ in range(3)]
    assert first == [frozenset({"a", "b"})] * 3
    assert _loads() == 3
    assert words.cache_info()["hits"] == 1


def by_shared_empty():
    global W
    if not W:
        W = _EMPTY
    return len(W)


def test_a_load_that_leaves_an_equal_unset_value_runs_every_time(disk_cash):
    """``if not W: W = _EMPTY``: an empty list loads another empty list.
    Keyed by value, a hit would leave the first list where plain Python
    leaves ``_EMPTY``."""
    MODULE.W = []
    words = disk_cash.cache(lambda: by_shared_empty())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [words() for _ in range(3)] == [0, 0, 0]
        assert MODULE.W is _EMPTY
        MODULE.W = []
        assert words() == 0
    assert MODULE.W is _EMPTY
    assert words.cache_info()["hits"] == 0


class _Opaque:
    def __bool__(self):
        return True


def test_a_test_cash_cannot_read_runs_uncached_with_a_warning(disk_cash):
    words = disk_cash.cache(lambda: by_falsy())
    MODULE.W_FALSY = _Opaque()
    with pytest.warns(CashImpurityWarning, match="IMPURE-SCOPE-MUTATION"):
        assert [isinstance(words(), _Opaque) for _ in range(3)] == [True] * 3
    assert words.cache_info()["hits"] == 0


def _reset():
    global W_NONE
    W_NONE = None


def loads_and_resets():
    words = by_none()
    _reset()
    return sorted(words)


def loads_then_sets_by_name():
    words = by_none()
    setattr(MODULE, "W_NONE", None)
    return sorted(words)


def by_or_another_test(refresh=False):
    global W_NONE
    if W_NONE is None or refresh:
        W_NONE = _load()
    return sorted(W_NONE)


def resets_in_a_class_body():
    global W_NONE
    if W_NONE is None:
        W_NONE = _load()
    words = sorted(W_NONE)

    class Resets:
        global W_NONE
        W_NONE = None

    return words


@pytest.mark.parametrize("fn", [loads_and_resets, loads_then_sets_by_name, by_or_another_test, resets_in_a_class_body])
def test_another_write_of_it_runs_every_call(disk_cash, fn):
    words = disk_cash.cache(fn)
    MODULE.W_NONE = frozenset({"a", "b"})
    with pytest.warns(CashImpurityWarning, match="IMPURE-SCOPE-MUTATION"):
        assert [words() for _ in range(3)] == [["a", "b"]] * 3
    assert words.cache_info()["hits"] == 0


def rebinds_unseen():
    words = by_none()
    operator.setitem(NS, "W_NONE", frozenset({"w"}))
    return sorted(words)


def test_a_rebinding_cash_does_not_read_is_not_stored(tmp_path):
    """``operator.setitem`` on the module's namespace rebinds the global
    where no code of the user's names it. Stored, a hit in a new process
    would leave the global where the call found it."""
    MODULE.W_NONE = frozenset({"a", "b"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False).cache(rebinds_unseen)
        assert first() == ["a", "b"]
        assert MODULE.W_NONE == frozenset({"w"})
        MODULE.W_NONE = frozenset({"a", "b"})
        second = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False).cache(rebinds_unseen)
        assert second() == ["a", "b"]
    assert MODULE.W_NONE == frozenset({"w"})
    assert second.cache_info()["hits"] == 0


def _captured_loader():
    words = None

    def load_in_a_cell():
        nonlocal words
        if words is None:
            words = _load()
        return sorted(words)

    return load_in_a_cell


def test_a_captured_variable_loaded_lazily_still_runs_uncached(disk_cash):
    words = disk_cash.cache(_captured_loader())
    with pytest.warns(CashImpurityWarning, match="IMPURE-SCOPE-MUTATION"):
        assert [words() for _ in range(3)] == [["a", "b"]] * 3
    assert words.cache_info()["hits"] == 0
    assert _loads() == 1


_BY_LANG: dict = {}


def by_lang(lang):
    if lang not in _BY_LANG:
        _BY_LANG[lang] = _load()
    return sorted(_BY_LANG[lang])


def test_a_memo_dict_filled_by_argument_still_runs_uncached(disk_cash, monkeypatch):
    monkeypatch.setattr(MODULE, "_BY_LANG", {})
    words = disk_cash.cache(by_lang)
    with pytest.warns(CashImpurityWarning, match="IMPURE-SCOPE-MUTATION"):
        assert [words("th") for _ in range(3)] == [["a", "b"]] * 3
    assert words.cache_info()["hits"] == 0
    assert _loads() == 1

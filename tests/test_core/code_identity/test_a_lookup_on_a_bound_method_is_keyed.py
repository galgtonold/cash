"""``getattr(method, ...)`` on a bound method is stored and served.

A cache adapter re-implementing nilearn's ``CacheMixin._cache`` names the
function it wraps with ``getattr(func, "__name__", type(func).__name__)``,
and runs inside NiMARE's cached ``_fit``. The method's type, ``method``, is
one of the interpreter's own types that no name in `builtins` holds, so the
trace refused the lookup ("a class no name holds") and every ``_fit`` ran
uncached after building its key. The `types` module names those types, and
nothing can set an attribute on them, so a lookup on one, by any name, is
checked like a lookup on ``str``.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.core, pytest.mark.filterwarnings("ignore::cash.exceptions.CashImpurityWarning")]


class _Est:
    def __init__(self, k):
        self.k = k

    def scale(self, x):
        return x * self.k


def _named(func):
    return getattr(func, "__name__", type(func).__name__)


def _by_name(func, name):
    return getattr(func, name)


def test_a_method_named_with_a_computed_default_is_stored_and_hit(disk_cash):
    @disk_cash.cache
    def run(k, x, attr, method="scale"):
        est = _Est(k)
        fit = getattr(est, method)  # by a run-time name: the call is traced
        label = _named(fit)
        owner = _by_name(fit, attr)
        return label, fit(x), type(owner).__name__

    first = run(2, 3, "__self__")
    assert run(2, 3, "__self__") == first == ("scale", 6, "_Est")
    assert run(3, 3, "__func__") == ("scale", 9, "function")
    info = run.cache_info()
    assert info["hits"] == 1, info["miss_reasons"]
    assert not info.get("not_stored"), info.get("not_stored")

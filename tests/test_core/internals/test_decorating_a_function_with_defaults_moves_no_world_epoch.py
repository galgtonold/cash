"""Decorating a function that has defaults moves no world epoch.

The wrapper ``@cash.cache`` returns carries the function's defaults. Set on
it after it was made, they moved the C extension's world epoch, which every
remembered hit, state segment and class watch checks: the first decoration
of such a function (NiMARE wraps its kernel's ``_transform`` inside the
first fit) threw all of them away. Made with them, it tells no watcher.
"""

from __future__ import annotations

import inspect
import sys

import pytest

from cash import Cash, _native

pytestmark = [
    pytest.mark.core,
    pytest.mark.skipif(_native.cwatch is None, reason="the world epoch is the C extension's"),
]


def test_the_wrapper_is_made_with_the_defaults(tmp_path):
    c = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False)

    @c.cache
    def warm(n):
        return n

    warm(1)

    def score(n, k=3, *, scale=2.0):
        """Docs."""
        return n * k * scale

    before = _native.cwatch.world_epoch()
    wrapped = c.cache(score)
    if sys.version_info >= (3, 13):
        assert _native.cwatch.world_epoch() == before, "decorating a function with defaults moved the world"
    assert wrapped.__defaults__ == (3,)
    assert wrapped.__kwdefaults__ == {"scale": 2.0}
    assert (wrapped.__name__, wrapped.__qualname__, wrapped.__doc__) == (
        "score",
        score.__qualname__,
        "Docs.",
    )
    assert wrapped.__wrapped__ is score
    assert inspect.signature(wrapped) == inspect.signature(score)
    assert wrapped(2) == 12.0
    assert wrapped(2) == 12.0
    assert wrapped.cache_info()["hits"] == 1


def test_a_method_bound_to_an_instance_keeps_its_defaults(tmp_path):
    c = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False)

    k = _Kernel()
    wrapped = c.cache(k.transform)
    assert wrapped.__defaults__ == (2,)
    assert wrapped(3) == 9
    assert wrapped(3) == 9
    assert wrapped.cache_info()["hits"] == 1


class _Kernel:
    def __init__(self):
        self.offset = 0

    def transform(self, x, power=2):
        return x**power + self.offset

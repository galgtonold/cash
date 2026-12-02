"""One watch of an argument's class serves both folds of it: the digest of
its code (its surface) and what that code reads (`class_memo.WIDEST`).

The watch with the analyses of its methods watches all the surface's watch
would, and more, so while it holds the surface's holds too. Scanned once
for each, the classes of a NiMARE ``Dataset`` cost a second scan each in
the first fits of every process.
"""

from __future__ import annotations

import importlib
import sys
import textwrap

import pytest

from cash import Cash
from cash.decorator import class_memo

pytestmark = [
    pytest.mark.core,
    pytest.mark.skipif(not class_memo.ENABLED, reason="the class memo needs the C extension's world watch"),
]


@pytest.fixture(autouse=True)
def _keyed_by_all_its_code(monkeypatch):
    """Unrecorded (``CASH_TRACE=0``), a call keys an argument's class by all
    its code, the fold remembered here. Recorded, it holds the class by its
    surface and checks the methods that ran
    (`tests/test_core/code_identity/test_an_argument_s_class_is_keyed_by_the_methods_that_ran.py`)."""
    monkeypatch.setenv("CASH_TRACE", "0")


_MODULE = """
RATE = 2


def scale(x):
    return x * RATE


class Sampler:
    def __init__(self, k):
        self.k = k

    def run(self, x):
        return scale(x) + self.k
"""


@pytest.fixture
def mod(tmp_path, monkeypatch):
    name = f"one_watch_{tmp_path.name.replace('-', '_')}"
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(_MODULE), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    yield module
    sys.modules.pop(name, None)


def test_the_class_is_scanned_once_and_both_folds_are_served(tmp_path, mod, monkeypatch):
    # Folded again behind every reuse: a mismatch raises.
    monkeypatch.setattr(class_memo, "VERIFY", True)
    c = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False)

    @c.cache
    def apply(sampler, x):
        return sampler.run(x)

    s = mod.Sampler(1)
    scans, verified = class_memo.STATS["scans"], class_memo.STATS["verified"]
    for _ in range(3):
        assert apply(s, 10) == 21
    apply.explain(s, 10)
    assert class_memo.STATS["scans"] - scans == 1, "the class was scanned once per fold"
    assert class_memo.STATS["verified"] > verified, "no fold was served from the one watch"


def test_an_edit_the_surface_sees_still_reaches_the_key(tmp_path, mod):
    c = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False)

    @c.cache
    def apply(sampler, x):
        return sampler.run(x)

    s = mod.Sampler(1)
    for _ in range(3):
        apply(s, 10)
    key = apply.explain(s, 10).cache_key

    def run(self, x):
        return scale(x) - self.k  # noqa: F821 - compiled for its code only

    mod.Sampler.run.__code__ = run.__code__
    assert apply.explain(s, 10).cache_key != key
    assert apply(s, 10) == 19

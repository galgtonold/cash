"""A new registration (``cash.cache(f)``, its analysis, its pin) changes
only cash's registry of cached functions. A class watch, and the folds
remembered under it, that read nothing of that registry stand through it
(`cash.decorator.registry_reads`); a fold that read it is folded again.

NiMARE's first fit registers its kernel's ``_transform`` after its key
build watched the classes of the ``Dataset`` it was handed, and each of
them was watched and folded again on the next fit.
"""

from __future__ import annotations

import importlib
import sys
import textwrap

import pytest

from cash import Cash
from cash.decorator import class_memo, state_memo

pytestmark = [
    pytest.mark.core,
    pytest.mark.skipif(not class_memo.ENABLED, reason="the class memo needs the C extension's world watch"),
]

_MODULE = """
RATE = 2


def scale(x):
    return x * RATE


class Sampler:
    def __init__(self, k):
        self.k = k

    def __getstate__(self):
        # Its own pickling hook keys it by all its code, the fold the
        # class memo remembers, with the call recorded too.
        return self.__dict__

    def run(self, x):
        return scale(x) + self.k


def unrelated(x, y):
    return x + y
"""


@pytest.fixture
def mod(tmp_path, monkeypatch):
    name = f"class_watch_reg_{tmp_path.name.replace('-', '_')}"
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(_MODULE), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    yield module
    sys.modules.pop(name, None)


def _served_apply(tmp_path, mod):
    c = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False)
    ran = []

    @c.cache
    def apply(sampler, x):
        ran.append(x)
        return sampler.run(x)

    s = mod.Sampler(1)
    apply(s, 10)
    apply(s, 10)
    before = class_memo.STATS["served"]
    apply.explain(s, 10)
    assert class_memo.STATS["served"] > before, "the argument's class was not remembered to begin with"
    return c, apply, s, ran


@pytest.mark.parametrize("registered", ["unrelated", "helper"])
def test_a_registration_leaves_the_watch_of_an_argument_class_standing(tmp_path, mod, monkeypatch, registered):
    """Registering a function, one the class's code calls by name included
    (``scale``, never rebound, so the code still calls the plain function),
    is no edit of the class: its fold is served again, and folding it again
    behind the reuse gives the same (the verify mode raises otherwise)."""
    monkeypatch.setattr(class_memo, "VERIFY", True)
    c, apply, s, ran = _served_apply(tmp_path, mod)
    key = apply.explain(s, 10).cache_key
    gen = state_memo.GEN[0]
    c.cache(getattr(mod, "unrelated" if registered == "unrelated" else "scale"))
    assert state_memo.GEN[0] != gen, "the registration moved nothing: the test shows nothing"
    scans, verified = class_memo.STATS["scans"], class_memo.STATS["verified"]
    assert apply.explain(s, 10).cache_key == key
    assert class_memo.STATS["scans"] == scans, "the class was watched again after a registration"
    assert class_memo.STATS["verified"] > verified, "no remembered fold was served"
    assert apply(s, 10) == mod.Sampler.run(s, 10)
    assert len(ran) == 1


def test_any_other_change_cash_keeps_still_drops_the_watch(tmp_path, mod):
    """The positive control: a move of cash's state that is not the
    registry's alone (a setting, a learned mutation, a clear) is seen."""
    c, apply, s, _ran = _served_apply(tmp_path, mod)
    state_memo.moved()
    scans = class_memo.STATS["scans"]
    apply.explain(s, 10)
    assert class_memo.STATS["scans"] > scans


def test_a_fold_that_read_the_registry_is_not_served_after_a_registration():
    class Plain:
        def run(self):
            return 1

    proof = class_memo.proof_for(Plain, "registry-test")
    assert proof is not None
    memo = class_memo.ClassMemo()
    # Keyed as the memo's users key: the class first, then the rest.
    read, unread = (id(Plain), "read"), (id(Plain), "unread")
    memo.put(read, proof, "a", reads_registry=True)
    memo.put(unread, proof, "b", reads_registry=False)
    assert memo.get(read, proof) == "a"
    state_memo.moved_registry()
    proof = class_memo.proof_for(Plain, "registry-test")
    assert proof is not None, "the watch of a class that read no registry did not stand"
    assert memo.get(read, proof) is class_memo.MISS
    assert memo.get(unread, proof) == "b"


def test_every_way_into_the_registry_is_noted(tmp_path):
    from cash.decorator import registry_reads

    c = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False)
    registry = c._registry
    reads = [
        lambda: registry.cached.get("x"),
        lambda: "x" in registry.functions,
        lambda: list(registry.source_hashes),
        lambda: registry.graph.get_dependencies("x"),
        lambda: registry.populated,
        lambda: c.functions.items(),
        lambda: c._pins.pin_own_source(_pinned),
    ]
    for read in reads:
        assert registry_reads.reading(read)[1]
    assert not registry_reads.reading(lambda: sorted([2, 1]))[1]
    # A read inside a nested reading counts for the outer one too.
    assert registry_reads.reading(lambda: registry_reads.reading(reads[0]))[1]


def _pinned():
    return 0

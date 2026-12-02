"""A remembered class fold is folded again when an object its world reaches
that pickles by reference changes in place.

The class memo (`cash.decorator.class_memo`) reads the data of a class's
world that no watcher sees whole again before every reuse, by pickling it.
An object that pickles by reference -- a logger's ``getLogger(name)``, a
registry found again by a lookup -- pickles as that lookup, so the pickle
stood still while the object's state changed. The key keys such an object
with its attributes, so the remembered fold kept the old state in the key:
under ``CASH_CLASS_MEMO_VERIFY`` the fold differed from folding it again.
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

_MODULE = """
class Table:
    \"\"\"Found again by a lookup when pickled, as a logger is.\"\"\"

    def __init__(self):
        self.scale = 1

    def __reduce__(self):
        return find_table, ()


TABLE = Table()


def find_table():
    return TABLE


class Model:
    def __getstate__(self):
        # Its own pickling hook keys it by all its code, the fold the
        # class memo remembers, with the call recorded too.
        return self.__dict__

    def predict(self, x):
        return x * find_table().scale
"""


@pytest.fixture
def mod(tmp_path, monkeypatch):
    name = f"by_reference_mod_{tmp_path.name.replace('-', '_')}"
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(_MODULE), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    yield module
    sys.modules.pop(name, None)


def test_a_change_to_an_object_pickled_by_reference_reaches_the_key(tmp_path, mod):
    c = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False)

    @c.cache
    def run(model, x):
        return model.predict(x)

    m = mod.Model()
    for _ in range(3):
        assert run(m, 3) == 3
    before = class_memo.STATS["served"]
    key = run.explain(m, 3).cache_key
    assert class_memo.STATS["served"] > before, "the class fold was not remembered: the test proves nothing"
    mod.TABLE.scale = 10
    assert run.explain(m, 3).cache_key != key, "the change did not reach the key"
    assert run(m, 3) == 30


def test_the_remembered_fold_is_what_folding_again_gives(tmp_path, mod, monkeypatch):
    """The verify mode folds again behind every reuse and raises on a difference."""
    monkeypatch.setattr(class_memo, "VERIFY", True)
    c = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False)

    @c.cache
    def run(model, x):
        return model.predict(x)

    m = mod.Model()
    for _ in range(3):
        run(m, 3)
    verified = class_memo.STATS["verified"]
    mod.TABLE.scale = 10
    for _ in range(3):
        assert run(m, 3) == 30
    assert class_memo.STATS["verified"] > verified, "no reuse was checked: the test proves nothing"

"""A class allocated where a watched class died is no rename of it.

The C extension keeps, for each class a scan watched, its name, bases and
MRO, and a class watched again under another name or bases moved the world
(memos made before may name it). No type watcher tells of a class freed, so
the dead class's entry stayed, and a new class allocated at its address --
the allocator hands the freed block straight back -- was taken for it
renamed: watching it moved the world, every memo of the process missed once,
and the scan that met the new class gave no proof. Which classes earlier
tests had freed decided whether a class's first watch held.
"""

from __future__ import annotations

import gc

import pytest

from cash._native import cwatch
from cash.decorator import class_memo

pytestmark = [
    pytest.mark.core,
    pytest.mark.skipif(not class_memo.ENABLED, reason="the class memo needs the C extension's world watch"),
]


def _made_over(addr: int, keep: list) -> type | None:
    """A new class at *addr*, or None when the allocator gives none there."""
    for i in range(5000):
        cls = type(f"New{i}", (), {"x": i})
        if id(cls) == addr:
            return cls
        keep.append(cls)
    return None


def test_a_class_made_where_a_watched_class_died_moves_no_world():
    reused = 0
    for trial in range(5):
        old = type(f"Old{trial}", (), {"x": -1})
        cwatch.world_watch_type(old)
        addr = id(old)
        del old
        gc.collect()
        keep: list = []
        new = _made_over(addr, keep)
        if new is None:
            continue
        reused += 1
        epoch = cwatch.world_epoch()
        cwatch.world_watch_type(new)
        assert cwatch.world_epoch() == epoch, "a new class was taken for the dead one renamed"
    assert reused, "control: no class was made where a watched one died"


def test_a_watched_class_renamed_still_moves_the_world():
    cls = type("Before", (), {"x": 1})
    cwatch.world_watch_type(cls)
    cls.__name__ = "After"  # writes no dict and reaches no type watcher
    epoch = cwatch.world_epoch()
    cwatch.world_watch_type(cls)
    assert cwatch.world_epoch() != epoch

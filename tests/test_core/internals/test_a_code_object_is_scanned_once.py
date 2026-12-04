"""`cash.analysis.bytecode` reads a code object's instructions once and
serves every later question about it from that reading: the globals a
helper reads, writes and reaches by name, and the modules it reads and
imports, asked of the same code three times or more in a fresh process's
first calls. A code object cannot change, so the reading stands for as long
as that object lives; another code object, even one that took the id of a
dead one, is read on its own.
"""

from __future__ import annotations

import dis
import weakref

import pytest

from cash.analysis import bytecode

pytestmark = pytest.mark.core


def _counting(monkeypatch) -> list:
    reads: list = []
    scan = bytecode._scan

    def spy(code):
        reads.append(code)
        return scan(code)

    monkeypatch.setattr(bytecode, "_scan", spy)
    return reads


def _dis(code, wanted=None):
    return [
        (i.opname, i.argval) if wanted is None else i.argval
        for i in dis.get_instructions(code)
        if wanted is None or i.opname in wanted
    ]


def test_every_question_about_one_code_object_reads_it_once(monkeypatch):
    code = compile("def f(x):\n    global G\n    G = x\n    return len(H) + y.z\n", "<t>", "exec").co_consts[0]
    reads = _counting(monkeypatch)
    wanted = frozenset({"LOAD_GLOBAL", "STORE_GLOBAL"})
    for _ in range(3):
        assert bytecode.instructions(code) == _dis(code)
        assert bytecode.argvals(code, wanted) == _dis(code, wanted)
        assert bytecode.argvals(code, bytecode.GLOBAL_WRITES) == _dis(code, bytecode.GLOBAL_WRITES)
    assert reads == [code]


def test_each_answer_is_a_new_list(monkeypatch):
    code = compile("a = b + c", "<t>", "exec")
    first = bytecode.instructions(code)
    first.clear()
    assert bytecode.instructions(code) == _dis(code)


def test_another_code_object_is_read_on_its_own(monkeypatch):
    reads = _counting(monkeypatch)
    one = compile("x = ONE", "<t>", "exec")
    two = compile("x = TWO", "<t>", "exec")
    assert bytecode.argvals(one, bytecode.NAME_LOADS) == ["ONE"]
    assert bytecode.argvals(two, bytecode.NAME_LOADS) == ["TWO"]
    assert reads == [one, two]


def test_a_code_object_that_took_a_dead_ones_id_is_read_again():
    # Dropped and made again until one takes a dead one's id (CPython
    # reuses freed memory quickly), or fifty times: either way, each is
    # answered by its own reading. A code object holds no cycle, so
    # ``del`` frees it at once: no collection, which takes seconds each
    # in a worker with a large heap.
    for _ in range(50):
        old = compile("x = OLD", "<t>", "exec")
        assert bytecode.argvals(old, bytecode.NAME_LOADS) == ["OLD"]
        kept = id(old)
        del old
        new = compile("x = NEW", "<t>", "exec")
        assert bytecode.argvals(new, bytecode.NAME_LOADS) == ["NEW"]
        assert bytecode.instructions(new) == _dis(new)
        if id(new) == kept:
            break


def test_a_reading_kept_for_another_object_under_its_id_is_not_served():
    other = compile("x = OTHER", "<t>", "exec")
    code = compile("x = MINE", "<t>", "exec")
    bytecode._SCANS[id(code)] = (weakref.ref(other), tuple(bytecode.instructions(other)))
    assert bytecode.argvals(code, bytecode.NAME_LOADS) == ["MINE"]

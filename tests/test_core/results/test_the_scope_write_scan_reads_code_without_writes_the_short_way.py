"""The check of what a call's code rebinds (`scope_writes`) reads a scope
that writes no global and no cell from its opcode bytes alone, and finds
exactly what reading every instruction with ``dis`` finds.

A cached library function runs a hundred helpers or more, and the check
read each one's instructions through ``dis.get_instructions`` in every new
process before its first call returned. Most write no global and no cell:
all the check takes from them is which names they read, whether they reach
a name by a string, and which attributes they set. Those are read in one
loop over the bytes (`bytecode.instructions`), and the full reading is kept
for scopes that do write.
"""

from __future__ import annotations

import ast
import collections
import dis
import email.message
import importlib
import json
import logging
import textwrap
import types

import pytest

import cash
from cash.decorator import scope_writes

_SOURCE = textwrap.dedent(
    """
    import sys
    COUNT = 0
    CACHE = None
    LOG = []

    def counter():
        global COUNT
        COUNT = COUNT + 1
        return 1

    def reader():
        return COUNT * 2

    def lazy():
        global CACHE
        if CACHE is None:
            CACHE = {"a": 1}
        return CACHE["a"]

    def by_name(name, value):
        setattr(sys.modules[__name__], name, value)

    def dynamic():
        return globals()["COUNT"]

    def nested_write():
        def inner():
            global COUNT
            COUNT = 5
        return [inner for _ in range(1)]

    def gen_reads():
        return list(x + COUNT for x in range(3))

    def closure():
        n = 0
        def bump():
            nonlocal n
            n += 1
            return n
        return bump

    def attr_store(obj):
        obj.CACHE = 1
        del obj.other

    def waived():
        global COUNT
        COUNT = 3  # @cash:assume-safe

    class Holder:
        def method(self):
            return self.value + COUNT

        @classmethod
        def build(cls):
            return super().__init_subclass__()
    """
)


def _module(tmp_path, monkeypatch) -> types.ModuleType:
    (tmp_path / "scanned_mod.py").write_text(_SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    return importlib.import_module("scanned_mod")


def _codes(*modules: types.ModuleType) -> list[types.CodeType]:
    found: dict[int, types.CodeType] = {}
    for module in modules:
        for value in vars(module).values():
            members = list(vars(value).values()) if isinstance(value, type) else [value]
            for member in members:
                code = getattr(getattr(member, "__func__", member), "__code__", None)
                if isinstance(code, types.CodeType):
                    found.setdefault(id(code), code)
    return list(found.values())


def _scans(codes: list[types.CodeType]) -> list:
    out = []
    for code in codes:
        try:
            out.append(scope_writes._scan(code))
        except Exception as e:  # compared as it fails: the long way must fail alike
            out.append(type(e).__name__)
    return out


@pytest.mark.parametrize("which", ["scanned", "library"])
def test_the_short_way_finds_what_dis_finds(tmp_path, monkeypatch, which):
    if which == "scanned":
        modules = [_module(tmp_path, monkeypatch)]
    else:
        modules = [ast, collections, dis, email.message, json, logging, textwrap, cash, scope_writes]
    codes = _codes(*modules)
    assert len(codes) > 10
    short = _scans(codes)
    # Every scope the long way: no byte is taken as one that writes nothing.
    monkeypatch.setattr(scope_writes, "_WRITE_BYTES", frozenset(range(256)))
    long = _scans(codes)
    assert short == long
    if which == "scanned":
        # A positive control: the scopes that write were read the long way and
        # the ones that do not, the short way, and both kinds are here.
        by_name = dict(zip((c.co_name for c in codes), short, strict=True))
        assert by_name["counter"].writes and not by_name["reader"].writes
        assert by_name["reader"].reads >= {"COUNT"}
        assert by_name["dynamic"].dynamic and by_name["by_name"].rebinds_by_name
        assert by_name["lazy"].lazy
        assert by_name["nested_write"].writes, "a write in a nested scope is found"
        assert by_name["gen_reads"].reads >= {"COUNT"}


def test_what_a_call_rebinds_is_unchanged(tmp_path, monkeypatch):
    mod = _module(tmp_path, monkeypatch)
    cases = [
        [mod.reader],
        [mod.counter, mod.reader],
        [mod.nested_write, mod.reader],
        [mod.lazy],
        [mod.lazy, mod.by_name],
        [mod.lazy, mod.dynamic],
        [mod.waived, mod.reader],
        [mod.closure, mod.gen_reads, mod.attr_store, mod.Holder.method],
    ]
    short = [(scope_writes.unwaived_writes(fs), [x[1:] for x in scope_writes.lazy_loads(fs)]) for fs in cases]
    monkeypatch.setattr(scope_writes, "_MEMO", {})
    monkeypatch.setattr(scope_writes, "_WRITE_BYTES", frozenset(range(256)))
    long = [(scope_writes.unwaived_writes(fs), [x[1:] for x in scope_writes.lazy_loads(fs)]) for fs in cases]
    assert short == long
    assert short[0] == ([], [])
    assert short[1][0] and short[2][0], short
    assert short[3][1] and not short[4][1] and not short[5][1], short

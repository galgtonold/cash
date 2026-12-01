"""Cash resolving its settings again leaves the world a watch proves still.

Each resolution of where "here" is re-exports it to the environment for
pool workers (``_CASH_PARENT_LAUNCH``), and ``os.environ`` is part of the
world a class watch proves still (`class_memo`). Written again with the same
answer, it moved that world. While no default instance exists, the settings
are resolved afresh each time they are asked for, and a class's scan asks
for them (where the scan store is): the scan moved its own world, and the
first watch of a class gave none. Which test ran before decided whether a
default instance existed, so the first watch of a class failed in some
orders of the suite and not in others.
"""

from __future__ import annotations

import importlib
import os
import sys
import textwrap
import uuid

import pytest

from cash import _active, _location
from cash._native import cwatch
from cash.decorator import class_memo, hit_memo

pytestmark = [
    pytest.mark.core,
    pytest.mark.skipif(not class_memo.ENABLED, reason="the class memo needs the C extension's world watch"),
]

_MODULE = """
TABLE = [1, 2, 3]


class First:
    def run(self, x):
        # {name}
        return x + TABLE[0]
"""


@pytest.fixture
def mod(tmp_path, monkeypatch):
    # A new name each run: a text no scan of this or an earlier process
    # parsed, or kept in the scan store.
    name = f"settings_scan_mod_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(_MODULE.format(name=name)), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    yield module
    sys.modules.pop(name, None)


@pytest.fixture
def resolutions(monkeypatch):
    """No default instance, so each ask resolves the settings afresh; the
    process's parse budget spent, so a scan looks a signature's names up
    in the scan store, which asks where the cache is; and how many times
    "here" was resolved. The environment's mapping is watched, as it is
    once any scan of the process walked to ``os.environ`` (a global bound
    to it), which an earlier test's may have done."""
    cwatch.world_watch_dict(os.environ._data, False)
    monkeypatch.setattr(_active, "_default", None)
    monkeypatch.setattr(hit_memo, "_PARSED_BUDGET", [0])
    calls = []
    real = _location._own_project_anchor

    def counting():
        calls.append(1)
        return real()

    monkeypatch.setattr(_location, "_own_project_anchor", counting)
    _location.project_anchor()
    del calls[:]
    return calls


def test_a_class_scanned_while_the_settings_are_resolved_afresh_is_watched(mod, resolutions):
    proof = class_memo.proof_for(mod.First, "digest")
    assert resolutions, "control: the scan resolved no settings"
    assert proof is not None, "the scan's own settings moved the world it watched"


def test_resolving_the_same_answer_again_moves_no_world(resolutions):
    epoch = cwatch.world_epoch()
    _location.project_anchor()
    assert resolutions, "control: nothing was resolved"
    assert cwatch.world_epoch() == epoch


def test_a_changed_answer_is_still_handed_on(monkeypatch, resolutions):
    monkeypatch.setenv(_location.LAUNCH_ENV, "{}")
    _location.project_anchor()
    assert os.environ[_location.LAUNCH_ENV] != "{}"

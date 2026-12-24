"""A statement's trace is kept in its own cache's folder, never in a shared one.

The trace of what a stored statement ran is checked before its entry is
served, and a miss checks the trace of the last store under its key. The
folder for the traces was asked of the backend as ``backend.local_dir()``,
but ``local_dir`` is a property: the call raised, and every notebook on the
machine kept its traces in one ``<tempdir>/shadow/traces.jsonl``. A trace any
other process stored there under the same key -- the same statement in
another notebook, another Python, a kernel with other library settings --
decided whether this cache's entry was served. Measured: the same commit's
restart/test_a_bare_fit_hits_after_a_restart.py failed 6 of 9 while other
test runs were writing that file, and passed 9 of 9 once it had been
deleted; a trace planted there under the data cell's key gave its outputs
other lineages, so every key built on them changed.
"""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from cash.backends import FileBackend, InMemoryBackend
from cash.backends.tiered_backend import TieredBackend
from cash.notebook import shadow


@pytest.fixture
def a_shadow():
    made = shadow.Shadow()
    if not made.ok:
        pytest.skip(made.reason)
    return made


def test_the_traces_go_to_the_cache_folder(a_shadow, tmp_path):
    backend = TieredBackend([InMemoryBackend(), FileBackend(cache_dir=str(tmp_path / ".cash"))])
    a_shadow.attach({"__name__": "__main__"}, {}, backend)
    assert a_shadow.dir == os.path.join(str(tmp_path / ".cash"), "shadow")


def test_a_cache_with_no_folder_keeps_them_in_memory(a_shadow, tmp_path, monkeypatch):
    # A trace another process left in the shared temp dir under some key.
    shared = tmp_path / "tmp"
    (shared / "shadow").mkdir(parents=True)
    (shared / "shadow" / "traces.jsonl").write_text(
        json.dumps({"k": "stmt:k", "g": "stmt:g:0", "kind": "stmt", "code": "x = 1", "items": [], "disk": True}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tempfile, "tempdir", str(shared))
    monkeypatch.setenv("CASH_CACHE_DIR", str(shared))

    a_shadow.attach({"__name__": "__main__"}, {}, TieredBackend([InMemoryBackend()]))

    assert a_shadow.dir is None
    assert a_shadow.changed_since_traced("stmt:k") is False
    assert "stmt:k" not in a_shadow.traces


def test_the_trace_files_are_cash_s_own():
    """So ``cash clear`` removes the folder with the cache rather than
    refusing it as the user's, and a statement's reads see no file of its own."""
    from cash.backends.cache_dir import is_cash_file

    assert is_cash_file("shadow/traces.jsonl")
    assert is_cash_file("shadow/log.jsonl")
    assert not is_cash_file("shadow/notes.txt")

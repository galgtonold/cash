"""A removed entry stays removed while another process rewrites its pack.

A rewrite takes each entry it moves aside for a moment and puts it back. An
entry removed in that moment was not there to remove, and came back with its
old value. A removal now waits for the rewrites under way and looks again.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time

import pytest

np = pytest.importorskip("numpy")

from cash.backends import chunk_store
from cash.backends.file_backend import FileBackend
from tests._scripts import child_env

ROWS = 200_000  # 1.6 MB per float64 column: each one a chunk

# Evicts "first", and stops with another entry aside until the test says go.
PAUSED_REWRITE = """
import os, time
from cash.backends import chunk_store
from cash.backends.file_backend import FileBackend

real = chunk_store._link_if_absent

def link_if_absent(src, dst):
    if not os.path.exists({aside!r}):
        open({aside!r}, "w").close()
        while not os.path.exists({go!r}):
            time.sleep(0.01)
    return real(src, dst)

chunk_store._link_if_absent = link_if_absent
FileBackend({cache!r}, flush_interval=0).delete("first")
"""


def _store_all(cache):
    rng = np.random.default_rng(1)
    shared = [rng.random(ROWS) for _ in range(2)]
    backend = FileBackend(str(cache), flush_interval=0)
    values = {"first": [*shared, *[rng.random(ROWS) for _ in range(3)]], "second": [*shared, np.ones(ROWS)]}
    for key, value in values.items():
        backend.set(key, value, {"execution_time": 1.0})
        backend._writes.wait_all()


def test_an_entry_removed_while_it_is_aside_does_not_come_back(tmp_path):
    cache, aside, go = tmp_path / "cache", tmp_path / "aside", tmp_path / "go"
    _store_all(cache)
    other = FileBackend(str(cache), flush_interval=0)
    assert other.get("second") != (None, None)
    script = PAUSED_REWRITE.format(cache=str(cache), aside=str(aside), go=str(go))
    proc = subprocess.Popen([sys.executable, "-c", textwrap.dedent(script)], cwd=tmp_path, env=child_env(tmp_path))
    try:
        end = time.monotonic() + 60
        while not aside.exists():
            assert proc.poll() is None and time.monotonic() < end, "the rewrite never took the entry aside"
            time.sleep(0.01)
        assert not os.path.exists(other._get_path("second"))
        threading.Timer(0.3, go.touch).start()
        other.delete("second")
        assert proc.wait(timeout=60) == 0
    finally:
        go.touch()
        if proc.poll() is None:
            proc.kill()
    assert FileBackend(str(cache), flush_interval=0).get("second") == (None, None)


def test_a_removal_waits_for_a_claim_but_not_for_one_a_crash_left(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    _store_all(cache)
    backend = FileBackend(str(cache), flush_interval=0)
    claim = cache / "chunks" / "gone.pack.claim"
    claim.touch()
    waits = []

    def sleep(_seconds):
        waits.append(1)
        old = time.time() - 60
        os.utime(claim, (old, old))

    monkeypatch.setattr(chunk_store.time, "sleep", sleep)
    backend.delete("first")
    assert waits == [1]
    backend.delete("second")
    assert waits == [1], "waited for a process long dead"
    assert backend.get("second") == (None, None)


def test_no_rewrite_begins_while_an_entry_is_being_removed(tmp_path, monkeypatch):
    """The rewriter, a second process here a second backend, gives way to a
    removal that has done its waiting, and rewrites again afterwards."""
    cache = tmp_path / "cache"
    _store_all(cache)
    remover, rewriter = (FileBackend(str(cache), flush_interval=0) for _ in range(2))
    rewritten = []
    monkeypatch.setattr(rewriter.chunks, "_rewrite", lambda name, *rest: rewritten.append(name) or 0)
    rewriter.chunks.ensure_index()
    packs = [p.name for p in (cache / "chunks").iterdir()]
    # What its removal of "first" does, the pack then mostly dead.
    rewriter.chunks.release(rewriter._stem("first"), None)
    assert len(rewritten) == 1, "the pack was not worth a rewrite"
    with remover.chunks.no_rewrites():
        rewriter.chunks._compact(packs)
        assert len(rewritten) == 1
    rewriter.chunks._compact(packs)
    assert len(rewritten) == 2
    assert not list((cache / "chunks").glob("*.claim"))

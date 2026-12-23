"""``cash.untracked()`` leaves the files a block reads out of the call's inputs.

A setup ran its helper inside the block so a game's config, which the game
rewrites at every start, would not rerun every call. The block's code is
still in the key, and a process setting it changes still runs the call
uncached: only files are left out.
"""

from __future__ import annotations

import logging
import warnings

import pytest

import cash
from cash import Cash

pytestmark = [pytest.mark.core]


def test_a_file_read_in_the_block_changing_reruns_nothing(tmp_path):
    config = tmp_path / "config.ini"
    config.write_text("v=0\n", encoding="utf-8")
    c = Cash(cache_dir=str(tmp_path / "cache"))
    runs = []

    @c.cache
    def setup(n):
        runs.append(n)
        with cash.untracked():
            size = len(config.read_text(encoding="utf-8"))
        return n * 2, size

    assert setup(3) == (6, 4)
    config.write_text("v=1, and longer\n", encoding="utf-8")
    assert setup(3) == (6, 4)  # served: the config is no input
    assert runs == [3]


def test_a_process_setting_changed_in_the_block_still_runs_uncached(tmp_path):
    c = Cash(cache_dir=str(tmp_path / "cache"))
    runs = []
    log = logging.getLogger("test-untracked-block")

    @c.cache
    def setup(n):
        runs.append(n)
        with cash.untracked():
            log.setLevel(5)
        return n * 2

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            setup(3)
            setup(3)
    finally:
        log.setLevel(logging.NOTSET)
    assert runs == [3, 3]
    assert caught, "the uncached call said nothing"

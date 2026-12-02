"""Which globals a function changes is kept across processes with its text
(`text_store`), unless a ``# @cash:assume-safe`` comment may waive one of
them: on its own lines, the line above its ``def`` or the two after its
last line. Such a function is worked out every time. Pinned here by
whether the store is asked, wherever the comment is, and for a function
that starts on its file's first line.
"""

from __future__ import annotations

import importlib
import sys
import textwrap
import uuid

import pytest

from cash.analysis import text_store
from cash.decorator.global_reads import GlobalReads

pytestmark = pytest.mark.core


def _asked(tmp_path, monkeypatch, source: str) -> bool:
    name = f"waiver_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(source).lstrip("\n"), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    monkeypatch.setitem(sys.modules, name, module)
    kinds: list[str] = []
    kept = text_store.kept

    def spy(kind, *args, **kwargs):
        kinds.append(kind)
        return kept(kind, *args, **kwargs)

    monkeypatch.setattr(text_store, "kept", spy)
    names = GlobalReads().read_global_data_names(module.f)
    assert "REG" not in names  # changed by f in every case: not folded as data
    return "mutated-globals" in kinds


BODY = """
REG = []


def other():
    return 1
{above}
def f():
    REG.append(1){own}
    return len(REG)
{after}

def far():
    return 2
{far}
"""


@pytest.mark.parametrize(
    ("above", "own", "after", "far", "asked"),
    [
        ("", "", "", "", True),
        ("# @cash:assume-safe", "", "", "", False),
        ("", "  # @cash:assume-safe", "", "", False),
        ("", "", "# @cash:assume-safe", "", False),
        ("", "", "", "# @cash:assume-safe", True),
    ],
)
def test_the_store_is_asked_only_with_no_waiver_near(tmp_path, monkeypatch, above, own, after, far, asked):
    source = BODY.format(above=above, own=own, after=after, far=far)
    assert _asked(tmp_path, monkeypatch, source) is asked


@pytest.mark.parametrize(("own", "asked"), [("", True), ("  # @cash:assume-safe", False)])
def test_a_function_on_the_first_line_of_its_file(tmp_path, monkeypatch, own, asked):
    source = f"def f():\n    REG.append(1){own}\n    return len(REG)\n\n\nREG = []\n"
    assert _asked(tmp_path, monkeypatch, source) is asked

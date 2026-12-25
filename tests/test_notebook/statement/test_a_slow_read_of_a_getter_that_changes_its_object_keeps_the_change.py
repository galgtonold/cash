"""A statement that reads an attribute through a getter of the user's
that changes its object is not served without the change.

``lazy = Lazy([1])``, ``s4 = {lazy.total}`` with ``total`` a
``functools.cached_property``, ``lazy.items.append(6)``, ``n6 =
[lazy.total]``: plain Python stores the first total on the object and
gives ``[10]`` on every Run All. A read slower than the store floor was
stored with ``s4`` alone; on the second Run All it was served, ``lazy``
(made again above it) never got its total, and ``n6`` came out ``[16]``.
On an idle machine a quick property hid it under the floor; a loaded one
(or a slow property) showed it. The same for a ``property`` whose getter
sets ``self.n``. Reading the attribute runs code of the user's handed
the object, so the object is watched around the statement as an
argument of such a call is (`getter_read_bases`), and the change is kept.
"""

from __future__ import annotations

import ast
import types

import pytest

from cash.analysis import namespace_effects
from tests._cell_driver import run_cash_cell
from tests.conftest import ABOVE_PERSISTENCE_FLOOR_S as F

LAZY = (
    "import functools, time\n"
    "class Lazy:\n"
    "    def __init__(self, items):\n"
    "        self.items = items\n"
    "        self.n = 0\n"
    "    @functools.cached_property\n"
    "    def total(self):\n"
    f"        time.sleep({F})\n"
    "        return sum(self.items) + 9\n"
    "    @property\n"
    "    def bump(self):\n"
    f"        time.sleep({F})\n"
    "        self.n += 1\n"
    "        return self.n\n"
    "lazy = Lazy([1])"
)

CASES = {
    "a cached_property, its result kept": ("s4 = {lazy.total}", "n6 = [lazy.total]"),
    "a cached_property, printed": ("print({lazy.total})", "n6 = [lazy.total]"),
    "a property setting its object": ("s4 = {lazy.bump}", "n6 = [lazy.n]"),
}


def _plain(cells: list[str]):
    ns: dict = {}
    for cell in cells:
        exec(compile(cell, "<cell>", "exec"), ns)
    return ns["n6"]


@pytest.mark.parametrize("case", sorted(CASES))
def test_every_run_all_gives_what_plain_python_gives(cash_magics, mock_shell, case):
    read, after = CASES[case]
    cells = [LAZY, read, "lazy.items.append(6)", after]
    expected = _plain(cells)
    for _ in range(3):
        for cell in cells:
            run_cash_cell(cash_magics, cell, cells=cells)
        assert mock_shell.user_ns["n6"] == expected


class _Own:
    def __init__(self):
        self.x = 1

    @property
    def p(self):
        return self.x

    def m(self):
        return self.x


def _names(code: str, ns: dict) -> frozenset[str]:
    return namespace_effects.getter_read_bases(ast.parse(code), ns)


def test_only_a_read_through_a_getter_of_the_users_is_watched():
    ns = {"o": _Own(), "s": types.SimpleNamespace(x=1), "c": complex(1, 2)}
    assert _names("y = o.p", ns) == {"o"}
    assert "o" in namespace_effects.call_arguments(ast.parse("y = o.p"), ns)
    # A plain attribute, a method, a library's or a builtin's getter: no.
    assert not _names("y = o.x", ns)
    assert not _names("y = o.m", ns)
    assert not _names("y = s.x", ns)
    assert not _names("y = c.real", ns)
    # A class's attribute read on the class is no instance's getter.
    assert not _names("y = K.p", {"K": _Own})
    # The body of a loop belongs to the loop.
    assert not _names("for i in r:\n    y = o.p", {**ns, "r": range(2)})

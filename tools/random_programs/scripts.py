"""Random scripts around ``@cash.cache``, run once per process.

A script is a `Program` whose cells are its blocks, joined into ``main.py``,
and whose every "all" step is a new process: one with cash and one where
``cash.cache`` does nothing. Between processes a block or a file is edited.
The two must print the same. A script has no other right answer: a plain
process starts from nothing each time.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import os
import random
import re
import signal
import subprocess
import sys
import textwrap
import types
from multiprocessing.connection import Pipe
from typing import Any

from tools.random_programs.judge import BrokenProgram, Difference, folder, write_file
from tools.random_programs.program import Program, apply

__all__ = ["ScriptJudge", "draw_script"]

TIMEOUT = 60

_MEMO = "@functools.lru_cache"
_NO_MEMO = "@(lambda f: setattr(f, 'cache_clear', lambda: None) or f)"

#: ``show`` prints a call's result and its arguments afterwards, both with
#: what ``repr`` leaves out: a type, a dtype, what is one object. Not whether
#: a result is one of the arguments, nor an array's strides: a hit gives a
#: copy, which cash says (CACHE-RESULT-SHARED).
PRELUDE = """
import cash, copy, dataclasses, datetime, decimal, enum, functools, os, random
import numpy as np
import pandas as pd
import lib
def say(v, seen=None):
    seen = {} if seen is None else seen
    if isinstance(v, (list, dict, set, np.ndarray, pd.DataFrame)) or dataclasses.is_dataclass(v):
        if id(v) in seen:
            return f"<same as {seen[id(v)]}>"
        seen[id(v)] = len(seen)
    if isinstance(v, (list, tuple, set)):
        return type(v).__name__ + "(" + ", ".join(say(i, seen) for i in v) + ")"
    if isinstance(v, dict):
        return type(v).__name__ + "{" + ", ".join(say(k, seen) + ": " + say(i, seen) for k, i in v.items()) + "}"
    if isinstance(v, np.ndarray):
        return f"array({v.tolist()}, {v.dtype}, {v.shape})"
    if isinstance(v, pd.DataFrame):
        return f"df({v.to_dict('split')}, {list(map(str, v.dtypes))}, {v.index.name}, {v.attrs})"
    if dataclasses.is_dataclass(v):
        return type(v).__name__ + say(vars(v), seen)
    return f"{type(v).__name__}:{v!r}"
def show(label, f, *a, **k):
    try:
        r = f(*a, **k)
    except Exception as e:
        r = e
    print(label, say(r), say(a), say(k))
    return r
""".strip()

LIB = """
FACTOR = {i}
CONFIG = {{"k": {j}, "deep": {{"n": {k}}}}}
def scale(x):
    return x * FACTOR
def deep(x):
    return x + CONFIG["deep"]["n"]
class Shop:
    rate = {j}
    def price(self, x):
        return x * self.rate
""".strip()

#: name -> (source, calls). Every ``f`` in them becomes the function's own
#: name; {i} {j} {k} are small numbers; {g} is a helper or global drawn from
#: `SHARED`, whose own calls and changes come with it.
FUNCTIONS: dict[str, tuple[str, list[str]]] = {
    "plain": (
        "@cash.cache\ndef F(x, y={i}):\n    return [x * {j} + y]",
        ["{num}", "{num}, {num}", "{num}, y={num}", "y={num}, x={num}"],
    ),
    "typed": ("@cash.cache\ndef F(x):\n    return type(x).__name__, x, str(x)", ["{odd}"]),
    "typed_in": (
        "@cash.cache\ndef F(x):\n    return [type(i).__name__ for i in x], repr(x)",
        ["[{odd}]", "({odd}, 1)", "{{1: {odd}}}.values()"],
    ),
    "kwargs": (
        "@cash.cache\ndef F(*a, **k):\n    return a, list(k.items())",
        ["a=1, b=2", "b=2, a=1", "1, a=1", "(1,), a=1", "{num}, b={num}"],
    ),
    "order": (
        "@cash.cache\ndef F(d):\n    return list(d)",
        ['{{"a": 1, "b": 2}}', '{{"b": 2, "a": 1}}', "{{8, 0}}", "{{0, 8}}", "[8, 0]", "(8, 0)"],
    ),
    "same": ("@cash.cache\ndef F(x):\n    return x", ["{lst}", "{nested}", "{arr}", "{df}"]),
    "twice": ("@cash.cache\ndef F(x):\n    return [x, x, list(x)]", ["{lst}", "{nested}"]),
    "alias_args": (
        "@cash.cache\ndef F(x, y):\n    x = [*x]\n    return x is y, [y, y]",
        ["{lst}, {lst}", "*[{lst}] * 2"],
    ),
    "same_args": ("@cash.cache\ndef F(x, y):\n    x.append({i})\n    return len(y)", ["{lst}, {lst}", "*[{lst}] * 2"]),
    "mutates": ("@cash.cache\ndef F(x):\n    x.append({i})\n    return len(x)", ["{lst}", "KEEP"]),
    "mutates_deep": ("@cash.cache\ndef F(x):\n    x[0].append({i})\n    return sum(x[0])", ["{nested}"]),
    "mutates_array": ("@cash.cache\ndef F(a):\n    a[0] = {i}\n    return a.sum()", ["{arr}", "ARR", "ARR[::-1]"]),
    "mutates_df": ("@cash.cache\ndef F(df):\n    df['z'] = {i}\n    return df.shape", ["{df}", "FRAME"]),
    "layout": (
        "@cash.cache\ndef F(a):\n    return a.flags.f_contiguous, a.ravel(order='K').tolist(), a.dtype.str",
        [
            "{arr2}",
            "{arr2}.T",
            "{arr2}.copy(order='F')",
            "{arr2}[::-1]",
            "{arr2}.astype('>i8')",
            "{arr2}.astype(float)",
        ],
    ),
    "array_view": ("@cash.cache\ndef F(a):\n    return a[::-1]", ["{arr}", "ARR"]),
    "frame": (
        "@cash.cache\ndef F(df):\n    return df.index.name, dict(df.attrs), df.sum(numeric_only=True).to_dict(), list(df.columns)",
        ["{df}", "{df}.rename_axis('i')", "{df}[['b', 'a']]", "{df}.astype(float)", "tagged({df}, {num})"],
    ),
    "raises": ("@cash.cache\ndef F(x):\n    if x % 2:\n        raise ValueError(x + {i})\n    return x", ["{num}"]),
    "recursive": ("@cash.cache\ndef F(n):\n    return {i} if n <= 0 else F(n - 1) + {j}", ["{num}"]),
    "default_list": ("@cash.cache\ndef F(x, acc=[]):\n    acc.append(x)\n    return list(acc)", ["{num}"]),
    "generator": ("@cash.cache\ndef F(n):\n    return list(x * {i} for x in range(n))", ["{num}"]),
    "yields": (
        "@cash.cache\ndef Fg(n):\n    for x in range(n):\n        yield x * {i}\ndef F(n):\n    return list(Fg(n))",
        ["{num}"],
    ),
    "file": (
        "@cash.cache\ndef F(k):\n    with open('data.txt') as fh:\n        return sum(map(int, fh)) + k",
        ["{num}"],
    ),
    "file_name": (
        "@cash.cache\ndef F(name):\n    return open(name).read() if os.path.exists(name) else None",
        ['"data.txt"', '"more.txt"'],
    ),
    "listdir": ("@cash.cache\ndef F(d):\n    return sorted(n for n in os.listdir(d) if n.endswith('.txt'))", ['"."']),
    "environ": ("@cash.cache\ndef F(x):\n    return os.environ.get('RP_X', '-') + str(x)", ["{num}"]),
    "seeded": (
        "@cash.cache\ndef F(n):\n    r = random.Random(n + {i})\n    return [r.randrange(99) for _ in range(3)]",
        ["{num}"],
    ),
    "rng_arg": ("@cash.cache\ndef F(r):\n    return int(r.integers(0, 99))", ["RNG", "np.random.default_rng({num})"]),
    "callable": (
        "@cash.cache\ndef F(g, x):\n    return g(x)",
        [
            "lambda v: v + {num}, {num}",
            "functools.partial(add, {num}), {num}",
            "add1, {num}",
            "lib.scale, {num}",
            "lib.Shop().price, {num}",
            "outer({num}), {num}",
        ],
    ),
    "closure": (
        "def F0(n):\n    @cash.cache\n    def inner(x):\n        return x + n * {i}\n    return inner\ndef F(n, x):\n    return F0(n)(x)",
        ["{num}, {num}"],
    ),
    "method": (
        "class CF:\n    unit = {i}\n    def __init__(self, n):\n        self.n = n\n    @cash.cache\n    def total(self, x):\n        return x * self.n + self.unit\n    def bump(self):\n        self.n += 1\nOF = CF({j})\ndef F(x):\n    r = OF.total(x)\n    OF.bump()\n    return r",
        ["{num}"],
    ),
    "classmethod": (
        "class CF:\n    unit = {i}\n    @classmethod\n    @cash.cache\n    def of(cls, x):\n        return cls.__name__, cls.unit * x\nclass DF(CF):\n    unit = {j}\ndef F(x):\n    return CF.of(x), DF.of(x)",
        ["{num}"],
    ),
    "point": (
        "@cash.cache\ndef F(p):\n    return p.x * {i} + len(p.tags)",
        ["Point({num})", "Point({num}, [1])", "Sub({num})", "POINT"],
    ),
    "point_type": (
        "@cash.cache\ndef F(p):\n    return type(p).__name__, dataclasses.replace(p, x=p.x + {i})",
        ["Point({num})", "Sub({num})", "POINT"],
    ),
    "enum": ("@cash.cache\ndef F(c):\n    return c.name, c.value, c", ["Colour.RED", "Colour.BLUE", "Colour(1)"]),
    "nonlocal": (
        "def F0():\n    n = {i}\n    @cash.cache\n    def step(x):\n        nonlocal n\n        n += x\n        return n\n    return step\nF = F0()",
        ["{num}"],
    ),
    "global_write": (
        "COUNTF = 0\n@cash.cache\ndef Fc(x):\n    global COUNTF\n    COUNTF += x\n    return x\ndef F(x):\n    return Fc(x), COUNTF",
        ["{num}"],
    ),
    "none": ("@cash.cache\ndef F(x):\n    return None if x > {i} else x", ["{num}", "0"]),
    "text": (
        "@cash.cache\ndef F(x):\n    return len(x), x[:1], type(x).__name__",
        ['"ab"', 'b"ab"', 'bytearray(b"ab")', '["a", "b"]', '("a", "b")', '"a\\u0301b"', '"\\u00e1b"'],
    ),
}

#: What a cached function's body may lean on: (source, expression of x, ways it changes).
SHARED: dict[str, tuple[str, str, list[str]]] = {
    "number": ("RATE = {i}", "RATE", ["RATE = {k}", "RATE = float(RATE)", "RATE += 1"]),
    "list": ("ITEMS = [{i}, {j}]", "sum(ITEMS)", ["ITEMS.append({k})", "ITEMS[0] = {k}", "ITEMS = [{k}]"]),
    "nested": (
        'CONF = {{"a": {{"b": {i}}}, "c": [{j}]}}',
        'CONF["a"]["b"]',
        ['CONF["a"]["b"] = {k}', 'CONF["c"].append({k})', 'CONF = {{"a": {{"b": {k}}}, "c": []}}'],
    ),
    "lib_number": ("", "lib.scale(x)", ["lib.FACTOR = {k}"]),
    "lib_deep": ("", "lib.deep(x)", ['lib.CONFIG["deep"]["n"] = {k}', 'lib.CONFIG["deep"] = {{"n": {k}}}']),
    "lib_class": (
        "SHOP = lib.Shop()",
        "SHOP.price(x)",
        ["SHOP.rate = {k}", "lib.Shop.rate = {k}", "lib.Shop.price = lambda self, x: x - {k}"],
    ),
    "helper": (
        "def aid(x):\n    return x + {i}",
        "aid(x)",
        ["def aid(x):\n    return x - {k}", "aid = lambda x: x * {k}"],
    ),
    "helper_global": ("STEP = {i}\ndef aided(x):\n    return x + STEP", "aided(x)", ["STEP = {k}"]),
    "helper_file": (
        "def lines(x):\n    return len(open('data.txt').read()) + x",
        "lines(x)",
        ["open('data.txt', 'w').write('{k}\\n' * {k})"],
    ),
    "memo": (
        "BASE = {i}\n@functools.lru_cache\ndef memo(x):\n    return x + BASE",
        "memo(x)",
        ["BASE = {k}", "BASE = {k}; memo.cache_clear()"],
    ),
    "memo_file": (
        "@functools.lru_cache\ndef parsed(name):\n    return open(name).read().split()",
        "len(parsed('data.txt')) + x",
        ["open('data.txt', 'w').write('{k}\\n' * {k})"],
    ),
    "table": (
        "TABLE = {{'go': lambda x: x + {i}}}",
        "TABLE['go'](x)",
        ["TABLE['go'] = lambda x: x * {k}", "TABLE['go'] = abs"],
    ),
    "object": (
        "class Settings:\n    level = {i}\nSETTINGS = Settings()",
        "SETTINGS.level",
        ["SETTINGS.level = {k}", "Settings.level = {k}", "SETTINGS = Settings()"],
    ),
    "array": ("WEIGHTS = np.arange({i} + 2)", "int(WEIGHTS.sum())", ["WEIGHTS[0] = {k}", "WEIGHTS = WEIGHTS * 2"]),
    "frame": (
        "TABLEAU = pd.DataFrame({{'a': [1, {i}]}})",
        "int(TABLEAU['a'].sum())",
        ["TABLEAU.loc[0, 'a'] = {k}", "TABLEAU['a'] *= 2"],
    ),
    "environ": ("os.environ['RP_X'] = '{i}'", "int(os.environ['RP_X'])", ["os.environ['RP_X'] = '{k}'"]),
    "cached": ("LEVEL = {i}\n@cash.cache\ndef below(x):\n    return x * LEVEL", "below(x)", ["LEVEL = {k}"]),
    "wrapped": (
        "def twice(f):\n    @functools.wraps(f)\n    def run(x):\n        return f(x) * {i}\n    return run\n@twice\ndef decorated(x):\n    return x + {j}",
        "decorated(x)",
        ["decorated = twice(lambda x: x - {k})"],
    ),
    "getter": (
        "class Lazy:\n    size = {i}\n    @property\n    def now(self):\n        return self.size * 2\nLAZY = Lazy()",
        "LAZY.now",
        ["LAZY.size = {k}", "Lazy.size = {k}"],
    ),
    "by_name": ("NAMED = {i}", "globals()['NAMED']", ["NAMED = {k}"]),
    "by_attr": ("", "getattr(lib, 'FACTOR')", ["lib.FACTOR = {k}"]),
}

COMMON = """
KEEP = [1, 2]
ARR = np.arange(4)
FRAME = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
RNG = np.random.default_rng(5)
def tagged(df, n):
    df.attrs["n"] = n
    return df
def add(a, b):
    return a * 2 + b
def add1(x):
    return x + 1
def outer(n):
    def inner(x):
        return x * n
    return inner
class Colour(enum.Enum):
    RED = 1
    BLUE = 2
@dataclasses.dataclass
class Point:
    x: int
    tags: list = dataclasses.field(default_factory=list)
class Sub(Point):
    pass
POINT = Point(3)
""".strip()

_ODD = ["1", "1.0", "True", "np.int64(1)", "np.float32(1)", "0", "0.0", "-0.0", "float('nan')", "None", "''", "'1'", "b'1'", "1+0j",
        "decimal.Decimal('1.0')", "decimal.Decimal('1.00')", "datetime.date(2020, 1, 1)", "datetime.datetime(2020, 1, 1)",
        "np.str_('1')", "Colour.RED", "(1,)", "[1]", "{1}", "frozenset({1})", "pd.Timestamp('2020-01-01')", "np.bool_(True)", "10**30"]  # fmt: skip
_POOLS = {
    "lst": ["[1, 2]", "[2, 1]", "[1.0, 2]", "[]", "KEEP", "list(KEEP)"],
    "nested": ["[[1], [2]]", "[[1]] * 2", "[KEEP, KEEP]", "[KEEP, list(KEEP)]"],
    "arr": ["np.arange(4)", "np.arange(4.0)", "np.arange(8)[::2]", "np.arange(4, dtype='i4')", "ARR"],
    "arr2": ["np.arange(4).reshape(2, 2)", "np.array([[0, 2], [1, 3]])"],
    "df": [
        "pd.DataFrame({'a': [1, 2], 'b': [3, 4]})",
        "pd.DataFrame({'a': [1, 2], 'b': [3, 4.5]})",
        "FRAME",
        "FRAME.copy()",
    ],
    "odd": _ODD,
}


def _fill(rng: random.Random, template: str) -> str:
    def one(match: re.Match) -> str:
        text = match.group()
        if text in ("{{", "}}"):
            return text[0]
        name = match.group(1)
        return rng.choice(_POOLS[name]) if name in _POOLS else str(rng.randint(1, 5))

    return re.sub(r"\{\{|\}\}|\{(\w+)\}", one, template)


def draw_script(seed: int, without: tuple[str, ...] = ()) -> Program:
    """The script *seed* names, with none of the ingredients in *without*."""
    rng = random.Random(seed)
    blocks = [PRELUDE, COMMON]
    calls: list[str] = []
    changes: list[str] = []
    for number, kind in enumerate(rng.sample([k for k in FUNCTIONS if k not in without], 2)):
        source, arguments = FUNCTIONS[kind]
        name = f"f{number}"
        blocks.append(re.sub(r"F(?=[^A-Za-z]|c\b|g\b)", name, _fill(rng, source)))
        calls += [f'show("{kind}", {name}, {_fill(rng, a)})' for a in rng.choices(arguments, k=4)]
    for number, kind in enumerate(rng.sample([k for k in SHARED if k not in without], 3)):
        source, expression, ways = SHARED[kind]
        name = f"s{number}"
        if source:
            blocks.append(_fill(rng, source))
        blocks.append(f"@cash.cache\ndef {name}(x):\n    return [x, {expression}]")
        calls += [f'show("{kind}", {name}, {rng.randint(1, 3)})' for _ in range(3)]
        changes += [_fill(rng, way) for way in rng.sample(ways, min(2, len(ways)))]
    rng.shuffle(calls)
    lines: list[str] = []
    for index, call in enumerate(calls):
        if changes and rng.random() < 0.3:
            lines.append(changes.pop())
        # What a caller does to a result must not reach the next one. Not for
        # "same": there the caller's list is the argument, which a hit copies.
        if rng.random() < 0.2 and '"same"' not in call:
            lines.append(f"r = {call}\nif isinstance(r, list): r.append({index})")
            lines.append(call)
        else:
            lines.append(call)
        if rng.random() < 0.25:
            lines.append(rng.choice(calls[: index + 1]))
    cells = [(f"b{i}", b) for i, b in enumerate(blocks + lines)]
    files = {"lib.py": _fill(rng, LIB), "data.txt": "1\n2\n"}
    program = Program(cells, files, [["all"]], seed)
    current, now = list(cells), dict(files)
    for _ in range(rng.randint(1, 3)):
        roll = rng.random()
        step: list[Any] | None = None
        if roll < 0.55:
            step = _edited(rng, [c for c in current[2:]])
        elif roll < 0.75:
            step = ["file", "data.txt", "".join(f"{rng.randint(1, 5)}\n" for _ in range(rng.randint(1, 4)))]
        elif roll < 0.9:
            step = ["file", "lib.py", re.sub(r"\d", lambda _: str(rng.randint(1, 5)), now["lib.py"])]
        if step:
            apply(step, current, now)
            program.steps.append(step)
        program.steps.append(["all"])
    return program


def _edited(rng: random.Random, blocks: list[tuple[str, str]]) -> list[Any] | None:
    """An edit of one number in one block."""
    places = [
        (i, s, m)
        for i, s in blocks
        for m in re.finditer(r"(?<![\w.'(\[])\d+(?![\w.'])", s)
        if "reshape" not in s and "ITEMS[" not in s
    ]
    if not places:
        return None
    cell, source, match = rng.choice(places)
    return ["edit", cell, source[: match.start()] + str(rng.randint(1, 5)) + source[match.end() :]]


def _script(cells: list[tuple[str, str]]) -> str:
    return "\n".join(source for _, source in cells) + "\n"


class ScriptJudge:
    """Runs a script's processes with cash and without. *real* starts a new
    interpreter for each, as a user does, where the default forks one that
    has done its imports."""

    def __init__(self, root: str, real: bool = False) -> None:
        self.root, self.real = root, real

    def _run(self, work: str, with_cash: bool) -> tuple[list[str], tuple[str, ...]]:
        out, err = (_spawned if self.real else _forked)(work, with_cash)
        if "Traceback" in err and "SystemExit" not in err:
            raise BrokenProgram(err[-800:])
        codes = tuple(sorted(set(re.findall(r"\b[A-Z]{3,}(?:-[A-Z]+)+\b", err))))
        return re.sub(r"0x[0-9a-fA-F]{6,}", "0x", out).splitlines(), codes

    def _play(self, program: Program, with_cash: bool) -> list[tuple[list[str], tuple[str, ...]]]:
        shown = []
        cells, files = list(program.cells), dict(program.files)
        with folder(self.root, files) as work:
            for step in program.steps:
                if step[0] == "all":
                    write_file(work, "main.py", _script(cells))
                    shown.append(self._run(work, with_cash))
                else:
                    apply(step, cells, files)
                    if step[0] == "file":
                        write_file(work, step[1], step[2])
        return shown

    def check(self, program: Program) -> list[Difference]:
        """The first line in which each process with cash prints something else.
        NEWER where all it prints instead is what the script prints without
        its own ``lru_cache``: a hit skipped the call that would have filled
        the memo, which later served plain Python an older value."""
        ran = [n for n, step in enumerate(program.steps) if step[0] == "all"]
        plain = self._play(program, False)
        try:
            cash = self._play(program, True)
        except BrokenProgram as exc:
            return [Difference("DIED", ran[0], "", "process", str(exc), "", "", ())]
        fresh = plain
        if any(mine != right for (right, _), (mine, _) in zip(plain, cash)):
            bare = [(cell, source.replace(_MEMO, _NO_MEMO)) for cell, source in program.cells]
            steps = [[*step[:-1], step[-1].replace(_MEMO, _NO_MEMO)] for step in program.steps]
            fresh = self._play(Program(bare, program.files, steps, program.seed), False)
        found = []
        for step, (right, _), (newer, _), (mine, codes) in zip(ran, plain, fresh, cash):
            newest = None
            for number, (a, b, c) in enumerate(itertools.zip_longest(mine, right, newer, fillvalue="<nothing>")):
                if a != b:
                    difference = Difference(
                        "NEWER" if a == c else "WRONG", step, b.split(" ")[0], f"line {number + 1}", a, b, b, codes
                    )
                    if a != c:
                        found.append(difference)
                        break
                    newest = newest or difference
            else:
                found += [newest] if newest else []
        return found


def _stub() -> types.ModuleType:
    module: Any = types.ModuleType("cash")
    module.cache = lambda function=None, **_: function if function is not None else (lambda f: f)
    module.pure = lambda function: function
    return module


def _environment(work: str) -> dict[str, str]:
    kept = {k: v for k, v in os.environ.items() if not k.startswith(("CASH_", "RP_"))}
    return {
        **kept,
        "CASH_CACHE_DIR": os.path.join(work, ".cash"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }


def _spawned(work: str, with_cash: bool) -> tuple[str, str]:
    if not with_cash:
        stub = os.path.join(work, "cash.py")
        write_file(
            work,
            "cash.py",
            "def cache(function=None, **_):\n    return function if function is not None else (lambda f: f)\n",
        )
    done = subprocess.run(
        [sys.executable, "main.py"], cwd=work, env=_environment(work), capture_output=True, text=True, timeout=TIMEOUT
    )
    if not with_cash:
        os.remove(stub)
    return done.stdout, done.stderr


def _forked(work: str, with_cash: bool) -> tuple[str, str]:
    ours, theirs = Pipe()
    pid = os.fork()
    if pid == 0:
        try:
            theirs.send(_main(work, with_cash))
        except BaseException as exc:
            with contextlib.suppress(Exception):
                theirs.send(("", f"Traceback {exc!r}"))
        finally:
            os._exit(0)
    theirs.close()
    try:
        return ours.recv() if ours.poll(TIMEOUT) else ("", "Traceback: timed out")
    except EOFError:
        return "", "Traceback: died"
    finally:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        ours.close()


def _main(work: str, with_cash: bool) -> tuple[str, str]:
    """``python main.py`` in *work*, in this process."""
    import atexit
    import traceback

    os.chdir(work)
    os.environ.clear()
    os.environ.update(_environment(work))
    sys.path[0:0] = [work]
    sys.argv = ["main.py"]
    sys.dont_write_bytecode = True
    if not with_cash:
        for name in [n for n in sys.modules if n.split(".")[0] == "cash"]:
            del sys.modules[name]
        sys.modules["cash"] = _stub()
    module = types.ModuleType("__main__")
    path = module.__file__ = os.path.join(work, "main.py")
    sys.modules["__main__"] = module
    out, err = io.StringIO(), io.StringIO()
    sys.stdout, sys.stderr = out, err
    try:
        with open(path, encoding="utf-8") as handle:
            exec(compile(handle.read(), path, "exec"), module.__dict__)
    except BaseException:
        traceback.print_exc()
    atexit._run_exitfuncs()
    return out.getvalue(), textwrap.shorten(err.getvalue(), 200_000)

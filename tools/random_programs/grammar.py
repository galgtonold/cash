"""Draws a random notebook and a random session on it.

The notebooks are small and dense: a handful of helpers that each keep or
read state in one way real code does (a global, a memo, a closure, a
module, a file, a class), and cells that combine them on a few shared
values. Nothing here is unseeded or reads a clock, so plain Python has one
right answer.
"""

from __future__ import annotations

import random
import re

from tools.random_programs.program import Program

__all__ = ["draw"]

INT, LIST, DICT, NESTED, SET, ARRAY, FRAME, BOX, TEXT, ROWS = (
    "int", "list", "dict", "nested", "set", "array", "frame", "box", "text", "rows",
)  # fmt: skip

LIB = """\
FACTOR = {a}
CONFIG = {{"k": {b}, "seen": []}}
def scale(x):
    return x * FACTOR
def note(x):
    CONFIG["seen"].append(x)
    return len(CONFIG["seen"])
def combine(x, y):
    return scale(x) + y + CONFIG["k"]
"""

#: Helpers: a name, the source, and how a call of it is written:
#: ``(result type, expression, needs)`` with ``{int}``, ``{list}`` ... filled
#: by an expression of that type. ``None`` as the type makes it a statement.
HELPERS: list[tuple[str, str, list[tuple[str | None, str]]]] = [
    ("pure", "def pure(x, y={a}):\n    return x * {b} + y", [(INT, "pure({int})"), (INT, "pure({int}, y={int})")]),
    ("uses_pure", "def twice(x):\n    return pure(x) + pure(x + {a})", [(INT, "twice({int})")]),
    ("reads_global", "K = {a}\ndef with_k(x):\n    return x + K", [(INT, "with_k({int})"), (None, "K = {int}")]),
    ("reads_config", "CFG = {{'rate': {a}, 'tags': [{b}]}}\ndef rated(x):\n    return x * CFG['rate'] + len(CFG['tags'])",
     [(INT, "rated({int})"), (None, "CFG['rate'] = {int}"), (None, "CFG['tags'].append({int})")]),
    ("logs", "LOG = []\ndef logged(x):\n    LOG.append(x)\n    return x + {a}",
     [(INT, "logged({int})"), (INT, "len(LOG)"), (INT, "sum(LOG)"), (None, "LOG.clear()")]),
    ("counts", "calls = 0\ndef counted(x):\n    global calls\n    calls += 1\n    return x + calls * {a}",
     [(INT, "counted({int})"), (INT, "calls")]),
    ("memo", "@functools.lru_cache(maxsize=None)\ndef memo(x):\n    return x * {a} + 1", [(INT, "memo({int})")]),
    ("memo_global", "BASE = {a}\n@functools.lru_cache(maxsize={b})\ndef memo_base(x):\n    return x + BASE",
     [(INT, "memo_base({int})"), (None, "BASE = {int}"), (None, "memo_base.cache_clear()")]),
    ("memo_list", "@functools.cache\ndef memo_list(n):\n    return [n, n + {a}]",
     [(LIST, "memo_list({int})"), (INT, "memo_list({int})[0]"), (None, "memo_list({small}).append({int})")]),
    ("dict_memo", "SEEN = {{}}\ndef remembered(x):\n    if x not in SEEN:\n        SEEN[x] = x * {a} + len(SEEN)\n    return SEEN[x]",
     [(INT, "remembered({int})"), (INT, "len(SEEN)")]),
    ("closure", "def make_counter(start):\n    n = start\n    def step(by={a}):\n        nonlocal n\n        n += by\n        return n\n    return step\ncounter = make_counter({b})",
     [(INT, "counter()"), (INT, "counter({small})"), (None, "counter = make_counter({int})")]),
    ("captures", "def adder(items):\n    return lambda x: x + sum(items)\nadd_shared = adder({list})",
     [(INT, "add_shared({int})"), (None, "add_shared = adder({list})")]),
    ("default_arg", "def keep(x, acc=[]):\n    acc.append(x)\n    return len(acc) * {a}", [(INT, "keep({int})")]),
    ("mutates", "def push(items, x):\n    items.append(x)\n    return items",
     [(LIST, "push({list}, {int})"), (None, "push({list}, {int})"), (LIST, "push(list({list}), {int})")]),
    ("sorts", "def ordered(items):\n    items.sort()\n    return items[-1] if items else {a}", [(INT, "ordered({list})")]),
    ("updates", "def put(d, k, v):\n    d[k] = v\n    return len(d)", [(INT, "put({dict}, 'k{small}', {int})")]),
    ("nested_change", "def grow(rows):\n    for row in rows:\n        row.append({a})\n    return sum(map(len, rows))",
     [(INT, "grow({nested})")]),
    ("registry", "KEPT = []\ndef keep_ref(items):\n    KEPT.append(items)\n    return len(KEPT)\ndef kept_total():\n    return sum(sum(k) for k in KEPT)",
     [(INT, "keep_ref({list})"), (INT, "kept_total()")]),
    ("generator", "def upto(n):\n    for i in range(n % 5):\n        yield i * {a}",
     [(LIST, "list(upto({int}))"), (INT, "sum(upto({int}))")]),
    ("cached", "@cash.cache\ndef deco(x):\n    return pure(x) + {a}", [(INT, "deco({int})")]),
    ("cached_global", "RATE = {a}\n@cash.cache\ndef priced(items):\n    return sum(items) * RATE",
     [(INT, "priced({list})"), (None, "RATE = {int}")]),
    ("cached_list", "@cash.cache\ndef spread(n):\n    return [n + i for i in range({a} % 4 + 1)]", [(LIST, "spread({int})")]),
    ("cached_mutates", "@cash.cache\ndef drain(items):\n    items.append(len(items))\n    return sum(items)", [(INT, "drain({list})")]),
    ("box", "class Box:\n    made = 0\n    def __init__(self, n):\n        self.n = n\n        self.items = [n]\n    def add(self, x):\n        self.items.append(x)\n        self.n += {a}\n        return self\n    def total(self):\n        return self.n + sum(self.items)\n    def __repr__(self):\n        return f'Box({{self.n}}, {{self.items}})'",
     [(BOX, "Box({int})"), (BOX, "Box({int})"), (INT, "{box}.total()"), (None, "{box}.add({int})"), (BOX, "{box}.add({int})"),
      (LIST, "{box}.items"), (None, "{box}.n = {int}"), (None, "{box}.items = {list}"), (None, "{box}.items.append({int})"),
      (None, "Box.made += 1"), (INT, "Box.made + {box}.n")]),
    ("subclass", "class Tall(Box):\n    def total(self):\n        return super().total() * {a}", [(BOX, "Tall({int})")]),
    ("cached_method", "class Shop:\n    def __init__(self, rate):\n        self.rate = rate\n    @cash.cache\n    def price(self, x):\n        return x * self.rate + {a}\nshop = Shop({b})",
     [(INT, "shop.price({int})"), (None, "shop.rate = {int}"), (None, "shop = Shop({int})")]),
    ("prop", "class Lazy:\n    def __init__(self, items):\n        self.items = items\n    @functools.cached_property\n    def total(self):\n        return sum(self.items) + {a}\nlazy = Lazy({list})",
     [(INT, "lazy.total"), (None, "lazy.items.append({int})"), (None, "lazy = Lazy({list})")]),
    ("lib", "import lib",
     [(INT, "lib.scale({int})"), (INT, "lib.combine({int}, {int})"), (INT, "lib.note({int})"), (None, "lib.FACTOR = {int}"),
      (None, "lib.CONFIG['k'] = {int}"), (INT, "len(lib.CONFIG['seen'])")]),
    ("lib_from", "from lib import scale, CONFIG", [(INT, "scale({int})"), (INT, "CONFIG['k'] + {int}"), (None, "CONFIG['k'] = {int}")]),
    ("reads_file", "def load(name):\n    with open(name) as fh:\n        return [int(line) for line in fh if line.strip()]",
     [(LIST, "load('data.txt')"), (INT, "sum(load('data.txt'))")]),
    ("memo_file", "@functools.lru_cache(maxsize=4)\ndef parsed(name):\n    return tuple(int(line) for line in open(name) if line.strip())\n@cash.cache\ndef file_total(k):\n    return sum(parsed('data.txt')) + k",
     [(INT, "sum(parsed('data.txt'))"), (INT, "file_total({small})")]),
    ("writes_file", "def save(items):\n    with open('out.txt', 'w') as fh:\n        fh.write('\\n'.join(map(str, items)))\n    return len(items)\nsave([{a}])",
     [(INT, "save({list})"), (INT, "len(open('out.txt').read())"), (TEXT, "open('out.txt').read()")]),
    ("environ", "os.environ['RP_MODE'] = '{a}'\ndef mode():\n    return int(os.environ['RP_MODE'])",
     [(INT, "mode() + {int}"), (None, "os.environ['RP_MODE'] = str({int})")]),
    ("rng", "rng = np.random.default_rng({a})",
     [(INT, "int(rng.integers(100))"), (ARRAY, "rng.integers(0, 50, 4)"), (None, "rng = np.random.default_rng({small})")]),
    ("rng_global", "random.seed({a})\ndef roll():\n    return random.randrange(100)",
     [(INT, "roll()"), (INT, "random.randrange(50)"), (None, "random.seed({small})")]),
    ("iterator", "stream = iter(range({a}, {a} + 40))", [(INT, "next(stream)"), (LIST, "[next(stream), next(stream)]")]),
    ("dispatch", "OPS = {{'inc': lambda x: x + {a}, 'dbl': lambda x: x * 2}}\ndef apply_op(name, x):\n    return OPS[name](x)",
     [(INT, "apply_op('inc', {int})"), (INT, "apply_op('dbl', {int})"), (None, "OPS['inc'] = lambda x: x - {small}")]),
    ("recursive", "def walk(n):\n    return {a} if n <= 0 else n + walk(n - 3)", [(INT, "walk({int} % 20)")]),
    ("partial", "def mix(a, b):\n    return a * 3 + b\nmix_a = functools.partial(mix, {a})",
     [(INT, "mix_a({int})"), (None, "mix_a = functools.partial(mix, {int})")]),
    ("raises", "def picky(x):\n    if x % 3 == 0:\n        raise ValueError(x)\n    return x + {a}\ndef tried(x):\n    try:\n        return picky(x)\n    except ValueError:\n        return -1",
     [(INT, "tried({int})")]),
    ("prints", "def loud(x):\n    print('loud', x)\n    return x + {a}", [(INT, "loud({int})")]),
    ("bound", "bag = [{a}]\nput_in = bag.append", [(None, "put_in({int})"), (INT, "len(bag)"), (LIST, "bag")]),
    ("dataclass", "@dataclasses.dataclass\nclass Point:\n    x: int\n    tags: list = dataclasses.field(default_factory=list)\npoint = Point({a})",
     [(INT, "point.x + len(point.tags)"), (None, "point.x = {int}"), (None, "point.tags.append({int})"), (None, "point = dataclasses.replace(point, x={int})")]),
]  # fmt: skip

#: Helpers another helper's source calls.
NEEDS = {"uses_pure": "pure", "cached": "pure", "subclass": "box"}

#: Expressions that need no helper, by type.
PLAIN: dict[str, list[str]] = {
    INT: ["{small}", "{int} + {int}", "len({list})", "sum({list})", "len({dict})", "sum({dict}.values())", "int({array}.sum())",
          "len({set})", "max({list}, default=0)", "sum(map(sum, {nested}))", "int({frame}['a'].sum())", "len({text})",
          "sum(r['v'] for r in {rows})", "{dict}.get('k1', 0)", "int({array}[0])"],
    LIST: ["[{int}, {int}]", "list({list})", "[v * 2 for v in {list}]", "{list}", "{list} + [{int}]", "sorted({list})",
           "{list}[:2]", "{nested}[0]", "list({dict}.values())", "{array}.tolist()", "[r['v'] for r in {rows}]", "sorted({set})"],
    DICT: ["{{'k1': {int}, 'k2': {int}}}", "dict({dict})", "{dict}", "{{**{dict}, 'k3': {int}}}", "{{k: v + 1 for k, v in {dict}.items()}}"],
    NESTED: ["[{list}, {list}]", "[[{int}], [{int}]]", "[{list}, {list}]", "copy.deepcopy({nested})", "list({nested})", "[[{int}]] * 2"],
    SET: ["set({list})", "{{{int}, {int}}}", "{set} | {{{int}}}"],
    ARRAY: ["np.arange({small})", "np.array([{int}, {int}, {int}])", "({array} * 2)", "{array}[1:]", "{array}.copy()", "{array}[::-1]", "{array}"],
    FRAME: ["pd.DataFrame({{'a': [{int}, {int}, {int}], 'b': [1, 2, 3]}})", "{frame}.assign(c={int})", "{frame}[{frame}['a'] > {small}]",
            "{frame}.copy()", "{frame}.sort_values('a')", "{frame}"],
    TEXT: ["str({int})", "{text} + 'x'", "'-'.join(map(str, {list}))", "repr({dict})"],
    ROWS: ["[{{'v': {int}}}, {{'v': {int}}}]", "[dict(r) for r in {rows}]", "list({rows})", "[r for r in {rows} if r['v'] > {small}]"],
}  # fmt: skip

#: Statements that change a value in place or steer the run.
STATEMENTS: list[str] = [
    "{list}.append({int})", "{list}.extend({list}[:2])", "{list}[:] = [{int}]", "{list}.insert(0, {int})", "{list}.reverse()",
    "if {list}:\n    {list}[0] = {int}", "{dict}['k{small}'] = {int}", "{dict}.update(k1={int})", "{dict}.pop('k1', None)",
    "{dict}.setdefault('k9', {int})", "{nested}[0].append({int})", "{nested}.append({list})", "{nested}[-1] = {list}",
    "{set}.add({int})", "{array}[0] = {int}", "{array} += 1", "np.add({array}, 1, out={array})", "{frame}.loc[0, 'a'] = {int}",
    "{frame}['b'] = {frame}['a'] * {small}", "{frame}.drop(columns=['b'], errors='ignore', inplace=True)", "{rows}[0]['v'] = {int}",
    "for r in {rows}:\n    r['v'] += {small}", "for row in {nested}:\n    row.append(len(row))",
    "for i in range({small}):\n    {list}.append(i * {int})", "for v in {list}[:3]:\n    {dict}[f'k{{v}}'] = v",
    "for i, v in enumerate({list}[:3]):\n    if v % 2:\n        continue\n    {list}[i] = v + 1",
    "while len({list}) > 4:\n    {list}.pop()", "if {int} % 2:\n    {list}.append(1)\nelse:\n    {dict}['odd'] = 0",
    "try:\n    {list}.append(1 // ({int} % 2))\nexcept ZeroDivisionError:\n    {list}.append(-1)",
    "with contextlib.suppress(KeyError):\n    {dict}['none']\n    {list}.append(9)",
    "{list}.sort()", "del {list}[1:]",
]  # fmt: skip

IMPORTS = (
    "import contextlib, copy, dataclasses, functools, os, random\nimport numpy as np\nimport pandas as pd\nimport cash"
)
_FIELD = re.compile(r"\{\{|\}\}|\{(\w+)\}")


class _Writer:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.variables: dict[str, list[str]] = {}  # type -> names
        self.calls: list[tuple[str | None, str]] = []
        self.count = 0
        self.loops = 0

    def small(self) -> str:
        return str(self.rng.randint(1, 9))

    def fill(self, template: str, depth: int = 0) -> str:
        def one(match: re.Match) -> str:
            if match.group(0) in ("{{", "}}"):
                return match.group(0)[0]
            return self.expression(match.group(1), depth + 1)

        return _FIELD.sub(one, template)

    def expression(self, kind: str, depth: int = 0) -> str:
        """An expression of type *kind*, mostly a variable that exists."""
        if kind in ("small", "a", "b"):
            return self.small()
        names = self.variables.get(kind, [])
        if names and (depth >= 2 or self.rng.random() < (0.7 if depth else 0.1)):
            return self.rng.choice(names[-4:])
        calls = [code for result, code in self.calls if result == kind]
        if calls and depth < 3 and self.rng.random() < (0.55 if depth else 0.7):
            return self.fill(self.rng.choice(calls), depth)
        choices = PLAIN.get(kind)
        if choices is None:  # a box, and no class to make one from
            raise _NoSuchValue(kind)
        if depth >= 2:
            choices = choices[:2] if kind != INT else ["{small}"]
        return self.fill(self.rng.choice(choices), depth)

    def box(self) -> str:
        """A first object, so that a call on one always has one to name."""
        self.variables[BOX] = ["box0"]
        return "box0 = " + self.fill("Box({int})")

    def assignment(self) -> str:
        kinds = [INT] * 5 + [LIST] * 5 + [DICT, NESTED, NESTED, SET, ARRAY, ARRAY, FRAME, TEXT, ROWS]
        kinds += [BOX] * (3 if any(kind == BOX for kind, _ in self.calls) else 0)
        kind = self.rng.choice(kinds)
        names = self.variables.setdefault(kind, [])
        value = self.expression(kind)
        if names and self.rng.random() < 0.25:
            name = self.rng.choice(names)  # rebound
        else:
            self.count += 1
            name = f"{kind[0]}{self.count}"
            names.append(name)
        if kind == INT and self.rng.random() < 0.15 and name in value:
            return f"{name} += {self.expression(INT, 1)}"
        return f"{name} = {value}"

    def statement(self) -> str:
        """A change in place; drawn on names that exist, so it changes one."""
        changes = [code for result, code in self.calls if result is None]
        for _ in range(20):
            template = self.rng.choice(changes if changes and self.rng.random() < 0.5 else STATEMENTS)
            first = _FIELD.search(template)
            kinds = {m.group(1) for m in _FIELD.finditer(template)} - {None, "small", INT}
            if first and all(self.variables.get(kind) for kind in kinds):
                self.loops += 1
                with _only_names(self, kinds):
                    return self.fill(template, 2)
        return self.assignment()

    def show(self) -> str:
        names = [name for kind in self.variables.values() for name in kind]
        chosen = self.rng.sample(names, min(len(names), self.rng.randint(1, 3)))
        shown = [f"{name}.to_dict()" if name in self.variables.get(FRAME, []) else name for name in chosen]
        shown = [f"sorted({name})" if name in self.variables.get(SET, []) else name for name in shown]
        return f"print({', '.join(shown)})"


class _NoSuchValue(Exception):
    pass


class _only_names:
    """Inside, an expression of one of *kinds* is a variable: a change to a
    fresh value would be lost."""

    def __init__(self, writer: _Writer, kinds: set[str]) -> None:
        self.writer, self.kinds = writer, kinds

    def __enter__(self) -> None:
        self.expression = self.writer.expression

        def expression(kind: str, depth: int = 0) -> str:
            if kind in self.kinds:
                return self.writer.rng.choice(self.writer.variables[kind])
            return self.expression(kind, depth)

        self.writer.expression = expression  # type: ignore[method-assign]

    def __exit__(self, *_exc: object) -> None:
        del self.writer.expression


def _change_a_number(rng: random.Random, source: str) -> str | None:
    numbers = [m for m in re.finditer(r"(?<![\w.'])\d+(?![\w.'])", source)]
    if not numbers:
        return None
    at = rng.choice(numbers)
    return source[: at.start()] + str(int(at.group()) + rng.randint(1, 5)) + source[at.end() :]


def draw(seed: int, without: tuple[str, ...] = ()) -> Program:
    """The program of *seed*: always the same one. *without* names helpers
    left out: those of a bug known already, which would hide the next one."""
    rng = random.Random(seed)
    writer = _Writer(rng)
    cells: list[str] = [IMPORTS]
    picked = rng.sample([h for h in HELPERS if h[0] not in without], rng.randint(2, 5))
    for name in [NEEDS.get(name) for name, _s, _c in picked]:
        if name and all(name != other for other, _s, _c in picked):
            picked.insert(0, next(h for h in HELPERS if h[0] == name))
    picked.sort(key=lambda h: h[0] in NEEDS)
    later = [h for h in picked if h[0] not in NEEDS and rng.random() < 0.2]
    cells.append("\n".join([writer.assignment(), writer.assignment()]))

    def define(helper: tuple) -> None:
        cells.append(writer.fill(helper[1], 1))
        if helper[0] == "box":
            cells[-1] += "\n" + writer.box()
        writer.calls += helper[2]

    for helper in picked:
        if helper not in later:
            define(helper)
    body = rng.randint(3, 7)
    for number in range(body):
        if later and number == body // 2:
            for helper in later:
                define(helper)
        lines = []
        for _ in range(rng.randint(1, 3)):
            try:
                lines.append(writer.statement() if rng.random() < 0.4 else writer.assignment())
            except _NoSuchValue:
                continue
        if rng.random() < 0.6:
            lines.append(writer.show())
        if lines:
            cells.append("\n".join(lines))
    if any(writer.variables.values()):
        cells.append(writer.show())
    files = {
        "lib.py": LIB.format(a=writer.small(), b=writer.small()),
        "data.txt": "\n".join(writer.small() for _ in range(3)) + "\n",
    }
    text = "\n".join(cells)
    if "lib" not in text:
        del files["lib.py"]
    if "data.txt" not in text:
        del files["data.txt"]
    program = Program([(f"c{i}", source) for i, source in enumerate(cells)], files, seed=seed)
    program.steps = _session(rng, writer, program)
    return program


def _session(rng: random.Random, writer: _Writer, program: Program) -> list[list]:
    """What the user does: Run All first, and a check from the top at the end."""
    steps: list[list] = [["all"]]
    sources = dict(program.cells)
    order = [cell_id for cell_id, _ in program.cells]
    started = True  # whether the kernel has run anything since it started
    for _ in range(rng.randint(3, 8)):
        kind = rng.choices(["all", "run", "restart", "edit", "undo", "insert", "file"], [3, 5, 3, 4, 1, 1, 1])[0]
        if kind == "all":
            steps.append(["all"])
            started = True
        elif kind == "run":
            steps.append(["run", rng.choice(order[2:] if len(order) > 2 else order)])
        elif kind == "restart" and started:
            steps.append(["restart"])
            started = False
        elif kind == "edit":
            cell_id = rng.choice(order[1:])
            changed = _change_a_number(rng, sources[cell_id])
            if changed:
                sources[cell_id] = changed
                steps.append(["edit", cell_id, changed])
        elif kind == "undo":
            edited = [c for c, source in program.cells if sources[c] != source]
            if edited:
                cell_id = rng.choice(edited)
                sources[cell_id] = dict(program.cells)[cell_id]
                steps.append(["edit", cell_id, sources[cell_id]])
        elif kind == "insert":
            at = rng.randint(max(2, len(order) - 3), len(order))
            try:
                source = writer.statement()
            except _NoSuchValue:
                continue
            cell_id = f"n{len(order)}"
            order.insert(at, cell_id)
            sources[cell_id] = source
            steps.append(["insert", at, cell_id, source])
        elif kind == "file" and "data.txt" in program.files:
            steps.append(["file", "data.txt", "\n".join(writer.small() for _ in range(rng.randint(2, 4))) + "\n"])
    if rng.random() < 0.7:
        steps.append(["restart"])
        if rng.random() < 0.5:
            steps.append(["run", rng.choice(order[2:])])
    steps.append(["all"])
    return steps

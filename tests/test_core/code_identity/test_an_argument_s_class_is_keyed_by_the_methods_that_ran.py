"""The class of an argument is keyed by the methods a call ran, not all of them.

A cached function is handed an object of a class of the user's (an
estimator, a study set), or is a method bound to one. Its key held that
class by all its code and the globals that code reads, folded again in
every fresh process. While the call's body is recorded (``CASH_TRACE`` on,
a plain function) the key holds the class by its surface -- its name, its
bases, what it holds, each method by name and by which function the name
holds -- and by its data, and the trace checks the code of each method
that ran and what it read. The code an instance runs without a call naming
it (an operator, ``len()``, a property) and a class whose instances are
hashed through code of its own (a pickling hook, ``__getattr__``) stay
keyed in full: hashing the argument for the key runs that code before any
trace starts. With the trace off, or when it could not be recorded, the
class is keyed by all its code as before.

Each run is a fresh interpreter over one cache folder; every result is
compared with the same program run without cash.
"""

from __future__ import annotations

import pytest

from tests._scripts import run_python
from tests.test_core.code_identity._edited_project import edited_runs

pytestmark = [pytest.mark.core, pytest.mark.timeout(300)]


MODEL = """
SCALE = 3
TOL = 1


class Base:
    OFFSET = 100

    def from_base(self, x):
        return x + self.OFFSET

    def via_super(self, x):
        return x + 1000

    def base_unused(self, x):
        return x - 1


def area_v1(self, x):
    return x * 7


def area_v2(self, x):
    return x * 7


class Model(Base):
    UNUSED = 1

    def __init__(self, k):
        self.k = k

    def fit(self, x):
        return (
            self.leastsq(x)
            + self.from_base(0)
            + self.via_super(0)
            + self.scaled
            + self.factor()
            + self.halve(20)
            + len(self)
            + self.area(1)
            + max([1, 2, 3], key=self.rank)
            + sum(map(self.triple, [1, 2]))
            + sorted([self, type(self)(0)])[1].k
        )

    def leastsq(self, x):
        return x * self.k * SCALE

    def via_super(self, x):
        return super().via_super(x)

    @property
    def scaled(self):
        return 10000

    @classmethod
    def factor(cls):
        return 100000

    @staticmethod
    def halve(v):
        return v // 2

    def __len__(self):
        return 3

    def __lt__(self, other):
        return self.k < other.k

    area = area_v1

    def rank(self, v):
        return -v

    def triple(self, v):
        return 3 * v

    def shgo(self, x):
        return x - TOL


class Sub(Model):
    def leastsq(self, x):
        return x * self.k * SCALE + 1000000
"""

#: How the cached function gets the object: the main program.
REACH = {
    "argument": """
        @cash.cache
        def fit(model, x):
            return model.fit(x)

        result = fit(Model(2), 2)
    """,
    "subclass argument": """
        @cash.cache
        def fit(model, x):
            return model.fit(x)

        result = fit(Sub(2), 2) - 1000000
    """,
    "bound self": """
        fit = cash.cache(Model(2).fit)
        result = fit(2)
    """,
    "class argument": """
        @cash.cache
        def fit(cls, x):
            return cls(2).fit(x)

        result = fit(Model, 2)
    """,
    "held by self": """
        class Runner:
            def __init__(self):
                self.model = Model(2)

            @cash.cache
            def go(self, x):
                return self.model.fit(x)

        fit = Runner().go
        result = fit(2)
    """,
}

MAIN = """
import os
os.environ["CASH_TRACE"] = "{trace}"
import cash
from model import Model, Sub
{reach}
print(result, {info}["hits"])
"""

#: Edits to code no call runs: served again, as plain Python computes the same.
UNRUN = {
    "uncalled method": ("return x - TOL", "return x - TOL - 5"),
    "uncalled base method": ("return x - 1\n", "return x - 9\n"),
    "constant only an uncalled method reads": ("TOL = 1", "TOL = 7"),
    "unbound function a name no longer holds": (
        "def area_v2(self, x):\n    return x * 7",
        "def area_v2(self, x):\n    return x * 70",
    ),
}

#: Edits to code a call runs, each reached its own way: recomputed.
RUN = {
    "called directly": ("x * self.k * SCALE\n\n    def via", "x * self.k * SCALE * 2\n\n    def via"),
    "via a base class": ("return x + self.OFFSET", "return x + self.OFFSET + 3"),
    "via super()": ("return x + 1000\n", "return x + 2000\n"),
    "via a property": ("return 10000", "return 30000"),
    "via a classmethod": ("return 100000", "return 300000"),
    "via a staticmethod": ("return v // 2", "return v // 4"),
    "via len()": ("return 3\n", "return 4\n"),
    "via sorted()'s comparison": ("return self.k < other.k", "return self.k > other.k"),
    "via a name bound to a function": (
        "def area_v1(self, x):\n    return x * 7",
        "def area_v1(self, x):\n    return x * 70",
    ),
    "via max()'s key": ("return -v", "return v"),
    "via map()": ("return 3 * v", "return 4 * v"),
    "constant a called method reads": ("SCALE = 3", "SCALE = 5"),
    "class attribute a called method reads": ("OFFSET = 100", "OFFSET = 400"),
}

#: Edits to a class's surface: whatever the cache does, the result is plain's.
SURFACE = {
    "add a method": ("    def shgo(self, x):", "    def brute(self, x):\n        return x\n\n    def shgo(self, x):"),
    "add an override that runs": (
        "    def leastsq(self, x):\n        return x * self.k * SCALE\n",
        "    def leastsq(self, x):\n        return x * self.k * SCALE\n\n"
        "    def from_base(self, x):\n        return x + 7\n",
    ),
    "remove an uncalled method": ("    def shgo(self, x):\n        return x - TOL\n", ""),
}

EXPECTED = {
    "argument": "111144",
    "subclass argument": "111144",
    "bound self": "111144",
    "class argument": "111144",
    "held by self": "111144",
}


def _files(reach: str, trace: str = "1", model: str = MODEL, result: str | None = None) -> dict[str, str]:
    info = "fit.cache_info()"
    script = REACH[reach]
    if result is not None:
        script = script.replace("return model.fit(x)", f"return {result}")
    main = MAIN.format(trace=trace, reach=_dedent(script), info=info)
    return {"model.py": model, "main.py": main}


def _dedent(text: str) -> str:
    import textwrap

    return textwrap.dedent(text)


def _value_and_hits(out: str) -> tuple[str, int]:
    value, hits = out.split()
    return value, int(hits)


def _edit(old: str, new: str) -> tuple[str, str, str]:
    return ("model.py", old, new)


@pytest.mark.parametrize("reach", list(REACH))
@pytest.mark.parametrize("edit", list(UNRUN))
def test_an_edit_to_code_no_call_runs_is_served(tmp_path, reach, edit):
    first, after, plain = edited_runs(tmp_path, _files(reach), [_edit(*UNRUN[edit])])
    assert _value_and_hits(first) == (EXPECTED[reach], 0)
    assert _value_and_hits(plain)[0] == EXPECTED[reach]
    assert _value_and_hits(after) == (EXPECTED[reach], 1), f"{edit}: recomputed though no call runs what changed"


@pytest.mark.parametrize("trace", ["1", "0"])
@pytest.mark.parametrize("reach", list(REACH))
@pytest.mark.parametrize("edit", list(RUN))
def test_an_edit_to_code_a_call_runs_recomputes(tmp_path, reach, edit, trace):
    if reach == "subclass argument" and edit == "called directly":
        # The subclass overrides it: its own override is what runs
        # (`test_an_override_is_keyed_by_what_the_subclass_runs`).
        edit_now = ("+ 1000000", "+ 1000003")
    else:
        edit_now = RUN[edit]
    first, after, plain = edited_runs(tmp_path, _files(reach, trace), [_edit(*edit_now)])
    assert _value_and_hits(first) == (EXPECTED[reach], 0)
    assert _value_and_hits(plain)[0] != EXPECTED[reach], edit
    assert _value_and_hits(after) == (_value_and_hits(plain)[0], 0), f"{edit}: served the result from before"


@pytest.mark.parametrize("reach", ["argument", "bound self"])
@pytest.mark.parametrize("edit", list(SURFACE))
def test_an_edit_to_a_class_s_surface_computes_what_plain_python_does(tmp_path, reach, edit):
    first, after, plain = edited_runs(tmp_path, _files(reach), [_edit(*SURFACE[edit])])
    assert _value_and_hits(first) == (EXPECTED[reach], 0)
    assert _value_and_hits(after)[0] == _value_and_hits(plain)[0], edit


#: The edits to code of the class no call runs (a function no name of the
#: class holds is in no key, with the trace or without).
UNRUN_IN_THE_CLASS = [edit for edit in UNRUN if edit != "unbound function a name no longer holds"]


@pytest.mark.parametrize("reach", list(REACH))
@pytest.mark.parametrize("edit", UNRUN_IN_THE_CLASS)
def test_with_the_trace_off_an_edit_to_code_no_call_runs_still_recomputes(tmp_path, reach, edit):
    first, after, plain = edited_runs(tmp_path, _files(reach, trace="0"), [_edit(*UNRUN[edit])])
    assert _value_and_hits(first) == (EXPECTED[reach], 0)
    assert _value_and_hits(after) == (_value_and_hits(plain)[0], 0)


@pytest.mark.parametrize("reach", list(REACH))
def test_unchanged_code_is_served_with_the_trace_on_or_off(tmp_path, reach):
    for trace in ("1", "0"):
        (tmp_path / trace).mkdir()
        first, after, plain = edited_runs(tmp_path / trace, _files(reach, trace), [])
        assert _value_and_hits(first) == (EXPECTED[reach], 0)
        assert _value_and_hits(after) == (EXPECTED[reach], 1)
        assert _value_and_hits(plain)[0] == EXPECTED[reach]


@pytest.mark.parametrize("edit", ["unchanged", "uncalled method", "called directly"])
def test_a_call_whose_trace_cannot_be_built_is_checked_on_all_the_code(tmp_path, edit):
    """A call returning an iterator, whose result is read after its trace
    ended, is stored with a check of the argument's code in full instead:
    an edit anywhere in the class recomputes, as with the trace off."""
    edits = [] if edit == "unchanged" else [_edit(*{**UNRUN, **RUN}[edit])]
    files = _files("argument", result="iter([model.fit(x)])")
    files["main.py"] = files["main.py"].replace("print(result,", "print(list(result)[0],")
    first, after, plain = edited_runs(tmp_path, files, edits)
    assert _value_and_hits(first) == (EXPECTED["argument"], 0)
    expected_hits = 1 if edit == "unchanged" else 0
    assert _value_and_hits(after) == (_value_and_hits(plain)[0], expected_hits)


#: Classes whose instances the key hashes through code of their own: keyed
#: by all their code, so an edit to a method no call runs recomputes too.
HASHED_BY_OWN_CODE = {
    "a pickling hook": "    def __getstate__(self):\n        return dict(self.__dict__)\n",
    "__getattr__": "    def __getattr__(self, name):\n        raise AttributeError(name)\n",
    "a descriptor of the user's": "    held = Held()\n",
}

DESCRIPTOR = """

class Held:
    def __get__(self, obj, owner=None):
        return 1
"""


@pytest.mark.parametrize("hook", list(HASHED_BY_OWN_CODE))
def test_a_class_hashed_through_its_own_code_is_keyed_by_all_of_it(tmp_path, hook):
    model = MODEL.replace("\n\nclass Model(Base):", DESCRIPTOR + "\n\nclass Model(Base):", 1)
    model = model.replace("    UNUSED = 1\n", "    UNUSED = 1\n" + HASHED_BY_OWN_CODE[hook], 1)
    first, after, plain = edited_runs(tmp_path, _files("argument", model=model), [_edit(*UNRUN["uncalled method"])])
    assert _value_and_hits(first) == (EXPECTED["argument"], 0)
    assert _value_and_hits(after) == (EXPECTED["argument"], 0), f"{hook}: served on a key without the class's code"


def test_a_pickling_hook_edit_that_keeps_the_key_bytes_recomputes(tmp_path):
    """The hook decides what the key holds of the instance, and never runs
    in the body: an edit to it that hashes two instances alike must not
    serve one the other's result."""
    hook = "    def __getstate__(self):\n        return {'k': self.k}\n"
    model = MODEL.replace("    UNUSED = 1\n", "    UNUSED = 1\n" + hook, 1)
    edit = _edit("return {'k': self.k}", "return {'k': 2}")
    files = _files("argument", model=model)
    first, after, plain = edited_runs(tmp_path, files, [edit])
    assert _value_and_hits(first) == (EXPECTED["argument"], 0)
    assert _value_and_hits(after) == (EXPECTED["argument"], 0)
    assert _value_and_hits(plain)[0] == EXPECTED["argument"]


def test_a_name_bound_to_another_unchanged_function_recomputes(tmp_path):
    """``area = area_v1`` becomes ``area = area_v2``, a function no call ran
    and whose code was edited: the stored trace checks ``area_v1``, which
    did not change, so the class's surface names which function ``area``
    holds."""
    edits = [
        _edit("def area_v2(self, x):\n    return x * 7", "def area_v2(self, x):\n    return x * 70"),
        _edit("area = area_v1", "area = area_v2"),
    ]
    first, after, plain = edited_runs(tmp_path, _files("argument"), edits)
    assert _value_and_hits(first) == (EXPECTED["argument"], 0)
    assert _value_and_hits(plain)[0] != EXPECTED["argument"]
    assert _value_and_hits(after) == (_value_and_hits(plain)[0], 0)


def test_a_method_its_qualified_name_no_longer_finds_recomputes(tmp_path):
    """A class body binds ``area`` to a function and then defines another
    of the same qualified name: the trace's item for that name checks the
    second, while ``area`` runs the first, which was edited."""
    before = "    area = area_v1\n"
    model = MODEL.replace(
        before,
        "    def other(self, x):\n        return x * 7\n\n    area = other\n\n"
        "    def other(self, x):\n        return x * 7\n",
        1,
    )
    edit = _edit(
        "    def other(self, x):\n        return x * 7\n\n    area",
        "    def other(self, x):\n        return x * 70\n\n    area",
    )
    first, after, plain = edited_runs(tmp_path, _files("argument", model=model), [edit])
    assert _value_and_hits(first) == (EXPECTED["argument"], 0)
    assert _value_and_hits(plain)[0] != EXPECTED["argument"]
    assert _value_and_hits(after) == (_value_and_hits(plain)[0], 0)


def test_an_override_is_keyed_by_what_the_subclass_runs(tmp_path):
    """Handed a ``Sub``, the call runs ``Sub.leastsq``, never the
    ``Model.leastsq`` it overrides: an edit to the overridden method is
    served, and plain Python computes the same."""
    first, after, plain = edited_runs(tmp_path, _files("subclass argument"), [_edit(*RUN["called directly"])])
    assert _value_and_hits(first) == (EXPECTED["subclass argument"], 0)
    assert _value_and_hits(plain)[0] == EXPECTED["subclass argument"]
    assert _value_and_hits(after) == (EXPECTED["subclass argument"], 1)


CACHED_METHOD = """
import cash


class Stage:
    @cash.cache
    def inner(self, x):
        return x * 10

    def unused(self):
        return 0
"""

CACHED_MAIN = """
import cash
from stage import Stage


@cash.cache
def warm(stage):
    return stage.inner(2)


@cash.cache
def fit(stage):
    return stage.inner(2) + 1


if {warm}:
    warm(Stage())
print(fit(Stage()), fit.cache_info()["hits"])
"""


@pytest.mark.parametrize("warm", [False, True], ids=["inner runs", "inner served"])
@pytest.mark.parametrize(
    ("edit", "served"),
    [(("x * 10", "x * 10 + 5"), False), (("return 0", "return 1"), True)],
    ids=["the cached method", "a method no call runs"],
)
def test_a_cached_method_of_the_class_is_keyed_by_its_own_entry(tmp_path, warm, edit, served):
    """A ``@cash.cache`` method of the argument's class: whether the call ran
    it or it was served from its own entry, an edit to it recomputes, and an
    edit to a method no call runs is served."""
    files = {"stage.py": CACHED_METHOD, "main.py": CACHED_MAIN.format(warm=warm)}
    first, after, plain = edited_runs(tmp_path, files, [("stage.py", *edit)])
    assert _value_and_hits(first) == ("21", 0)
    assert _value_and_hits(after) == (_value_and_hits(plain)[0], 1 if served else 0)


WRITTEN = """
class Stage:
    START = 0

    def reset(self):
        Stage.START = 0

    def fit(self, x):
        return x + self.START
"""

WRITTEN_MAIN = """
import cash
from stage import Stage


@cash.cache
def fit(stage, x):
    return stage.fit(x)


print(fit(Stage(), 1), fit.cache_info()["hits"])
"""


def test_a_class_attribute_its_own_code_writes_is_keyed_with_all_its_code(tmp_path):
    """``START`` is written by ``reset`` (state, left out of the class's
    data) and read by ``fit``: what it starts as is in the class body, so an
    edit to it recomputes, though no call runs ``reset``."""
    files = {"stage.py": WRITTEN, "main.py": WRITTEN_MAIN}
    first, after, plain = edited_runs(tmp_path, files, [("stage.py", "START = 0\n\n", "START = 7\n\n")])
    assert _value_and_hits(first) == ("1", 0)
    assert _value_and_hits(plain)[0] == "8"
    assert _value_and_hits(after) == ("8", 0)


SOURCE = """
import os

import cash
from cash import DataSource


class Version(DataSource):
    def get_id(self):
        return "version"

    def state_token(self):
        return os.environ["VERSION"]


@cash.cache(depends_on=[Version()])
def load(x):
    return x


class Stage:
    def loaded(self, x):
        return load(x)
"""

SOURCE_MAIN = """
import cash
from stage import Stage, load


@cash.cache
def fit(stage, x):
    return stage.loaded(x)


if {warm}:
    load(1)
print(fit(Stage(), 1), fit.cache_info()["hits"])
"""


@pytest.mark.parametrize("warm", [False, True], ids=["load runs inside", "load served inside"])
def test_a_source_of_a_cached_callee_the_methods_reach_is_checked(tmp_path, warm):
    """``load``'s ``depends_on=`` source is in its own key, which no code
    item of the caller's trace holds. Whether ``load`` ran inside the call
    or was served there, a new version recomputes the caller."""
    (tmp_path / "stage.py").write_text(SOURCE.lstrip("\n"), encoding="utf-8")
    (tmp_path / "main.py").write_text(SOURCE_MAIN.format(warm=warm).lstrip("\n"), encoding="utf-8")

    def run(version: str) -> tuple[str, int]:
        return _value_and_hits(
            run_python("main.py", cwd=tmp_path, cache_dir=tmp_path / "cache", env={"VERSION": version}).stdout
        )

    assert run("1") == ("1", 0)
    assert run("1") == ("1", 1)
    assert run("2") == ("1", 0), "served though the callee's source moved"

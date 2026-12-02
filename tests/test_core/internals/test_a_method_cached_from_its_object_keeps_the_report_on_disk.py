"""A method cached from the object it is bound to (``cash.cache(est._fit)``,
which a library's ``self._cache(self._fit)`` does on every call) keeps its
purity report on disk, and a fresh process reads it back instead of
walking the method's helpers again.

A bound method is a new object on every read, so no name leads back to
it, and its report was left out of the store: every process walked its
helpers again before its first call returned. It is stored under its
function, as the analyzer's own memo already shares it between every
method bound from that function, and read back only while everything it
was worked out from is the same.

The adversarial half: an edit, between processes, to the method, to a
helper it calls or to a global that helper reads, must be walked again and
give the edited result; and the method bound to an object of a subclass
that overrides what ``self.step()`` calls must be keyed by that override,
with the shared report read back.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from tests._scripts import run_python

_RUNNER = textwrap.dedent(
    """
    import json, sys, warnings
    sys.path.insert(0, sys.argv[1])
    import cash, models
    from cash.analysis import report_store

    # Which roots had their report read back, by the name of the code.
    read_back = []
    load = report_store.load

    def noted(func):
        report = load(func)
        if report is not None:
            read_back.append(getattr(func, "__qualname__", "?") + (" (bound)" if hasattr(func, "__self__") else ""))
        return report

    report_store.load = noted
    kind, how = sys.argv[2], sys.argv[3]
    obj = getattr(models, kind)(2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if how == "bound":
            run = cash.cache(obj.run)
            value, key = run(3), run.explain(3).cache_key
        else:
            run = cash.cache(getattr(models, kind).run)
            value, key = run(obj, 3), run.explain(obj, 3).cache_key
    report_store.flush()
    print(json.dumps({
        "stats": report_store.status(),
        "read_back": read_back,
        "key": key,
        "value": value,
        "warnings": [str(w.message) for w in caught],
    }))
    """
)

_MODELS = """
K = 10


def helper(x):
    return x * K


class Base:
    def __init__(self, scale):
        self.scale = scale

    def step(self, x):
        return x + 1

    def run(self, x):
        return helper(self.step(x)) * self.scale


class Sub(Base):
    def step(self, x):
        return x + 100
"""


#: How the runner names the root read back: the method bound to an object.
_BOUND = "Base.run (bound)"


def _write(code: Path, models: str = _MODELS) -> None:
    code.mkdir(exist_ok=True)
    (code / "models.py").write_text(models, encoding="utf-8")


def _run(code: Path, kind: str = "Base", how: str = "bound", verify: bool = False) -> dict:
    env = {"CASH_ANALYSIS_MEMO_VERIFY": "1" if verify else None}
    out = run_python("-c", _RUNNER, str(code), kind, how, cwd=code, cache_dir=code / ".cash", env=env)
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert not any("StoredReportMismatch" in w or "KEY-HELPERS-UNWALKABLE" in w for w in result["warnings"]), result
    return result


def test_the_next_process_reads_the_report_back(tmp_path):
    code = tmp_path / "code"
    _write(code)
    first = _run(code)
    assert first["value"] == 80
    assert first["read_back"] == [], first
    second = _run(code)
    assert _BOUND in second["read_back"], second
    assert (second["key"], second["value"]) == (first["key"], first["value"])
    checked = _run(code, verify=True)
    assert checked["stats"]["verified"] >= 1, checked["stats"]
    assert (checked["key"], checked["value"]) == (first["key"], first["value"])


def test_an_edit_to_the_method_is_walked_again(tmp_path):
    code = tmp_path / "code"
    _write(code)
    first = _run(code)
    assert _BOUND in _run(code)["read_back"]
    _write(code, _MODELS.replace("* self.scale", "* self.scale + 5"))
    # The stored report holds the old text: walked again, and stored anew.
    edited = _run(code)
    assert edited["value"] == 85 and edited["key"] != first["key"], edited
    assert _BOUND not in edited["read_back"], edited
    checked = _run(code, verify=True)
    assert checked["value"] == 85 and checked["key"] == edited["key"], checked
    assert _BOUND in checked["read_back"], checked


def test_an_edit_to_a_helper_or_the_global_it_reads_is_walked_again(tmp_path):
    code = tmp_path / "code"
    _write(code)
    first = _run(code)
    assert _BOUND in _run(code)["read_back"]
    _write(code, _MODELS.replace("return x * K", "return x * K + 1"))
    helper_edit = _run(code)
    assert helper_edit["value"] == 82 and helper_edit["key"] != first["key"], helper_edit
    assert _BOUND not in helper_edit["read_back"], helper_edit
    assert _run(code, verify=True)["value"] == 82
    _write(code, _MODELS.replace("K = 10", "K = 20"))
    global_edit = _run(code)
    assert global_edit["value"] == 160 and global_edit["key"] != first["key"], global_edit


def test_a_subclass_override_is_keyed_with_the_shared_report_read_back(tmp_path):
    code = tmp_path / "code"
    _write(code)
    base = _run(code, "Base")
    sub = _run(code, "Sub")
    # `Sub().run` is `Base.run`: its report is the one the first process stored.
    assert _BOUND in sub["read_back"], sub
    assert sub["value"] == 2060 and sub["key"] != base["key"], sub
    _write(code, _MODELS.replace("return x + 100", "return x + 200"))
    edited = _run(code, "Sub")
    assert edited["value"] == 4060 and edited["key"] != sub["key"], edited
    assert _run(code, "Base")["key"] == base["key"]


def test_the_function_cached_on_its_own_keeps_its_report_apart(tmp_path):
    code = tmp_path / "code"
    _write(code)
    bound = _run(code, how="bound")
    plain = _run(code, how="function")
    assert plain["value"] == bound["value"] == 80
    # Each is read back as walked from its own root, which verify mode checks.
    for how in ("bound", "function"):
        again = _run(code, how=how, verify=True)
        assert (_BOUND if how == "bound" else "Base.run") in again["read_back"], again
        assert again["stats"]["verified"] >= 1, again["stats"]
        assert again["value"] == 80

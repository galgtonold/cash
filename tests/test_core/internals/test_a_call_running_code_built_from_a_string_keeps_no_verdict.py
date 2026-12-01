"""A call refused for running code compiled from a string that no name
holds keeps no refusal verdict: the next call, which may not build that
code again, is keyed, stored and served.

numba's compiler builds a ``closure`` with ``exec`` in the jitted
function's module, once per compile; later processes load the compiled
code from numba's own cache and never run it. Kept as a verdict, the first
refusal ran NiMARE's ``_fit`` uncached in every later process, for up to
`REPROBE_EVERY` calls. A call that does run such code is still refused.
"""

from __future__ import annotations

import json
import os
import textwrap

from tests._scripts import child_env, run_python

JITLIB = """
_COMPILED = {}


def compiled(func):
    # A library's compiler: code built from a string in the function's own
    # module globals and run once per compile, its result kept.
    if func not in _COMPILED:
        loc = {}
        exec("def closure():\\n    return 2\\n", func.__globals__, loc)
        _COMPILED[func] = loc["closure"]() * func()
    return _COMPILED[func]
"""

LIB = """
import os

import jitlib


def _kernel():
    return 1


class Est:
    def _fit(self, data):
        self.n_ = len(data)
        scale = getattr(self, os.environ.get("SCALE", "_scale"))()
        return len(data) * scale

    def _scale(self):
        return jitlib.compiled(_kernel)
"""

JOB = """
import json, sys, warnings
import cash
import lib

c = cash.Cash(cache_dir=sys.argv[1], register_magic=False)
results, hits = [], []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for i in range(int(sys.argv[2])):
        fit = c.cache(lib.Est()._fit)
        results.append(fit([0, 0, 0]))
        hits.append(fit.cache_info()["hits"])
print(json.dumps({"results": results, "hits": hits}))
"""


def _run(tmp_path, calls):
    site = os.pathsep + str(tmp_path / "site-packages")
    env = {"PYTHONPATH": child_env()["PYTHONPATH"] + site}
    out = run_python("job.py", str(tmp_path / "cache"), str(calls), cwd=tmp_path, env=env)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_call_after_the_one_that_compiled_is_stored(tmp_path):
    (tmp_path / "site-packages").mkdir()
    (tmp_path / "site-packages" / "jitlib.py").write_text(textwrap.dedent(JITLIB), encoding="utf-8")
    (tmp_path / "lib.py").write_text(textwrap.dedent(LIB), encoding="utf-8")
    (tmp_path / "job.py").write_text(textwrap.dedent(JOB), encoding="utf-8")
    first = _run(tmp_path, 3)
    assert first["results"] == [6, 6, 6], first
    # The compiling call is refused; the next is stored, the third served.
    assert first["hits"] == [0, 0, 1], first
    # A new process is served from its first call.
    again = _run(tmp_path, 3)
    assert again["results"] == [6, 6, 6], again
    assert again["hits"] == [1, 1, 1], again

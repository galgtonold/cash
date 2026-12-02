"""A call that changes the instance it is bound to, refused because it ran
module-level code no loaded module holds, keeps no refusal verdict: the
next call, which need not run that code again, is keyed, stored and served.

numba compiles an array expression by running code it built under the
jitted function's file in a namespace of its own, once per compile; later
processes load the compiled code from numba's cache and never run it. What
such code read cannot be known (`argument_sharing.reads_of`), so the call
that compiled is not stored with the attributes it bound. Kept as a verdict,
that refusal ran NiMARE's ``_fit`` uncached in every later process, for up
to `REPROBE_EVERY` calls. A call that runs such code every time is still
refused every time, and a changed argument is still a miss.
"""

from __future__ import annotations

import json
import os
import textwrap

from tests._scripts import child_env, run_python

JITLIB = """
import os

_COMPILED = {}


def compiled(func):
    # A library's compiler: module-level code built under the function's
    # file and run in a namespace of its own, once per compile (every call
    # with RECOMPILE set), its result kept.
    if func not in _COMPILED or os.environ.get("RECOMPILE"):
        namespace = {}
        exec(compile("factor = 2\\n", func.__code__.co_filename, "exec"), namespace)
        _COMPILED[func] = namespace["factor"] * func()
    return _COMPILED[func]
"""

LIB = """
import jitlib


def _kernel():
    return 1


class Est:
    def _fit(self, data):
        self.n_ = len(data)
        return sum(data) * jitlib.compiled(_kernel)
"""

JOB = """
import json, sys, warnings
import cash
import lib

c = cash.Cash(cache_dir=sys.argv[1], register_magic=False)
data = json.loads(sys.argv[3])
results, hits, sizes = [], [], []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for i in range(int(sys.argv[2])):
        est = lib.Est()
        fit = c.cache(est._fit)
        results.append(fit(data))
        sizes.append(est.n_)
        hits.append(fit.cache_info()["hits"])
print(json.dumps({"results": results, "hits": hits, "sizes": sizes}))
"""


def _write(tmp_path):
    (tmp_path / "site-packages").mkdir()
    (tmp_path / "site-packages" / "jitlib.py").write_text(textwrap.dedent(JITLIB), encoding="utf-8")
    (tmp_path / "lib.py").write_text(textwrap.dedent(LIB), encoding="utf-8")
    (tmp_path / "job.py").write_text(textwrap.dedent(JOB), encoding="utf-8")


def _run(tmp_path, calls, data, **env):
    site = os.pathsep + str(tmp_path / "site-packages")
    env = {"PYTHONPATH": child_env()["PYTHONPATH"] + site, **env}
    out = run_python("job.py", str(tmp_path / "cache"), str(calls), json.dumps(data), cwd=tmp_path, env=env)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_call_after_the_one_that_compiled_is_stored(tmp_path):
    _write(tmp_path)
    first = _run(tmp_path, 3, [1, 2, 3])
    assert first["results"] == [12, 12, 12], first
    assert first["sizes"] == [3, 3, 3], first
    # The compiling call is refused; the next is stored, the third served.
    assert first["hits"] == [0, 0, 1], first
    # A new process, which compiles nothing, is served from its first call,
    # with the attribute the call binds on the instance.
    again = _run(tmp_path, 2, [1, 2, 3])
    assert again["results"] == [12, 12], again
    assert again["sizes"] == [3, 3], again
    assert again["hits"] == [1, 1], again


def test_other_data_is_still_a_miss(tmp_path):
    _write(tmp_path)
    _run(tmp_path, 3, [1, 2, 3])
    other = _run(tmp_path, 1, [5, 5])
    assert other == {"results": [20], "hits": [0], "sizes": [2]}, other


def test_a_call_that_compiles_every_time_is_never_served(tmp_path):
    _write(tmp_path)
    first = _run(tmp_path, 3, [1, 2, 3], RECOMPILE="1")
    assert first == {"results": [12, 12, 12], "hits": [0, 0, 0], "sizes": [3, 3, 3]}, first
    again = _run(tmp_path, 2, [1, 2, 3], RECOMPILE="1")
    assert again == {"results": [12, 12], "hits": [0, 0], "sizes": [3, 3]}, again

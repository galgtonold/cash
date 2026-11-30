"""Each key build keeps its own record of the captures it folded.

A global handed to a call is folded into the key provisionally, then hashed
again after the body ran: if the call itself moved it, the name stops being
folded (see ``test_capture_fold_bare_arg``). The names to re-check were kept as
scratch state on the ``Cash`` instance and reset by every key build. Another
key build in between -- a second thread, or a cached call made by a
``dynamic_depends_on`` resolver while the outer key is being built -- replaced
the outer call's record with its own, so the outer call judged the wrong names.
An accumulator was then never seen changing, so it was never reported.
Seen, a list the function reads and changes in place runs it uncached
(``test_a_call_that_changes_a_global_it_reads_in_place_runs_uncached``).
"""

from __future__ import annotations

import linecache
import uuid
import warnings

import cash


def test_a_cached_call_in_a_resolver_does_not_replace_the_outer_record(tmp_path, monkeypatch):
    monkeypatch.setattr("cash.decorator.store.other_thread_alive", lambda *a, **k: False)
    c = cash.Cash(cache_dir=str(tmp_path / "cache"))

    @c.cache
    def lookup():
        return 1

    def resolver():
        lookup()
        return []

    def mutate(x):
        x.append(len(x))
        return len(x)

    ns = {"__name__": "cash_test_ns", "mutate": mutate, "ACC": []}
    src = "def f():\n    return mutate(ACC)\n"
    filename = f"<cash-test-{uuid.uuid4().hex}>"
    linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)
    exec(compile(src, filename, "exec"), ns)
    fn = c.cache(dynamic_depends_on=resolver)(ns["f"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vals = [fn() for _ in range(5)]

    assert vals == [1, 2, 3, 4, 5]
    seen = [str(w.message) for w in caught if "IMPURE-SCOPE-MUTATION" in str(w.message)]
    assert any("'cash_test_ns.ACC'" in m for m in seen), seen

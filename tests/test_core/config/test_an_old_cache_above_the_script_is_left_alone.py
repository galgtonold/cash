"""An older cash's cache found only by looking above the script is neither
used nor cleared.

A script with no project marker above it adopts the first ``.cash`` cash made
in a folder above it. When that cache was written in an older format, opening
it cleared it: a full run of the test suite with its base temp under
``C:\\Temp`` cleared the user's own ``C:\\Temp\\.cash``. Nothing in such a cache
can be read, so adopting it gains nothing and may destroy what another project
or an older cash install still uses. It is left alone and named
(CACHE-FORMAT-OLDER-LEFT). A cache in the current format is still adopted, and
one the user configured, or the project root a marker shows, is still cleared
on a format change.
"""

from __future__ import annotations

import textwrap

from cash.backends.cache_dir import CACHE_FORMAT_VERSION
from tests._scripts import run_python

# The sleep makes the call worth storing on disk, so a second run can show
# where the first one stored it.
_SCRIPT = """
import sys, time
import cash

@cash.cache(assume_safe=True)
def work(n):
    print("RAN", file=sys.stderr, flush=True)
    time.sleep(0.2)
    return n * 2

work(21)
cash.get_config()
print(cash.get_config().cache_dir)
"""

_CODE = "[CACHE-FORMAT-OLDER-LEFT]"
_OLD = CACHE_FORMAT_VERSION - 1
_OLD_ENTRIES = [f"f{_OLD}_{i:064d}.entry" for i in range(4)]


def _cache_above(tmp_path, stamp: int):
    """``outside/.cash`` stamped *stamp* with four entries, and a script in
    ``outside/tools`` with no project marker between them."""
    outside = tmp_path / "outside"
    cache = outside / ".cash"
    cache.mkdir(parents=True)
    (cache / "CACHE_VERSION").write_text(str(stamp), encoding="utf-8")
    for name in _OLD_ENTRIES:
        (cache / name).write_text("old", encoding="utf-8")
    tools = outside / "tools"
    tools.mkdir()
    script = tools / "solo.py"
    script.write_text(textwrap.dedent(_SCRIPT), encoding="utf-8")
    return outside, script


def _snapshot(cache):
    return {p.name: p.read_bytes() for p in sorted(cache.iterdir())}


def _run(script, **kwargs):
    return run_python(script, cwd=script.parent, cache_dir=None, **kwargs)


def test_an_old_cache_above_is_left_as_it_is_and_named_once(tmp_path):
    outside, script = _cache_above(tmp_path, _OLD)
    before = _snapshot(outside / ".cash")

    first = _run(script)
    second = _run(script)

    assert _snapshot(outside / ".cash") == before, "the old cache above the script was changed"
    own = str(script.parent / ".cash")
    assert first.stdout.strip() == second.stdout.strip() == own
    assert "RAN" in first.stderr
    assert "RAN" not in second.stderr, "the second run did not find what the first stored in its own cache"
    # Once, although the run reads its settings three times.
    assert first.stderr.count(_CODE) == 1, first.stderr
    assert str(outside / ".cash") in first.stderr, first.stderr
    told = " ".join(first.stderr.split())
    assert f"(cache format {_OLD}; this cash reads and writes format {CACHE_FORMAT_VERSION})" in told, told
    assert f"so it is left alone, neither used nor cleared, and this run caches in {own} instead." in told, told
    # The script's own cache is now the first one up, so the walk stops there.
    assert _CODE not in second.stderr, second.stderr


def test_a_current_cache_above_is_still_the_scripts(tmp_path):
    outside, script = _cache_above(tmp_path, CACHE_FORMAT_VERSION)
    out = _run(script)
    assert out.stdout.strip() == str(outside / ".cash")
    assert _CODE not in out.stderr


def test_an_old_cache_in_the_project_root_is_still_cleared(tmp_path):
    outside, script = _cache_above(tmp_path, _OLD)
    (outside / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "0"\n', encoding="utf-8")
    out = _run(script)
    assert out.stdout.strip() == str(outside / ".cash")
    assert not any((outside / ".cash" / name).exists() for name in _OLD_ENTRIES)
    assert (outside / ".cash" / "CACHE_VERSION").read_text(encoding="utf-8") == str(CACHE_FORMAT_VERSION)
    assert _CODE not in out.stderr


def test_an_old_cache_named_in_the_environment_is_still_cleared(tmp_path):
    outside, script = _cache_above(tmp_path, _OLD)
    out = _run(script, env={"CASH_CACHE_DIR": str(outside / ".cash")})
    assert out.stdout.strip() == str(outside / ".cash")
    assert not any((outside / ".cash" / name).exists() for name in _OLD_ENTRIES)
    assert _CODE not in out.stderr

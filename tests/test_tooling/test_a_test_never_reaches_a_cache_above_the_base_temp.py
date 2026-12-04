"""A test's scripts never find a cache or a project above the pytest base temp.

A script with no project marker walks up for one, and for a ``.cash`` cash
made, to decide where it caches. With the base temp under ``C:\\Temp``, the
suite's scripts found the user's own ``C:\\Temp\\.cash``, cached there, and
-- written in an older format -- cleared it. The root conftest stops every
such walk at the base temp; these tests put the ceiling inside ``tmp_path``
so the folder "outside" it is one the test owns.
"""

from __future__ import annotations

import os
import textwrap

from cash._location import WALK_CEILING_ENV
from cash.backends.cache_dir import CACHE_FORMAT_VERSION
from tests._scripts import run_python

_SCRIPT = """
import cash

@cash.cache(assume_safe=True)
def work(n):
    return n * 2

work(21)
print(cash.get_config().cache_dir)
"""

_ENTRIES = [f"f{CACHE_FORMAT_VERSION}_{i:064d}.entry" for i in range(4)]


def _outside_and_script(tmp_path):
    """A folder holding a cache in this cash's format, and a script in a
    project-less folder below it, with the ceiling between the two. (An
    older-format cache above a script is passed over in any case.)"""
    outside = tmp_path / "outside"
    cache = outside / ".cash"
    cache.mkdir(parents=True)
    (cache / "CACHE_VERSION").write_text(str(CACHE_FORMAT_VERSION), encoding="utf-8")
    for name in _ENTRIES:
        (cache / name).write_text("old", encoding="utf-8")
    ceiling = outside / "basetemp"
    tools = ceiling / "test0" / "tools"
    tools.mkdir(parents=True)
    script = tools / "solo.py"
    script.write_text(textwrap.dedent(_SCRIPT), encoding="utf-8")
    return outside, ceiling, script


def test_the_conftest_sets_the_ceiling_to_the_base_temp(tmp_path_factory):
    assert os.environ.get(WALK_CEILING_ENV) == str(tmp_path_factory.getbasetemp())


def test_a_script_below_the_ceiling_caches_beside_itself_and_leaves_the_cache_above_alone(tmp_path):
    outside, ceiling, script = _outside_and_script(tmp_path)
    out = run_python(script, cwd=script.parent, cache_dir=None, env={WALK_CEILING_ENV: str(ceiling)})
    assert out.stdout.strip() == str(script.parent / ".cash")
    assert sorted(p.name for p in (outside / ".cash").iterdir()) == sorted(["CACHE_VERSION", *_ENTRIES])


def test_a_project_file_above_the_ceiling_is_not_the_scripts_project(tmp_path):
    outside, ceiling, script = _outside_and_script(tmp_path)
    (outside / "pyproject.toml").write_text('[project]\nname = "outside"\n', encoding="utf-8")
    out = run_python(script, cwd=script.parent, cache_dir=None, env={WALK_CEILING_ENV: str(ceiling)})
    assert out.stdout.strip() == str(script.parent / ".cash")


def test_control_without_the_ceiling_the_cache_above_is_found(tmp_path):
    """The walk the ceiling stops: without it, the script adopts the cache
    above it and stores its result there."""
    outside, _ceiling, script = _outside_and_script(tmp_path)
    out = run_python(script, cwd=script.parent, cache_dir=None, env={WALK_CEILING_ENV: str(tmp_path)})
    assert out.stdout.strip() == str(outside / ".cash")
    assert len(list((outside / ".cash").iterdir())) > len(_ENTRIES) + 1

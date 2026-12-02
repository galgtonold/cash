"""A cached method of an installed package recomputes after a reinstall.

``cash.cache(est._fit)`` with the estimator's package installed (a plain
``pip install``, not editable): ``_fit`` calls ``self._describe()``, which
reads the package's ``__version__``, computed at import from another module
(versioneer's ``_version.py``). The method's code is keyed, but what it reads
was not: the package is the cached function's own, so it was left out of
the installed library versions, and its classes are not the user's code, so
the methods reached through ``self`` or an argument were not folded either.
After a reinstall of another version, a fresh process was served the old
version's result (NiMARE's ``description_`` named the version before).

The own package's installed version and files are keyed for a call whose
``self`` or arguments hold its objects, as a library's are: a reinstall of
other code recomputes, the same files reinstalled hit.
"""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import textwrap

import pytest

from tests._scripts import CASH_SRC, run_python

pytestmark = [pytest.mark.core, pytest.mark.timeout(300)]

JOB = """
import sys
import cash
import pk

which = sys.argv[1]
if which == "bound_self":
    print(cash.cache(pk.Est()._fit)(3))
elif which == "argument":
    print(cash.cache(pk.run)(pk.Est(), 3))
"""

PACKAGE = """
from . import _v

__version__ = _v.get()


class Est:
    def _fit(self, x):
        print("[RUN]", file=__import__("sys").stderr)  # @cash:assume-safe
        return f"{x} {self._describe()}"

    def _describe(self):
        return f"made with pk {__version__}"


def run(est, x):
    return est._fit(x)
"""


def _install(folder, version):
    """What ``pip install`` of *version* leaves: the package and a RECORD
    with each file's hash."""
    shutil.rmtree(folder, ignore_errors=True)
    package = folder / "pk"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(textwrap.dedent(PACKAGE), encoding="utf-8")
    (package / "_v.py").write_text(f"def get():\n    return {version!r}\n", encoding="utf-8")
    info = folder / f"pk-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: pk\nVersion: {version}\n", encoding="utf-8")
    (info / "top_level.txt").write_text("pk\n", encoding="utf-8")
    rows = []
    for f in sorted(package.glob("*.py")):
        data = f.read_bytes()
        h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rows.append(f"pk/{f.name},sha256={h},{len(data)}")
    rows.append(f"pk-{version}.dist-info/RECORD,,")
    (info / "RECORD").write_text("\n".join(rows) + "\n", encoding="utf-8")


@pytest.fixture
def proj(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pyproject.toml").write_text('[project]\nname = "proj"\n', encoding="utf-8")
    (proj / "job.py").write_text(JOB, encoding="utf-8")
    return proj


def _run(proj, folder, which):
    p = run_python("job.py", which, cwd=proj, env={"PYTHONPATH": os.pathsep.join([CASH_SRC, str(folder)])})
    assert p.returncode == 0, p.stderr
    return p.stdout.strip(), "[RUN]" in p.stderr


@pytest.mark.parametrize("which", ["bound_self", "argument"])
def test_a_reinstall_of_another_version_recomputes(proj, tmp_path, which):
    lib = tmp_path / "site"
    _install(lib, "1.0")
    assert _run(proj, lib, which) == ("3 made with pk 1.0", True)
    assert _run(proj, lib, which) == ("3 made with pk 1.0", False), "an unchanged install recomputed"
    _install(lib, "2.0")
    assert _run(proj, lib, which) == ("3 made with pk 2.0", True), "the reinstall served the old version's result"
    assert _run(proj, lib, which) == ("3 made with pk 2.0", False)


def test_the_same_files_reinstalled_keep_the_entry(proj, tmp_path):
    lib = tmp_path / "site"
    _install(lib, "1.0")
    assert _run(proj, lib, "bound_self") == ("3 made with pk 1.0", True)
    _install(lib, "1.0")
    assert _run(proj, lib, "bound_self") == ("3 made with pk 1.0", False), "the same files reinstalled recomputed"

"""An import folder named relatively (``PYTHONPATH=src``) is no read of the
cached call that imports from it.

A read inside the call asks whether the code that made it is the user's
(`read_credit.frame_kind`), which lists the import folders the file may
sit in to find the libraries installed there. Inside the call, that
listing was taken for a read of the call's own, whose classing listed the
folder again, without end: the call ran every time with a warning that
cash failed to record a read. Whether it did depended on whether
anything had listed the folder before the call: a module run from its
bytecode alone, whose source the call's key cannot read beforehand, met
it unlisted.
"""

from __future__ import annotations

import os
import textwrap

import pytest

from tests._scripts import CASH_SRC, run_python

pytestmark = [pytest.mark.core, pytest.mark.timeout(300)]


def test_a_module_compiled_from_a_relative_import_folder_runs_with_its_own_warning(tmp_path):
    import py_compile

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "helpmod.py").write_text("def scale(x):\n    return x * 2\n", encoding="utf-8")
    py_compile.compile(str(tmp_path / "src/helpmod.py"), cfile=str(tmp_path / "helpmod.pyc"), doraise=True)
    (tmp_path / "job.py").write_text(
        textwrap.dedent(
            """
            import sys
            import cash

            @cash.cache
            def total(values):
                print("[RUN]", file=sys.stderr)  # @cash:assume-safe
                from helpmod import scale
                return sum(scale(v) for v in values)

            print(total([1, 2, 3]))
            """
        ),
        encoding="utf-8",
    )
    env = {"PYTHONPATH": os.pathsep.join([CASH_SRC, "src"])}
    first = run_python("job.py", cwd=tmp_path, env=env)
    assert first.stdout.strip() == "12"
    assert "RecursionError" not in first.stderr and "KEY-READ-UNRECORDED" not in first.stderr, first.stderr[-2000:]
    # Bytecode alone has no source to stand for it (`KEY-UNTRACKABLE-DEP`).
    assert "cannot read without running it" in first.stderr, first.stderr[-2000:]

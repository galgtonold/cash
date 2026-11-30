"""Code whose file does not exist and that no loaded module was read from
(a Cython function's ``.pyx``, named relative to where it was built) is
answered "no source file" without ``inspect.getmodule``'s walk.

A code object names no module, so ``inspect.getsourcefile`` asks
``getmodule``, which resolves the file of every loaded module (a
``realpath`` each): 48-72 ms on the first hit of each process reaching
hdbscan's metrics. Its answer is None unless a loaded module's file, or
that file's real path, is the code's file. What must hold: the answers
``inspect`` gives (a module read from a zip archive or through a symbolic
link is still found, and its file named), with no ``getmodule`` call
where none is found.
"""

from __future__ import annotations

import os
import re
import textwrap

from tests._scripts import run_python

SCRIPT = textwrap.dedent(
    """
    import inspect
    import os
    import sys
    import zipfile

    sys.path.insert(0, os.getcwd())
    from cash import source_reading

    calls = []
    real = inspect.getmodule


    def spy(obj, _filename=None):
        if not inspect.ismodule(obj):  # a module is its own answer, looked up at no cost
            calls.append(obj)
        return real(obj, _filename)


    inspect.getmodule = spy


    def code_named(name):
        namespace = {}
        exec(compile("def f():\\n    return 1\\n", name, "exec"), namespace)
        return namespace["f"].__code__


    def lines(code):
        try:
            return source_reading.getsourcelines(code)
        except OSError:
            return "OSError"


    def inspect_lines(code):
        try:
            return inspect.getsourcelines(code)
        except OSError:
            return "OSError"


    def ours(code):
        calls.clear()
        found = source_reading.getsourcefile(code)
        return found, len(calls)


    # A namespace package (``__file__`` None) loaded, as scipy has some.
    os.makedirs("nspkg", exist_ok=True)
    import nspkg  # noqa: F401

    # A module read from a zip archive: its code's file is no file on disk.
    with zipfile.ZipFile("lib.zip", "w") as archive:
        archive.writestr("zipped.py", "def g():\\n    return 2\\n")
    sys.path.insert(0, os.path.abspath("lib.zip"))
    import zipped

    # A module read through a symbolic link whose target is gone since.
    with open("real_target.py", "w") as f:
        f.write("def h():\\n    return 3\\n")
    os.symlink("real_target.py", "linked.py")
    import linked
    os.remove("real_target.py")

    pyx = code_named("pkg/metrics.pyx")
    calls.clear()
    version = source_reading.settled_source_version(pyx)
    print("PYX-KEYED", version, len(calls))
    calls.clear()
    print("PYX-LINES", lines(pyx), len(calls), inspect_lines(pyx))
    print("PYX", ours(pyx), inspect.getsourcefile(pyx))
    from cash.analysis import helper_code

    calls.clear()
    print("PYX-MODULE", helper_code._defining_module(pyx), len(calls), real(pyx))
    print("ZIP-MODULE", helper_code._defining_module(zipped.g.__code__) is zipped)
    stem_alike = code_named("zipped.pyx")
    print("STEM", ours(stem_alike)[0], inspect.getsourcefile(stem_alike))
    zipped_code = zipped.g.__code__
    print("ZIP", ours(zipped_code)[0] == inspect.getsourcefile(zipped_code) == zipped_code.co_filename)
    gone = code_named(os.path.abspath("real_target.py"))
    print("LINK", ours(gone)[0] == inspect.getsourcefile(gone) == gone.co_filename)
    """
)


def test_answers_are_inspect_s_and_a_file_no_module_has_needs_no_walk(tmp_path):
    (tmp_path / "check.py").write_text(SCRIPT, encoding="utf-8")
    out = run_python("check.py", cwd=tmp_path).stdout
    # Windows asks inspect every time (file names there have spellings the
    # proof does not cover), so only the answers are cash's own there.
    walks = r"\d+" if os.name == "nt" else "0"
    assert re.search(rf"PYX-KEYED None {walks}\n", out), out
    assert re.search(rf"PYX-LINES OSError {walks} OSError\n", out), out
    assert re.search(rf"PYX \(None, {walks}\) None\n", out), out
    assert re.search(rf"PYX-MODULE None {walks} None\n", out), out
    assert "ZIP-MODULE True" in out, out
    assert "STEM None None" in out, out
    assert "ZIP True" in out, out
    assert "LINK True" in out, out

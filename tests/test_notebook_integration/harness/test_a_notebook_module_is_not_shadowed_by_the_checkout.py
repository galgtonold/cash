"""A notebook's own module wins over a package of this checkout's root.

A local run puts the checkout on ``PYTHONPATH`` (``<checkout>/src:<checkout>``)
so the kernel loads the cash under test. ``PYTHONPATH`` comes ahead of the
kernel's working directory on ``sys.path``, so a notebook's ``tools.py``
imported as the repository's ``tools/`` package, which has none of its names:
``module 'tools' has no attribute 'stamp'`` in
loops/test_a_loop_drawing_through_a_helper_reruns_what_reads_it.py, on a fresh
kernel and a warm one alike. A user's kernel, and CI's, has no checkout on its
path.
"""

from __future__ import annotations

import os

import pytest

from tests._nbharness.kernels import _CHECKOUT_ROOT, kernel_env

pytestmark = [pytest.mark.integration, pytest.mark.timeout(120)]


def test_the_checkout_root_is_taken_off_the_kernels_path(monkeypatch, tmp_path):
    src = os.path.join(_CHECKOUT_ROOT, "src")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([src, _CHECKOUT_ROOT, str(tmp_path)]))
    assert kernel_env()["PYTHONPATH"] == os.pathsep.join([src, str(tmp_path)])
    monkeypatch.setenv("PYTHONPATH", _CHECKOUT_ROOT + os.sep)
    assert "PYTHONPATH" not in kernel_env()


@pytest.mark.fresh_kernel
def test_a_notebook_tools_module_is_the_one_imported(nb_runner, monkeypatch):
    # The kernel is launched below, so it takes this PYTHONPATH.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([os.path.join(_CHECKOUT_ROOT, "src"), _CHECKOUT_ROOT]))
    (nb_runner.work_dir / "tools.py").write_text("MARK = 'the notebook folder'\n", encoding="utf-8")
    nb_runner.create_notebook(["import tools\nprint('MARK', tools.MARK)"])
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "MARK the notebook folder" in nb_runner.get_output(1), nb_runner.get_raw_output(1)

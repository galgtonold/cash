"""A pytest-timeout alarm that goes off between a test's phases fails that
test; it does not end the worker.

pytest-timeout's timer runs through the whole test protocol, the reports and
the hooks around the phases too. On a macOS CI job a test ran past 30 s, the
alarm went off in the root conftest's cleanup in
``pytest_runtest_logfinish``, the ``Failed`` it raised was an INTERNALERROR,
and the worker and the run ended (exit code 3) with no test failed
(tests/_timeout_phases.py). Each case is run in a pytest of its own, with a
hook that is slow where the alarm should go off, once without the plugin to
show the crash it prevents.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from tests._scripts import run_tied

REPO = Path(__file__).resolve().parents[2]

TEST_FILE = """\
import time

def test_it():
    time.sleep(float(__import__("os").environ["BODY_S"]))
"""

# Slow where the alarm is meant to go off: after the test (the cleanup the
# root conftest did there) or in the call's report, between two phases.
CONFTEST = """\
import os, time

def pytest_runtest_logfinish(nodeid, location):
    if os.environ["SLOW_IN"] == "logfinish":
        time.sleep(1.5)

def pytest_runtest_logreport(report):
    if os.environ["SLOW_IN"] == "call-report" and report.when == "call":
        time.sleep(1.5)
"""

needs_alarm = pytest.mark.skipif(os.name == "nt", reason="the thread method has no alarm to hold")


def _pytest(tmp_path: Path, *, slow_in: str, body_s: float, plugin: bool, workers: int = 0):
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text(CONFTEST, encoding="utf-8")
    (tmp_path / "test_slow.py").write_text(TEST_FILE, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env.update(PYTHONPATH=str(REPO), SLOW_IN=slow_in, BODY_S=str(body_s))
    argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "timeout=1"]
    argv += ["-n", str(workers)] if workers else ["-p", "no:xdist"]
    if plugin:
        argv += ["-p", "tests._timeout_phases"]
    argv += ["--basetemp", str(tmp_path / "bt"), "test_slow.py"]
    return run_tied(argv, timeout=120, cwd=tmp_path, env=env)


@needs_alarm
def test_an_alarm_in_the_cleanup_after_the_test_is_dropped(tmp_path):
    """Every phase ended inside the limit; nothing is left to fail."""
    done = _pytest(tmp_path, slow_in="logfinish", body_s=0.5, plugin=True)

    assert done.returncode == 0, done.stdout + done.stderr
    assert "INTERNALERROR" not in done.stdout + done.stderr
    assert "1 passed" in done.stdout


@needs_alarm
@pytest.mark.parametrize("workers", [0, 1], ids=["in-process", "xdist"])
def test_an_alarm_between_phases_fails_the_test(tmp_path, workers):
    done = _pytest(tmp_path, slow_in="call-report", body_s=0, plugin=True, workers=workers)

    out = done.stdout + done.stderr
    assert done.returncode == 1, out
    assert "INTERNALERROR" not in out
    assert "Timeout (>1.0s) from pytest-timeout" in out
    assert "1 passed, 1 error" in out  # the call passed; its teardown timed out


@needs_alarm
@pytest.mark.parametrize("slow_in", ["logfinish", "call-report"])
def test_control_without_the_plugin_the_alarm_ends_the_run(tmp_path, slow_in):
    done = _pytest(tmp_path, slow_in=slow_in, body_s=0.5 if slow_in == "logfinish" else 0, plugin=False)

    assert done.returncode == 3, done.stdout + done.stderr
    assert "INTERNALERROR" in done.stdout + done.stderr


def test_the_suite_holds_alarms_and_cleans_up_off_the_tests_time(request):
    """The root conftest registers the plugin, and its cleanup after each
    test wraps pytest-timeout's timer instead of running inside it."""
    manager = request.config.pluginmanager
    assert manager.get_plugin("cash-timeout-phases") is not None
    # Called last to first: a later wrapper is the outer one.
    order = [impl.plugin_name for impl in request.config.hook.pytest_runtest_protocol.get_hookimpls()]
    conftest = next(i for i, name in enumerate(order) if Path(name).parts[-2:] == ("tests", "conftest.py"))
    assert conftest > order.index("timeout"), order

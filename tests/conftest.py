"""
Pytest configuration and fixtures for test isolation.

This module provides comprehensive fixtures for testing Cash functionality
with proper isolation between tests.
"""

import itertools
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

# Write queues take their writes to run at one fixed rate instead of measuring
# them (`cash.backends.write_cost.PIN_ENV`), so a test's store decisions do not
# depend on how loaded the machine is. Set before cash makes any queue; the
# test kernels get the same (`tests/_nbharness/kernels.py`).
os.environ.setdefault("CASH_TEST_WRITE_MIB_PER_S", "1024")

# ---------------------------------------------------------------------------
# Crash visibility (ALL workers): dump a C-level traceback when a worker dies
# silently. This lives in the ROOT conftest so every xdist worker enables it at
# startup, regardless of which test modules it ends up running. (The notebook
# conftest only loads for notebook modules, so a worker running unit tests would
# otherwise have no faulthandler installed - which is why earlier dumps were
# empty.) Per-PID file survives xdist's stderr capture. CASH_TEST_FAULTHANDLER=0
# to disable. Inspect after a crash: %TEMP%/cash_faulthandler/worker_*.log
# ---------------------------------------------------------------------------
if os.environ.get("CASH_TEST_FAULTHANDLER", "1") == "1":
    import faulthandler as _faulthandler
    import tempfile as _tempfile

    # The system temp dir, not the basetemp one _temp_files_under_basetemp
    # points TEMP at: workers inherit that TEMP, and pytest rotates it away.
    _FH_DIR = os.path.join(os.environ.get("CASH_TEST_SYSTEM_TMPDIR") or _tempfile.gettempdir(), "cash_faulthandler")
    try:
        os.makedirs(_FH_DIR, exist_ok=True)
        _FH_FILE = open(  # kept open for the worker's lifetime
            os.path.join(_FH_DIR, f"worker_{os.getpid()}.log"), "w", encoding="utf-8"
        )
        _faulthandler.enable(file=_FH_FILE, all_threads=True)
    except OSError:
        _faulthandler.enable(all_threads=True)
    else:

        def _drop_empty_fault_log():
            # A worker that exits normally wrote nothing; only a crash's
            # dump is worth keeping, or every run adds one file per worker.
            _faulthandler.disable()
            _FH_FILE.close()
            try:
                if os.path.getsize(_FH_FILE.name) == 0:
                    os.remove(_FH_FILE.name)
            except OSError:
                pass

        import atexit as _atexit

        _atexit.register(_drop_empty_fault_log)

# ---------------------------------------------------------------------------
# Stall watchdog (ALL processes: xdist master AND every worker).
#
# `timeout = 30` in pyproject is a PER-TEST backstop, so it only covers time
# spent inside a test. It cannot see a stall in collection, in worker startup,
# or in the master waiting on workers -- and that is exactly where this suite
# hangs. Observed twice: a 15h hang under the old loadscope scheduler, and
# (2026-07-19, worksteal) an 11.5h hang on a chunk that normally takes 3 min,
# producing NO output and leaving 23 orphaned python processes. Nothing
# reported it; the run simply never returned, so an unattended sweep can eat a
# whole session before anyone notices.
#
# This converts any such stall into a fast, loud failure with a stack dump.
# In a worker, exiting looks like an ordinary worker death, which worksteal
# already recovers from by redistributing the remaining tests -- so one stuck
# worker costs one test instead of the entire run. In the master, it ends the
# process (taking the workers with it) so the caller gets a non-zero exit
# instead of blocking forever.
#
# Tuning: CASH_TEST_STALL_TIMEOUT seconds (default 300; 0 disables). The floor
# is set by the longest legitimate silence -- a single integration test may run
# up to its 120s mark -- so 300 leaves ample margin while still turning an
# 11-hour hang into a 5-minute one.
# ---------------------------------------------------------------------------
_STALL_TIMEOUT = float(os.environ.get("CASH_TEST_STALL_TIMEOUT", "300"))
#: The watchdog's clock, taken before any test can patch ``time.monotonic``:
#: the file-state epoch tests freeze it at 1,000 s, which on a Windows runner
#: (its clock starts at boot) read as minutes without progress and killed
#: the worker mid-test.
_monotonic = time.monotonic


class _StallWatchdog:
    """Kills this process if no test progress happens for _STALL_TIMEOUT."""

    def __init__(self, timeout: float) -> None:
        import threading

        self.timeout = timeout
        self._lock = threading.Lock()
        self._last = _monotonic()
        self._current = "<none yet>"
        self._started = False
        self._allowance: float | None = None
        # An xdist worker between tests is blocked in execnet waiting for the
        # master, not stalled: it holds the LAST item it was sent until more
        # work or shutdown arrives, and at the tail of a run that wait can
        # outlast the limit while other workers finish. Killing it then reports
        # that pending item as "node down: Not properly terminated" for a test
        # that never started. A parked worker is not timed; the master's own
        # watchdog still catches a run that stops altogether.
        self._parked = False
        # Waited on, never set: the poll's timer. Not `time.sleep`, which a
        # test may patch -- tests/docs patched it to a no-op for every docs
        # test, and this thread then spun holding the GIL, slowing whatever
        # test was running 10-100x until pytest-timeout killed the worker
        # ("node down: Not properly terminated", a different test each run).
        self._tick = threading.Event()
        self._stopped = False

    def stop(self) -> None:
        """End the thread without firing: a test's own watchdog, which left
        running fired in a later test, its ``_fire`` then running inside that
        test's statement (`tests/test_tooling/test_stall_watchdog.py`)."""
        with self._lock:
            self._stopped = True
        self._tick.set()

    def poke(self, what: str | None = None) -> None:
        with self._lock:
            self._last = _monotonic()
            self._parked = False
            if what is not None:
                self._current = what

    def park(self, what: str) -> None:
        """Stop timing until the next poke(); only in an xdist worker."""
        self.poke(what)
        if os.environ.get("PYTEST_XDIST_WORKER"):
            with self._lock:
                self._parked = True

    def set_allowance(self, seconds: float | None) -> None:
        """Let the running test raise the silence limit for its own duration.

        A test that declares ``@pytest.mark.timeout(N)`` with N above the stall
        limit is asserting that N seconds of silence is legitimate for it. The
        wheel gate is the real case: one test that builds a wheel, provisions a
        venv and drives a real Jupyter server for ~13 minutes, declaring 1800s.
        Against a flat 300s limit it was killed at 300s on every single run, so
        the release gate could never pass through pytest at all.

        Only ever raises, never lowers -- a short per-test timeout must not
        shorten the watchdog and turn a slow-but-healthy phase into a kill.
        """
        with self._lock:
            self._allowance = seconds if (seconds and seconds > self.timeout) else None

    def effective_timeout(self) -> float:
        with self._lock:
            return self._allowance or self.timeout

    def start(self) -> None:
        import threading

        if self._started or self.timeout <= 0:
            return
        self._started = True
        thread = threading.Thread(target=self._run, name="cash-stall-watchdog", daemon=True)
        thread.start()
        # The test run's own: no value of a test's it changes
        # (`trace_recorder.other_thread_alive`).
        from cash.tracking import trace_recorder

        trace_recorder.HOST_THREADS.add(thread)

    @property
    def poll_interval(self) -> float:
        """How often to check. Scales down for the short timeouts tests use."""
        return min(5.0, max(0.05, self.timeout / 4.0))

    def _run(self) -> None:
        while True:
            self._tick.wait(self.poll_interval)
            with self._lock:
                if self._stopped:
                    return
                idle = _monotonic() - self._last
                current = self._current
                limit = self._allowance or self.timeout
                parked = self._parked
            if not parked and idle >= limit:
                self._fire(idle, current)
                return

    def banner(self, idle: float, current: str) -> str:
        worker = os.environ.get("PYTEST_XDIST_WORKER", "master")
        # Report the limit that actually applied, which a long-running test
        # may have raised for its own duration.
        limit = self.effective_timeout()
        return (
            f"\n{'=' * 72}\n"
            f"CASH STALL WATCHDOG: no test progress for {idle:.0f}s "
            f"(limit {limit:.0f}s)\n"
            f"  process : {worker} (pid {os.getpid()})\n"
            f"  last    : {current}\n"
            f"  Dumping all thread stacks, then killing this process.\n"
            f"  Raise or disable with CASH_TEST_STALL_TIMEOUT.\n"
            f"{'=' * 72}\n"
        )

    def _fire(self, idle: float, current: str) -> None:
        worker = os.environ.get("PYTEST_XDIST_WORKER", "master")
        banner = self.banner(idle, current)
        # stderr may be captured by xdist, so also write a per-PID file that
        # survives, next to the faulthandler dumps.
        try:
            sys.stderr.write(banner)
            sys.stderr.flush()
        except Exception:  # never let reporting hide the stall
            pass
        try:
            import faulthandler
            import tempfile

            # Not tempfile.gettempdir(): by now that is <basetemp>/tmp, which
            # the next runs rotate away, taking the only stack of the stall.
            path = os.path.join(
                os.environ.get("CASH_TEST_SYSTEM_TMPDIR") or tempfile.gettempdir(),
                "cash_faulthandler",
                f"stall_{worker}_{os.getpid()}.log",
            )
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(banner)
                fh.flush()
                faulthandler.dump_traceback(file=fh, all_threads=True)
        except Exception:
            pass
        _kill_child_processes()
        # os._exit, not sys.exit: whatever is stuck (a zmq recv, a spin loop,
        # a dead kernel handshake) will not unwind on an exception.
        os._exit(3)


def _kill_child_processes() -> None:
    """Best-effort reap of this process's children (Jupyter kernels, workers).

    Without this a watchdog exit leaves the orphans that made the observed hang
    so expensive to clean up by hand.
    """
    try:
        import psutil
    except ImportError:
        return
    try:
        me = psutil.Process(os.getpid())
        children = me.children(recursive=True)
    except Exception:
        return
    for child in children:
        try:
            child.kill()
        except Exception:
            continue


_STALL_WATCHDOG = _StallWatchdog(_STALL_TIMEOUT)


from traitlets.config import Configurable

from cash import Cash
from cash.backends import FileBackend, InMemoryBackend
from cash.notebook.ipython.magics import CashMagics
from tests import _between_tests
from tests._moto import stop_fsspec_io_thread

_between_tests.track_cash_exit_work()

# ============================================================================
# Backend Fixtures
# ============================================================================


@pytest.fixture
def no_file_watch(monkeypatch):
    """No folder watched (``CASH_FILE_WATCH=0``): every file a check asks
    about is stat-ed, as on macOS or a network drive. For a test of how
    the stats themselves are shared and dated."""
    from cash.notebook import run_memo
    from cash.tracking import file_watch

    monkeypatch.setenv("CASH_FILE_WATCH", "0")
    file_watch.reset()
    run_memo._COVERED_SNAPSHOTS.clear()
    run_memo._COVERED_COMPONENTS.clear()
    yield
    monkeypatch.delenv("CASH_FILE_WATCH")
    file_watch.reset()


@pytest.fixture
def clean_backend():
    """Provide a fresh InMemoryBackend for each test."""
    backend = InMemoryBackend()
    yield backend
    backend.clear()


@pytest.fixture
def temp_cache_dir(tmp_path):
    """Provide a unique temporary directory for file-based caches."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    yield str(cache_dir)
    # Cleanup with retry for Windows file locking
    max_retries = 3
    for i in range(max_retries):
        try:
            shutil.rmtree(cache_dir, ignore_errors=False)
            break
        except (PermissionError, OSError):
            if i < max_retries - 1:
                time.sleep(0.1)


@pytest.fixture
def file_backend(temp_cache_dir):
    """Provide a FileBackend with unique temp directory."""
    backend = FileBackend(cache_dir=temp_cache_dir)
    yield backend
    backend.clear()


# ============================================================================
# Cash Instance Fixtures
# ============================================================================


@pytest.fixture
def cash_instance(clean_backend):
    """Provide a fresh Cash instance with InMemoryBackend."""
    cash = Cash(backend=clean_backend, register_magic=False)
    yield cash
    cash.backend.clear()


@pytest.fixture
def disk_cash(tmp_path):
    """A Cash over a cache folder of this test's own (``tmp_path/.cash``), as
    ``Cash(cache_dir=...)`` builds it: for decorator tests that need entries
    on disk. ``cash_instance`` is the in-memory one. Nothing here deletes the
    folder, so there is no background write to wait for."""
    return Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False)


@pytest.fixture
def full_warning_text(monkeypatch):
    """``CASH_WARNING_DETAIL=full`` for this test: a warning prints its fix
    and every finding, not the one-line default. For a test that pins what
    the fix or a listed finding says; a ``Cash`` built in the test reads it.
    Use it as ``pytestmark = pytest.mark.usefixtures("full_warning_text")``
    or by name. The default instance, when an earlier test built it, is
    switched too: a warning outside any call follows it."""
    monkeypatch.setenv("CASH_WARNING_DETAIL", "full")
    from cash import _active

    default = _active.default_cash()
    if default is not None:
        monkeypatch.setattr(default.config, "warning_detail", "full")


@pytest.fixture
def cash_with_file_backend(file_backend):
    """Provide a Cash instance with FileBackend."""
    cash = Cash(backend=file_backend, register_magic=False)
    yield cash
    cash.backend.clear()


# ============================================================================
# IPython Shell Mock Fixtures
# ============================================================================


class RecordingDisplayPub:
    """The shell's display publisher: keeps what was published, in order.

    Not a ``unittest.mock`` object. A real kernel's publisher is not one,
    and cash refuses to store a ``@cash.cache`` result when any mock was
    called while the body ran, from any thread (`EffectObserver.mock_called`).
    The RUNNING badge is published from a timer thread once a statement has
    run for ``BadgePresenter.MIN_RENDER_INTERVAL``; through a mock, that
    publish turned every decorated call slower than the interval into one
    that is never stored.
    """

    def __init__(self) -> None:
        self.published: list[tuple[tuple, dict]] = []

    def publish(self, *args: Any, **kwargs: Any) -> None:
        self.published.append((args, kwargs))


class MockShell(Configurable):
    """The IPython shell every unit test of the notebook code runs against.

    Just the attributes cash reads from a real ``InteractiveShell``: the
    namespace (``user_global_ns`` is the same dict, as in IPython), the input
    history, the event registry, the transformer lists, ``run_cell`` and the
    display publisher. Use it through the ``mock_shell`` and ``cash_magics``
    fixtures below rather than copying it.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # A module's namespace, as IPython's: the ``mock_shell`` fixture puts
        # it in ``sys.modules["__main__"]``, as IPython does its user module.
        self.user_module = types.ModuleType("__main__")
        self.user_ns = self.user_module.__dict__
        self.user_global_ns = self.user_ns
        self.user_ns["_ih"] = []  # Input history
        self.events = MagicMock()
        self.events.register = MagicMock(return_value=None)
        self.ast_transformers = []
        self.input_transformers_cleanup = []
        self.run_cell = MagicMock()
        self.display_pub = RecordingDisplayPub()
        self.magics_manager = MagicMock()
        self.magics_manager.magics = {"cell": {}, "line": {}}

    def reset(self):
        """Reset shell state."""
        self.user_ns.clear()
        self.user_ns["__name__"] = "__main__"
        self.user_ns["_ih"] = []


@pytest.fixture
def mock_shell(monkeypatch):
    """Provide a mock IPython shell, its namespace ``__main__``'s."""
    shell = MockShell()
    monkeypatch.setitem(sys.modules, "__main__", shell.user_module)

    # Configure run_cell to execute code in user_ns
    def run_cell_impl(cell):
        try:
            exec(cell, {}, shell.user_ns)
            result = MagicMock()
            result.success = True
            return result
        except Exception as e:
            result = MagicMock()
            result.success = False
            result.error_in_exec = e
            return result

    shell.run_cell.side_effect = run_cell_impl
    yield shell
    shell.reset()


# ============================================================================
# CashMagics Fixtures
# ============================================================================


@pytest.fixture
def cash_magics(mock_shell, cash_instance):
    """The CashMagics every notebook unit test uses: ``mock_shell`` in front,
    ``cash_instance`` (and so ``clean_backend``) behind.

    As ``%load_ext cash`` leaves it, before ``%cash_on``: run a cell through
    it with ``tests._cell_driver.run_cash_cell``. A test that needs other
    settings builds on this fixture and says what it changes; it does not
    construct its own shell or magics.
    """
    magics = CashMagics(mock_shell, cash_instance)
    yield magics
    # Cleanup. %cash_on holds cash's I/O watch until %cash_off or until the
    # magics are collected, which a cycle can put off past later tests: a
    # cached call's miss there installed none of its own reader patches.
    release = magics._io_release
    if release is not None and release.alive:
        release()
    cash_instance.backend.clear()
    mock_shell.reset()


@pytest.fixture
def statement_processor(cash_magics):
    """The StatementProcessor inside ``cash_magics``, wired to the same shell,
    backend and tracking state, for tests that drive one statement at a time.
    """
    return cash_magics._statement_processor


# ============================================================================
# Isolation and Cleanup Fixtures
# ============================================================================


@pytest.fixture(autouse=True)
def disable_auto_magic_registration(monkeypatch):
    """
    Disable automatic magic registration during tests.
    This prevents Cash() from trying to access get_ipython() and register magics,
    which can cause TraitErrors or warnings when running tests.
    Tests that need magics should register them manually or use the cash_magics fixture.
    """
    from cash.core import Cash

    monkeypatch.setattr(Cash, "register_magic", lambda self: None)


@pytest.fixture(autouse=True)
def _io_watch_held_no_longer_than_the_test():
    """Turn off what a test left holding cash's I/O watch.

    ``%cash_on`` holds the watch until ``%cash_off`` or until its magics are
    collected (a ``weakref.finalize``). A test that turned cash on and left
    the magics alive (in a shell, a cycle) kept it held into later tests in
    the same worker, where a cached call's miss installed none of its own
    reader patches. Each hold a test's ``%cash_on`` opened is closed after
    it, as ``%cash_off`` would.
    """
    import weakref

    from cash.tracking import io_watch

    def releasers() -> set:
        return {f for f, info in list(weakref.finalize._registry.items()) if info.func is io_watch.release}

    before = releasers()
    yield
    for left in releasers() - before:
        left()


@pytest.fixture(autouse=True)
def _no_library_thread_kept_after_the_test():
    """Stop the threads a library keeps for the process once a test
    started them: tqdm's monitor (``TMonitor``), started with the first
    progress bar, joblib's reusable loky executor (its manager and queue
    feeder threads), started by the first ``Parallel(n_jobs=...)``, and
    fsspec's IO loop, started by the first s3fs call (cash's own, asking a
    remote object's token before a read, among them).

    cash counts such a thread as one that may do the program's work, and
    only on Linux can it read that it sat idle, so on Windows and macOS
    every later test of the worker had a change to a process setting or a
    random stream left undecided (STORE-STATE-CHANGED) instead of blamed
    on the call. The next bar, ``Parallel`` or s3fs call starts them again.
    A loop a module's fixture started before the test is left to it.
    """
    asyn = sys.modules.get("fsspec.asyn")
    fsspec_loop = asyn.loop[0] if asyn is not None else None
    yield
    asyn = sys.modules.get("fsspec.asyn")
    if asyn is not None and fsspec_loop is None and asyn.loop[0] is not None:
        stop_fsspec_io_thread()
    if "tqdm" in sys.modules:
        for thread in threading.enumerate():
            if type(thread).__module__ == "tqdm._monitor" and type(thread).__name__ == "TMonitor":
                thread.exit()
                owner = getattr(thread, "tqdm_cls", None)
                if owner is not None and getattr(owner, "monitor", None) is thread:
                    owner.monitor = None
    loky = sys.modules.get("joblib.externals.loky.reusable_executor")
    if loky is not None and getattr(loky, "_executor", None) is not None:
        # Its queues' feeder threads end after the shutdown returns.
        feeders = [t for t in threading.enumerate() if _runs_loky_code(t)]
        with loky._executor_lock:
            executor, loky._executor = loky._executor, None
        executor.shutdown(wait=True, kill_workers=True)
        for thread in feeders:
            thread.join(timeout=10)


def _runs_loky_code(thread: threading.Thread) -> bool:
    target = getattr(thread, "_target", None)
    return str(getattr(target, "__module__", "")).startswith("joblib.externals.loky.")


#: The process's own ``__main__``, as pytest started it.
_MAIN = sys.modules["__main__"]


@pytest.fixture(autouse=True)
def _pandas_scalars_values_again():
    """Count pandas scalars as values again after a test that set an
    attribute on one.

    ``t.tag = 1`` on a ``pd.Timestamp`` turns on, for the whole process,
    keeping them by identity in the share check. Left on, it changed what
    later tests in the same worker saw: about ten failed or passed by how
    xdist spread them."""
    yield
    shared = sys.modules.get("cash.notebook.shared_objects")
    if shared is not None and (shared.scalar_identity() or shared._SCALAR_IDENTITY_NEWS):
        shared.reset_scalar_identity()


@pytest.fixture(autouse=True)
def _lineage_aliases_forgotten():
    """Forget the lineage aliases a test recorded.

    ``record_lineage_alias`` keeps them for the whole process. An alias
    ``L2 -> L1`` one test left made a later test's read-only array, bound
    as ``L2``, come back as ``L1`` (the writeable one's), so
    ``test_only_an_equal_array_that_is_as_writeable_takes_the_lineage``
    failed by how xdist spread the tests and passed alone."""
    yield
    formula = sys.modules.get("cash.notebook.lineage_formula")
    if formula is not None and formula._LINEAGE_ALIASES:
        formula._LINEAGE_ALIASES.clear()


@pytest.fixture(autouse=True)
def _settings_unseen_already_said(monkeypatch):
    """Where no body is recorded (``CASH_TRACE=0``),
    count KEY-LIBRARY-STATE-UNSEEN as said already.

    It is said once a process, for the first call stored: which test that
    is depends on how xdist spreads them, and that test then saw one more
    warning than it asked about. The tests of the note itself set
    ``library_reads.UNSEEN_SAID`` back to ``False``."""
    from cash.decorator import code_trace, library_reads

    if not code_trace.on():
        monkeypatch.setattr(library_reads, "UNSEEN_SAID", True)


@pytest.fixture(autouse=True)
def _reducer_veto_put_back():
    """Disarm the reducer veto a test's ``%cash_on`` left armed.

    ``reducer_writes.watch`` stays armed until ``%cash_off``; a later test's
    ``@cash.cache`` then refused to store any result whose reducer cash
    cannot read (a class made by ``exec``), as in a cash-on notebook."""
    yield
    from cash.kept_state import set_reducer_veto

    set_reducer_veto(None)


@pytest.fixture(autouse=True)
def _process_seeds_put_back():
    """Forget which global RNG streams a test seeded.

    Outside a notebook a watched ``np.random.seed(...)`` makes every later
    drawing function key on the stream's position; a seed one test set would
    otherwise turn the next test's unseeded draw into a seeded one.

    The ledger a notebook's statement engine publishes (`publish_seed_epochs`)
    is put back too: nothing unpublishes it when a test's notebook goes, so
    a ``np.random.seed(42)`` in one test's notebook stood behind every later
    decorator's draws in that worker, and their unseeded draws were keyed on
    the stream and never hit (restore/test_realistic_commented_scenario.py
    ahead of decorator/test_the_decorator_warns_about_unseeded_randomness.py:
    6 failed, every time).
    """
    from cash.tracking.randomness import lineage

    seeded = lineage._PROCESS_SEEDED
    seeded.clear()
    published = lineage._ACTIVE_SEED_EPOCHS, lineage._ACTIVE_LEDGERED_GENERATION
    yield
    seeded.clear()
    lineage.publish_seed_epochs(*published)


@pytest.fixture(autouse=True)
def _main_module_put_back():
    """Put the process's ``__main__`` back after every test.

    ``InteractiveShell.instance()`` installs the shell's user module as
    ``sys.modules["__main__"]`` and ``clear_instance()`` leaves it there, and
    ``shell.reset()`` deletes ``__spec__`` from it. A spawned process later in
    the same worker then failed to start (``get_preparation_data`` reads
    ``__main__.__spec__``): ``test_a_worker_process_is_one`` raised
    ``AttributeError: module '__main__' has no attribute '__spec__'`` in a
    full run, after the edit-effectiveness test's shell, and passed alone.
    """
    yield
    if sys.modules.get("__main__") is not _MAIN:
        sys.modules["__main__"] = _MAIN


@pytest.fixture(autouse=True)
def _incremental_simulation_agrees():
    """Under ``CASH_VERIFY_INCREMENTAL_SIM``, fail a test in which a check
    that reused cell memos simulated otherwise than one that did not
    (``cash.notebook.upstream.cell_memo``). The check also raises, but the
    cell executor steps aside on any error, so the test might not see it.
    A kernel's differences go to ``CASH_VERIFY_INCREMENTAL_SIM_LOG``."""
    from cash._verify import requested

    if not requested("CASH_VERIFY_INCREMENTAL_SIM"):
        yield
        return
    from cash.notebook.upstream import virtual_lineage

    del virtual_lineage.VERIFY_FAILURES[:]
    yield
    found = list(virtual_lineage.VERIFY_FAILURES)
    del virtual_lineage.VERIFY_FAILURES[:]
    assert not found, found


@pytest.fixture(autouse=True)
def _cash_logger_put_back():
    """Leave the ``cash`` logger, and cash's record of its own handlers, as
    the test found them.

    ``Cash(debug=True)``, ``cash.configure(debug=True)`` or ``verbose=True``
    give the ``cash`` logger a level and a ``StreamHandler`` on the
    ``sys.stderr`` of that moment, which under pytest is the test's capture
    file. Both outlived the test: cash's debug lines went to a dead capture
    for the rest of the worker, and a later test that passed a logger to a
    cached function reached that handler. Handlers the test added are closed.
    """
    cash_logger = logging.getLogger("cash")
    handlers, level, propagate = cash_logger.handlers[:], cash_logger.level, cash_logger.propagate
    log_module = sys.modules.get("cash._log")
    own = list(log_module._OWN_HANDLERS) if log_module else []
    level_set = log_module._LEVEL_SET if log_module else None
    yield
    for handler in cash_logger.handlers:
        if handler not in handlers:
            handler.close()
    cash_logger.handlers[:] = handlers
    cash_logger.setLevel(level)
    cash_logger.propagate = propagate
    log_module = sys.modules.get("cash._log")
    if log_module is not None:
        log_module._OWN_HANDLERS[:] = own
        log_module._LEVEL_SET = level_set


# ---------------------------------------------------------------------------
# Unit tests never write into the checkout.
#
# Under pytest, cash anchors its default ``.cash`` to the project pytest was
# started in, which is this checkout. Every test that built ``Cash()`` or used
# the module-level ``@cash.cache`` without a ``cache_dir`` wrote there, so a
# unit run left a ``.cash/`` in the working tree and tests could serve each
# other's entries. ``CASH_CACHE_DIR`` is the documented way to move the default,
# so the unit suite sets it: to a per-test folder while a test runs, and to a
# per-process folder while a test module is imported (a module-level
# ``@cash.cache`` or ``Cash()`` builds its instance then, and keeps it).
#
# Integration and wheel-gate tests are left alone. Their kernels and venvs are
# other processes that choose their own directories, and would inherit the
# variable: the per-worker kernel would keep the first test's folder.
# ---------------------------------------------------------------------------
_OWN_CACHE_DIRS = ("test_notebook_integration", "test_wheel_gate")
_DEFAULT_CACHE_DIRS = itertools.count()
_IMPORT_TIME_CACHE_DIR: str | None = None


def _runs_in_process(path: Path) -> bool:
    return not any(part in _OWN_CACHE_DIRS for part in path.parts)


def _import_time_cache_dir() -> str:
    global _IMPORT_TIME_CACHE_DIR
    if _IMPORT_TIME_CACHE_DIR is None:
        import tempfile

        _IMPORT_TIME_CACHE_DIR = tempfile.mkdtemp(prefix="cash-tests-import-")
    return _IMPORT_TIME_CACHE_DIR


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    """Set the import-time folder around a module's collection, which imports it.

    Set and put back in one wrapper, not in ``pytest_collectstart`` and
    ``pytest_collectreport``: pytest skips the report for a module it only
    passes through on the way to a test named by node id, which is how the
    core set and CI select tests, and the folder then stayed set for the rest
    of the session and reached every notebook kernel booted after it.
    """
    if not (isinstance(collector, pytest.Module) and _runs_in_process(collector.path)):
        return (yield)
    previous = os.environ.get("CASH_CACHE_DIR")
    os.environ["CASH_CACHE_DIR"] = _import_time_cache_dir()
    try:
        return (yield)
    finally:
        if previous is None:
            os.environ.pop("CASH_CACHE_DIR", None)
        else:
            os.environ["CASH_CACHE_DIR"] = previous


def pytest_unconfigure(config):
    if _IMPORT_TIME_CACHE_DIR is not None:
        shutil.rmtree(_IMPORT_TIME_CACHE_DIR, ignore_errors=True)


@pytest.fixture(autouse=True)
def _default_cache_dir_outside_the_checkout(request, monkeypatch):
    """Point ``CASH_CACHE_DIR`` at a folder of this test's own, and fail the
    test if a ``.cash/`` still appears in the repository root.

    A test that needs the real default still gets it with
    ``monkeypatch.delenv("CASH_CACHE_DIR")``.

    The base temp comes from the config, not the session-scoped
    ``tmp_path_factory`` fixture: a function-scoped fixture that requests a
    session-scoped one adds its finalizer (and its request) to that one's
    list, emptied only when the session ends, so every test left one more.
    """
    if not _runs_in_process(request.node.path):
        yield
        return
    checkout_cache = request.config.rootpath / ".cash"
    existed = checkout_cache.exists()
    # Not created here: cash makes it on first write, and most tests never write.
    per_test = request.config._tmp_path_factory.getbasetemp() / "default_cache" / str(next(_DEFAULT_CACHE_DIRS))
    monkeypatch.setenv("CASH_CACHE_DIR", str(per_test))
    yield
    if not existed and checkout_cache.exists():
        pytest.fail(
            f"{checkout_cache} appeared while this test ran. A unit test must not "
            f"write into the checkout: pass cache_dir=tmp_path, or keep the "
            f"CASH_CACHE_DIR this conftest sets. (Under xdist, a test running at "
            f"the same time in another worker may be the one that wrote it.)",
            pytrace=False,
        )


# ============================================================================
# Data Fixtures
# ============================================================================


@pytest.fixture
def sample_dataframe():
    """Provide a sample pandas DataFrame for testing."""
    try:
        import pandas as pd

        return pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    except ImportError:
        pytest.skip("pandas not installed")


# ============================================================================
# Pytest Configuration
# ============================================================================


# The session's config, for hooks that are not handed it.
_CONFIG: list[pytest.Config] = []
_XDIST_WORKER = bool(os.environ.get("PYTEST_XDIST_WORKER"))


@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    """Configure pytest with custom markers."""
    _CONFIG[:] = [config]
    from tests import _timeout_phases

    if not config.pluginmanager.is_registered(_timeout_phases):
        config.pluginmanager.register(_timeout_phases, "cash-timeout-phases")
    _STALL_WATCHDOG.start()
    _temp_files_under_basetemp(config)
    _walks_stop_at_basetemp(config)
    # A hint's own error is a debug line in a session; here it is a warning,
    # shown with the test that fails for a hint that never came.
    from cash.notebook.statement import processor

    processor.HINT_ERROR_LEVEL = logging.WARNING
    # With CASH_TEST_AUDIT_MISS_REASONS set, check that a statement run again
    # says why (tests/_miss_reason_audit.py).
    from tests import _miss_reason_audit

    _miss_reason_audit.install()
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "requires_ipython: marks tests that require IPython")
    # CashImpurityWarning fires on the call-counter pattern that
    # virtually every test uses (`n['calls'] += 1` to count invocations
    # — a real scope mutation). Treating it as noise for the broad
    # suite; dedicated purity tests opt back in with their own filter.
    config.addinivalue_line(
        "filterwarnings",
        "ignore::cash.CashImpurityWarning",
    )


def _walks_stop_at_basetemp(config) -> None:
    """Stop cash's walks up from a test's folders at the pytest base temp.

    A script under ``tmp_path`` looks upward for its project, a
    ``pyproject.toml`` and an existing ``.cash`` (`cash._location`). With
    the base temp under ``C:\\Temp``, it found the user's own
    ``C:\\Temp\\.cash``, cached there and, the format having changed,
    cleared it. Set in the environment, so every script, worker and kernel
    a test starts stops there too.
    """
    factory = getattr(config, "_tmp_path_factory", None)
    if factory is None:
        return
    from cash._location import WALK_CEILING_ENV

    os.environ[WALK_CEILING_ENV] = str(factory.getbasetemp())


def _temp_files_under_basetemp(config) -> None:
    """Send ``tempfile`` and every child process's temp dir to
    ``<basetemp>/tmp``.

    A test (or a kernel, or a script a test runs) that makes a temp dir with
    ``tempfile.mkdtemp()`` and never removes it otherwise leaves it in the
    system temp dir, which then grows by that much on every run. Under the
    basetemp it goes when pytest rotates old runs away. The real system temp
    dir stays in ``CASH_TEST_SYSTEM_TMPDIR`` for what must be shared across
    runs (the kernel boot throttle).
    """
    factory = getattr(config, "_tmp_path_factory", None)
    if factory is None:
        return
    tmp = factory.getbasetemp() / "tmp"
    # A Unix socket's path holds at most 104 bytes (macOS; 108 on Linux), and
    # multiprocessing puts its forkserver's socket at <temp>/pymp-*/listener-*,
    # 32 more. A basetemp too deep for that (macOS's own temp dir is) stays
    # in the system temp dir.
    if os.name != "nt" and len(str(tmp)) > 70:
        return
    tmp.mkdir(exist_ok=True)
    os.environ.setdefault("CASH_TEST_SYSTEM_TMPDIR", tempfile.gettempdir())
    for name in ("TMPDIR", "TEMP", "TMP"):
        os.environ[name] = str(tmp)
    tempfile.tempdir = str(tmp)


def pytest_collection_modifyitems(config, items):
    """Every test under ``tests/test_notebook_integration`` IS an integration
    test, whether or not its file remembered to say so.

    The marker was declared but applied by hand, so 249 of 911 files in that
    directory carried it and the other 662 did not. `-m "not integration"`
    therefore still spun up kernels for most of the suite -- it looks like it
    selected a unit run, takes minutes, and brings the load-dependent notebook
    flakes with it. CI never hit this because it excludes the directory by
    path (`--ignore=tests/test_notebook_integration`); only a human or an
    agent typing `-m` did.

    Marking by location makes `-m "not integration"` mean what CI's --ignore
    means. Files that already declare the marker are unaffected: applying it
    twice is a no-op.
    """
    integration_dir = str(Path(__file__).parent / "test_notebook_integration")
    for item in items:
        if str(getattr(item, "fspath", "")).startswith(integration_dir):
            item.add_marker(pytest.mark.integration)


# --- Stall-watchdog progress hooks -----------------------------------------
# Every hook below runs in BOTH the xdist master (where reports arrive from
# workers) and each worker (where they arrive locally), so a stall is caught
# whichever side stops making progress.


def pytest_collectreport(report):
    """Per-FILE collection progress.

    Collecting 768 integration files is slow, and pokes only at
    ``collection_finish`` would let a healthy but lengthy collection look
    exactly like a stall.
    """
    _STALL_WATCHDOG.poke(f"collecting {report.nodeid}")


def pytest_collection_finish(session):
    _STALL_WATCHDOG.park(f"collected {len(session.items)} items")


def pytest_runtest_logstart(nodeid, location):
    _STALL_WATCHDOG.poke(f"started {nodeid}")


@pytest.hookimpl(hookwrapper=True, optionalhook=True)
def pytest_timeout_set_timer(item, settings):
    """pytest-timeout's timer, where it times a test by a thread (its only
    way on Windows, which has no SIGALRM), is the test run's own: it
    changes no value of the test's (`trace_recorder.HOST_THREADS`).

    Counted, it was a thread that may do the program's work, alive through
    every test, and cash cannot read off Linux that it sat idle: on
    Windows every change a cached call made to a process setting or a
    random stream was left undecided (STORE-STATE-CHANGED) instead of
    blamed on the call, and the waiver, unseeded draw and seed purity
    tests failed in every run there.
    """
    yield
    from cash.tracking import trace_recorder

    for thread in threading.enumerate():
        if isinstance(thread, threading.Timer) and getattr(thread.function, "__module__", None) == "pytest_timeout":
            trace_recorder.HOST_THREADS.add(thread)


def pytest_runtest_setup(item):
    """Give a test that declares a long ``timeout`` mark that much silence.

    Without this the flat 300s stall limit overrides every longer per-test
    budget in the suite. The wheel gate (``@pytest.mark.timeout(1800)``, ~13
    minutes of wheel build + venv provisioning + a real Jupyter server) was
    killed at 300s on every run, so ``pytest -m wheel_gate`` could not succeed
    -- it exited 3 with no output, which reads like a broken gate rather than a
    watchdog kill.
    """
    seconds = None
    mark = item.get_closest_marker("timeout")
    if mark is not None:
        raw = mark.args[0] if mark.args else mark.kwargs.get("timeout")
        try:
            seconds = float(raw)
        except (TypeError, ValueError):
            seconds = None
    _STALL_WATCHDOG.set_allowance(seconds)


# Failures that were retried away, kept so the run can still report them.
#
# A rerun that passes is reported as a bare `R` and a "1 rerun" tally -- the
# failure text is dropped. For the infra signatures the global --only-rerun
# covers (a kernel that could not get a socket) that is the right amount of
# noise. For a test that opts in with `@pytest.mark.flaky` because it is
# load-sensitive, it is not: those failures are rare, not summonable, and
# carry the on-disk evidence that says which mechanism fired. Retrying them
# without this hook would spend the occurrence and keep nothing.
_RERUN_FAILURES: list[tuple[str, str]] = []


def pytest_runtest_logreport(report):
    if report.when == "teardown":
        _STALL_WATCHDOG.park(f"{report.when}:{report.outcome} {report.nodeid}")
    else:
        _STALL_WATCHDOG.poke(f"{report.when}:{report.outcome} {report.nodeid}")
    if report.outcome == "rerun" and report.longrepr is not None:
        _RERUN_FAILURES.append((report.nodeid, str(report.longrepr)))
    if report.when == "teardown":
        # Back to the default limit; the next test declares its own.
        _STALL_WATCHDOG.set_allowance(None)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    try:
        return (yield)
    finally:
        _between_tests.forget_test_instance(item)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    """Drop what the test left in the process that no later test needs
    (tests/_between_tests.py): a worker's heap otherwise grows by ~100
    objects a test, and every heap read cash makes slows down with it.

    Done around the whole protocol, after pytest-timeout has stopped the
    test's timer: in ``pytest_runtest_logfinish`` it ran on the test's own
    time, and on a macOS CI job the timeout of a test that ran long went off
    in ``memo.clear()`` there, outside any phase, and ended the worker
    (tests/_timeout_phases.py)."""
    result = yield
    _between_tests.forget_cash_memos()
    _between_tests.forget_ipython_outputs()
    _between_tests.forget_dead_cash_exit_work()
    if _XDIST_WORKER and _CONFIG:
        _between_tests.forget_passed_reports(_CONFIG[0])
    return result


def pytest_terminal_summary(terminalreporter):
    """Print what each retried-away failure actually said."""
    if not _RERUN_FAILURES:
        return
    tr = terminalreporter
    tr.write_sep("=", "failures that passed on a retry", yellow=True)
    tr.write_line(
        "These did not fail the run. They are shown because a green retry "
        "otherwise discards the only evidence a rare failure produces."
    )
    for nodeid, longrepr in _RERUN_FAILURES:
        tr.write_line("")
        tr.write_line(f"--- {nodeid}", bold=True)
        for ln in _retry_evidence(longrepr):
            tr.write_line(f"    {ln.strip()}")


#: A traceback entry's location line, ``path/to/file.py:123: in func``.
_FRAME_LOCATION = re.compile(r"^\S.*?\.py:\d+: ")


def _retry_evidence(longrepr: str) -> list[str]:
    """The lines of a retried-away failure worth printing.

    The assertion line carries the diagnostic of a failed assertion; the
    frames above it are the same every time and would bury the summary. A
    timeout's message says only how long pytest waited, so for one the
    frames it was stuck in come first, each with its source line under
    ``--tb=short``: where it hung is the whole finding.
    """
    lines = longrepr.splitlines()
    errors = [ln for ln in lines if ln.startswith("E ")]
    if not any("Timeout" in ln for ln in errors):
        return (errors or lines)[-6:]
    frames = []
    for i, ln in enumerate(lines):
        if _FRAME_LOCATION.match(ln):
            code = lines[i + 1].strip() if i + 1 < len(lines) and lines[i + 1].startswith("    ") else ""
            frames.append(f"{ln.strip()}  {code}".rstrip())
    return frames[-8:] + errors[-2:]


# ---------------------------------------------------------------------------
# Persistence-floor constant for notebook tests.
#
# In a notebook, cash caches every statement and call unit by itself, so it
# keeps a result past RAM only when recomputing it costs more than a compute
# floor (``cash.backends.persistence_policy.COMPUTE_FLOOR_S``, 0.1 s). A
# notebook test that restarts the kernel and asserts something about a
# *cached* value therefore proves nothing unless the work exceeds the floor:
# the restarted kernel simply recomputes, and the assertion holds whether or
# not the bug under test exists.
#
# ``@cash.cache`` has no such floor: decorating a function is the decision to
# cache it, however quick it is, so decorator tests need no sleep to reach
# disk. Use ABOVE_PERSISTENCE_FLOOR_S only for notebook statements and call
# units, and assert the body ran once so the test also proves the value was
# genuinely cached.
# ---------------------------------------------------------------------------
ABOVE_PERSISTENCE_FLOOR_S = 0.2


# ---------------------------------------------------------------------------
# Silent-degradation guard: a discarded cache write must fail the suite.
#
# A failed cache write does not raise. The entry is simply absent, the work is
# recomputed, and every test still passes -- so a cache that has quietly
# stopped caching looks exactly like one that works. Cash reports it once, from
# ``_report_failed_writes`` at shutdown, which in a notebook means at kernel
# death: in practice, never.
#
# That is not hypothetical. Windows denied ``os.replace`` whenever a reader
# held the destination open, discarding writes on effectively every Windows CI
# job and 10 of 12 consecutive local runs of one test -- green the whole time,
# and found only by grepping the full logs of PASSING jobs. This guard is the
# detector that would have caught it on the first run.
#
# Delta-snapshotted rather than absolute: a queue outlives the test that made
# it, so an absolute check would blame whichever test ran next. And drained
# before the check: a write still in flight when its test ends would otherwise
# fail, or log, during the NEXT test and be charged to it. The first disk store
# logs the cache's size cap on cash.storage from the write worker, so without
# the drain that line landed in the next test's caplog.
#
# Opt out with ``@pytest.mark.expects_failed_writes`` for tests that induce a
# failure deliberately.
# ---------------------------------------------------------------------------
def _discarded_write_count():
    try:
        from cash.backends._writes import discarded_writes
    except Exception:  # import cycles during collection
        return 0
    return len(discarded_writes())


def _discarded_since(n):
    from cash.backends._writes import discarded_writes

    return discarded_writes()[n:]


def _drain_pending_writes():
    """Let every background write submitted so far finish, with whatever it
    logs or fails with, before the next test starts."""
    try:
        from cash.backends._writes import all_pending_writes
    except Exception:  # import cycles during collection
        return
    for queue in all_pending_writes():
        try:
            queue.wait_all()
        except Exception:  # a dying queue is not a finding
            continue


@pytest.fixture(autouse=True)
def _no_silently_discarded_cache_writes(request):
    before = _discarded_write_count()
    yield
    # This test's writes land in this test: a failure is charged to it, and a
    # record a write logs (the size cap on cash.storage) cannot reach the next
    # test's caplog or handlers. test_label_consistency and a verbose-logging
    # test each once caught the previous test's tail.
    _drain_pending_writes()
    if request.node.get_closest_marker("expects_failed_writes"):
        from tests._discarded_writes import reset_discarded_writes

        reset_discarded_writes(keep=before)
        return
    new = _discarded_since(before)
    if not new:
        return
    detail = "\n".join(f"    {key}\n        {exc}" for key, exc in new)
    pytest.fail(
        f"{len(new)} cache write(s) failed and were silently discarded.\n"
        f"The entries are absent, so the work will be recomputed -- a cache "
        f"that has stopped caching without anything going red.\n"
        f"(Each test's writes are drained when it ends, so these are its own.)\n{detail}",
        pytrace=False,
    )


#: Discarded writes reported back by xdist workers, collected on the controller.
_WORKER_DISCARDED: list[tuple[str, str]] = []


# optionalhook: an xdist hook, and the wheel tests (wheels.yml) run without xdist.
@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """Collect each xdist worker's discarded writes as it finishes.

    Required because the backstop below runs *per process*. Under ``-n auto``
    that is a worker, whose ``session.exitstatus`` the controller never reads --
    so a worker-side failure vanished entirely. Verified: with the bug present,
    ``-n0`` exited 1 and ``-n4`` exited 0. CI runs ``-n auto``, so without this
    handoff the guard would have been decorative exactly where it matters.
    """
    payload = (getattr(node, "workeroutput", None) or {}).get("cash_discarded_writes")
    if payload:
        _WORKER_DISCARDED.extend(tuple(item) for item in payload)


def pytest_sessionfinish(session, exitstatus):
    """Backstop for writes that failed after their own test had finished.

    The per-test fixture cannot see a write still in flight when the test ends.
    Draining every live queue here catches that tail, at the cost of no
    attribution -- the right trade for a detector whose job is to ensure the
    class cannot pass silently.
    """
    try:
        from cash.backends._writes import all_pending_writes, discarded_writes
    except Exception:
        return
    for queue in all_pending_writes():
        try:
            queue.wait_all()
        except Exception:  # a dying queue is not a finding
            continue

    leaked = list(discarded_writes())

    # In an xdist worker: hand the findings to the controller and stop. Failing
    # here would be invisible.
    workeroutput = getattr(session.config, "workeroutput", None)
    if workeroutput is not None:
        workeroutput["cash_discarded_writes"] = [list(item) for item in leaked]
        return

    leaked = _WORKER_DISCARDED + leaked  # controller, or plain -n0 run
    if not leaked or exitstatus != 0:
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line("")
        reporter.write_line(
            f"DISCARDED CACHE WRITES: {len(leaked)} write(s) failed and were thrown away during this session.",
            red=True,
        )
        reporter.write_line(
            "The work was recomputed. Nothing raised at the call site, so this "
            "is a cache doing less than it appears to.",
            red=True,
        )
        for key, exc in leaked[:10]:
            reporter.write_line(f"    {key}: {exc}")
        if len(leaked) > 10:
            reporter.write_line(f"    ... and {len(leaked) - 10} more")
    session.exitstatus = 1

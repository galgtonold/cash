"""Kernels cheap enough to start thousands of: forks of a warm process.

A `Zygote` is a process that has imported IPython, numpy, pandas (and cash,
on the cash side) and run nothing. Each `Kernel` is a fork of it holding a
real ``InteractiveShell``, fed one cell at a time through a pipe, so a
"restart" costs milliseconds where a Jupyter kernel takes seconds. What a
fork leaves out (ZMQ, the front end) no finding should depend on; a finding
is run again in real kernels with ``--confirm``.

Linux and macOS only: it needs ``os.fork``.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import signal
import sys
import time
import traceback
from multiprocessing.connection import Connection, Pipe
from typing import Any

__all__ = ["CONFIGS", "Kernel", "KernelDied"]

#: Seconds one cell may take before its kernel counts as hung.
CELL_TIMEOUT = 60

#: What the cash side sets, by config. ``eager`` caches and writes to disk
#: even the cheapest statement, which is what lets small programs reach the
#: rules at all; ``default`` is what a user has.
CONFIGS: dict[str, dict[str, str]] = {
    "eager": {
        "CASH_MIN_EXECUTION_TIME_TO_CACHE_SECONDS": "0",
        "CASH_CALL_COST_FLOOR_SECONDS": "0",
        "CASH_TEST_WRITE_MIB_PER_S": "1024",
    },
    "default": {"CASH_TEST_WRITE_MIB_PER_S": "1024"},
}


def eager_setup() -> list[str]:
    """Cells that finish the ``eager`` settings, run after ``%cash_on``."""
    floor = "# @cash:no-cache\nimport cash.notebook.call_unit as _unit; _unit._COST_FLOOR_S = 0; del _unit"
    return [floor, "%cash_persist on"]


class KernelDied(RuntimeError):
    """The kernel exited or hung during a cell."""


class Kernel:
    """One forked kernel. *config* None is plain Python."""

    def __init__(self, work: str, notebook: str, config: str | None) -> None:
        ours, theirs = Pipe()
        sys.stdout.flush()
        sys.stderr.flush()
        self.pid = os.fork()
        if self.pid == 0:
            ours.close()
            status = 1
            try:
                _serve(theirs, work, notebook, config)
                status = 0
            except BaseException:
                with contextlib.suppress(Exception):
                    theirs.send({"died": traceback.format_exc()})
            finally:
                os._exit(status)
        theirs.close()
        self._pipe: Connection = ours

    def _ask(self, message: dict) -> dict:
        try:
            self._pipe.send(message)
            if not self._pipe.poll(CELL_TIMEOUT):
                raise KernelDied(f"no answer in {CELL_TIMEOUT} s")
            answer = self._pipe.recv()
        except (EOFError, OSError) as exc:
            raise KernelDied(repr(exc)) from exc
        if "died" in answer:
            raise KernelDied(answer["died"])
        return answer

    def run(self, cell_id: str, source: str) -> dict:
        """Run a cell. Returns ``out`` (stdout, value and error as shown),
        ``error`` (its type's name or None), ``warned`` (cash's warning
        codes) and ``names`` (fingerprints of the notebook's variables)."""
        return self._ask({"id": cell_id, "source": source})

    def close(self) -> None:
        """Let the kernel finish its cache writes and exit, as a restart does."""
        with contextlib.suppress(OSError, ValueError):
            self._pipe.send({"exit": True})
            self._pipe.poll(10)
        with contextlib.suppress(OSError):
            os.kill(self.pid, signal.SIGKILL)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(self.pid, 0)
        self._pipe.close()


def preload(with_cash: bool) -> None:
    """Import what every kernel needs, once, before the first fork."""
    import IPython.core.interactiveshell  # noqa: F401 - imported once before the fork, for its cost
    import numpy  # noqa: F401 - imported once before the fork, for its cost
    import pandas  # noqa: F401 - imported once before the fork, for its cost

    if with_cash:
        import cash.notebook.ipython.magics  # noqa: F401 - imported once before the fork, for its cost


def _serve(pipe: Connection, work: str, notebook: str, config: str | None) -> None:
    os.chdir(work)
    sys.path.insert(0, work)
    sys.dont_write_bytecode = True
    for name in [n for n in os.environ if n.startswith("CASH_")]:
        del os.environ[name]
    os.environ.update(CONFIGS[config] if config else {})
    os.environ["CASH_CACHE_DIR"] = os.path.join(work, ".cash")
    os.environ["IPYTHONDIR"] = os.path.join(work, ".ipython")

    from IPython.core.interactiveshell import InteractiveShell
    from traitlets.config import Config

    settings = Config()
    settings.HistoryManager.enabled = False
    settings.InteractiveShell.colors = "nocolor"
    shell: Any = InteractiveShell.instance(config=settings)
    sys.modules["__main__"] = shell.user_module
    parent: dict = {"metadata": {}}
    shell.get_parent = lambda: parent
    shell.user_ns["__vsc_ipynb_file__"] = notebook
    if config is not None:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            shell.run_cell("%load_ext cash\n%cash_on")
            for source in eager_setup() if config == "eager" else []:
                shell.run_cell(source)
    before = set(shell.user_ns)

    while True:
        message = pipe.recv()
        if "exit" in message:
            sys.stdout, sys.stderr = io.StringIO(), io.StringIO()
            import atexit

            atexit._run_exitfuncs()
            pipe.send({})
            return
        parent["metadata"] = {"cellId": message["id"]}
        pipe.send(_run_cell(shell, message["source"], before))


def _run_cell(shell: Any, source: str, before: set[str]) -> dict:
    from tools.plain_checker._fingerprint import fingerprint

    out, err = io.StringIO(), io.StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        result = shell.run_cell(source, store_history=True)
    error = result.error_before_exec or result.error_in_exec
    names = {
        name: fingerprint(value)
        for name, value in list(shell.user_ns.items())
        if name not in before and not name.startswith("_") and _is_data(value)
    }
    return {
        "out": shown(out.getvalue(), type(error).__name__ if error is not None else None, str(error)),
        "error": type(error).__name__ if error is not None else None,
        "warned": sorted(set(re.findall(r"\b[A-Z]{3,}(?:-[A-Z]+)+\b", err.getvalue()))),
        "stderr": err.getvalue()[-4000:],
        "names": names,
        "seconds": time.perf_counter() - started,
    }


def shown(text: str, error: str | None, message: str | None) -> str:
    """What a cell printed, without what differs between any two runs:
    addresses, execution counts, a traceback's lines. The badge is left out,
    which outside Jupyter prints as its ``repr``."""
    if error is not None:
        text = text.split("-" * 75)[0] + f"{error}: {message}"
    lines = (line for line in text.splitlines() if "IPython.core.display.HTML object" not in line)
    return re.sub(r"0x[0-9a-fA-F]{6,}|(?m:^Out\[\d+\]: ?\n?)", "", "\n".join(lines)).strip("\n")


def _is_data(value: Any) -> bool:
    """Whether a variable is compared: not a function, class or module, whose
    ``repr`` says nothing."""
    import types

    return not isinstance(
        value, (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType)
    ) and not hasattr(value, "cache_info")


def write_notebook(path: str, cells: list[tuple[str, str]]) -> None:
    """Save *cells* (id, source) as Jupyter does."""
    body = {
        "cells": [
            {
                "cell_type": "code",
                "id": cell_id,
                "metadata": {},
                "source": source,
                "outputs": [],
                "execution_count": None,
            }
            for cell_id, source in cells
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(body, handle)
    os.replace(temporary, path)

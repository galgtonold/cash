"""A pytest-timeout alarm that goes off between a test's phases fails the
test, not the worker.

pytest-timeout times a test's whole ``pytest_runtest_protocol``: its setup,
call and teardown, and also what runs around them -- the report of each
phase (``pytest_runtest_logreport``, which an xdist worker sends to the
controller), ``pytest_runtest_logstart`` and ``pytest_runtest_logfinish``,
and pytest-rerunfailures' wait between attempts. Its alarm raises ``Failed``
wherever the test process is. Inside a phase pytest makes that the phase's
failure; outside one nothing catches it, so it is an INTERNALERROR that ends
the worker, and xdist then names the test as the one that crashed and stops
the whole run (exit code 3). On a macOS CI job the alarm of a test that ran
past 30 s went off in the root conftest's cleanup after the test, and the
run ended with no failure to read.

Registered by the root conftest, this wraps the handler pytest-timeout
installs: inside a phase it runs as before; outside one it is held, and the
test's next phase starts by running it, so the test fails with
pytest-timeout's own message (and pytest-rerunfailures retries it as it does
any timeout). An alarm that goes off after the test's last phase has nothing
left to fail -- every phase ended within the limit -- and is dropped when the
test's protocol ends.

Only the signal method can be held. The thread method (Windows, which has no
SIGALRM) ends the process with ``os._exit`` wherever the alarm goes off,
which xdist reports as a crashed test that it retries.
"""

from __future__ import annotations

import signal
from collections.abc import Callable, Generator
from typing import Any

import pytest

#: Whether a setup, call or teardown of a test is running.
_in_phase = [False]
#: pytest-timeout's handler, when its alarm went off outside a phase.
_held: list[Callable[[int, Any], Any]] = []


def _held_outside_phases(handler: Callable[[int, Any], Any]) -> Callable[[int, Any], Any]:
    def on_alarm(signum: int, frame: Any) -> Any:
        if _in_phase[0]:
            return handler(signum, frame)
        _held[:] = [handler]
        return None

    return on_alarm


@pytest.hookimpl(wrapper=True, optionalhook=True)
def pytest_timeout_set_timer(item: pytest.Item, settings: Any) -> Generator[None, Any, Any]:
    result = yield
    alarm = getattr(signal, "SIGALRM", None)
    if alarm is not None:
        handler = signal.getsignal(alarm)
        if callable(handler) and getattr(handler, "__module__", None) == "pytest_timeout":
            signal.signal(alarm, _held_outside_phases(handler))
    return result


def _phase() -> Generator[None, Any, Any]:
    _in_phase[0] = True
    try:
        if _held:
            _held.pop()(signal.SIGALRM, None)
        return (yield)
    finally:
        _in_phase[0] = False


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, Any, Any]:
    return (yield from _phase())


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, Any, Any]:
    return (yield from _phase())


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> Generator[None, Any, Any]:
    return (yield from _phase())


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> Generator[None, Any, Any]:
    try:
        return (yield)
    finally:
        _held.clear()

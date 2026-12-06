"""A call that sets a process registry is a write of the process by its call.

The run of a statement sees a registry write only when it changes what it
finds, so ``logging.getLogger('app').setLevel(5)`` run where the level is
already 5 (left so by an earlier spelling of the cell) changed nothing,
was stored, and after a restart the reader run alone got the level unset.
Named by its call, it is a write of the process whatever it finds, as
``os.chdir`` is. A block that puts the setting back as it ends
(``warnings.catch_warnings``, ``np.errstate``) leaves nothing set.
"""

from __future__ import annotations

import atexit
import logging
import sys
import warnings

import numpy as np
import pytest

from cash.notebook.callee_reach import REGISTRY, process_state_writes

NS = {
    "logging": logging,
    "warnings": warnings,
    "sys": sys,
    "np": np,
    "atexit": atexit,
    "log": logging.getLogger("zz.registry-setter"),
    "handler": logging.StreamHandler(),
}


@pytest.mark.parametrize(
    "code",
    [
        "logging.getLogger('zz.cell').setLevel(5)",
        "log.setLevel(5)",
        "log.addHandler(handler)",
        "logging.basicConfig(level=10)",
        "warnings.simplefilter('error')",
        "warnings.filterwarnings('ignore', category=UserWarning)",
        "np.seterr(divide='raise')",
        "sys.setrecursionlimit(4321)",
        "atexit.register(print)",
    ],
)
def test_a_registry_setter_is_a_write_of_the_process(code):
    assert process_state_writes(code, NS) == {REGISTRY}


def test_a_setter_spelled_where_the_namespace_cannot_say_is_one_too():
    assert process_state_writes("warnings.simplefilter('error')", {}) == {REGISTRY}


@pytest.mark.parametrize(
    "code",
    [
        "log.info('x')",
        "handler.setLevel(5)",
        "print(sys.getrecursionlimit())",
        "with warnings.catch_warnings():\n    warnings.simplefilter('ignore')\n    y = 1",
        "with np.errstate(all='ignore'):\n    np.seterr(divide='raise')\n    z = 1",
    ],
)
def test_what_leaves_no_registry_set_is_not(code):
    assert REGISTRY not in process_state_writes(code, NS)

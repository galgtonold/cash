"""A class a bound method's ``self`` holds and an argument carries too is
folded once per key build: the fold of ``self`` skips the carrier the
argument's fold put in the key (`CodeArgs.fold_code_args`). NiMARE's
``Studyset``, handed to ``_fit`` and kept on the estimator, was folded
twice on every key build.

The key still holds it: an edit to what it reaches recomputes
(`tests/test_core/code_identity/test_a_class_held_by_self_and_passed_in_is_keyed_once_and_still_keyed.py`).
"""

from __future__ import annotations

import pytest

from cash.decorator import code_args


@pytest.fixture(autouse=True)
def _keyed_by_all_its_code(monkeypatch):
    """Unrecorded (``CASH_TRACE=0``), a call keys an argument's class by all
    its code, the fold remembered here. Recorded, it holds the class by its
    surface and checks the methods that ran
    (`tests/test_core/code_identity/test_an_argument_s_class_is_keyed_by_the_methods_that_ran.py`)."""
    monkeypatch.setenv("CASH_TRACE", "0")


SCALE = 2


class Data:
    def __init__(self, n):
        self.n = n

    def total(self):
        return self.n * SCALE


class Est:
    def __init__(self, data):
        self.data_ = data

    def fit(self, data):
        return self.data_.total() + data.n


def test_the_class_is_folded_once(cash_instance, monkeypatch):
    folded = []
    real = code_args.CodeArgs._user_carrier_parts_now

    def counting(self, carrier, *args, **kwargs):
        folded.append(carrier)
        return real(self, carrier, *args, **kwargs)

    monkeypatch.setattr(code_args.CodeArgs, "_user_carrier_parts_now", counting)
    data = Data(3)
    fit = cash_instance.cache(Est(data).fit)
    assert fit(data) == 9
    assert folded.count(Data) == 1, folded
    assert folded.count(Est) == 1, folded

"""A cell run alone in a fresh kernel first runs the statements above it
that call a method or function of the notebook's which changes its
receiver or its argument in place, as Restart and Run All does.

``class S`` keeping ``self.xs = [1, 2, 3]``, ``take`` returning
``self.xs.pop(0)``, ``s = S()``, ``a = s.take()``, ``b = s.take()``, then
``print(b)``: Run All prints 2. Run alone, the last cell had cash leave
``a = s.take()`` out, since nothing in its text changes ``s``, and printed
1. Likewise a method appending to a list on ``self``, one updating a dict
on ``self``, one storing on ``self``, and a function popping from a list
on its argument.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

CASES = {
    "a_method_popping_from_a_list_on_self": (
        [
            "class S:\n    def __init__(self):\n        self.xs = [1, 2, 3]\n"
            "    def take(self):\n        return self.xs.pop(0)\ns = S()",
            "a = s.take()",
            "b = s.take()",
        ],
        "print('R', b)",
        "R 2",
    ),
    "a_method_appending_to_a_list_on_self": (
        [
            "class S:\n    def __init__(self):\n        self.xs = []\n"
            "    def push(self, v):\n        self.xs.append(v)\n        return len(self.xs)\ns = S()",
            "a = s.push(7)",
            "b = s.push(8)",
        ],
        "print('R', b)",
        "R 2",
    ),
    "a_method_updating_a_dict_on_self": (
        [
            "class S:\n    def __init__(self):\n        self.d = {}\n"
            "    def put(self, k):\n        self.d.update({k: len(self.d)})\n        return len(self.d)\ns = S()",
            "a = s.put('x')",
            "b = s.put('y')",
        ],
        "print('R', b)",
        "R 2",
    ),
    "a_method_storing_on_self": (
        [
            "class S:\n    def __init__(self):\n        self.n = 0\n"
            "    def bump(self):\n        self.n += 1\n        return self.n\ns = S()",
            "a = s.bump()",
            "b = s.bump()",
        ],
        "print('R', b)",
        "R 2",
    ),
    "a_function_popping_from_a_list_on_its_argument": (
        [
            "class S:\n    def __init__(self):\n        self.xs = [1, 2, 3]\n"
            "def take(o):\n    return o.xs.pop(0)\ns = S()",
            "a = take(s)",
            "b = take(s)",
        ],
        "print('R', b)",
        "R 2",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_prints_what_run_all_prints(nb_runner, case):
    above, reader, expected = CASES[case]
    cells = ["import cash\n%cash_on", *above, reader]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_cell(len(cells))

    output = nb_runner.get_output(len(cells))
    assert expected in output, nb_runner.get_raw_output(len(cells))
    assert "NOTEBOOK-REPAIR-GAP" not in output, nb_runner.get_raw_output(len(cells))

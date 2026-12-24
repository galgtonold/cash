"""A cell run alone in a fresh kernel first runs the statements above it
that draw from a stream an object keeps, or that set a value on a module
inside a function or method the notebook defines, as Restart and Run All
does.

``class S`` keeping ``self.it = iter(range(5, 40))``, ``take`` returning
``next(self.it)``, ``s = S()``, ``a = s.take()``, ``b = s.take()``, then
``print(b)``: Run All prints 6. Run alone, the last cell had cash leave
``a = s.take()`` out, since an object holding a stream was not taken for
one, and printed 5. Likewise a generator kept on an object.

``import lib``, ``def f(v): lib.FACTOR = v``, ``a = lib.scale(3)``,
``f(5)``, ``b = lib.scale(3)``, then ``print(a, b)``: Run All prints 6 15.
Run alone, ``f(5)`` was left out, since a store on ``lib`` inside ``f`` was
not taken for a change of it, and it printed 6 6. Likewise through a method
and through ``setattr(lib, ...)``.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

LIB = "FACTOR = 2\ndef scale(x):\n    return FACTOR * x\n"

CASES = {
    "an_iterator_kept_on_an_object": (
        [
            "class S:\n    def __init__(self):\n        self.it = iter(range(5, 40))\n"
            "    def take(self):\n        return next(self.it)\ns = S()",
            "a = s.take()",
            "b = s.take()",
        ],
        "print('R', b)",
        "R 6",
    ),
    "a_generator_kept_on_an_object": (
        [
            "def gen():\n    yield from range(5, 40)\nclass S:\n    def __init__(self):\n        self.g = gen()\n"
            "    def take(self):\n        return next(self.g)\ns = S()",
            "a = s.take()",
            "b = s.take()",
        ],
        "print('R', b)",
        "R 6",
    ),
    "a_module_value_set_in_a_notebook_function": (
        ["import lib_scale_set as lib\ndef f(v):\n    lib.FACTOR = v", "a = lib.scale(3)", "f(5)", "b = lib.scale(3)"],
        "print('R', a, b)",
        "R 6 15",
    ),
    "a_module_value_set_in_a_method": (
        [
            "import lib_scale_set as lib\nclass C:\n    def set(self, v):\n        lib.FACTOR = v\nc = C()",
            "a = lib.scale(3)",
            "c.set(5)",
            "b = lib.scale(3)",
        ],
        "print('R', a, b)",
        "R 6 15",
    ),
    "a_module_value_set_through_setattr": (
        [
            "import lib_scale_set as lib\ndef f(v):\n    setattr(lib, 'FACTOR', v)",
            "a = lib.scale(3)",
            "f(5)",
            "b = lib.scale(3)",
        ],
        "print('R', a, b)",
        "R 6 15",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_prints_what_run_all_prints(nb_runner, case):
    above, reader, expected = CASES[case]
    (nb_runner.work_dir / "lib_scale_set.py").write_text(LIB, encoding="utf-8")
    cells = ["import cash\n%cash_on", *above, reader]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_cell(len(cells))

    output = nb_runner.get_output(len(cells))
    assert expected in output, nb_runner.get_raw_output(len(cells))
    assert "NOTEBOOK-REPAIR-GAP" not in output, nb_runner.get_raw_output(len(cells))

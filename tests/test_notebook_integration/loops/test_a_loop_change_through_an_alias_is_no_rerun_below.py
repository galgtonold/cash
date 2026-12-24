"""Run All runs a cell below a loop once when the loop changed the object
that cell changes through another name.

``n = [l]`` and ``m = [l]``, the loop ``l.append(i)``, then
``n.append(5)``: the append's first run was taken for a re-run on its own
earlier output, because the content ``n`` was recorded with stayed the
one it was made with. ``l`` and ``n`` were rebuilt from the top, and the
next cell's rebuild ran the append again (``[[1, 0, 1]] [[1, 0, 1], 5,
5]`` where plain Python prints ``[[1, 0, 1]] [[1, 0, 1], 5]``). A list
read from a file under a second name was read again from the file
written below it (``[3, 2, ...]`` where plain Python prints ``[1, 2,
...]``).
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.loops, pytest.mark.timeout(180)]

SAVE = "def save(items):\n    with open('out.txt', 'w') as f:\n        f.write('\\n'.join(map(str, items)))\nsave([4])"


def test_the_append_below_the_loop_runs_once(nb_runner):
    cells = [
        "import cash\n%cash_on",
        "l = [1]\nn = [l]",
        "m = [l]",
        "for i in range(2):\n    l.append(i)",
        "n.append(5)",
        "print(m, n)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_all()

    assert nb_runner.get_output(6).strip() == "[[1, 0, 1]] [[1, 0, 1], 5]", nb_runner.get_raw_output(6)
    assert nb_runner.peek("m[0] is l and n[0] is l") == "True"


def test_a_list_read_from_a_file_keeps_the_value_it_was_read_with(nb_runner):
    cells = [
        "import cash\n%cash_on",
        SAVE,
        "l3 = [len(open('out.txt').read()), 2]\nl1 = l3",
        "r = save(l3)",
        "def push(items, x):\n    items.append(x)",
        "for i in range(3):\n    l1.append(i)",
        "push(l3, 5)\nprint(l3)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_all()

    assert nb_runner.get_output(7).strip() == "[1, 2, 0, 1, 2, 5]", nb_runner.get_raw_output(7)
    assert nb_runner.peek("l1 is l3") == "True"

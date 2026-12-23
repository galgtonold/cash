# Random programs

Draws small programs at random, runs each with cash and in plain Python, and
reports every place the two differ. The plain checker (`tools/plain_checker`)
does this for a shape you give it; this tool finds the shapes.

```bash
python -m tools.random_programs --seeds 0:500 --seconds 300            # notebooks
python -m tools.random_programs --seeds 0:500 --seconds 300 --scripts  # @cash.cache
python -m tools.random_programs --seeds 184 --confirm                  # one again, in real Jupyter
```

A seed always draws the same program, until the grammar changes. Findings go
to a JSON-lines file with `--json`, which keeps the whole program. The exit
status is 1 when something was wrong. Linux and macOS only (it forks).

## Notebooks

A program is a list of cells and what is done with them: Run All, one cell
run alone, a cell edited or added, a file changed, a restart. The cells use
helpers from `grammar.py`, chosen for what makes caching hard: globals,
memos, closures, arguments changed in place, iterators, files, random draws.

Each kernel is a fork of a process that has done its imports, holding a real
`InteractiveShell`, so a program takes a second or two. `--confirm` judges a
finding again in real Jupyter kernels.

| `--config` | What it sets |
|---|---|
| `eager` (the default) | no cost floors and `%cash_persist on`, so that cheap statements are stored too |
| `default` | nothing: what a user has |

Two answers can be right. **From the top** is what a fresh plain kernel
gives that runs the notebook as it stands, which is what cash promises.
**Same clicks** is what a plain kernel gives that was used the same way.

| Verdict | Meaning |
|---|---|
| OK | from the top, everywhere |
| WRONG | neither answer |
| WARNED | neither, but the cell came with a warning that says so (`judge.ADMITS`) |
| AS-CLICKED | only the same clicks give it: worth a look |
| DIED | the kernel died |
| FLAKY | wrong once, right the second time |
| BROKEN | the program fails in plain Python, so it says nothing |
| TOOL-ERROR | this tool's own fault |

## Scripts

With `--scripts` a program is a `main.py` with some `@cash.cache` functions,
run two to four times, each in a new process, with an edit or a file change
in between. What the functions read changes while it runs, and callers
change the results they get. Each run must print what it prints when
`cash.cache` does nothing.

Whether a result is the same object as an argument is not compared: a hit
gives a copy, and cash says so (CACHE-RESULT-SHARED).

When a hit skips the call that would have filled an `lru_cache`, a later call
can read the newer value where plain Python still has the older one in the
memo. That is no error of cash's. A script is judged NEWER, not WRONG, when
all that differs is what the script prints without its own memos.

## Reading a finding

A finding is first made smaller (`--shrink`, in seconds). What is left still
fails the same way, but shrinking can cross from one bug to another with the
same verdict, so check the reason before counting two findings as two bugs.
Then write it as a plain-checker shape and as a test.

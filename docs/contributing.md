---
search:
  boost: 0.5
---

# Contributing to cash

!!! info "Applies to: both paths"
    Contributors: setting up, finding your way around the code, and getting a change through CI.

How to set up a checkout, find your way around the code, and get a change
through review.

## Setup

You need Python 3.12 or later and Git.

```bash
git clone https://github.com/galgtonold/cash.git
cd cash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev,docs-test]"
pip install ruff==0.15.8 pre-commit   # the ruff version CI uses
pre-commit install                     # runs ruff on each commit
```

With [uv](https://docs.astral.sh/uv/) installed, one command does all of this
in a fresh git worktree, then checks the result:

```bash
python tools/dev_env.py create ../cash-x --branch my-fix --python 3.13
python tools/dev_env.py check ../cash-x   # whenever something looks off
python tools/dev_env.py clean ../cash-x   # its worktree and venv only
```

`check` fails when `import cash` or the `python3` Jupyter kernel finds a
cash other than that checkout's `src/`, when the C extension is older than
its sources, or when the disk is nearly full (`--min-free-gb`, default 5).
`create --here` sets up a `.venv` in the current checkout instead.

`docs-test` holds the packages the documentation's examples import. Without it,
`pytest tests/docs` fails on real imports.

With a C compiler, the editable install also compiles
the C extension (`src/cash/_c/`) into `src/cash/`. After changing its C
sources, rebuild it with `python hatch_build.py`. Without a compiler, or with
`CASH_PURE_PYTHON=1`, cash runs its pure-Python path; `cash info` shows which.
The build hook is `hatch_build.py`; the release wheels are built by
`.github/workflows/wheels.yml` with cibuildwheel (`[tool.cibuildwheel]` in
`pyproject.toml`), and each one runs the C extension's tests on its own
platform against the installed wheel (`tests/_wheel_selftest.py`).

## The code

cash has two engines: the decorator (`@cash.cache`) and the notebook engine
(`%cash_on`). They share the hashing, effect rules, file tracking and storage,
but each builds its own keys. [How cash works](how-it-works/overview.md)
describes both.

```text
src/cash/
├── __init__.py         # the public API (cash.__all__) and the
│                       #   default Cash instance
├── __main__.py         # the `cash` command line
├── core.py             # the Cash class: its settings and the wiring
│                       #   of decorator/
├── decorator/          # what a cached call does: the wrapper, its key
│                       #   (code, globals, closures, arguments, seed,
│                       #   files), the call itself, explain(), the
│                       #   warnings it raises and the run summary
├── notebook/           # the notebook engine (only the magics loaders
│                       #   import it)
│   ├── ipython/        #   the magics, the cell executor and the
│   │                   #   session statistics
│   ├── statement/      #   statement-level caching
│   ├── control_structures/ #   per-iteration loop and branch caching
│   ├── upstream/       #   upstream simulation and restore
│   ├── badge_renderer/ #   the HTML and text badge
│   └── *.py            #   the statement cache key, lineage store, call
│                       #   units, provenance, live cell sources, ...
├── analysis/           # static analysis: statement inputs and
│                       #   outputs, # @cash: annotations, mutations,
│                       #   cacheability, the purity analysis of a
│                       #   decorated function
├── tracking/           # what a computation reads at run time: files,
│                       #   function source, modules, randomness
├── backends/           # storage: memory, file, tiered, SQLite,
│                       #   Redis, S3; serialization, the entry format,
│                       #   eviction, size caps
├── ui/                 # the dashboard and the cache explorer
├── labextension/       # the prebuilt JupyterLab extension (source in
│                       #   labextension/ at the repo root)
├── config/            # settings: the CashConfig schema, reading files
│                       #   and CASH_* variables, merging the layers,
│                       #   the config file template
├── units.py            # byte sizes: "2GB" read, and written back
├── effects.py          # which calls write files, send requests, read
│                       #   the clock or environment
├── builtin_calls.py    # what each builtin does with its arguments: the
│                       #   one table every analysis reads
├── effect_observer.py  # side effects a cached function performs on
│                       #   its first call
├── purity.py           # @pure, @stateful and the known-pure registry
├── dependency_state.py # the state hash: own source, dependencies,
│                       #   helpers
├── canonical_form.py   # the form a key pickles a value in
├── content_hashers.py  # content hashes of frames, arrays, tables
├── pint_values.py      # pint quantities and unit registries, keyed by
│                       #   value and by the registry's definitions
├── sizing.py           # how big a frame, array or container is
├── value_hash.py       # the notebook's value hash (compute_hash)
├── value_watch.py      # reuses a value's digest while the C watchers
│                       #   prove it unchanged
├── cython_digest.py    # a Cython function keyed by the code it reaches
├── rewrite_in_place.py # writes a stored state back into the object a
│                       #   call or statement changed in place
├── mutation_fingerprint.py # a digest that moves on an in-place edit
├── source_norm.py      # normalises source before hashing (comments,
│                       #   blank lines, docstrings)
├── code_digest.py      # the digest that stands for a callable's or a
│                       #   module's code
├── source_reading.py   # reads source files and source lines, memoised
│                       #   per file version
├── process_start.py    # when this process started (no psutil import)
├── loaded_code.py      # is the code on disk still the code running?
├── cost_model.py       # predicted serialise and restore time per
│                       #   type and backend
├── effectiveness.py    # notices when caching costs more than it
│                       #   saves
├── phase_times.py      # CASH_PHASE_TIMES: a cached call's time, phase
│                       #   by phase
├── data_source.py      # the DataSource protocol
├── file_source.py      # FileDataSource for a local file
├── remote_source.py    # RemoteFileDataSource for s3, gs, az and http
├── diagnostics.py      # the stable code of every warning
├── exceptions.py       # public exceptions and warnings
├── analytics.py        # cache-usage analytics
├── graph.py            # the function dependency graph (Cash.graph)
├── nbconvert.py        # nbconvert preprocessor that strips badges
│                       #   and magics
├── reconfigure.py      # cash.configure() on a running instance
├── _agent_guide.py     # the text cash.help() returns; identical to
│                       #   docs/for-coding-agents.md
└── _*.py, *.py         # small helpers: logging, console output,
                        #   paths, where the project and cache are,
                        #   clocks, type sets
```

The JupyterLab extension sends unsaved cell sources to the kernel, so the
upstream check can see edits not yet saved. Node is needed only to rebuild it
after changing `labextension/src/index.ts`; the build output is committed.

## Before you push

CI runs these on every push and pull request; run the ones your change touches.

```bash
ruff check .
ruff format --check .

# Unit tests (16 xdist workers by default; add -n 0 -s to debug)
pytest tests/ --ignore=tests/test_notebook_integration \
    --ignore=tests/test_wheel_gate --ignore=tests/docs -m "not perf"

# Integration tests: the files named after what you changed,
# then the core set
pytest tests/test_notebook_integration/loops/ -v
pytest @tools/test_selection/core_set.txt

# Docs
pytest tests/docs
```

The integration core set is the few hundred integration tests that together
cover every line, feature and step sequence of the whole suite, plus at least
5% of each feature folder's tests; the whole suite runs nightly on Python
3.12, 3.13 and 3.14. Don't run the whole suite while iterating. To re-pick the
core set after large changes, see `tools/test_selection/`.

**Show that a new test fails without your fix:**

```bash
python scripts/fails_first.py tests/test_core/reads/test_new_rule.py
```

It runs your tests against the last commit's `src/` in a temporary
worktree, and fails if they pass anyway. A test can pass vacuously when the mechanism never engages (in a
notebook, a statement faster than the persistence floor never reaches disk;
sleep `tests.conftest.ABOVE_PERSISTENCE_FLOOR_S` there. A `@cash.cache`
function persists however quick it is), when empty input satisfies the
assertion, or when it checks state instead of behaviour.

**Changing behaviour the docs describe:**

```bash
# claims resting on a file
python scripts/claims.py --report cash/cost_model.py
# fill new `@?` anchors
python scripts/claims.py --pin
# claims to re-read
python scripts/claims.py --queue
# refresh test counts and similar
python scripts/doc_numbers.py --update
```

[`tests/docs/README.md`](https://github.com/galgtonold/cash/blob/main/tests/docs/README.md)
explains claim anchors, skipped examples and derived numbers.

**Changing a memo or a fast path:** cash keeps many answers between calls
(the key of a hit met again, the code part of a key and the library versions
beside it, what a class folds to,
a stored analysis, a watched value's digest, a simulated cell), and each
must give what the slow path gives. Each has a switch that works the answer
out again behind every reuse and raises when the two differ. `CASH_VERIFY=1`
turns all of them on at once:

```bash
CASH_VERIFY=1 pytest tests/test_core/globals_and_closures \
    tests/test_core/arguments -m "not perf"
```

| Switch | Checks | Raises |
|---|---|---|
| `CASH_HITPATH_VERIFY` | a hit served without building its key, and a helper fold reused | `HitMemoMismatch` |
| `CASH_STATE_MEMO_VERIFY` | the remembered code part of a key | `StateMemoMismatch` |
| `CASH_CLASS_MEMO_VERIFY` | what a class folds to | `ClassMemoMismatch` |
| `CASH_LIBRARY_MEMO_VERIFY` | the installed library versions remembered beside a code part | `LibraryMemoMismatch` |
| `CASH_ANALYSIS_MEMO_VERIFY` | analysis answers reused in a process or read from the cache folder | `StoredReportMismatch` and its siblings |
| `CASH_CWATCH_VERIFY` | a digest the C extension's watchers call unchanged | `WatchMismatch` |
| `CASH_VERIFY_INCREMENTAL_SIM` | a notebook cell's simulation reused after an edit | fails the test (`tests/conftest.py`) |

Each exception is a `cash._verify.Mismatch`, and a key build that raises one
raises it to the caller of the cached function: it is not turned into a
warning and an uncached call, as other key-build errors are.
A switch set to `0` stays off under `CASH_VERIFY=1`. A checked run is several
times slower and does more work, so the work-count tests
(`tests/test_*/internals/`) are not run with it, and a script a test starts
with `run_python` does not inherit it. The nightly workflow runs the unit
suite and the integration core set this way (`self-check` in
`.github/workflows/nightly.yml`); a failure there that names one of the
exceptions above is a memo that disagreed with the slow path.

## Writing tests

| Folder | What goes there |
|---|---|
| `tests/test_core/<feature>/` | the decorator: `code_identity`, `globals_and_closures`, `arguments`, `reads`, `purity`, `results`, `reporting`, `config`, `project`, `watchers` (the C watchers' fast path) |
| `tests/test_backends/` | storage backends |
| `tests/test_notebook/<feature>/` | notebook unit tests, with a real IPython shell: `session`, `statement`, `calls`, `control_structures`, `upstream`, `lineage`, `files`, `modules`, `restore`, `analysis`, `values`, `randomness`, `badges` |
| `tests/test_ui/`, `tests/test_cli/` | the dashboard and explorer; the `cash` command |
| `tests/test_tooling/` | CI workflows, test selection, repository hygiene |
| `tests/test_notebook_integration/<feature>/` | real kernels over real notebooks, one folder per feature |
| `tests/docs/` | the documentation's examples and claims |
| `tests/test_wheel_gate/` | the built wheel in a fresh environment; skipped unless switched on |

Name a new file after the behaviour it checks and put it in the folder of the
feature it covers.

A notebook unit test uses the fixtures in `tests/conftest.py` (`mock_shell`,
`cash_magics`, `cash_instance`, `clean_backend`, `statement_processor`) and
runs a cell with `run_cash_cell`:

```python
from tests._cell_driver import run_cash_cell

def test_feature(cash_magics, mock_shell):
    mock_shell.user_ns["x"] = 10
    run_cash_cell(cash_magics, "y = x * 2")
    assert mock_shell.user_ns["y"] == 20
```

Pass `cells=[...]` when the upstream check needs the notebook's other cells.
Read state through `cash_magics.tracking_state` or
`cash_magics.cash_status("dict")`, not private attributes. A test that has
to pin how the work is done (a memo, a call counter, a spy on a private
method) goes in the `internals/` folder of `tests/test_core/` or
`tests/test_notebook/`, so a refactor knows which failures to expect.

A decorator test takes `disk_cash` (a `Cash` over a cache folder of the
test's own) or `cash_instance` (in memory). To show that a result survives
into the next process, run the script with `run_python` from
`tests/_scripts.py`; it gives every child the same clean environment (no
inherited `CASH_*` settings, no `.pyc` files, a timeout):

```python
from tests._scripts import run_python

def test_a_second_process_hits(tmp_path):
    (tmp_path / "job.py").write_text(JOB, encoding="utf-8")
    assert "RAN" in run_python("job.py", cwd=tmp_path).stderr
    assert "RAN" not in run_python("job.py", cwd=tmp_path).stderr
```

An integration test drives a real kernel with the `nb_runner` fixture:

```python
def test_feature(nb_runner):
    nb_runner.create_notebook(
        ["x = 10", "y = x * 2", "print(f'Result: {y}')"]
    )
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "Result: 20" in nb_runner.get_output(3)
```

Helpers such as `shows_cached` come from `tests._nbharness`.

The root conftest gives every test its own `CASH_CACHE_DIR` and fails a test
that leaves a `.cash/` folder in the checkout, or that discards a cache write.
A test that calls `InteractiveShell.instance()` must call
`InteractiveShell.clear_instance()` in teardown.

## Code style

- `ruff check` and `ruff format`, as configured in `pyproject.toml`.
- Type hints and docstrings on public functions and methods.
- Every statement cache key goes through `compute_cache_key()` in
  `cash.notebook.cache_key`, and every lineage write through `LineageStore`.
  Keys contain code and input lineages; files reach a statement key only
  through the lineage of the variable they were read into.

## Pull requests

1. Branch from `main`.
2. Add tests, and show they fail without the fix.
3. Run the checks above.
4. Update the documentation the change affects.
5. Describe what changed and why.

Commit messages use Conventional Commits (`fix:`, `feat:`, `docs:`, ...).

## Related

- [How cash is tested](how-it-works/testing.md): the suites, where each one
  runs, and their sizes.
- [How it works](how-it-works/overview.md): the two engines this page's
  directory map points into.
- [Versioning](versioning.md): what counts as public API, and so what a
  change may break.

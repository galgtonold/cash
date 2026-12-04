# Agent Instructions for Cash

> **Scope:** the single source of truth for AI coding assistants in this repo:
> GitHub Copilot, Claude Code (via `CLAUDE.md`), Cursor, Codex and others.
> Change conventions here, not in per-tool config.

## Project overview

Cash is a Python caching library with two entry points:

1. **`@cash.cache`**, a decorator that caches function results and tracks what they depend on.
2. **`%cash_on`**, IPython magics that cache Jupyter notebooks statement by statement.

It is published on PyPI as `cash-lib`. The version lives only in `src/cash/__init__.py`
(`__version__`); released versions and their notes are in `CHANGELOG.md`. Cash is
still `0.x`, so the cache format may change between minor versions.

Read these instead of relying on this file for details:

- `docs/contributing.md`: setup, the directory map, running and writing tests.
- `docs/how-it-works/`: how keys, lineage, invalidation and storage work.
- `pyproject.toml` (`[tool.pytest.ini_options]`) and `tests/conftest.py`,
  `tests/test_notebook_integration/conftest.py`: test settings, markers and fixtures.
  The kernel runner behind the integration fixtures is the `tests/_nbharness/` package.

## Commit messages

- **Never include `Co-Authored-By: Claude ...`** or any other AI-attribution trailer. Author the commit normally.
- Conventional-Commits prefixes (`feat:`, `fix:`, `test:`, `chore:`, `build:`, `ci:`, `docs:`, `refactor:`), optional scope (`feat(badge): ...`).
- Subject at most 72 characters, body wrapped at 72. Lead with *why*.
- One logical change per commit.
- Never reference the private tracker (see *Project management*).

## Architecture

Cash has two engines. The decorator keys a call on
`{function}:{state}:{dynamic}:{args}` and always writes the result to disk. The
notebook keys a statement on its source and the lineage of its inputs, and
decides per statement whether to persist. They share the hashing helpers, the
storage backends and the effect vocabulary (`effects.py`), not a key builder.

- **`src/cash/core.py`**: the `Cash` class and `@cash.cache`: its settings and
  the wiring of the objects below.
- **`src/cash/decorator/`**: the objects `Cash.__init__` builds and wires together.
  Each one takes what it uses as constructor arguments; there are no mixins and no
  shared `self`. `FunctionRegistry` holds the cached functions and their analysis.
  `Wrappers` (`wrappers.py`) builds the function `@cash.cache` returns.
  `KeyBuilder` and `CallRunner` (`runtime.py`) build the key and run a call.
  `ResultStore` stores results, and `Explainer` answers `f.explain()`.
  `Maintenance` deletes entries and `RunSummary` prints the end-of-run table.
  The key folds: `closure_fold.py` (captures and defaults), `globals_fold.py`
  (the globals a function reads, through `global_reads.py`,
  `global_values.py`, `class_data.py` and `module_attrs.py`), `code_args.py`,
  `code_surface.py` (code reached from a value), `function_identity.py`
  (source and bytecode fingerprints), `environment_fold.py` and
  `arg_hashing.py`.
- **`src/cash/backends/`**: storage backends. `factory.py` maps a `TierConfig.type`
  (`memory` / `file` / `sqlite` / `redis` / `s3` / `tiered`) to a class. The default is
  `TieredBackend([InMemoryBackend, FileBackend])`.
- **`src/cash/config/`**: the settings. `schema.py` holds `CashConfig` and
  `TierConfig` and what each value may be; `sources.py` reads a config file and
  the `CASH_*` variables; `resolve.py` merges the layers (`get_config`);
  `template.py` writes the documented config file. `env_names.py` lists the
  `CASH_*` switches that are not settings; a new switch is added there, or a
  mistyped setting cannot be told from it. Which keys a tier type uses
  is `backends/factory.py`'s `TIER_FIELDS`. Byte sizes (`"2GB"`) are read and
  formatted in `units.py`.
- **`src/cash/tracking/`** and **`src/cash/analysis/`**, plus `purity.py`,
  the value hashing modules and `cost_model.py` at the top level: the layer that
  the decorator and the notebook share. `canonical_form.py` is the form a key
  pickles a value in, `content_hashers.py` the per-library hashes of frames,
  arrays and tables, `value_hash.py` the notebook's value hash (`compute_hash`),
  `mutation_fingerprint.py` the in-place-edit digest and `sizing.py` how big a
  value is. Code identity is split the same way: `source_norm.py` reduces source
  text to its canonical form, `source_reading.py` reads source files (memoised
  per settled file version), `code_digest.py` builds `callable_identity` and
  `module_identity` from the two, `loaded_code.py` checks the running code
  against disk and `process_start.py` says when the process started.
  `tracking/` records what a computation depends on at run time (file reads and snapshots, function source, randomness);
  `analysis/` is static analysis (statement inputs and outputs, `# @cash:`
  annotations, cacheability, the purity analysis of a decorated function).
  The purity analysis is `purity_analyzer.py` (the report memo) running
  `helper_walk.py` (the walk that keys and audits each helper), with the body
  rules in `purity_visitor.py` and the report types in `purity_report.py`.
  `effects.py` names the calls that write files,
  send requests, read the clock or the environment; the decorator warns on
  them and the notebook refuses to cache them.
- **`src/cash/notebook/`**: the notebook subsystem. Its large parts are packages:
  `ipython/` (`CashMagics`, the cell executor, and `CashSession`, the one
  owner of the session statistics), `statement/` (`StatementProcessor`
  and its siblings), `upstream/` (`UpstreamChecker`, `NotebookSimulator` and
  the parts it wires together: `VirtualLineage` for the forward simulation,
  `StatementLineage` for one statement's key and lineages, `CacheProbe` for
  backend reads, `SimulatedCallables`, `ControlSimulation`, `CacheRestorer`),
  `control_structures/` (per-iteration loop and branch caching)
  and `badge_renderer/`. `cache_key.py` and `lineage_store.py` hold the rules below.
- **Layering:** `notebook/` imports `core` and the shared layer, never the reverse.
  Outside `notebook/`, only the magics loaders (`Cash.register_magic`,
  `load_ipython_extension`, `nbconvert`) import it, so `@cash.cache` runs without
  the notebook package (`tests/test_core/project/test_decorator_without_notebook.py`).
  That test lists the few imports inside functions that still break the rule
  (the id() check of a result is one); the list may only shrink.

### JupyterLab extension (`labextension/`)

The only non-Python part. It sends the notebook's unsaved cell sources over the
`cash_live_cells` comm that `notebook/live_cells.py` receives, the only way cash
sees an edit not yet written to the `.ipynb`.

Node is never needed to install, test or build the wheel: the bundle is
committed under `src/cash/labextension/`. Only after changing
`labextension/src/index.ts`, run `cd labextension && npm install && npm run build`
and commit the regenerated bundle. `comm.commsOverSubshells = 'disabled'` in that
file is load-bearing and guarded by a build script and
`tests/test_notebook/session/test_labextension_packaging.py`; read `labextension/README.md`
before touching it.

### C extension (`src/cash/_c/`)

Optional: `hatch_build.py` compiles it into `cash._cwatch` on CPython,
and a failed compile builds a pure-Python wheel instead. Import it only
through `cash._native` (`cwatch` is the module or None, `REASON` says why
not; `cash info` and `%cash_status` show it). `CASH_PURE_PYTHON=1` leaves it
out at build and at run time. Every key and digest must be the same with and
without it.

## Critical conventions

### Unified cache-key computation

**Every statement cache key goes through `compute_cache_key()` in
`cash.notebook.cache_key`.** Never build a key anywhere else. The decorator's
key has its own single builder, `KeyBuilder.build` in
`decorator/runtime.py`, which both a call and `explain()` use, so `explain()`
predicts the key the call looks up.

Keys are computed at runtime (`_analyze_and_hash` in `statement/processor.py`),
during upstream simulation and virtual restore (`StatementLineage.apply` in
`upstream/statement_lineage.py`, `try_virtual_restore` in
`upstream/cache_restore.py`) and for call units (`call_key.py`). If two of these disagree, a kernel restart turns into cache
misses or stale values; that has caused critical bugs more than once. To change
the key, change only `compute_cache_key()`, and add tests next to
`tests/test_notebook/upstream/test_virtual_restore_modules.py`.

A key is `{namespace}:{sha256(...)}`, where the namespace is `stmt` for statements
and `call` for call units, and the hash covers the statement's source hash, the
lineage of each input, the source of called functions and modules, and the
statement's occurrence index in the cell.

### Lineage

- A variable's **lineage hash** stands for its full dependency chain: the code that
  produced it plus the lineages of its inputs.
- `LineageStore` (`notebook/lineage_store.py`) is the one place lineage is read and
  written. `LineageStore.resolve` applies the priority order: the simulation's
  `virtual_lineage` first, then the store (`variable_lineage`), then the object's
  tag (`cash.lineage_tag.own_tag`), then `compute_hash_fn(value)`.
- Neither path writes onto a user's object: tags live in the side table of
  `cash.lineage_tag` (`set_tags`), keyed by identity. The notebook's lineage
  store (`tag_value`) replaces whatever tags the decorator left, so the
  latest writer wins. Read tags only through `own_tag`, never `getattr`.
- The simulator also tracks `executed_cell_codes` (variable to the code that last
  produced it) and `executed_input_lineages` (variable to the input lineages used).
- The runtime and the upstream simulation must derive every lineage from the
  same strings. A probe that inspects a live object (a mutation observed on a
  receiver, a drained iterator, a view's base) records its verdict for the
  simulation to read back; it never recomputes a source hash or feeds
  `compute_cache_key`.

### Module-level memos in the notebook path

A dict, list, set or memo object kept at the top level of a `cash.notebook`
module outlives the session that filled it. Each one is listed with its
scope (`statement`, `cell`, `session`, `process` or `block`) in
`notebook/memo_lifetimes.py`, and `cash.reset_session()` clears the session's
through `cash._memo_registry.reset`. A new one gets an entry there
(`tests/test_notebook/internals/test_memo_lifetimes.py` fails otherwise), and
may be given a scope a reset clears only if dropping an entry can cost a
recomputation or a miss and nothing else.

### Broad handlers in key-deciding code

In a module that builds a key, a digest or a lineage, a broad
`except Exception` says on its `except` line which way it fails:
`# noqa: BLE001 - fails closed: <why>` when the failure costs a miss, an
uncached run or a value hashed again, `fails open: <what goes unkeyed>` when
it could let a stale result through. A new handler should fail closed; one
that fails open is counted per module in
`tests/test_tooling/test_a_broad_handler_in_a_key_module_says_which_way_it_fails.py`,
which also lists the modules held to this.

### pandas internals

pandas is not a dependency, so a user's upgrade decides which pandas cash
meets. Every private pandas attribute (`_mgr`, `_ndarray`, `_pa_array`, ...)
and private module (`pandas.core.*`, `pandas._libs.*`) is spelled in
`src/cash/_pandas_compat.py` only: call an accessor from there, or add one
(`tests/test_tooling/test_pandas_internals_have_one_home.py`). The frame memo
(skip hashing a frame nothing wrote to) is used only with a pandas no newer
than `NEWEST_TESTED` there and only after its start-up check passed; a new
way to write into a frame's memory goes into `WRITE_ROUTES`, which that
check and the nightly `pandas-prerelease` job run.

### Cache metadata

Inside cash, entry metadata is a frozen dataclass (`CacheMetadata` for the
decorator, `StatementCacheMetadata` for the notebook). Into and out of every
backend it is a plain dict: `to_dict()` just before `backend.set`, `from_dict()`
just after `backend.get`. Backends never see the dataclass, and `from_dict`
ignores keys it does not know. A change to the on-disk format bumps
`CACHE_FORMAT_VERSION` (`backends/cache_dir.py`); a cache written in another
format is cleared on first open.

## Testing

- **Set up each work stream with `python tools/dev_env.py create <dir> --branch <b>`**
  (a worktree, its own `.venv`, editable install, C extension built), and run
  `python tools/dev_env.py check <dir>` before trusting a test run: it fails when
  `import cash` or the `python3` kernel loads another checkout's cash, the C
  extension is stale, or the disk is nearly full. `clean <dir>` removes it.
- **Every feature and bug fix needs a unit test, and an integration test when it
  touches notebook behaviour.**
- Unit tests live in feature folders: `tests/test_core/`, `test_backends/`,
  `test_notebook/`, `test_ui/`, `test_cli/`, `test_tooling/` (CI, test selection,
  hygiene), plus `tests/docs/`. Each is a package; put a new file in the folder
  of the feature it pins, named after the behaviour, not at the top of `tests/`.
  `test_core/` and `test_notebook/` are split once more by feature
  (`test_core/code_identity/`, `test_core/reads/`, `test_notebook/upstream/`,
  ...); a new file goes in one of those sub-folders, never at their top.
- Notebook unit tests use a real IPython with the one `MockShell` in
  `tests/conftest.py`, through its fixtures: `mock_shell`, `clean_backend`,
  `cash_instance`, `cash_magics` (as `%load_ext cash` leaves it) and
  `statement_processor`. Run a cell with `run_cash_cell(cash_magics, code)` from
  `tests/_cell_driver.py`; pass `cells=[...]` when the upstream check needs the
  notebook's cells. Do not copy the shell or build another `CashMagics` over an
  in-memory Cash: a test that needs other settings (a disk cache, `persist_all`,
  a second kernel over the same cache dir) builds that one difference on the
  shared fixtures and says why. Read state through `magics.tracking_state` and
  `%cash_status` (`cash_status("dict")`) where they have it, not private
  attributes, and take the processor and the Cash from the
  `statement_processor` and `cash_instance` fixtures. A test that must pin
  how the work is done (a memo, a call counter, a spy on a private method)
  goes in `tests/test_core/internals/` or `tests/test_notebook/internals/`,
  where a refactor expects failures. Use `tmp_path` for files. Never mock
  `IPython` in `sys.modules`.
- Decorator unit tests use `disk_cash` (a `Cash` over `tmp_path/.cash`) or
  `cash_instance` (in memory). A test that runs a script in a fresh
  interpreter calls `run_python` from `tests/_scripts.py`, never
  `subprocess.run` with an environment of its own: it drops inherited
  `CASH_*` settings, writes no `.pyc`, puts the cash under test on the path
  and sets a timeout. Write plain pytest functions or classes, not
  `unittest.TestCase`, so the shared fixtures reach them.
- The root conftest points `CASH_CACHE_DIR` at a per-test directory under the
  pytest base temp, and fails a test that leaves `.cash/` in the checkout. A test
  of the default cache location must set or clear `CASH_CACHE_DIR` itself.
  It also sets `_CASH_TEST_WALK_CEILING` to the base temp: cash's walk up for a
  project marker, a `pyproject.toml` or an existing `.cash` stops there, so a
  test's script never finds (or format-clears) a cache above the base temp.
- Integration tests live in `tests/test_notebook_integration/<feature>/`, one
  folder per feature (`basics`, `loops`, `upstream`, `restart`, `files`,
  `calls`, `language`, ...; each folder's `__init__.py` says what it covers).
  Add a test to the file whose name says the behaviour it checks, or start a
  file named that way; never name a file after the sweep or review that found
  the bug.
- Integration tests use `nb_runner`, which
  drives a real kernel over a real `.ipynb`: `create_notebook`, `load`,
  `start_kernel`, `run_all` / `run_cells` (1-based), `set_cell_source`,
  `get_output`, `peek` (`tests/_nbharness/runner.py`). Import helpers such as
  `shows_cached` from `tests._nbharness`, never from a conftest. Assert on
  `get_output(n)` for what the user sees and on `nb_runner.peek(expr)` for
  kernel state: a cache hit replays stdout, so printed
  output can describe the value from when the entry was written.
- Do not count executions of a cached callee with a counter it writes itself; the
  write is restored on a hit. Count with an `os.open`/`os.write` append in a
  function, with `# @cash:assume-safe` on the `os.open` line:
  `fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT)  # @cash:assume-safe`.
  Cash counts that append as a write like any other (a notebook statement calling
  the helper would run every time, a decorated function would warn); the waiver,
  the documented one for a write a hit may skip, keeps it out of what is tested.
  Never put it on a cell's top-level line, where it caches the statement, and do
  not use `builtins.open` (the file tracker turns a read mode into a dependency).
- After every test the root conftest empties cash's process-wide memos and
  IPython's output history and drops the exit hooks of collected `Cash`
  instances (`tests/_between_tests.py`): an xdist worker's heap otherwise
  grows with every test, and every heap read cash makes slows with it. No
  test may count on a memo an earlier test filled.
- `InteractiveShell.instance()` creates a process-wide shell. A test that calls it
  must call `InteractiveShell.clear_instance()` in teardown, as
  `tests/docs/_harness.py` and `benchmarks/tests/conftest.py` do.
- Settings live in `pyproject.toml`: xdist workers and scheduler, reruns for
  kernel-boot failures, the 30 s per-test timeout (override with
  `@pytest.mark.timeout(...)`), strict xfails, and the markers. Use `-n 0` to
  debug. Integration workers reuse one warm kernel per worker; mark a test
  `fresh_kernel` when it needs a real restart, or set `CASH_TEST_REUSE_KERNEL=0`
  to rule out cross-test contamination.
- Whether an entry reaches disk weighs the time its write takes, which cash
  measures. The suite pins that rate instead (`CASH_TEST_WRITE_MIB_PER_S`,
  1024 MiB/s, set by `tests/conftest.py` and every test kernel), so a loaded
  machine does not change what is stored. A test about the write cost sets
  its own rate, or deletes the variable to measure.
- `perf` marks wall-clock threshold tests; CI's unit job skips them.
- CI (`ci.yml`) has two tiers: pushes to the merge branch (`claude/batch` and a number)
  run a smaller, sharded matrix that fits the free runner limits (Windows on
  the newest Python only); `main`, pull requests and runs by hand run every OS and Python.
  Other branches run CI only by hand (workflow_dispatch). Run the full tier
  by hand on the merge branch before moving main.
  `benchmarks/tests/` tests the benchmark tooling and runs separately.
- Before moving main: `python tools/test_selection/impacted.py --run`. It runs
  the tests whose recorded coverage reaches the diff from `origin/main`
  (map: `impacted.py build`, nightly; `--file-level` without one; see
  `docs/how-it-works/testing.md`).

### Performance checks

- **Work counts** (`tests/test_*/internals/test_work_counts.py`, counters in
  `tests/_work_counts.py`): bytes hashed and pickled, deepcopy steps, statements
  run, calls keyed, asserted under generous bounds in ordinary unit tests. A
  change that makes cash do more work fails CI there, with no timer. Add one
  when you fix a slowdown whose cost can be counted.
- **Speed set** (`python benchmarks/speed_set.py [--quick] [--json F]`, ~4 min,
  `--quick` ~1.5 min): ~30 scenarios from real use, each reported as the ratio
  cash / plain Python measured in the same process, so it compares across
  machines. Scenarios live in `benchmarks/_speed_scenarios.py`.
- **A/B** (`python benchmarks/speed_compare.py [A] [B]`, default `main HEAD`;
  `WORKTREE` = uncommitted `src/`): runs the speed set against each ref's
  `src/` (temporary git worktrees, `PYTHONPATH`), alternating A B B A, and
  exits 1 when a ratio rose more than 20% (`--threshold`), every round
  agreeing. About 8 min with the defaults; on a busy machine, `--rounds 3`.
- **Per-test durations** (`python benchmarks/durations_diff.py results.xml`):
  compares a run's `--junitxml` with the last run saved in
  `~/.cash-test-durations` (`--store`), flags tests >2x and >1 s slower,
  then saves this run as the new baseline.

On Philipp's PC, the full run ends with both, after the suite (never at the
same time as it or another long job): run the suite with
`--junitxml=<temp>/full.xml`, then
`python benchmarks/durations_diff.py <temp>/full.xml --label <sha>` and
`python benchmarks/speed_compare.py main <branch head>`, and report what
either flags.

### Choosing integration tests

Never run the whole integration suite while iterating; it takes a long time.
Run the files whose names match what you changed, at most about ten; the
feature folders (`tests/test_notebook_integration/loops/` and so on) are where
to look for them. For a
broader check, run the core set, the same one CI runs on every push:

```bash
pytest @tools/test_selection/core_set.txt
```

The core set is the few hundred integration tests that together cover every
line, feature, feature pair and step sequence the whole suite covers, plus at
least 5% of each feature folder's tests. The whole suite runs nightly in
shards on Python 3.12, 3.13 and 3.14 (`.github/workflows/nightly.yml`), on the
merge branch when it is scheduled and on the chosen branch when started by
hand; to run one shard locally, add `-p tools.test_selection.shard --shard=2/6` to
`python -m pytest tests/test_notebook_integration`.

To re-pick the core set after the suite has changed a lot:

```bash
python tools/test_selection/run_baseline.py   # the whole suite once, with per-test coverage (slow)
python tools/test_selection/select_core.py    # re-pick from an existing baseline
```

`select_core.py` greedily picks the passing tests that add new covered lines,
features, feature pairs or step sequences per second of runtime, and writes
`.testsel/core_set.txt` plus a report. Copy both over the committed ones in
`tools/test_selection/`. It then tops each feature folder up to the 5% floor.
After adding many tests to one folder without a new baseline,
`python tools/test_selection/select_core.py --top-up` adds what the floor
asks for to the committed list; run the tests it prints before committing.

A workflow names each action by commit hash with the version in a comment
(`uses: actions/checkout@<40 hex> # v6`), and sets `permissions: contents:
read` at the top; a job that needs more asks for it itself.

### Before reporting work as done

1. Run the unit tests for the area you touched (`pytest tests/test_notebook/` for notebook work).
2. Run the relevant integration tests, chosen as above.
3. Show that a new test fails without the fix: `python scripts/fails_first.py <test file>`.
   It runs the tests against the last commit's `src/` in a temporary worktree and fails if any pass anyway. Common ways a
   test passes vacuously: the mechanism never engages (in a notebook, a
   statement or call unit faster than the persistence floor is never written
   to disk; sleep `tests.conftest.ABOVE_PERSISTENCE_FLOOR_S` there. A
   `@cash.cache` function persists however quick it is, so decorator tests
   need no such sleep), empty input satisfies the assertion, a different gate
   stands in for the real one, or state is checked instead of behaviour. Give
   every filter or exclusion a positive control.

### Debugging

`%cash_debug on` prints the cache decisions, with prefixes such as `[UPSTREAM]`,
`[UPSTREAM_DEBUG]`, `[CACHE_KEY]`, `[CONTROL]` and `[TIMING_PROXY]`. In VS Code,
reproduce notebook bugs with the built-in notebook tools, not a Jupyter MCP
server, then pin the fix with an `nb_runner` test. Keep throwaway scripts in
`scratch/` at the repo root (gitignored).

## Writing documentation

- **Know the audience.** Every page in the nav outside the *Project* tab is for
  users: it describes behaviour and what to do about it. No private names
  (`_anything`), class or method walkthroughs, test-file references or GitHub
  source links there. Contributor material goes in `docs/contributing.md`,
  `tests/docs/README.md` or this file.
- **Keep the two paths apart.** Right after the H1, every page states its path
  in a box: `!!! info "Applies to: decorator"`, `"Applies to: notebook"` or
  `"Applies to: both paths"`, plus one line saying who it is for. (Not on the
  mkdocstrings `api/*` pages, which use one sentence, and not on
  `for-coding-agents.md`, which must stay byte-identical to `_agent_guide.py`.)
  A decorator page must be usable without notebook knowledge: no `%cash_*`,
  `# @cash:` annotations or badges. A notebook page does not wander into the
  decorator; the bridge is *Moving to a module*. On a both-paths page, put
  path-specific content in content tabs labelled exactly `=== "Decorator"` then
  `=== "Notebook"`, so the reader's choice follows them across pages.
- **Present tense, current behaviour.** No "used to", "no longer",
  "previously", "was fixed", migration notes for old versions, incident or
  user-testing stories, or tracker ids. History belongs in `CHANGELOG.md`.
- **One home per rule.** State a rule once, on the page that owns it, and link
  there from anywhere else with one sentence.
- **Never cite a line number** (`` `core.py:1234` ``) in a published page;
  `tests/docs/test_doc_claims.py` fails on it. Name the symbol instead.
- **Derive numbers about the repository** (test counts, the CI matrix) with
  `<!-- docnum:NAME -->` markers; `python scripts/doc_numbers.py --update`
  fills them and CI checks them.
- **Anchor every mechanism claim** to the source that decides it:
  `<!-- claim: cash/core.py:Cash.cache @? -->`, then `python scripts/claims.py --pin`.
  Prefer a value anchor (`== 0.01`) when the prose quotes a constant.
- Before changing code, `python scripts/claims.py --report <src file>` lists the
  claims that rest on it.
- Full guide: `tests/docs/README.md`.

## Project management

**Two trackers, different jobs.** Use the right one:

| tracker | what goes there |
| --- | --- |
| **`galgtonold/cash-tracker`** (private) | Everything internal: bugs, follow-ups, tech debt, roadmap. This is the single source of truth for planning. |
| **`galgtonold/cash`** (public) | Only issues filed by outside users — the README's bug-report link, the badge's "Report a bug" button, the links at the end of `%cash_help`. Do not file internal work here. |

Board: <https://github.com/users/galgtonold/projects/1> (private) — views *All work*, *Board*, *High priority*, *Correctness*, *Docs*.

**Never reference a private tracker issue from the public repo.** No `Fixes cash-tracker#12` in a commit that lands on `galgtonold/cash`, no private issue numbers in public PR descriptions or CHANGELOG entries. A public reader cannot open them, so it reads as noise. Describe the change on its own terms instead.

Do **not** create or resurrect roadmap markdown. The old `planning/ROADMAP.md` no longer exists in the working tree at all (neither `planning/` nor `planning/archive/` is present) — if you need that history, read it out of git, and do not recreate the directory.

**Behavioral rules for AI assistants (do these without being asked):**
1. **Look in the tracker by default.** Before proposing what to work on, run
   `gh issue list --repo galgtonold/cash-tracker --state open --label prio:high`
   (and drop the label filter for the full picture). Don't ask the user to paste issue state — fetch it.
2. **Auto-create on flag.** The moment you notice deferred work, an out-of-scope fix, a real bug, or a "do this later" — file it immediately (don't let it die in chat):
   `gh issue create --repo galgtonold/cash-tracker --title "..." --body-file <file> --label "prio:medium" --label "type:bug"`
   Best-guess priority is fine. Better an imperfectly-triaged issue than a lost one.
3. **Cross-check on reference.** When the user mentions an issue — by number or description — read it (`gh issue view <n> --repo galgtonold/cash-tracker`) and work from its current state and comments, not from memory. **Ticket claims are unreliable**: roughly a third describe code that has since changed. Verify against the source before acting on a description.
4. **Close with evidence.** When work is verified, close the issue with a comment naming what you checked (`--reason completed --comment "..."`). Don't close silently, and don't delete.

**Historical Linear ids.** Issues lived in Linear (team `Cash`, prefix `CAS`) until 2026-08-21, when all 68 open ones were migrated. Old commit messages and `CHANGELOG.md` entries still cite ids of the form `CAS-<n>`; those are **not** GitHub issue numbers. Every migrated issue carries a canonical footer instead, so map an old id to its issue with (put the number in for `<n>`):

```bash
gh issue list --repo galgtonold/cash-tracker --state all --limit 300 \
  --json number,title,body \
  --jq '.[] | select(.body | contains("Migrated from Linear `CAS-<n>`")) | "#\(.number) \(.title)"'
```

Match on the **backticked** id, not a bare search: `--search` returns every issue that merely mentions the id, and an unanchored regex matches a longer id that starts with the same digits. The footer format is uniform across all 68 precisely so this stays a one-line exact lookup — keep it that way when filing new issues.

Nothing else in the repo cites a tracker id or a user-testing round: `tests/test_tooling/test_repo_hygiene.py` fails on one anywhere outside `CHANGELOG.md`. Say what a change protects instead.

**Structure:**
- **Priority** — `prio:high` / `prio:medium` / `prio:low`. Every issue has exactly one.
- **Type** — `type:bug`, `type:feature`, `type:improvement`, `type:docs`, `type:tech-debt`.
- **Workstreams** — `correctness` (can serve a stale or wrong result), `cache-perf`, `release`.
- **Area** — `area:notebook`, `area:decorator`, `area:backends`, `area:badge`, `area:tests`. Optional.
- **`known-limitation`** is load-bearing (it replaces Linear's `xfail`): an issue with it maps to a `pytest.mark.xfail` in the suite, and closing it means flipping that marker to a passing test. Some are *documented limitations we do not intend to fix* — read the body before "fixing" one.

**Other:**
- **Breaking changes**: Document in `CHANGELOG.md` under the upcoming version and call them out in the PR description.
- **Version control**: Commit in logical chunks with clear messages (see *Commit messages* section above).

## Release process

When asked to cut a release or bump the version:

### 1. Pick the version

- Bug fixes only: bump the patch number.
- New features: bump the minor number.
- Breaking change: while `0.x`, bump the minor number and list it under **Breaking**.
- Go to 1.0 only once the API is one we are willing to freeze.

Never reuse a version that was published. The numbers under *Pre-release
development history* in `CHANGELOG.md` were never published. Prefer final
versions over `bN`/`rcN`: pip ignores pre-releases without `--pre`.

### 2. Clear the doc-claim queue

```bash
python scripts/claims.py --queue
```

It must print `No drifted claims.` For each entry, re-read the claim against the
code (`--accept <page>` shows it), then fix the prose or re-pin with
`--accept <page> --yes`. Do this before the CHANGELOG: a wrong claim is often a
**Fixed** entry. `publish.yml` re-runs this check with `CASH_CLAIMS_STRICT=1` and
blocks the release on drift.

### 3. Write the CHANGELOG entry from `git log`

```bash
PREV=$(git describe --tags --abbrev=0 2>/dev/null || echo "")
git log --no-merges --pretty=format:"%h %s" ${PREV:+$PREV..HEAD}
```

The log is the source, not the output. Read the whole range (and the diff when a
subject is unclear), then write notes a user wants:

- Ground every entry in the log; never describe a change that is not in the range.
- One entry per user-visible change, however many commits it took.
- Leave out test, CI, refactor and build changes with no user-visible effect.
- Lead with what changed for the user and why it matters.

Sort into Keep-a-Changelog sections, using prefixes as a hint: `feat` → **Added**,
`fix` → **Fixed**, user-visible `refactor`/`perf`/`build`/`chore` → **Changed**,
`!` or `BREAKING CHANGE:` → **Breaking** (first). Add the section as
`## [X.Y.Z] - YYYY-MM-DD` below `## [Unreleased]`, above the previous release.
Leave *Pre-release development history* untouched. **The user reviews the entry
before it is committed.**

### 4. Bump the version

Edit only `__version__ = "..."` in `src/cash/__init__.py`. `pyproject.toml` reads it
(`dynamic = ["version"]`, `[tool.hatch.version]`); never add a `version =` line there.
`tests/test_core/project/test_docs_version_currency.py` fails if a user-facing page names
another version.

For a new minor version, measure the per-call cost again on a quiet machine
and refresh the pages that quote it (the benchmarks page, *Why cash*, the
FAQ, the threads guide):
`python benchmarks/measure_call_cost.py --out benchmarks/call_cost.frozen.csv`,
then `python scripts/doc_numbers.py --update`. The same test file fails while
the CSV names another minor version.

Then move the try-it notebooks to the new version: run
`python scripts/build_try_cash_colab.py` and set the `cash-lib~=X.Y.0` pin in
`binder/requirements.txt`. `tests/docs/test_try_cash_notebooks_in_sync.py`
checks both.

### 5. Build and verify, always into an empty `dist/`

```bash
rm -rf dist/            # python -m build adds to dist/, it never clears it
python -m build --sdist
CASH_PURE_PYTHON=1 python -m build --wheel   # the universal wheel, without the C extension
ls dist/                # exactly two files, both X.Y.Z: the py3-none-any wheel and the sdist
```

These are what `publish.yml` builds itself. The platform wheels with the C
extension (`hatch_build.py` compiles it; plain `python -m build` on
CPython gives one for this machine only) come from
`.github/workflows/wheels.yml`, which `publish.yml` runs: cibuildwheel on
Linux, macOS and Windows runners, each wheel running the C extension's
tests on its own platform (`tests/_wheel_selftest.py`). Run that
workflow by hand before tagging when the C sources or the build changed.

- `pytest tests/test_notebook -x`
- `twine check dist/*`
- The wheel gate, against that wheel:
  `python scripts/wheel_gate.py --wheel dist/cash_lib-X.Y.Z-py3-none-any.whl`
  (or `CASH_WHEEL_GATE=1 pytest -m wheel_gate tests/test_wheel_gate -n 0`). It
  installs the wheel into a fresh venv and drives a real Jupyter server through
  kernel restarts, which no other suite does. It exits 0 only when every
  scenario matches its recorded baseline. The nightly workflow runs it too;
  check that its last run on the commit you tag is green.
- In a fresh venv, `pip install dist/cash_lib-X.Y.Z-py3-none-any.whl`, then
  `python -c "import cash; print(cash.__version__)"` prints `X.Y.Z`.
- In that venv, `pip install "jupyterlab>=4,<5"` and `jupyter labextension list`
  must show `cash-live-cells ... enabled OK (python, cash-lib)`. `publish.yml`
  repeats both checks on the wheel it builds and uploads nothing if either
  fails, or if `__version__` does not match the release tag.

### 6. Commit and tag

```bash
git add src/cash/__init__.py CHANGELOG.md
git commit -m "release: X.Y.Z"
git tag vX.Y.Z
```

If any commit landed after step 2 (a CI fix, say), run
`python scripts/claims.py --queue` again on the commit you tag: `publish.yml`
blocks on drift that CI on `main` only reports.

Push only after the user confirms. Pushing the tag does not publish:
`publish.yml` runs on a published GitHub Release (or a manual dispatch).

### 7. Publish

Publish by creating the GitHub Release, which runs `publish.yml` from a fresh
checkout. Only if that workflow is broken, upload by hand, naming both files
explicitly and never `dist/*`: a PyPI version can never be uploaded again, and a
stale `dist/` has held old builds that a glob would have published.

```bash
twine upload dist/cash_lib-X.Y.Z-py3-none-any.whl dist/cash_lib-X.Y.Z.tar.gz
```

Afterwards, check that `pypi.org/project/cash-lib/X.Y.Z/` is live and
`pip install cash-lib==X.Y.Z` resolves on a clean machine.

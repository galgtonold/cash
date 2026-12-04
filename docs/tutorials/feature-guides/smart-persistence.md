# Restarts and persistence

!!! info "Applies to: notebook"
    Notebooks with `%cash_on`. What survives a kernel restart, and how to keep
    more of it.

cash keeps every cached statement in memory for the rest of the session and
writes the ones worth keeping to disk. After a kernel restart, only what is on
disk comes back.

## What survives a restart

A statement's result goes to disk when it took more than **0.1 s** to compute,
reading it back is clearly faster than computing it again, and one re-run
saves more than writing it takes on this machine. Quicker results
stay in memory, and results under 10 ms are not stored at all. The
[cost model](../../cost-model.md) has the exact rules and the settings that tune
them.

<!-- claim: cash/backends/memory_backend.py:_hit_no_faster @5532d7f8, cash/backends/memory_backend.py:_slower_than_its_compute @baa0aba7, cash/backends/memory_backend.py:restored_no_faster @cdf958e0 -->
An object that takes as long to load as to compute is not kept at all. Some
objects rebuild their data when they are loaded: a fitted statsmodels result,
for example, rebuilds its design matrix. cash keeps such an object as the
bytes it is written to disk in, and times reading it back: in memory when it
stores it, and on disk the first time a hit reads it. When that read was no
faster than running the statement, cash drops the entry from where it was
read and the statement runs again next time; the next object of that class is
judged by the time it took, before it is stored. Until an object of a class
has been read back, the size-based [cost model](../../cost-model.md) judges
it, so the first one may be written to disk and restored slowly once. A value you mark
`# @cash:persist` is kept regardless.

With `%cash_badge print` each row shows where its result went. Here `slow`
takes 0.3 s and `mid` 0.05 s:

```text title="Output"
[Cash] EXECUTED (0.37s)
  EXECUTED: a = slow(1)  (0.30s) -> RAM+DISK
    sub-call slow(1): 0/1 hit
  EXECUTED: b = mid(2)  (0.05s) -> RAM
    sub-call mid(2): 0/1 hit
  EXECUTED: c = a + 1  (0.00s)
  intercepted calls:
    slow() [intercepted]: counted in the sub-call lines above (0.300s)
    mid() [intercepted]: counted in the sub-call lines above (0.050s)
```

After a restart, the same cell restores `a` and runs `b` and `c` again:

```text title="Output"
[Cash] CACHED (1 restored, 2 ran; 0.06s, saved 0.29s)
  CACHED: a = slow(1)  (saved 0.30s)
  EXECUTED: b = mid(2)  (0.05s) -> RAM
    sub-call mid(2): 0/1 hit
  EXECUTED: c = a + 1  (0.00s)
  intercepted calls:
    mid() [intercepted]: counted in the sub-call lines above (0.050s)
```

The HTML badge shows the same with the storage dots on each row.

## How a restart picks up

Run any cell after a restart. cash works out which variables the cell needs,
checks that the code and files behind each one are unchanged, and restores them
from disk instead of running the cells that built them. A deep pipeline comes
back in the time it takes to read the results. Whatever it cannot restore, such
as a value that was kept in memory only, it computes by running the statements
that produced it. See
[Picking up after a kernel restart](../../how-it-works/notebook-path.md#picking-up-after-a-kernel-restart).

cash finds those statements in the notebook file. A headless run (papermill,
nbconvert, CI) has no notebook file, so there a cell run on its own after a
restart does not get the values the cells above it built: run from the top.
See [Running a notebook headless](../../notebook_caching_api.md#running-a-notebook-headless).

<!-- claim: cash/notebook/statement/rebuild_cost.py:RebuildCostLedger.end_cell_persistence @1dbec4d2 -->
**A cheap value over expensive inputs is written too.** `latest =
sales["week"].max()` takes milliseconds, but after a restart `sales` may be gone,
and so is everything it was built from. So at the end of each cell, cash adds up
what rebuilding each value would cost after a restart (the statement plus every
statement behind it that is not on disk) and writes the value when reading it
back is cheaper. An import of a module counts for nothing there: a restart runs
it again whatever is on disk. Only the version the cell ends with is written: a name the cell
assigns three times is stored once.

<!-- claim: cash/notebook/upstream/simulator.py:NotebookSimulator.plan_cell_run @80ed16ff -->
Running such a cell again after a restart restores the last versions it has on
disk and runs only the statements they do not cover, in order, and those below
a restore that read a name it binds again (`held = {id(df): "df"}` below a
restored `df`), so they see the new object, as in a plain run. What the
skipped statements printed is shown again, as for any restored statement.

## Keeping more

To store a result on disk however quick it was, mark the statement:

<!-- test:skip reason="illustrative: build_lookup and raw are the reader's own" -->
```python { .nb-cell }
# @cash:persist
lookup = build_lookup(raw)  # 50 ms, but needed after every restart
```

`%cash_persist on` does the same for every statement until `%cash_persist off`.
It suits a benchmark or a reproducible run; for everyday work it fills the disk
with values that are faster to compute than to read.

A slow cell made of cheap parts is a common surprise: a cell of 120 independent
statements at 0.05 s each takes six seconds and stores nothing on disk, because
the threshold applies to each statement on its own. Mark the ones you need with
`# @cash:persist`, or move the expensive work into one statement.

## Writes happen in the background

<!-- claim: cash/backends/_writes.py:MAX_BACKLOG_S == 2.0 -->
A cell does not wait for its results to reach the disk. The writes finish in
the background while you run the next cell. A cell waits only when the writes
still queued would take more than about 2 s, so a kernel restart, or a crash,
loses at most the last couple of seconds of writes. A lost write does no
harm: the statement runs again the next time, as if it had never been stored.

## Checking what was written

- The badge: `-> RAM+DISK` in the text badge, the storage dots in the HTML
  badge.
- `%cash_debug on` logs `[STORAGE] Stored in: RAM, DISK` for each write, and
  `[SIZE_AWARE] ... below 10ms floor` for a result too cheap to store. See
  [Debugging](debugging-and-monitoring.md).
- `cash inspect` in a terminal lists what is on disk, with the time each entry
  saves.

## Related

- [Cost model](../../cost-model.md): the thresholds and how to tune them.
- [Notebook guide](../../notebook_caching_api.md#where-the-cache-is): where the
  cache folder is and how to clear it.
- [Where your cache lives](../../how-it-works/storage.md): memory and disk tiers,
  size caps and eviction.

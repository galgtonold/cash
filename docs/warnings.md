---
search:
  boost: 2
---

# Warnings

!!! info "Applies to: both paths"
    Every warning code cash emits, for `@cash.cache` users and notebook users. Each code says which path it comes from.

<!-- claim: cash/diagnostics.py:DIAGNOSTIC_CODES @15d86330 -->
Every cash warning starts with a code in square brackets, such as
`[CACHE-THRASH]`, and ends with a link to that code's section below.

## How much a warning says {#warning-detail}

<!-- claim: cash/diagnostics.py:short_diagnostic @c2ec4888, cash/decorator/reporting.py:Notices._displayed @f33ddf79, cash/diagnostics.py:repeat_diagnostic @cb619e23 -->
By default a warning is one line: the code, what happened, the fix,
and where to read more. A list of findings or effects
is cut to how many there are and the first one. The rest is in the code's
section below, which the link opens:

```text title="Output"
model.py:10: CashImpurityWarning: [IMPURE-OBSERVED-EFFECTS] @cash.cache on model.backtest: the first call had effects static analysis did not see, which a cache hit will not repeat: 3 effects, e.g. file write: .../__pycache__/helpers.kern-2.py313.nbi.tmp.cc1b, at model.py:5 Fix: split the function if an effect is part of the result -- an 'argument mutation' line means an object the CALLER still holds stops being changed. If it is incidental, put `# @cash:assume-safe` on the line named (any line of yours on the way to it counts) or run it inside `with cash.assume_safe():`; @cash.cache(assume_safe=True) waives the whole function instead, including effects added later. (backtest.cache_info()['warnings']; https://cash-lib.readthedocs.io/en/latest/warnings/#impure-observed-effects)
```

For a decorated function, `f.cache_info()["warnings"]` keeps the full text
(every finding), which the line names. When a second function
gets a warning under a code the first already showed, its line keeps what
was found in that function and leaves out the explanation and the fix:

```text title="Output"
[IMPURE-SIDE-EFFECTS] export: 2 findings, e.g. line 14: [impure_call] open() - known I/O / side-effecting. Same fix as for report. (export.cache_info()['warnings'])
```

A different kind of finding under that code (the first function's effects
will not repeat on a hit, the second's calls are never stored) gets its
full line.

Set [`warning_detail`](getting-started/configuration.md#output-and-switches)
to `"full"` (`CASH_WARNING_DETAIL=full`) to print the full text instead:

```text title="Output"
[CACHE-THRASH] the cache is full at its 500 MB cap.
  Fix: raise max_cache_size, or cache fewer values.
  https://cash-lib.readthedocs.io/en/latest/warnings/#cache-thrash
```

Logging (when your program configures it) always gets the full text.

## Silencing one code {#silencing-one-code}

Filter on the code. The message always starts with it, so this silences one
code and nothing else:

```python
import warnings

warnings.filterwarnings("ignore", message=r"\[CACHE-THRASH\]")
```

<!-- claim: cash/diagnostics.py:warn_diagnostic @61e48045 -->
Every warning also carries its code on `.code`, so a handler can test
`w.message.code == "CACHE-THRASH"` instead of matching the wording. Filtering
by class catches many codes at once (each code's section names its class);
the class recipes are in
[Exceptions and warnings](api/exceptions.md#filtering-warnings).
For a decorated function, `f.cache_info()["warnings"]` keeps the last twenty
warnings it raised, in case one scrolled past.

For the warnings about what a cached function does, three waivers act on
the code instead of the message. Each of those codes ends with a **Silencing
it** line that says which of them it honours.

- `# @cash:assume-safe` on a line waives that one finding and keeps the rest
  of the function checked.
- `with cash.assume_safe():` waives what the comment waives, for every line
  in the block, and the effects observed while the block runs.
- `@cash.cache(assume_safe=True)` waives every finding in the function,
  including code added to it later.

## Codes by family {#index}

Codes share a prefix with the others of their kind. Each family below
starts with a table of its codes; each code's section names its path and
its warning class.

| Family | Prefix | Codes | What it reports |
|---|---|---:|---|
| [Annotations](#annot-codes) | `ANNOT-` | 2 | A `# @cash:` comment that cash could not honour. |
| [Caching](#cache-codes) | `CACHE-` | 27 | Caching happened, or refused to, and it is worth saying. |
| [Configuration](#config-codes) | `CONFIG-` | 3 | A setting cash found but could not act on. |
| [Side effects](#impure-codes) | `IMPURE-` | 4 | The function does something a cache hit will not repeat. |
| [Cache keys](#key-codes) | `KEY-` | 30 | Something the result depends on may not be in the cache key. |
| [Notebook](#notebook-codes) | `NOTEBOOK-` | 32 | Only in notebooks: the cells around the one you run, or a statement cash runs every time to stay safe. |
| [Randomness](#random-codes) | `RANDOM-` | 5 | A cached value that randomness makes non-reproducible. |
| [Remote files](#remote-codes) | `REMOTE-` | 3 | Checking whether a remote file changed. |
| [Storing results](#store-codes) | `STORE-` | 16 | The call succeeded, but its result was not written. |

## Annotations {#annot-codes}

A `# @cash:` comment that cash could not honour. Every code here starts `ANNOT-`.

| Code | Applies to | Meaning |
|---|---|---|
| [ANNOT-TTL-INVALID](#annot-ttl-invalid) | notebook | `# @cash:ttl=` is not whole seconds; ignored |
| [ANNOT-UNKNOWN-DIRECTIVE](#annot-unknown-directive) | both | `# @cash:<name>` is not a directive; ignored |

### ANNOT-TTL-INVALID {#annot-ttl-invalid}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/analysis/annotations.py:parse_annotation_line @58513e3e -->
**What happened.** The value after `# @cash:ttl=` is not a whole number of
seconds (`ttl=5m`, `ttl=300.0`, `ttl=-5`, or no `=`), so cash ignored the
annotation.

**Why it matters.** The statement is still cached, with no expiry of its own.
If the TTL was the only thing meant to refresh it, the stored value is served
until something else invalidates it.

<!-- claim: cash/analysis/annotations.py:ANNOTATION_PATTERN @412c3ce1, cash/analysis/annotations.py:parse_annotation_line @58513e3e -->
**What to do.** Write plain seconds: `# @cash:ttl=300` for five minutes. See
[Annotations](annotations.md).

**When it is safe to ignore.** When cash already tracks what the value depends
on (a file, a `DataSource`) and the TTL was only a backup.

### ANNOT-UNKNOWN-DIRECTIVE {#annot-unknown-directive}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/analysis/annotations.py:KNOWN_DIRECTIVES @8fb45149, cash/analysis/annotations.py:_warn_unknown_directive @24d9ef6e -->
**What happened.** A comment starts `# @cash:` but the word after it is not a
directive, so cash ignored it. The known directives are `no-cache`, `persist`,
`ttl=N`, `allow-random`, `no-cache-calls` and `assume-safe`. When
your spelling is close to one, the message suggests it.

**Why it matters.** The code behaves as if the comment were not there. A
misspelled `no-cache` means the statement is cached anyway.

**What to do.** Fix the spelling and run the cell again. See
[Annotations](annotations.md).

**When it is safe to ignore.** When the comment was never meant as a
directive. Reword it so it does not start `# @cash:`.

## Caching {#cache-codes}

Caching happened, or refused to, and it is worth saying. Every code here starts `CACHE-`.

| Code | Applies to | Meaning |
|---|---|---|
| [CACHE-ARG-WRITTEN-BACK](#cache-arg-written-back) | decorator | the call changed an argument in place, and a hit writes that change back |
| [CACHE-ASYNC-GENERATOR](#cache-async-generator) | decorator | async generators are not cached |
| [CACHE-CLEAR-INCOMPLETE](#cache-clear-incomplete) | decorator | `cache_clear()` could not remove some entries; they are still served |
| [CACHE-DIR-NEW](#cache-dir-new) | decorator | cash created its default cache folder, and says where |
| [CACHE-DIR-UNWRITABLE](#cache-dir-unwritable) | both | the cache directory cannot be written |
| [CACHE-EVICTED-RECOMPUTE](#cache-evicted-recompute) | both | the size cap had evicted a costly result, so it was computed again |
| [CACHE-FORMAT-NEWER](#cache-format-newer) | both | the cache was written by a newer cash, so it is left alone |
| [CACHE-FORMAT-OLDER-LEFT](#cache-format-older-left) | decorator | an older cash's cache above the script was neither used nor cleared |
| [CACHE-FRESHNESS-COST](#cache-freshness-cost) | decorator | checking tracked files costs much of what a hit saves |
| [CACHE-HIT-COPIES-HELD](#cache-hit-copies-held) | decorator | hits keep copying the result because other code holds earlier ones; `frozen=True` would hand back one object |
| [CACHE-IDENTITY-COUPLED](#cache-identity-coupled) | decorator | a live matplotlib figure is never stored |
| [CACHE-IDENTITY-UNCHECKED](#cache-identity-unchecked) | decorator | a result was stored without being checked for a live object's `id()` |
| [CACHE-IF-BYPASSED](#cache-if-bypassed) | decorator | a chunked result was stored without running `cache_if` |
| [CACHE-IF-RAISED](#cache-if-raised) | decorator | the `cache_if` predicate raised |
| [CACHE-LOOP-GROWTH](#cache-loop-growth) | notebook | a loop stores every state of a growing value |
| [CACHE-MEMO-UNFILLED](#cache-memo-unfilled) | decorator | a hit skipped the body, so a `functools.lru_cache` memo it calls was not filled; matters only if a global the memo reads changes later |
| [CACHE-NET-LOSS](#cache-net-loss) | decorator | caching this function costs more time than it saves |
| [CACHE-NONDETERMINISTIC](#cache-nondeterministic) | decorator | computed again, a result differs from the one stored before |
| [CACHE-NOT-WORTH-BYTES](#cache-not-worth-bytes) | notebook | a big, cheap value was not written to disk |
| [CACHE-PANDAS-UNTESTED](#cache-pandas-untested) | both | this pandas is newer than cash was tested with, so frames are hashed in full every time |
| [CACHE-PER-ITEM-RERUN](#cache-per-item-rerun) | notebook | a slow step ran again over a whole collection, though most of it is unchanged |
| [CACHE-RETURNS-AWAITABLE](#cache-returns-awaitable) | decorator | a sync function returned a coroutine, which is not stored |
| [CACHE-RESULT-SHARED](#cache-result-shared) | decorator | the result shares state with an object outside the call |
| [CACHE-SERVED-VIEW](#cache-served-view) | decorator | a write into a pandas table a cached function returned from the cache will not reach a NumPy array taken from the table before it |
| [CACHE-THRASH](#cache-thrash) | both | the cache is full and evicts what it just stored |
| [CACHE-VALUE-TOO-BIG](#cache-value-too-big) | both | a value is bigger than the disk cap |
| [CACHE-WRITE-ABANDONED](#cache-write-abandoned) | both | the process exited before its writes finished |

### CACHE-ARG-WRITTEN-BACK {#cache-arg-written-back}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/decorator/purity_checks.py:PurityChecks._report_written_back @f2c5cb4d -->
**What happened.** The call changed an argument in place (`np.clip(a, 0, 1,
out=a)`, `v.sort()`), and cash could take the state it left the argument in.
That state is stored with the result, and a hit writes it into the argument
you hand in, so the call is cached like any other:
`clip_in_place changed 'a' in place; cash stores the state it leaves 'a' in, and a hit writes it back.`
[Which arguments](decorator-limitations.md#results-cash-refuses-to-store)
can be written back.

**Why it matters.** Nothing is lost: after a hit the argument holds what the
call would have left in it. The note is there so the write-back does not
surprise you, and it costs the size of the argument in the entry.

**What to do.** Nothing. To store less, return a new object instead of
changing the argument.

**When it is safe to ignore.** Always. A call that changes an argument cash
cannot write back is not stored and says why under
[IMPURE-OBSERVED-EFFECTS](#impure-observed-effects).

**Silencing it.** A `# @cash:assume-safe` line or a `with cash.assume_safe():`
block does not reach it: the change is cached, not waived. Whole function:
`@cash.cache(assume_safe=True)` silences the note; a hit still writes the
argument back. See [Silencing one code](#silencing-one-code).

### CACHE-ASYNC-GENERATOR {#cache-async-generator}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/core.py:Cash.cache @1db754d3 -->
**What happened.** You put `@cash.cache` on an async generator (an
`async def` that `yield`s). cash does not cache those, so it returned your
function unwrapped.

**Why it matters.** Every call runs the whole body.

**What to do.** If the results fit in memory, move the work into a plain
`async def` that returns a list and cache that. Otherwise cache the expensive
step inside the generator.

**When it is safe to ignore.** When the generator is cheap and you do not
need it cached.

### CACHE-CLEAR-INCOMPLETE {#cache-clear-incomplete}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/maintenance.py:Maintenance.delete_function_entries @bd12fb09, cash/backends/file_eviction.py:FileEvictor.remove_path @5711153f -->
**What happened.** `f.cache_clear()` could not remove some of the function's
entries. The message says how many.

**Why it matters.** Those entries are still stored, so the next call with
their arguments is served the result you meant to clear.

**What to do.** On Windows, a file cannot be removed while another process has
it open: a reader, a virus scanner, a search indexer. cash retries briefly
first. Close whatever holds the cache folder and clear again, or run
`cash clear --function NAME` once it has let go.

**When it is safe to ignore.** Never when you cleared to get rid of a wrong
result. For freeing space only, the entries go at the next clear.

### CACHE-DIR-NEW {#cache-dir-new}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/_location.py:announce_new_cache_dir @5260de8d, cash/_location.py:_existing_cache_near @5a8af10d, cash/backends/factory.py:build_backend_from_config @ef844e4c -->
**What happened.** cash created its cache folder for the first time, in the
default place: the project root above the running script, or beside the
script when no project is found above it. The message names the folder. When
a cache cash made, in this version's format, already exists in the current
directory or a folder above it, or above the new folder, the message names
that one too. It is shown
once per folder and process, not in IPython, and not when you
chose the folder with `CASH_CACHE_DIR`, `[tool.cash] cache_dir` or
`Cash(cache_dir=...)`.

**Why it matters.** A new folder is an empty cache, so this run computes
everything. That is expected the first time. If the code already has a cache
somewhere else, this run is not using it.

**What to do.** Nothing, if the folder named is where you want the cache. To
use another one, set `CASH_CACHE_DIR` for the run, or `cache_dir` under
`[tool.cash]` in the project's `pyproject.toml`. A script in a folder with no
project marker uses a `.cash` in a folder above it, so moving the script into
the folder that holds the cache works too. See
[Where the cache folder is](how-it-works/storage.md#where-the-cache-folder-is).

**When it is safe to ignore.** When the folder named is the one you meant.

### CACHE-DIR-UNWRITABLE {#cache-dir-unwritable}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/backends/cache_dir.py:warn_if_unwritable @9e04bdbc -->
**What happened.** cash could not create a file in its cache directory: a
read-only mount, missing permissions, or a path that no longer exists. The
message names the directory and the OS error. On Windows without long paths
it is also a directory whose path is too long for an entry: entry names are
70 characters, so a cache directory of about 188 characters or more takes
entry paths past the 260-character limit, and the message says so.

**Why it matters.** Nothing is written to disk for the rest of the run, so
every new process recomputes. Results are still correct, and in-process repeats
still hit the RAM tier.

**What to do.** Point cash at a writable directory, or give this account write
permission on the one named:

<!-- test:skip reason="repoints the cache at a fixed absolute path; running it would send every later fence on this page to a directory that outlives the test" -->
```python
# or set CASH_CACHE_DIR=/var/tmp/cash in the environment
cash.configure(cache_dir="/var/tmp/cash")
```

In a container, check the cache path is on a writable volume. On Windows,
use a shorter path or enable long paths (`LongPathsEnabled`).

**When it is safe to ignore.** When the directory is read-only on purpose: a
shared cache you only read from.

### CACHE-FORMAT-NEWER {#cache-format-newer}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/backends/cache_dir.py:CacheDirStamp.check @5ae84fb2, cash/backends/cache_dir.py:warn_newer_format @b94ee668 -->
**What happened.** The cache was written by a newer cash than the one running:
its format number is higher than the one this version reads and writes. The
message names the cache and both numbers. It appears when two environments
with different cash versions share one cache, or after going back to an older
release.

**Why it matters.** This version cannot trust entries in a format it does not
know, and deleting them would throw away the newer version's results. So it
leaves the cache as it is and stores nothing on disk for the rest of the run:
every new process recomputes. Results are still correct, and in-process
repeats still hit the RAM tier.

**What to do.** Upgrade cash in this environment to the version that wrote the
cache. To keep both versions, give this environment a cache of its own with
`CASH_CACHE_DIR` or `cache_dir` under `[tool.cash]`. To start over with this
version, delete the cache named in the message.

**When it is safe to ignore.** For a one-off run in the older environment,
when computing everything once is acceptable.

### CACHE-FORMAT-OLDER-LEFT {#cache-format-older-left}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/_location.py:_holds_existing_cache @981d8f9b, cash/_location.py:warn_old_ancestor_caches @4541a429 -->
**What happened.** A script with no project marker above it looks for a
cache cash made in a folder above it, and uses the first one it finds. The
one it found was written by an older cash, in a format this version cannot
read. cash did not use it and did not clear it: the script caches where it
would if that folder held no cache, beside itself or in a project further up.
The message names the old cache, both format numbers and this run's cache
folder. It is shown once per old cache and process.

**Why it matters.** A cache in an older format is cleared when cash opens it.
One found only by looking above the script may belong to another project, or
to an older cash install still in use, so clearing it would throw away results
nobody asked to lose. A cache you name with `CASH_CACHE_DIR`,
`[tool.cash] cache_dir` or `Cash(cache_dir=...)`, or one in the project root a
project marker shows, is still cleared on a format change and used.

**What to do.** To use that folder anyway, its old entries cleared, set
`CASH_CACHE_DIR` or `cache_dir` under `[tool.cash]` to it. If nothing uses it
any more, delete it. See
[Where the cache folder is](how-it-works/storage.md#where-the-cache-folder-is).

**When it is safe to ignore.** When the old cache belongs to something else
and this script's own cache is where you want it.

### CACHE-EVICTED-RECOMPUTE {#cache-evicted-recompute}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/backends/budget_notices.py:evicted_recompute_warning @0dd945bf, cash/effectiveness.py:CUMULATIVE_WASTE_SECONDS == 2.0, cash/decorator/reporting.py:Notices.evicted_recompute @94976b5e, cash/notebook/statement/evictions.py:EvictedRecomputes.attribute @c24d956b -->
**What happened.** A result was stored on disk, then removed when the cache
reached its size cap, and now it was needed again and had to be computed
again. Recomputing it took at least two seconds. The message names the
function or statement, the time it took and the cap.

**Why it matters.** The cap removes the entries worth least per byte, but
something was still lost: you waited for work the cache had once held. If it
keeps happening, the cap is too small for what you use.

**What to do.** Raise `max_cache_size` above the cap named, if the disk has
room (the message says how much is free). If it does not, cache smaller
results, or move `cache_dir` to a bigger volume.

<!-- claim: cash/decorator/explain.py:MissHistory.absent_entry_reason @f48a9e33 -->
**When it is safe to ignore.** When the result is rarely needed and a
recompute now and then is cheaper than the disk it would take. It is said once
per function or statement per process. Cheaper recomputes are not warned
about, but `f.explain()`, the per-call log and a notebook badge still say
"evicted to make room" for them.

### CACHE-FRESHNESS-COST {#cache-freshness-cost}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/file_deps.py:FileDeps._warn_if_local_validation_is_expensive @45f85758, cash/remote_source.py:validation_is_expensive @18292cc6 -->
**What happened.** Before serving a hit, cash checks every file the call read.
Here that check cost more than half of the compute it saved, or more than two
seconds. The result was correct.

**Why it matters.** A hit should be nearly free. The usual causes are many
files, very large files, or a slow filesystem such as a network share.
File dependencies also pass up to cached callers, so a wide set is checked on
every caller's hit too.

**What to do.** Make the entry depend on less. Split the function so each
input is read by its own cached loader and the aggregate depends on their
results.

**When it is safe to ignore.** When the numbers in the message are still a good
trade, such as half a second of checking against a five-minute job. It fires
once per function per process.

### CACHE-HIT-COPIES-HELD {#cache-hit-copies-held}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/held_copies_notice.py:tally @7516250a, cash/held_copies_notice.py:text @7d6d5f98 -->
**What happened.** A hit hands back the object the last hit returned when
nothing else holds it. Here other code kept the results earlier calls
returned (a tokenizer keeping every dictionary it is given, a list of
results), so most hits had to copy the cached result instead. The message
says how many hits did and how long the copies took. The results were
correct.

**Why it matters.** Each copy rebuilds the whole result, and the garbage
collector then has the extra objects to look through: tens of milliseconds a
hit for a dictionary trie of a few hundred thousand nodes.

**What to do.** If nothing changes what the function returns, declare it
`@cash.cache(frozen=True)`: every hit then hands back the same object, held or
not ([a hit hands back the same object](decorator.md#frozen-and-large-arguments)).
If something does change it after all,
[`KEY-FROZEN-MUTATED`](#key-frozen-mutated) says so and the next hit gets a
new copy.

**When it is safe to ignore.** When callers change the result they get: then
each needs a copy of its own, and `frozen=True` is wrong. It fires once per
function per process, after at least five hits that copied, more than half
of its hits, that took a quarter of a second together.

### CACHE-IDENTITY-COUPLED {#cache-identity-coupled}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/purity_checks.py:PurityChecks.refuses_identity_coupled @9a87665b -->
**What happened.** The function returned a live matplotlib `Figure` or `Axes`,
or a container holding one, and cash did not store it.

**Why it matters.** A restored copy would not be the figure pyplot tracks, so
`plt.savefig()` could write a blank image. Refusing keeps your plot correct;
the function simply runs every time.

**What to do.** If the function does real work before it plots, split it:
cache the part that computes the numbers, and draw in an uncached function.

**When it is safe to ignore.** Almost always, when the function only draws.

### CACHE-IDENTITY-UNCHECKED {#cache-identity-unchecked}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/decorator/purity_checks.py:PurityChecks.refuses_identity_held @d9e2e1ff, cash/decorator/purity_checks.py:_identity_reason @799c5374 -->
**What happened.** Before storing a result, cash looks through it for the
`id()` of a live object or a weak reference
([STORE-IDENTITY-HELD](#store-identity-held)). The look could not finish,
and the result was stored as before, unchecked. The message says why: the
result held more objects than cash looks through in twice what the call
took (and at least a second); it held an object of a library cash does not
look inside next to a number that could be an `id()`; the call's arguments
and the function's module globals hold more objects than cash looks through
for such a number; or cash's check could not be imported. It is said once per function.

**Why it matters.** If the result does hold an object's `id()`, as a number
or in text (`f"run-{id(x)}"`, a default `repr`), a cache hit in another
process hands back the old process's address, where running the function
gives the current one.

**What to do.** Nothing, if the result holds no `id()` and no default
`repr` of an object. Otherwise return a name or key of your own for the
object, or do not cache the function.

**When it is safe to ignore.** When the result holds no address of an
object: most big results of numbers, text and objects of your own do not.

### CACHE-RETURNS-AWAITABLE {#cache-returns-awaitable}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/store.py:ResultStore._refuse_awaitable @5c780223 -->
**What happened.** The cached function is a plain (sync) function that
returned a coroutine or another awaitable, and cash did not store it. This is
what `@cash.cache` sees over an ordinary wrapper, such as a retry or timing
decorator, around an `async def`: the wrapper is not itself `async`, so it
hands back the coroutine and the caller awaits it after cash has returned.

**Why it matters.** The function's value does not exist yet when cash would
store it, so the call is never cached: the body runs on every call.

**What to do.** Put `@cash.cache` directly on the `async def`, under the
wrapper:

<!-- test:skip reason="illustrative: retry is the reader's own wrapper" -->
```python
@retry
@cash.cache
async def fetch(x):
    ...
```

**When it is safe to ignore.** When the function is not meant to be cached;
then remove `@cash.cache`. It fires once per function per process.

### CACHE-IF-BYPASSED {#cache-if-bypassed}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/store.py:ResultStore._warn_cache_if_bypassed @e205ecf4 -->
**What happened.** The function returned an iterator big enough to be stored
in chunks. Chunks are written as they arrive, so the result was stored without
calling your `cache_if=` predicate.

**Why it matters.** Whatever the predicate was meant to keep out of the cache
is now in it.

**What to do.** Raise `chunk_max_items` / `chunk_max_bytes` above this result's
size, or return a list instead of an iterator. Both hold the whole result in
memory. If that is too big, gate the call before it runs instead.

**When it is safe to ignore.** When the predicate only saved space.

### CACHE-IF-RAISED {#cache-if-raised}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/reporting.py:Notices.cache_if_raised @4031c5e5 -->
**What happened.** Your `cache_if=` predicate raised when called with the
function's result. The call returned normally; only storing was skipped.

**Why it matters.** Every result that makes the predicate raise is recomputed
on every call. The warning appears once per function, not once per call.

**What to do.** Read the exception and make the predicate handle every result
shape, for example `lambda r: r is not None and len(r) > 0`.

**When it is safe to ignore.** When those results are cheap to recompute.

### CACHE-LOOP-GROWTH {#cache-loop-growth}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/notebook/statement/amplification.py:AmplificationGuard._warn @5193540b -->
**What happened.** A statement in a loop stores a value that grows on each
pass (a list being appended to, a frame being concatenated). The copies now
add up to many times the value's size, so cash stopped storing further passes.

**Why it matters.** Caching a growing value on every pass costs the sum of
every intermediate size.

**What to do.** Build the finished value in one statement, such as a
comprehension or a function call, so it is stored once. Calls inside the loop
are still cached per call.

**When it is safe to ignore.** It is not urgent: the extra writing has already
stopped. A new kernel re-runs the loop from where storing stopped.

### CACHE-MEMO-UNFILLED {#cache-memo-unfilled}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/decorator/file_deps.py:FileDeps.warn_memos_left_unfilled @f60e3a68, cash/decorator/file_deps.py:_reads_a_global @82c1c3bd -->
**What happened.** A call of a cached function was a hit, so its body did
not run, and neither did the call of a `functools.lru_cache` (or
`functools.cache`) function the body makes. That memo was not filled for
this call. The message names the cached function and the memo. It is said
on the first hit of the function in a process where its body has not run,
and only for a memo whose code reads a global of its module that holds data
(`BASE = 6`), directly or through a function of the same module it calls, or
a closure variable. A name bound to a function, a class, a module or another
callable (`sqrt` from `from math import sqrt`, a helper, `Point`) is not
counted, so a helper redefined later in the run is not warned about.

**Why it matters.** Run without cash, the body fills the memo, and a later
call of the memo with the same arguments returns the answer it kept, even
after a global it reads was rebound. After the hit the memo is empty, so
that later call computes from the globals as they are then: the program
prints the newer value where plain Python prints the older one. This matters
only if a global the memo reads changes later in this run: cash cannot know
at the hit whether one will, so the warning is said for a data global that
is never rebound too.

```python
import functools

import cash

BASE = 6

@functools.lru_cache
def memo(x):
    return x + BASE

@cash.cache
def outer(x):
    return memo(x) * 10

outer(2)        # a hit in the second run: memo is not filled
BASE = 1
print(memo(2))  # 3 with the hit, 8 in plain Python
```

**What to do.** Put `@cash.cache` on the memo in place of
`functools.lru_cache`. It keys on the globals it reads, so it gives the same
answer whether or not a call above it was a hit. To keep the memo, clear it
(`memo.cache_clear()`) when a global it reads changes, or pass the value as
an argument.

**When it is safe to ignore.** When nothing the memo reads changes while it
holds answers: then filled or empty, it gives the same answer.

### CACHE-NET-LOSS {#cache-net-loss}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/effectiveness.py:CUMULATIVE_WASTE_SECONDS == 2.0 -->
**What happened.** cash times what it spends on each call (building the key,
the lookup, storing the result) and compares it with the function's own run
time. For this function, caching has lost more than two seconds in total so
far, and a hit costs more than the function's longest run. The message gives
the numbers and names the costliest argument. It waits for the function's
first hit in the process: before one, nothing could have been saved, and what
a hit costs is not known.

<!-- claim: cash/effectiveness.py:EffectivenessLedger.final_verdicts @d94c91a3 -->
**Why it matters.** The decorator makes your program slower. The usual cause
is a large argument, such as a big DataFrame, being hashed on every call.
The check also runs at exit, so a script that calls each function once is
covered, and several small losers are named together.

<!-- claim: cash/effectiveness.py:_message @431af025 -->
When almost none of the cost is the key (the function takes no arguments, or
its costliest argument hashes quickly), the message says the cost is the
lookup instead: loading the stored result, or copying it into memory and
writing it, takes longer than running the function. Then drop the decorator,
or cache something smaller that the rest is computed from (the aggregate
rather than the rows).

<!-- claim: cash/core.py:Cash.register_hasher @0fc93c81 -->
**What to do.** If a cached function produced the argument and nothing
changes it afterwards, mark the producer `@cash.cache(frozen=True)`: the
argument is then keyed by the call that made it. If the argument is an object
of your own class holding the large data, give the class a
[`__cash_key__`](tutorials/feature-guides/custom-hashers.md#cash-key) method
that returns a version or id. Otherwise register a cheap hasher for its type
that returns a version or content id. For numpy and dataframe types this needs
`override=True`, and what it returns becomes the value's whole identity. If
none fits, remove the decorator. See
[`frozen=` and large arguments](decorator.md#frozen-and-large-arguments).

<!-- test:skip reason="fragment: names a type or helper the page does not define" -->
```python
cash.register_hasher(
    pd.DataFrame, lambda df: df.attrs["version"], override=True
)
```

**When it is safe to ignore.** When speed is not why you cache, for example to
avoid a paid API call or to hold a result steady.

### CACHE-NONDETERMINISTIC {#cache-nondeterministic}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashRandomnessWarning</span>

<!-- claim: cash/decorator/store.py:ResultStore._warn_if_result_changed @c19fb467 -->
**What happened.** A `frozen=True` function's result (a DataFrame, an array
or a table) was stored, then evicted or cleared, and computed again in the
same process for the same arguments and the same files. The new result's
content differs from the one stored before.

**Why it matters.** Something in the call is not reproducible: an unseeded
random draw (often from a generator the code makes itself, such as
`np.random.default_rng()`), the clock, or an input cash does not see. The value
a hit returns is one draw of it, and another run would have cached another.

**What to do.** Seed what draws (`random_state=0`, `np.random.default_rng(0)`),
or pass the changing input in as an argument. If any one of the results will
do, pass `@cash.cache(allow_random=True)`.

**When it is safe to ignore.** When the difference is meant: the function
reads something that changes on purpose. Then give it a `ttl`, which this
check leaves alone, or pass the source with `dynamic_depends_on=`. Only
results cash already hashes are compared, so a miss costs no extra hashing,
and a function whose results are not compared is not warned about.

### CACHE-NOT-WORTH-BYTES {#cache-not-worth-bytes}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/backends/value_policy.py:worth_its_bytes, cash/backends/store_notices.py:StoreNotices.not_worth_bytes @04581c7b -->
**What happened.** A value over 8 MiB was cheap enough to rebuild that storing
it would cost more than 128 MiB of disk per second of compute saved, so it was
not written to disk. The message names the size and compute time, and divides
one by the other: "215 MiB of cache per second saved, against the 128 MiB"
means a 430 MiB value that takes 2 s to compute, above the 128 MiB a second
cash spends. It is shown once per statement in a session; a new kernel
recomputes the value, so it shows the warning again. A slow call that cash
caches inside a statement faces the same rule unless a statement stores a
reference to it (`b = load(p)`); the message then names the function, as in
`load(...)`.

<!-- claim: cash/notebook/statement/store.py:StatementStore._with_decorator_ref @9edb344d, cash/backends/persistence_policy.py:PersistencePolicy.decide @f269c827 -->
The result of a `@cash.cache` function is not judged by this rule: the
decorator writes every result to disk, and a statement that only binds it
(`df = mylib.build_features(raw)`) refers to that entry instead of storing
it again.

**Why it matters.** A new kernel recomputes it, which is usually faster than
you would notice. The rule keeps big, cheap values from filling the disk.

**What to do.** Usually nothing. To store it anyway, put `# @cash:persist` on
the statement ([Cost model](cost-model.md)), or `@cash.cache` on the function
that computes it. Better still, store something smaller: the aggregate or the
columns you use. When the statement calls a `@cash.cache` function
(`b = load(p) * 2`), the message names it instead of advising the decorator:
that function's own entry is stored as usual, and what was refused is the
value the statement builds from its result.

**When it is safe to ignore.** Usually. Act on it when the message names a
recompute time you can feel on every restart.

### CACHE-PANDAS-UNTESTED {#cache-pandas-untested}

<span class="md-tag cash-warning-path">both</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/_pandas_compat.py:frame_memo_usable @124afdcf, cash/_pandas_compat.py:self_test @130807bd -->
**What happened.** With pandas 3 (copy-on-write), cash does not read a
DataFrame or Series again while it can prove that nothing has written to it
since it was last hashed. That proof rests on how pandas keeps its data, which
can change with a pandas release. So the first time a frame reaches cash, it
checks two things: that the installed pandas is no newer than the newest one
cash was tested with, and that on a few small frames of its own it
notices a write through every route it knows. One of the two failed, and the
message says which, and names the newest pandas this cash was tested with.
It is shown once per process.

**Why it matters.** Nothing stale is served: cash reads every frame in full
each time it builds a key, as it does with pandas 2. Keying a large frame
takes longer, on every call.

**What to do.** Upgrade `cash-lib`; a release that has been tested with your
pandas turns the check back on. Until then, the pandas version the message
names keeps it on.

**When it is safe to ignore.** Always, for correctness. Only the time to key
large frames is affected.

### CACHE-PER-ITEM-RERUN {#cache-per-item-rerun}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/notebook/per_item_reruns.py:PerItemReruns.after_run @3109d431, cash/notebook/per_item_reruns.py:MIN_COST_S == 1.0, cash/notebook/per_item_reruns.py:MIN_UNCHANGED == 0.5, cash/notebook/per_item_reruns.py:HASH_SHARE == 0.03, cash/notebook/per_item_reruns.py:STEP_SHARE == 0.1 -->
**What happened.** A statement that took a second or more ran again over a
whole collection, although most of it is what it was when the statement last
ran: 400 images were added to 3,000, one batch in the middle was exported
again, or a season was appended to fifty. The message names the statement,
the input, how many of its rows differ and where:

```text
[CACHE-PER-ITEM-RERUN] `clean = F.preprocess(imgs, sigma=1.0)`
re-ran over all 3,400 rows of `imgs` (26 s) but only 400 rows differ
from the last run (rows 3000-3399). Fix: do the work in a @cash.cache
function that takes one chunk of rows ...
```

A row is an item of the first axis of an array, a row of a pandas or polars
frame or series, or an array in a list of arrays. Cash compares the input
with the last run's in blocks of rows, so the rows it names are whole blocks:
a change to one row names the block of rows around it. It is shown once per
statement per session, and not when every row changed (most of a per-item
helper would run again too) or when the input is the same (the statement ran
for another reason, such as an edit to a function it calls), nor when
another input changed too (a parameter with a new value).

**Why it matters.** The input is one value, and it changed, so cash cannot
reuse any of the last run: the work on the unchanged rows is done again.

**What to do.** Do the work through a `@cash.cache` function that takes one
item or one chunk of rows, and combine the results. Each call is cached on
its own chunk, so after new data arrives only the chunks that changed run:

<!-- test:skip reason="fragment: names a type or helper the page does not define" -->
```python
@cash.cache
def prep_batch(batch):
    return np.stack([prep_one(img) for img in batch])

starts = range(0, len(imgs), 250)
clean = np.concatenate([prep_batch(imgs[s:s + 250]) for s in starts])
```

A frame splits the same way, on a column that stays put, such as the
batch or the season:

<!-- test:skip reason="fragment: names a type or helper the page does not define" -->
```python
parts = [summarize(g) for _, g in df.groupby("batch")]
```

A cached call costs about a millisecond, a little more the first time, so
give each call a chunk worth a tenth of a second or more of work rather
than one tiny item. Cut the chunks on something that does not move when data
is added (a batch column, a fixed row count): rows inserted at the front
shift every fixed-size chunk after them. When each step needs what the one
before it left (a rating carried from season to season), pass that in and
return it: `hist, ratings = run_season(season, ratings)`, season by season,
reuses every season up to the first one that changed.

You do not need to write catch-up logic of your own (work out what is new,
compute only that, merge it with a saved result): the cached helper does that
part, and stays correct when an old row is corrected.

**When it is safe to ignore.** When the work is not separable by rows (a
model fitted on all of them, a statistic over the whole column), or when the
step is fast enough as it is.

<!-- claim: cash/row_blocks.py:fingerprint @cb18bf3c, cash/notebook/per_item_reruns.py:HASH_SHARE == 0.03, cash/notebook/per_item_reruns.py:STEP_SHARE == 0.1 -->
**What it costs.** Cash keeps a digest per block of rows, never the values,
with the statement's other records, so the comparison holds across a kernel
restart. It hashes an input only after a statement that took a second or
more, once per value however many statements read it. All of it stays
within 3% of the time the session's slow statements took, and within 10%
of any one statement's; an input that would take longer is skipped. A
large frame of text columns hashes at about 0.2 s per million rows.

### CACHE-RESULT-SHARED {#cache-result-shared}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/decorator/purity_checks.py:PurityChecks.warn_shared_result @af1e5f6d, cash/decorator/purity_checks.py:PurityChecks.warn_shared_on_hit @cdd6af30, cash/decorator/purity_checks.py:PurityChecks._shared_with @712b939a, cash/decorator/purity_checks.py:_shared_argument_item @d1be9c9d, cash/decorator/purity_checks.py:SHARED_ARGUMENT_ITEMS == 500000 -->
**What happened.** The result shares state with an object outside the
call: an argument, or something the function reaches by name. On the first
run, a write through one shows in the other. A cache hit returns a separate
copy, so from then on it does not. The warning is stored with the entry,
so a process that only ever gets the hit (after a restart) shows it too.
cash looks at every result it stores, and says the warning once per
function; each entry carries the words of what it shares, so a later
process is told about the one it gets. cash looks two levels into the result, at the
first 256 values of each dict of any kind, list, tuple, set, deque, object's
attributes and object array, for:

- an argument, an attribute of an argument that is an object of your class
  (`return self.rows`, `{"rows": t.rows}`), or memory shared with an array
  argument;
- an item of a list, tuple, dict, set or deque argument, at any depth of
  such containers (`[r for r in records if r["k"] == k]`, `cfg["section"]`,
  `rows[0]`, `cfg["a"]["b"]`); the warning names it (`records[0]`);
- a closure variable, a module global the body names, a default argument,
  or an attribute of the function itself;
- an attribute of a class or a module of yours the body names
  (`Holder.ROWS`), or of an object of your class it names
  (`REGISTRY.entries`);
- one of the first 256 items of a container among the last two groups
  (`CONFIG["sub"]`, `Holder.CFG["sub"]`, a list inside a global tuple);
- memory shared with any of those arrays, at the top of the result or
  inside it (`return ARR[1:4]`, `{"train": X[:8], "test": X[8:]}`), or,
  without pandas copy-on-write (pandas 2 by default), with most columns of
  one of those frames (`return DF["a"]`, a view of the frame there): numpy
  columns, pandas' own `Int64`, `boolean`, `category`, time-zone
  datetime, period and Python-string columns, and a column holding the very
  interval, sparse or Arrow-backed array of the frame's;
- the array of a column of one of those frames, or of a frame the call
  is handed (`DF["c"].array` of a numpy, object or extension column, or
  `.values` of an `Int64`, time-zone or category column), with
  copy-on-write too: it is the frame's own, or one over its memory, and a
  write through it reaches the frame.

The items of the arguments are searched only for an object that something
besides the result holds when the call returns, so a result built of new
objects costs no look at the arguments, however long they are. For such an
object cash compares up to 500,000 items of the arguments' containers, all
levels together. When that is not enough to search them to the end, the
warning says the result "holds an object something else holds too, possibly
an item of the argument" and names the argument: it may be a false alarm
there, and `assume_safe=True` waives it.

Not reported: a result that IS an argument the call changed in place and
a hit writes back (`stft(y, out=buf)` filling and returning `buf`, where
`buf` is a NumPy array, a pandas frame or Series, or a plain list, dict or
set): a hit writes the stored state into the `buf` handed in and returns
that object, as a plain run does. Nor a value nothing can be written through (a number, a string,
an enum member, a frozen dataclass of immutable fields, a view of an array
that is read-only all the way down), and a global whose type compares by
identity (a plain class without `__eq__`, such as a sentinel), since a hit
hands back that global itself, and a pandas column under copy-on-write
(the pandas 3 default), where a write through it copies first and never
reaches the frame. Nor are pandas' `Timestamp`, `Timedelta`, `Period` and
`NaT`, its dtypes (`Int64Dtype()`, `CategoricalDtype([...])`), or an
object, yours or a library's, that a hit hands back as itself, with what
it holds: one pickle rebuilds by its name, or by a call on plain values
with no state applied after, to `logging.getLogger` (a `logging.Logger`,
`getLogger('app')`, already made) or a function that only returns a module
global (`def get_registry(): return REGISTRY`). To find out, cash asks the
object for its pickle recipe (its own `__reduce__`) and calls nothing that
recipe names: it looks the logger up and reads the function. Any other
call, a `functools.partial` of a class included, is reported. One rebuilt by calling its class is
reported, a singleton too: a hit runs its `__init__` again on the live
object. So is one whose pickle carries a state: a hit would write that
state over the live object. Not seen: sharing deeper than
two levels or past the 256th value of a container (`BIG_LIST[300]`), an
item of an attribute of an object (`REGISTRY.entries["a"]`), what an enum
member holds (`Color.RED.value`), an attribute of a library module or of a
library object (`LOG.filters`), and memory two arrays share without one
viewing the other or both viewing the same object (two arrays made from
separate `memoryview`s of one buffer).

**Why it matters.** A caller that writes through the result, such as filling
a preallocated array, works on the first run and silently stops working on
later runs.

**What to do.** Return a value of its own: `.copy()`, `list(...)`,
`dict(...)`. If the sharing is the point, do not cache the function.

**When it is safe to ignore.** When callers only read the result.

**Silencing it.** Whole function: `@cash.cache(assume_safe=True)`. No line
carries this finding, so neither `# @cash:assume-safe` nor
`with cash.assume_safe():` applies. See [Silencing one
code](#silencing-one-code).

### CACHE-SERVED-VIEW {#cache-served-view}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/backends/frame_sharing.py:_warn_at_write @3bda0831, cash/backends/frame_sharing.py:_note_shared @b455aa07 -->
**What happened.** A line of yours wrote into a pandas table that a cached
function returned from the memory cache (`df.iloc[0, 0] = 100`), while a
NumPy array taken from the table before the write (`v = df["t"].to_numpy()`,
`.values`, `.array`) was still held. A served table shares its memory with
the cache's copy, so pandas copies the column before writing it, and the
array keeps the old values. In plain Python, with no other table sharing
the column, pandas writes it in place and the array sees the write. The
warning names the line that writes, once per line, and comes as the write
is made, so an array taken and dropped inside a function counts too. A
table the call computed, or one read from disk, is your own and never gets
this warning. In a notebook cell cash runs, the same write warns
[NOTEBOOK-SERVED-VIEW](#notebook-served-view) instead; after `%cash_off`
it warns this code. On a free-threaded Python with the GIL off, reference
counts are not exact, so cash cannot tell an array held from none: the
first write into a served table warns once that it cannot check.

**Why it matters.** Code that reads the array after the write (`v[0]`)
gets the old value where plain Python gets the new one.

**What to do.** Take the array after the write, or copy the returned table
(`df = df.copy()`) and take the array from the copy.

**When it is safe to ignore.** When the code does not read the array after
the write, or the array would not have changed anyway. cash counts who
reads the table's memory, not which column or which table, so it also
warns when the array is of another column the write leaves alone, of
another hit of the same cached call (`a = load(); b = load()`, an array of
`b`, a write into `a`), or when another table shared the column anyway, as
in a chained write (`df["t"].iloc[0] = 100`) that plain Python copies too.
An array keeps no trace of which hit or column it was taken from, so these
cannot be told apart from an array the write does miss.

### CACHE-THRASH {#cache-thrash}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/backends/file_eviction.py:FileEvictor.warn_thrash @9c41f109 -->
**What happened.** The cache is at its size cap and evicts entries within a
few writes of storing them. The message names the cap and how much room the
volume has.

**Why it matters.** You pay for computing and for writing, and almost nothing
survives to be reused.

**What to do.** Raise `max_cache_size` if the volume has room. If not, cache
smaller values, or move `cache_dir` to a bigger volume.

**When it is safe to ignore.** Never: it always costs time.

### CACHE-VALUE-TOO-BIG {#cache-value-too-big}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/backends/store_notices.py:StoreNotices.too_big @0b79929c, cash/backends/file_backend.py:FileBackend.promotion_size_cap @db165d55 -->
**What happened.** One value, serialized, is bigger than every disk tier's
whole cap, so it was not written to disk. The message names its size and the
cap.

<!-- claim: cash/backends/memory_backend.py:InMemoryBackend._evict_to_byte_cap @2e17ed9e, cash/backends/memory_backend.py:InMemoryBackend.set @6a1fb648 -->
**Why it matters.** It is offered to the RAM tier instead, but the RAM cap is
usually smaller, so usually nothing is cached at all.

**What to do.** Raise `max_cache_size` well above the size named, or cache
something smaller.

**When it is safe to ignore.** When you did not need that value cached. For a
decorated function, `f.cache_info()` shows whether you get any hits.

### CACHE-WRITE-ABANDONED {#cache-write-abandoned}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/config/schema.py:CashConfig.shutdown_write_timeout @5ac9f606, cash/backends/_writes.py:PendingWrites.shutdown @8bf24fea, cash/backends/_writes.py:_DaemonWriterPool.shutdown @814ad0be, cash/backends/_writes.py:PendingWrites._warn_abandoned_writes @e502ed89 -->
**What happened.** At exit, cash waited for its background writes (60 s by
default) and some were still running, so the process exited without them. The
message says how many. With `shutdown_write_timeout=0`, which asks not to
wait, it is not shown: a write still running is only logged.

**Why it matters.** Those results were not stored; the next run recomputes
them. The results you already got are unaffected. The wait is bounded so a
stuck write never keeps a finished process alive.

**What to do.** Check the cache directory first: this usually means storage
that cannot accept writes. If it is only slow, raise the deadline:

```bash
CASH_SHUTDOWN_WRITE_TIMEOUT=300 python nightly_job.py
```

**When it is safe to ignore.** A one-off after writing an unusually large
result. If it fires every run, those entries are never stored.

## Configuration {#config-codes}

A setting cash found but could not act on. Every code here starts `CONFIG-`.

| Code | Applies to | Meaning |
|---|---|---|
| [CONFIG-FILE-MISSING](#config-file-missing) | both | `Cash(config_path=...)` names a missing file |
| [CONFIG-INVALID](#config-invalid) | both | a setting or config file cash cannot use |
| [CONFIG-UNKNOWN-KEY](#config-unknown-key) | both | a config key that is not a setting |

### CONFIG-FILE-MISSING {#config-file-missing}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/config/resolve.py:_resolve_config @75ccfd52, cash/config/resolve.py:_warn_named_file_missing @fa72ccc3 -->
**What happened.** Your code passed `Cash(config_path=...)` naming a file that
does not exist. cash used the other configuration layers.

**Why it matters.** None of the file's settings apply. Usual causes: a wheel
that did not include the file, or a path relative to the working directory.

**What to do.** Build the path from the module, and ship the file as package
data:

<!-- test:skip reason="illustrative: a packaged tool's layout" -->
```python
from pathlib import Path
app = cash.Cash(config_path=Path(__file__).parent / "cash.toml")
```

`cash info --config PATH` shows what a file resolves to.

**When it is safe to ignore.** When the file is optional. Then check for it
before passing it.

### CONFIG-INVALID {#config-invalid}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/config/resolve.py:_validated_layer @ea2b7c73, cash/config/sources.py:_warn_toml_malformed @7aa948bd, cash/config/sources.py:load_toml_layer @35b9f6ac, cash/config/resolve.py:_build_tiers @d17e1cb5, cash/config/schema.py:TierConfig.__post_init__ @0ed9c588 -->
**What happened.** cash could not use part of its configuration:

* a value of the wrong type in a config file or `CASH_*` variable (that
  setting keeps its default);
* a config file that is not valid TOML, including one saved with a UTF-8 BOM
  (every setting in it is ignored);
* a config file with its settings outside a `[cash]` or `[tool.cash]` table;
* a tier with no `type` (left out of the stack);
* a tier key its `type` does not use, such as `default_ttl` on a `memory`
  tier or `wal_mode` on a `file` tier (the tier is built without it).

A bad value passed in code, to `Cash(...)` or `cash.configure()`, raises
`ValueError` instead.

**Why it matters.** The setting you wrote is not in effect.

**What to do.** Fix the value or the file (save it as UTF-8 without a BOM),
then check with `cash info`.

**When it is safe to ignore.** When the default is what you want. Then delete
the line.

### CONFIG-UNKNOWN-KEY {#config-unknown-key}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/config/resolve.py:_validated_layer @ea2b7c73, cash/config/resolve.py:_unknown_key @6098acf3, cash/config/sources.py:_notice_if_misspelt @5685ec88 -->
**What happened.** A `[tool.cash]` table, a `[cash]` table, a
`CASH_TIER_<N>_*` variable or a misspelt `CASH_*` variable sets a key that is
not a cash setting. The message names the closest real setting:

```text title="Output"
[CONFIG-UNKNOWN-KEY] …/pyproject.toml sets `max_cache_siz`,
which is not a cash setting, so it does nothing. Did you mean
`max_cache_size`?
```

A plain `CASH_*` variable is reported when its name is nearly that of a
setting, as `CASH_DISABLED` is of `CASH_DISABLE`. One that resembles no
setting is not reported, because other tools use that prefix. The same key
given in code, to `Cash(...)` or `cash.configure(...)`, raises `ValueError`
instead.

**Why it matters.** The setting you meant is not in effect.

**What to do.** Rename or remove the key. `cash info` lists every setting in
effect and where it came from.

**When it is safe to ignore.** Never for long: the key does nothing.

## Side effects {#impure-codes}

The function does something a cache hit will not repeat. Every code here starts `IMPURE-`.

| Code | Applies to | Meaning |
|---|---|---|
| [IMPURE-HANDED-CALLABLE](#impure-handed-callable) | decorator | an argument is a function of yours that changes state |
| [IMPURE-OBSERVED-EFFECTS](#impure-observed-effects) | decorator | the first call wrote, sent or changed something |
| [IMPURE-SCOPE-MUTATION](#impure-scope-mutation) | decorator | the function rewrites a global it reads |
| [IMPURE-SIDE-EFFECTS](#impure-side-effects) | decorator | the source has likely side effects |

### IMPURE-HANDED-CALLABLE {#impure-handed-callable}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/decorator/runtime.py:KeyBuilder._hands_a_state_changing_callable @1f8f919e, cash/analysis/handed_callables.py:hands_a_state_changing_callable @0967f66a -->
**What happened.** The call handed the cached function a function of yours
that changes a global or a variable it closes over when it is called. It may
be passed directly (`run(record, 3)`), as a bound method, inside a
`functools.partial`, or in a list or object that the body calls into. An
object of your class counts when a special method or property of its class
changes a global (`__exit__` of a timer the body enters with `with cm:`, a
`__getitem__` or a property the body reads). A
function whose source cannot be read counts too, because cash cannot tell what
it changes. (A change to an object you passed in is seen after the call
instead, and reported as an argument mutation under
[IMPURE-OBSERVED-EFFECTS](#impure-observed-effects).)

**Why it matters.** A hit returns the stored value without running the body,
so the function you passed would not run and its change would be skipped.
That is why such a call runs uncached, every time, as plain Python runs it.
The warning is given once per cached function. Under `strict=True` the call
raises `CashImpureFunctionError` instead.

**What to do.** Have the function you pass return its result instead of
changing state, or call it outside the cached function and pass in what it
returns.

**When it is safe to ignore.** When the change is bookkeeping that nobody
reads back. The call is still correct; it is just not cached.

**Silencing it.** A `# @cash:assume-safe` line or a `with cash.assume_safe():`
block in the body does not reach it, because the caller hands the function in.
Whole function: `@cash.cache(assume_safe=True)` caches such calls again and
skips the change on a hit. See [Silencing one code](#silencing-one-code).

### IMPURE-OBSERVED-EFFECTS {#impure-observed-effects}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

**What happened.** cash watched the first (missing) call and saw it reach
outside its return value: a `file write`, a `subprocess`, or an `argument
mutation` (an object you passed in changed). Or it changed a setting the
process keeps outside any variable (`np.seterr(...)`,
`logging.getLogger("lib").setLevel(10)`, `sys.setrecursionlimit(n)`,
`atexit.register(f)`, `os.environ["MODE"] = "b"`): that call, and every later call of the function, is
not stored, since a hit would not make the setting. A connection to a server is a read
the key cannot see, reported as [KEY-NETWORK-READ](#key-network-read).
Each effect names the path or address and the line of your code that led to it; the one-line form shows how many there are and the first, and `f.cache_info()["warnings"]` lists them all.

<!-- claim: cash/tracking/read_classification.py:is_runtime_cache_path @0049e388 -->
Writes into a runtime's own cache are not reported: anything under a
`__pycache__` folder or under `NUMBA_CACHE_DIR`, and bytecode and numba cache
files (`.pyc`, `.nbi`, `.nbc`, and the `.nbi.tmp.<hex>` file numba writes
first). A hit that skips one only leaves the runtime to compile again.

**Why it matters.** A hit runs none of the body, so these effects happened
once and will not happen again. If the next step relies on them, later runs
behave differently from the first.

<!-- claim: cash/decorator/store.py:ResultStore.refusal @a4c15474, cash/decorator/purity_checks.py:PurityChecks.check_argument_mutation @f55c7b84 -->
<!-- claim: cash/decorator/purity_checks.py:PurityChecks.argument_identities @0b1d9a15, cash/_plain_data.py:identity_changed @c64ac6c0 -->
A call that changes an argument is **not stored**, so it runs every time,
unless cash can write the argument's new state back on a hit
([which arguments](decorator-limitations.md#results-cash-refuses-to-store)).
<!-- claim: cash/decorator/purity_checks.py:PurityChecks._report_written_back @f2c5cb4d -->
When it can write back every argument the call changed, the warning is one
line under its own code, [CACHE-ARG-WRITTEN-BACK](#cache-arg-written-back),
with nothing to fix.
A call that only binds attributes on an object it was handed is stored with
them and a hit binds them again, so nothing is said about it; where a hit
cannot replay them, the line says why (`... changed 'est' in place, and a hit
cannot replay it: it bound est.cache_ to an object that was there before the
call -- the result was not stored ...`).
The
arguments are checked on every miss, whatever their size, except those
[left out of the key with `ignore=`](decorator.md#leaving-arguments-out-of-the-key),
which are not checked at all. A plain list or tuple (of numbers, strings,
dates, and lists and tuples of them) is checked by the identity of every item
it holds, at every level, which costs a fraction of a hash; when every argument
is either such a list or a value that cannot change (a number, a string, a tuple
of them), nothing is hashed a second time. Any other argument is hashed again
after the call, and one that cannot be hashed again counts as changed. So does a draw from a random
generator held by an argument that `__cash_key__` or a registered hasher keys,
which that key does not see move. Past about 50 ms of hashing,
the message may say "an argument" instead of naming which one, when more than
one argument could have changed.

**What to do.** If the effect is part of the job, split the function: cache the
computation and do the writing in an uncached caller
([example](decorator.md#side-effects)). For an argument
mutation, return a modified copy instead. If the effect is incidental (a log
file, a temp file), put `# @cash:assume-safe` on the line the message names, or
run the code in `with cash.assume_safe():`.

<!-- claim: cash/decorator/runtime.py:CallRunner._refuse_registries @631605a3 -->
A call that changes a process setting (`np.seterr`, a logger's level,
`atexit.register`, `os.environ`) is not stored, and runs every time. Make
the setting outside the cached function if you can. If a hit may skip it,
waive it where it is made, as a file write: `# @cash:assume-safe` on its
line or on the `def` line, or `with cash.assume_safe():` around it. A
waiver around the call of the cached function does not reach into it
([details](how-it-works/decorator-path.md#side-effects)). In a notebook,
`# @cash:assume-safe` on the statement that changes a process setting
caches it. While other threads are running, a setting another thread
changed is not blamed on the function
([Threads and processes](tutorials/feature-guides/thread-safety.md#what-threads-share-and-what-each-call-keeps)).

<!-- claim: cash/decorator/purity_checks.py:PurityChecks.report_observed_effects @987ecb33 -->
**When it is safe to ignore.** When everything listed is bookkeeping nobody
reads back. Only the path this call took was watched, so an empty report does
not prove the function is pure.

**Silencing it.** Per line: `# @cash:assume-safe` on the line the message
names (an argument mutation names no line). Per block:
`with cash.assume_safe():` around the code that performs the effect. Whole
function: `@cash.cache(assume_safe=True)`. A process setting is waived the
same ways (above). See
[Silencing one code](#silencing-one-code).

### IMPURE-SCOPE-MUTATION {#impure-scope-mutation}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/decorator/purity_checks.py:PurityChecks.learn_mutating_captures @55d8f744 -->
**What happened.** The function reads a module global or captured variable,
and calling the function changed it. Binding one of its attributes or entries
to a new object counts too, even when the new value is equal
(`HELD.last = [n]`): a hit would leave the old object there. The message names
the variable and the line that changes it, which may be in a helper. A callable object that changes
what it holds when called (an instance memoising into `self`, a library
wrapper filling its cache) is not reported: cash just stops folding what it
holds, after one extra miss. Nor is a random generator the body draws from:
it stays in the key, and a hit moves it on as the computed call did.

<!-- claim: cash/decorator/runtime.py:CallRunner._refuse_class_writes @1376edfd, cash/decorator/class_writes.py:changed @b243ace2 -->
A call that binds an attribute of one of your classes (`Cfg.items =
Cfg.items + [x]`, `Cfg.count += 1`, `setattr(Cfg, "k", v)`, a classmethod's
`cls.items = ...`, an equal new list included) is also reported here, and is
not stored: a hit, or a new process, would leave the class as it was, where
plain Python leaves the new binding. Calls that do this run uncached. A
waiver where the write is made (`# @cash:assume-safe` on its line, `with
cash.assume_safe():` around it, `assume_safe=True`) stores it again, and a
hit then skips the write.

<!-- claim: cash/decorator/runtime.py:KeyBuilder._rebinds_its_scope @4c4e2b1c, cash/decorator/scope_writes.py:unwaived_writes @7ac0a833 -->
A function that rebinds a module global or a variable it closes over
(`global N; N = N + 1`, `nonlocal n; n += 1`), in its own body, in a helper
it calls or in a cached function it runs, is reported here too, and every
call runs uncached: plain Python reads the new value on the next call,
which the key does not hold and a hit would not set. A variable of the
call that a function defined inside it rebinds is not such state, and a
global it loads lazily is cached once loaded (below). Nor is a
pure counter: a name nothing the call runs reads except to move itself on
(`N += k`, `N = N + k`, `N = N - 1`, with `k` a constant, a local or a name
the call does not rebind) cannot change what it returns, so the call is
cached with the IMPURE-SIDE-EFFECTS warning and a hit skips the step. Any
other read of it (in the return, a condition, a helper, an argument,
`globals()`, `getattr`) runs the call uncached. A waiver
where the write is made (`# @cash:assume-safe` on its line, on its
`global` / `nonlocal` line or on the `def` line, or `assume_safe=True`)
caches it again, and a hit then skips the write and returns what the first
call returned.

<!-- claim: cash/decorator/lazy_init.py:may_load @74e7a54c, cash/decorator/runtime.py:KeyBuilder._lazy_loads @ef1bff75 -->
A global the code loads lazily is cached once it is loaded:
`if WORDS is None: WORDS = load()` (or `not WORDS`, `WORDS == ()`,
`WORDS is _UNSET`, an early `if WORDS is not None: return WORDS`,
`WORDS = WORDS or load()`, the same test again under a lock). When every
write of the global is behind such a test and the value it holds fails the
test, no write can run, so the call is keyed by that value and a hit leaves
the global as plain Python does. While it is unset the call runs uncached,
without a warning, and loads it; a new process loads it again on its first
call. A test cash cannot read without running your code (`not WORDS` on
an instance of your class) runs every call uncached, with this warning, as
does another write of the name in the call, `setattr` or `globals()` in
it, a variable captured from an enclosing function loaded this way, and a
memo dict filled per argument (`if k not in CACHE: CACHE[k] = load(k)`).

<!-- claim: cash/decorator/scope_writes.py:inplace_changes_read @d3983750, cash/decorator/scope_writes.py:_use @efcb4d22 -->
A function that changes in place a module global or an object it closes
over, and also reads it (`LOG.append(x); return len(LOG)`, `M[k] =
M.get(k, 0) + 1`, `if x in SEEN: return False` then `SEEN.add(x)`), in its
own body, in a helper or in a cached function it runs, is reported here
too, and every call runs uncached: before, the key left the name out, a hit
skipped the change, and the first result was served for good. A change is
a container method that changes it (`append`, `add`, `update`, `pop`,
...), an item or attribute stored or deleted, or `+=` on one; any other use
of the name reads it, handing it to a call included. A list, dict, set,
deque, bytearray or NumPy array the function reads and hands to code that
changes it (`add(LOG, x); return len(LOG)`) is caught when a call is seen
changing it: that call is not stored, and every later call runs uncached.
While another thread runs, which may have made the change, the call is not
stored and the variable stays in the key instead.
Some uses are not such state and keep caching: a global the body only
reads, a copy it changes, a list it only appends to and never reads (a hit
skips the append, as [IMPURE-SIDE-EFFECTS](#impure-side-effects) says), a
call counter `RUNS["n"] += 1` or `C[k] = C.get(k, 0) + 1` (the read only
feeds the change), `D.setdefault(k, v)` as a statement of its own, a logger
or `warnings.warn`. A memo dict the function reads and fills runs uncached
too, and so does a get-or-create registry in a helper it calls (`if k not
in REG: REG[k] = make(k)`): cash cannot tell either from a set of values
already seen, whose result depends on what earlier calls left. Waive it
where the write is made
(`# @cash:assume-safe` on its line or on the `def` line, or
`assume_safe=True`) and it is cached, with the change skipped on a hit.

**Why it matters.** A hit skips the change, so a counter stops counting. cash
also stops folding that variable into the key, so a change you make to it
elsewhere no longer invalidates the entry. While other threads are running,
cash cannot tell the call's change from another thread's, so that call's
result is not stored either
([STORE-STATE-CHANGED](#store-state-changed)).

**What to do.** Pass the value in as an argument and return the new value. If
updating shared state is the function's job, cache only the expensive part.

**When it is safe to ignore.** When the variable is the function's own memo
whose entries are what the function would compute anyway, or a log you are
happy for a hit to skip: waive the line, and calls are cached again.

**Silencing it.** Per line: `# @cash:assume-safe` on the line the message
names. Per block: `with cash.assume_safe():` around that line.
`assume_safe=True` on the decorator does not silence this code; filter it by
code if you must. See [Silencing one code](#silencing-one-code).

### IMPURE-SIDE-EFFECTS {#impure-side-effects}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/decorator/purity_checks.py:PurityChecks.surface_purity @045afef4 -->
**What happened.** Before the first call, cash read the source of the
function and its helpers and found shapes that make a cached result doubtful.
Each finding has a line number and a label:

<!-- claim: cash/decorator/purity_checks.py:PurityChecks._mutable_global_is_keyed @3ab7cf16 -->
<!-- claim: cash/analysis/purity_flow.py:_FreshFlow._check_insertion @70874c70, cash/analysis/purity_flow.py:_FreshFlow._loop_targets @bd0ebd1c, cash/analysis/purity_flow.py:is_log_line @90d04d4b, cash/effects.py:is_read_only_sql @94e903d1, cash/analysis/purity_visitor.py:PurityVisitor._writer_call @979d8bd0 -->
| Label | What it flags | Reported as |
|---|---|---|
| `impure_call` | A call made for its effect: `print` to stdout, `open(..., "w")`, `os.remove`, `subprocess.run`, `requests.post`, a write method such as `df.to_csv` on an object the function did not create, an in-place method such as `rows.sort()` on one (a `sort` whose result is used, as polars' `df.sort("ts")` is, returns a new object and is not reported), or a `@stateful` function; also reading the keyboard or standard input (`input()`, `sys.stdin.read()`, `for line in sys.stdin`) | this code |
| `scope_mutation` | `global` / `nonlocal`, or assigning to another object's attribute or item. `setattr` / `delattr` (`object.__setattr__`, `operator.setitem` / `delitem`, and a name bound to one) on an object a global or a captured variable holds, or on an element of one a loop or comprehension goes over (`[setattr(b, "x", v) for b in BOXES]`), counts too, however the call's value is used. An object the function made is its own: a literal, a copy, or what a numpy, pandas or polars function returns (`load = np.bincount(...); load[c] -= d`, `counts = pd.crosstab(...); counts.columns = [...]`), except a view of an argument (`np.reshape`, `np.asarray`, `out=`) | this code |
| `mutable_global` | A module global that other code in the module reassigns, and that the key does not fold | this code |
| `dynamic_pattern` | A callable picked at run time from a runtime namespace: `globals()[name]` or `vars(mod)[name]` called through (`globals()[name].fit(x)`), a local bound to one (`ns = globals(); ns[name]()`), or a table holding `eval` / `exec` | this code |
| `ambient_read` | The clock, a fresh UUID, an environment variable named at run time | [KEY-AMBIENT-READ](#key-ambient-read) |
| `network_read` | A GET request or a read-only SQL query | [KEY-NETWORK-READ](#key-network-read) |
| `untrackable_dep` | `eval` / `exec` / `compile`, a call to a function that `exec` / `eval` built from a string into a namespace of no module (`ns = {}; exec(rules_text, ns)`), `getattr(obj, name)()`, `globals()[name]()`, `globals().get(name)()` or `vars(mod)[name]()`, `operator.attrgetter(name)` or `methodcaller(name)` with a run-time name, `importlib.import_module`, `sys.modules[name]` | [KEY-UNTRACKABLE-DEP](#key-untrackable-dep) |

<!-- claim: cash/decorator/purity_checks.py:PurityChecks._hold_argument_mutations @594f6769, cash/decorator/purity_checks.py:PurityChecks.surface_held_mutations @bed8413c -->
A line of the function's own body that changes one of its arguments in place
(`rows.sort()`) is reported once that first call has run, and only when cash
cannot write the argument's new state back on a hit; when it can, the one line
of [CACHE-ARG-WRITTEN-BACK](#cache-arg-written-back) says so instead.
When the call bound attributes a hit cannot replay, the report ends with why
(`a hit cannot replay the attributes the call bound: it also changed
something else in its arguments in place: self.history.append (line 12)`).

Log lines (`logging`, `print(..., file=sys.stderr)`) are not reported. A
table of functions is not reported either, wherever it lives: a module-level
one (`HANDLERS[kind]()`) is hashed as a global, one built in the body
(`t = {...}; t[kind]()`) names its functions there, and one an argument holds
(`router.table[key]()`) is keyed with the argument; see
[Dispatch tables](decorator-limitations.md#dispatch-tables). Nor is a lookup
whose name is written out
(`sys.modules["helper"].g`, `getattr(helper, "g")`, `attrgetter("g")(helper)`):
cash follows the code it names.

**Why it matters.** `impure_call` and `scope_mutation` mean
a hit will not repeat the effect. `mutable_global` and `dynamic_pattern` are
worse: something the result depends on is not in the key, so editing it does
not invalidate the entry.

**What to do.** Fix the findings that are real. For each line you have checked
and accept, add `# @cash:assume-safe`:

<!-- test:skip reason="fragment: names a type or helper the page does not define" -->
```python
def build_report(rows):
    print(f"building {len(rows)} rows")  # @cash:assume-safe
    return summarise(rows)
```

<!-- claim: cash/analysis/mutable_globals.py:mutable_global_reads @cf411bf2, cash/analysis/helper_walk.py:_drop_audited @9ac7f1c5 -->
A `mutable_global` finding is listed once for each line that reads or changes
the global (`line 4: [mutable_global] reads module global 'RUNS' ...`). The
comment on such a line covers that line, and the global is no longer reported
once every line of the body that names it carries the comment. The key is the
same with or without the comment: it only says you accept that a change to the
global may not reach a cached result.

On the `def` line, the comment waives findings about the whole body, every
`mutable_global` finding included. For
several lines in a row, wrap them in `with cash.assume_safe():` instead. A line
that changes an argument in place is better fixed than waived: return a
modified copy.

<!-- claim: cash/decorator/reporting.py:Notices._not_shown_before @7e3fc337, cash/decorator/reporting.py:Notices.warn_once @772110d6 -->
**When it is safe to ignore.** When every line is a `print` to stdout or a
progress bar: you only lose the printout on hits. Never ignore
`mutable_global` or `dynamic_pattern`. This warning is shown once per cache,
not once per process. An edit that only moves the lines it names (a line added
above the function) does not show it again; one that changes the findings
does. A run whose warning filters ignore it, or turn it into
an error, does not count as having shown it, so a CI job that fails on it
fails on every run.

**Silencing it.** Per line: `# @cash:assume-safe`. Per block:
`with cash.assume_safe():`. Whole function: `@cash.cache(assume_safe=True)`.
See [Silencing one code](#silencing-one-code).

## Cache keys {#key-codes}

Something the result depends on may not be in the cache key. Every code here starts `KEY-`.

| Code | Applies to | Meaning |
|---|---|---|
| [KEY-AMBIENT-READ](#key-ambient-read) | both | the body reads the clock or a fresh UUID |
| [KEY-BOOL-STATE-TOKEN](#key-bool-state-token) | decorator | `state_token()` returned a bool |
| [KEY-BUILD-FAILED](#key-build-failed) | decorator | building the key raised; the call ran uncached |
| [KEY-CALLABLE-HASHER](#key-callable-hasher) | decorator | a hasher registered for every function |
| [KEY-DEPENDS-ON-OPAQUE](#key-depends-on-opaque) | decorator | a `depends_on=` target has no source or bytecode to fingerprint |
| [KEY-DYNAMIC-DEP-FAILED](#key-dynamic-dep-failed) | decorator | a `dynamic_depends_on` resolver failed |
| [KEY-DYNAMIC-DEPENDENCY](#key-dynamic-dependency) | decorator | code in an argument picks what it calls at run time |
| [KEY-FROZEN-MUTATED](#key-frozen-mutated) | decorator | a `frozen=True` result was modified |
| [KEY-FROZEN-NO-EFFECT](#key-frozen-no-effect) | decorator | `frozen=True` cannot mark this result |
| [KEY-FUNCTION-IMPURE](#key-function-impure) | decorator | the `key=` function reads something besides its arguments |
| [KEY-FUNCTION-RAISED](#key-function-raised) | decorator | the `key=` function raised; the call ran uncached |
| [KEY-HELPERS-UNWALKABLE](#key-helpers-unwalkable) | both | the code a function runs cannot all be found; not cached |
| [KEY-INSTANCE-STATE](#key-instance-state) | decorator | a bound method's instance cannot be hashed |
| [KEY-ITERATOR-CONSUMED](#key-iterator-consumed) | decorator | a registered hasher read an iterator argument; the call ran uncached |
| [KEY-LIBRARY-STATE-UNREAD](#key-library-state-unread) | decorator | the body read a library setting, a `ContextVar` or an object found by a lookup whose value cannot be compared; not cached |
| [KEY-LIBRARY-STATE-UNSEEN](#key-library-state-unseen) | both | with `CASH_TRACE=0`, for a coroutine or a returned iterator, a changed library setting is not detected; said once per process |
| [KEY-LIBRARY-VALUE-UNREAD](#key-library-value-unread) | both | a value set on a library's module is too big to look through for an iterator; code reading it runs every time |
| [KEY-MEMO-BEFORE-IMPORT](#key-memo-before-import) | both | a `functools` memo already held results when cash was imported |
| [KEY-LOOP-VAR-CHANGED](#key-loop-var-changed) | notebook | a loop body changes its loop variable before work cached for each pass |
| [KEY-NATIVE-READ-UNSEEN](#key-native-read-unseen) | both | a library read a file in compiled code that cash cannot see without the native file hook (macOS); the call or statement runs every time |
| [KEY-NETWORK-READ](#key-network-read) | decorator | the body reads from a server or database |
| [KEY-OPAQUE-CALLABLE](#key-opaque-callable) | decorator | a callable's code cannot be hashed |
| [KEY-READ-UNRECORDED](#key-read-unrecorded) | both | cash failed to record a read; the call or statement runs every time |
| [KEY-READS-NOT-KEPT](#key-reads-not-kept) | decorator | a helper read more files outside cached calls than cash remembers; a call it may have handed data to is not stored |
| [KEY-SOURCE-CHANGED](#key-source-changed) | decorator | a code file changed after import |
| [KEY-STALE-CASH-KEY](#key-stale-cash-key) | decorator | one `__cash_key__` stands for two different contents |
| [KEY-UNHASHABLE-ARG](#key-unhashable-arg) | decorator | an argument cannot be hashed; not cached |
| [KEY-UNHASHABLE-CAPTURE](#key-unhashable-capture) | decorator | a value a closure reads cannot be hashed; not cached |
| [KEY-UNHASHABLE-DEFAULT](#key-unhashable-default) | decorator | a parameter default cannot be hashed; not cached |
| [KEY-UNHASHABLE-GLOBAL](#key-unhashable-global) | decorator | a global the function reads cannot be hashed |
| [KEY-UNTRACKABLE-DEP](#key-untrackable-dep) | decorator | the body picks code by a run-time name in a way cash cannot check; not cached |

### KEY-AMBIENT-READ {#key-ambient-read}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/effects.py:MODULE_CALLS @635ceceb, cash/analysis/purity_visitor.py:PurityVisitor.visit_Subscript @3b13759e -->
<!-- claim: cash/analysis/ambient_reads.py:ambient_call @00d7cd08, cash/effects.py:_canonical_names @afe31e4b -->
<!-- claim: cash/effects.py:CLOCK_WHEN_ARGS_OMITTED @3c78d511, cash/effects.py:_reads_clock_when_omitted @b543a896 -->
**What happened.** The function reads the clock, a fresh UUID or random
bytes from the system (`datetime.now()`, `date.today()`, `time.time()`,
`uuid.uuid4()`, `os.urandom()`, `secrets.token_hex()`, `pd.Timestamp.now()`), an environment variable whose name is only known at
run time (`os.getenv(name)`), or the whole environment (`os.environ.copy()`,
`.items()`, `dict(os.environ)`). A helper whose body only returns one of
these reads is reported where it is called, however it is called: `now()`,
`clocks.now()`, `Clock.now()` or `self.stamp()`.
The same read in code the call runs without naming it is reported too, naming
that code: a function held in a table or a list (`HANDLERS["stamp"](x)`),
passed as an argument, and a property or dunder method (`settings.stamp`,
`settings["KEY"]`, `with settings as mode:`) of an object the function reads
or is given.

<!-- claim: cash/analysis/helper_walk.py:HelperWalk._reads_unseen @2f850546, cash/analysis/helper_code.py:unseen_reads @5688ee75 -->
A helper built by `exec` from a string
(`exec("def stamp(x):\n    return x + time.time()", globals())`) has no
source to show such a read. When its compiled code reads an attribute,
imports, or calls something other than its arguments, builtins such as
`len` and functions of yours cash reads, it is reported as reading state cash
cannot see: the decorator warns, and a notebook statement calling it runs
every time. A helper built so that only computes on its arguments is cached
as before.

<!-- claim: cash/effects.py:environment_input @3b23d3f4, cash/decorator/environment_fold.py:EnvironmentFold.fold_environment @3b2635d0 -->
<!-- claim: cash/analysis/purity_flow.py:is_log_helper @6bf250bd, cash/analysis/ambient_reads.py:log_helper_names @8960a844 -->
<!-- claim: cash/analysis/ambient_reads.py:clock_helper_read @a0285688 -->
An environment read with the name written out (`os.getenv("TENANT")`,
`"DEBUG" in os.environ`) or held in a module constant named in capitals
(`os.getenv(TENANT_VAR)`), what a standard-library helper reads for you
(`os.path.expandvars("$DATA_DIR/x")`, `os.path.expanduser`, `Path.home()`,
`tempfile.gettempdir()`, `shutil.which`), a read of the working directory
(`os.getcwd()`, `Path.cwd()`, `os.path.abspath(p)` or `Path(p).resolve()` on
a path that may be relative), a read of the command line (`sys.argv`, or
`parser.parse_args()` with no list of its own) and a read of the process
itself (`os.getpid()`, `threading.get_ident()`, `hash()` of text, which
depends on `PYTHONHASHSEED`) are not reported: their values are folded into
the key. A
reading that only goes into a log line is not reported either.

**Why it matters.** The value is an input the key cannot see. The first call's
value is stored and returned to every later call, in every later process.

<!-- claim: cash/analysis/cacheability_decision.py:_helper_ambient_reasons @bb79fa35 -->
In a notebook, a statement that calls a function of yours making such a read
(`s = stamp(1)`, where `stamp` returns `time.time()`), there or in a helper it
calls, is not cached: it runs every time, as it would without cash, and the
warning names the function and the read once per session. A clock that
measures time passing (`time.perf_counter()`, `time.monotonic()`) does not
count there.

**What to do.** Pass the value in, so it reaches the key:

```python
from datetime import date

import cash

# as_of is an argument, so it is in the key
@cash.cache
def report(rows, as_of):
    return sum(rows), as_of

report([1, 2, 3], as_of=date.today())
```

For an environment variable, write its name out.

**When it is safe to ignore.** When freezing the value is the point, such as
a timestamp of when the result was computed. Like
[IMPURE-SIDE-EFFECTS](#impure-side-effects), it is shown once per cache, and
again only when an edit changes the findings.

**Silencing it.** Per line: `# @cash:assume-safe`. Per block:
`with cash.assume_safe():`. Whole function: `@cash.cache(assume_safe=True)`.
See [Silencing one code](#silencing-one-code).

### KEY-BOOL-STATE-TOKEN {#key-bool-state-token}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/data_source.py:state_token_of @9063dc22 -->
**What happened.** Your `DataSource.state_token()` returned `True` or
`False`.

**Why it matters.** A bool cannot say "the data is different now", so entries
never invalidate when the source changes.

**What to do.** Return something that changes with the data: a version, a
digest, an mtime, an ETag. See [Data sources](api/data_sources.md).

**When it is safe to ignore.** Never, if the source can change while your
program runs.

### KEY-BUILD-FAILED {#key-build-failed}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/runtime.py:KeyBuilder.resolve @3e7101e2 -->
**What happened.** Something raised while cash built the cache key. The
message names the exception and, when it can, the argument type. The call ran
and returned its real result, uncached.

**Why it matters.** That call is not cached. Nothing stale can be served.

**What to do.** If the exception points at a type of yours, register a hasher
for it with `cash.register_hasher`. If it does not, please report it as a bug
with the traceback.

**When it is safe to ignore.** When the function is cheap enough to run every
time.

### KEY-CALLABLE-HASHER {#key-callable-hasher}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/core.py:Cash.register_hasher @0fc93c81 -->
**What happened.** You registered a hasher for `types.FunctionType`,
`types.MethodType` or `functools.partial`. The registration took effect.

**Why it matters.** That hasher decides the identity of every function passed
to a cached function. Closures from one factory share a name and a body, so a
hasher keyed on the name gives them one entry, and the second call gets the
first one's result.

**What to do.** Pass a module-level function and give the captured value to
the cached function as an argument. If you keep the hasher, make it return the
captured values too.

**When it is safe to ignore.** When your hasher already returns everything that
tells two such functions apart.

### KEY-DEPENDS-ON-OPAQUE {#key-depends-on-opaque}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/registry.py:FunctionRegistry._register_declared_callable_dep @ca1f6c51, cash/decorator/registry.py:warn_inert_dependency @6242cef6 -->
**What happened.** A callable in `depends_on=` has no source and no Python
bytecode (a builtin, a NumPy ufunc, or an installed compiled extension). cash
can key it only by its name, so the declaration does next to nothing. An
extension built inside your project (`build_ext --inplace`, an editable
install) does not warn: it is keyed by the content of its built file.

**Why it matters.** Changing that callable will not invalidate the entry.

**What to do.** For an extension you build and install yourself, pass its
version as an argument, or use a `DataSource` whose token is the build id.

**When it is safe to ignore.** Usually: a stdlib or pinned third-party builtin,
such as `depends_on=[math.sqrt]`, will not change between runs.

### KEY-DYNAMIC-DEP-FAILED {#key-dynamic-dep-failed}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/registry.py:resolve_dynamic_dependencies @7d3cf520 -->
**What happened.** A `dynamic_depends_on=` resolver raised, or returned
something that is not a `DataSource`, a list of them, or `None`. The call ran
uncached, and so did any cached function that called it: its result depends
on sources nothing recorded.

**Why it matters.** Every such call recomputes. Nothing stale is served.

**What to do.** Fix the resolver. It receives the same arguments as your
function. Wrap a raw value in a `DataSource`, and return `None` for calls with
no dependency.

**When it is safe to ignore.** When the function is cheap. If the dependency
no longer changes, remove `dynamic_depends_on=`.

### KEY-DYNAMIC-DEPENDENCY {#key-dynamic-dependency}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/decorator/code_args.py:CodeArgs._warn_untrackable_in_carrier_once @03164528 -->
**What happened.** An object you passed to a cached function carries code, and
that code picks what it calls at run time: `getattr(module, name)()` with
`name` in a variable, `eval`, a dynamic import. The message names the method,
line and argument.

**Why it matters.** The key cannot name the function the call lands on, so
the call is treated as the same line in the cached function's own body is
([KEY-UNTRACKABLE-DEP](#key-untrackable-dep)): a
lookup by name (`getattr`, `import_module`) is served only while a trace of
what the call ran still holds; anything else, or any lookup
with `CASH_TRACE=0`, runs uncached. `getattr(self, name)()` in a
method of the argument's own class is not reported: every method of that
class is in the key already. Nor, on a traced call, is an `import` in a
method of a module not loaded yet: an import that runs is in the trace, and
an edit to that module recomputes; with no trace such a call runs uncached.

**What to do.** Call the function by name where you can. Otherwise list the
candidates with `depends_on=[...]`.

**When it is safe to ignore.** When the functions it can pick never change.

**Silencing it.** Per line: `# @cash:assume-safe` on the line the message
names. Per block: `with cash.assume_safe():` around that line.
`assume_safe=True` on the decorator does not silence this code, because the
line is in an argument's code, not the function's. See [Silencing one
code](#silencing-one-code).

### KEY-FROZEN-MUTATED {#key-frozen-mutated}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/decorator/frozen.py:FrozenResults.audit @b021d0b5, cash/backends/memory_backend.py:InMemoryBackend._frozen_hit @689abacc -->
**What happened.** A function marked `@cash.cache(frozen=True)` promised its
result is not modified, and a later check found one of its results modified.

**Why it matters.** Until the check, cached functions receiving that object
could be served results computed for the unmodified object. From the check on,
it is keyed by content, so later calls are correct. Where cash can, the check
runs at every use as an argument, so the call right after the change is
keyed correctly: a copy-on-write pandas frame, and a dict, list, set or plain
instance (by the C extension's watchers; under 64 KiB by
hashing it). For anything else checks run at the 8th use and every 64th after
that, or every use under `CASH_DEBUG=1`
([which results](decorator.md#frozen-and-large-arguments)). A hit of the
frozen function checks the object it handed out before, whenever it would
hand it back again and cash can watch it: once changed, that object is not
handed out again, and the hit gets a new copy of the stored result. One cash
cannot watch (a list or tuple returned as the result, a small value) is
handed back unchecked.

**What to do.** Find what modifies it (often `model.fit(...)`), then either
remove `frozen=True` or modify a copy.

**When it is safe to ignore.** Never.

**Silencing it.** No waiver silences this code: not `# @cash:assume-safe`,
`with cash.assume_safe():` or `assume_safe=True`. See [Silencing one
code](#silencing-one-code).

### KEY-FROZEN-NO-EFFECT {#key-frozen-no-effect}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

**What happened.** A `frozen=True` function returned a value cash cannot mark:
a `set`, or an object that takes no new attributes (`__slots__`, many C
types).

**Why it matters.** `frozen=True` does nothing for this result; cached
functions receiving it still hash it in full.

**What to do.** Return a numpy array, a dataframe, a list, tuple or dict, or an
object that takes attributes. Or remove `frozen=True`.

**When it is safe to ignore.** When the result is small.

### KEY-FUNCTION-IMPURE {#key-function-impure}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/decorator/arg_key.py:key_function_impurities @b523bd66, cash/decorator/runtime.py:KeyBuilder.key_arguments @316e84b5 -->
**What happened.** The function passed as `key=` reads something besides its
arguments: a file, the clock, a random number, the network, a database, a
subprocess or the environment. Reading its code finds most of these when the
function is decorated; a file read through a reader cash does not name is
caught on the first call.

**Why it matters.** The key decides which stored result a call gets. A key
that depends on something else can give equal arguments different keys (no
hits), or give two calls whose results differ the same key (a wrong result
served).

**What to do.** Compute the key from the arguments alone. Pass anything else
it needs as an argument of the cached function, or let the cached function
read it, where cash tracks it.

**When it is safe to ignore.** Never, unless what it reads cannot change while
the cache is in use.

**Silencing it.** Whole function: `@cash.cache(assume_safe=True)`.
`strict=True` raises `CashImpureFunctionError` instead. See [Silencing one
code](#silencing-one-code).

### KEY-FUNCTION-RAISED {#key-function-raised}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/arg_key.py:keyed_arguments @2ce02f52 -->
**What happened.** The function passed as `key=` raised when called with the
call's arguments. The call ran and returned its real result, uncached.

**Why it matters.** Every call that makes the key function raise runs the
body. The warning appears once per function, not once per call.

**What to do.** Read the exception and make the key function handle every
call the cached function accepts, defaults included.

**When it is safe to ignore.** When those calls are cheap to recompute.

### KEY-HELPERS-UNWALKABLE {#key-helpers-unwalkable}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

**What happened.** cash keys a function by the code of every helper it can
reach, however deep, and so the code an argument's code reaches and every
function a decorated callable wraps. Here that code could not all be found.
Either it never ran out: something hands out a new function each time it is
read (a module `__getattr__` that builds one, for example), so the walk passed
thousands of them. Or finding it failed: reading the function's helpers raised,
or an object it runs could not be looked into (the message names the error).
The function ran uncached.

In a notebook, cash follows every function a statement calls, however deep, to
find one that writes a file. When that walk passes thousands of functions, cash
cannot tell, so the statement runs every time, as if it wrote a file.

**Why it matters.** That function is never cached. Nothing stale can be served:
cash does not cache under a key that leaves code out.

**What to do.** Stop creating the helper on every read (build it once and keep
it). If the message names an error that is not your code's, report it as a
bug with that error.

**When it is safe to ignore.** When the function is cheap enough to run every
time.

### KEY-INSTANCE-STATE {#key-instance-state}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/closure_fold.py:ClosureFold.fold_bound_self @fc2b3d0f -->
**What happened.** You cached a bound method (`c.cache(obj.method)`) and the
instance could not be hashed, so cash keyed on the object's in-memory identity.

**Why it matters.** Identity means nothing in a new process, so every new run
recomputes.

**What to do.** Register a hasher for the class that returns what the result
depends on:

<!-- test:skip reason="fragment: names a type or helper the page does not define" -->
```python
cash.register_hasher(Config, lambda c: c.fingerprint)
```

**When it is safe to ignore.** In a long-running process with one instance.

### KEY-ITERATOR-CONSUMED {#key-iterator-consumed}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/runtime.py:KeyBuilder._check_iterators_unread @5c064713 -->
**What happened.** An argument is an iterator (`map(...)`, `iter(rows)`,
an iterator class of your own), and building the key read it: a hasher
registered for its type, or some other part of the key. An iterator can be
read once, so the body got what was left of it. The call ran uncached.
When cash cannot tell how far an iterator was read and a registered hasher
could have read it, it says so too.

Two cases do not lose items. A `key=` function reads a copy of the
iterator. A generator keyed by a hasher registered for generators is read
once, and the hasher and the body each get a generator over its items; only
one with more than 100,000 items runs uncached with this warning, and its
body still gets every item.

**Why it matters.** The body's result was computed from an emptied
iterator. Stored, it would be served to every later call with the same
key, a list of the same rows included.

**What to do.** Pass a list or a tuple instead of the iterator, or use
`key=` to key the call by its items.

**When it is safe to ignore.** When the message says the iterator *may* have
been read and you know the key did not read it. When it says it was read,
the result of that call came from an emptied iterator.

### KEY-LIBRARY-STATE-UNREAD {#key-library-state-unread}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

**What happened.** While the body ran, it (or a library it called) read a
setting kept outside its arguments: a `ContextVar`, or a library's settings
object. cash records such reads as the body runs
and checks each again before it serves the entry: `sc.settings.n_jobs`,
`sklearn.set_config(...)`, `pd.set_option(...)`, NumPy's print options and
error handling, `decimal`'s context, a `ContextVar` of yours, a logger the
body looked up by its name. This one holds a value that is not plain data
(numbers, strings, enums, and lists, tuples, sets and dicts of them), an
object the body found by a lookup could not be read, or the setting cannot
be read without changing it (the umask, outside Linux), so cash cannot tell
whether a later call sees the same value.

**Why it matters.** Nothing is wrong with the results. The call is not
stored, so it costs its full time on every run.

Reading the objects the body found by a lookup can also take longer than the
time cash allows for it (a garbage collection landing in the read, say).
Then only that call is not stored: the message says so, and the next call is
checked again and stored when the read fits in time.

**What to do.** For a `ContextVar`, keep plain data in the variable (a name
or a number standing for the object). For an object found by a lookup, look
it up outside the function and pass in what the body needs from it (a
logger's level). Otherwise pass the value in as an argument. When only an
occasional call says it ran out of time, nothing needs doing.

**When it is safe to ignore.** When the function is quick, or when the
message is about a read that ran out of time and comes rarely.

### KEY-LIBRARY-STATE-UNSEEN {#key-library-state-unseen}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

**What happened.** A cached call was stored, and its body ran unrecorded:
with `CASH_TRACE=0`, as a coroutine, or returning an
iterator whose code runs after the call. Or, for a function, what its body
finds by a lookup (a logger by its name) could not be watched, as the
`sys.monitoring` tool ids cash would take for it (5 and 2) are held by other
tools. Only a recorded body has the
library settings it read checked before a hit is served (see
[KEY-LIBRARY-STATE-UNREAD](#key-library-state-unread)). In a notebook, the
same for a statement that reads a library's object (an imported class, a
DataFrame) and was stored with `CASH_TRACE=0`. Cash
says this once per process, the first time such a call or statement is
stored, whatever the function calls: a library is often reached through an
argument (`df.to_string()`, `model.fit(X)`), which the function's own code
does not name.

**Why it matters.** A setting changed between two calls with the same
arguments, or in another cell, is not seen: `sklearn.set_config(...)`, `np.seterr(...)`,
`pd.set_option(...)`, `sc.settings.n_jobs = ...`, `decimal`'s context, a
`ContextVar`, an attribute set on a library's class (`Model.scale = 5`). The
later call or statement is served the result made under the old
setting. Library versions, environment variables and your own globals are
still keyed, and so, in a notebook, is a setting made on a module the
statement names (`sklearn.preprocessing.StandardScaler()` after
`sklearn.set_config(...)`).

**What to do.** Pass the setting in as an argument, or clear the cache
after changing a setting. The message also names the way out for its case:
with `CASH_TRACE=0`, unset it; for
an `async def`, move the part that reads the setting into a sync function
and cache that one instead; for a returned iterator, return a finished
value such as a list. In a notebook, `# @cash:no-cache` runs a statement
whose result a setting changes every time.

**When it is safe to ignore.** When your cached code does not depend on
library settings, or you never change them between runs.

**Silencing it.** No waiver silences this code: not `# @cash:assume-safe`,
`with cash.assume_safe():` or `assume_safe=True`. Filter it by its message:
`warnings.filterwarnings("ignore",
message=r"\[KEY-LIBRARY-STATE-UNSEEN\]")`. See [Silencing one
code](#silencing-one-code).

### KEY-LIBRARY-VALUE-UNREAD {#key-library-value-unread}

<span class="md-tag cash-warning-path">both</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/notebook/callee_reach.py:_holds_a_draw @4bd590bd -->
**What happened.** Your code set a value on a library's module
(`textwrap.rows = ...`), and code you run reads it. Cash looks inside such a
value for an iterator, an open file or a random generator, because reading
one moves it and a cached result would not. This value was too big or too
deeply nested to look through: more than 5,000 containers and objects in
all (plain numbers and strings do not count), nested more than 32 deep, or
more than a million items in one. Cash cannot say it holds no iterator, so it treats it as one:
code reading it runs every time instead of being served from the cache.

**Why it matters.** Nothing is wrong with the results. The code that reads
the value is not cached, so it costs its full time on every run.

**What to do.** Keep iterators and random generators out of values you set
on a library's module, and keep such values small, or hold the value in a
variable of your own instead.

**When it is safe to ignore.** When the code reading the value is quick.

### KEY-MEMO-BEFORE-IMPORT {#key-memo-before-import}

<span class="md-tag cash-warning-path">both</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/tracking/memos_before_import.py:find_memos_filled_before_import @e09c920f, cash/tracking/memos_before_import.py:warn_memos_filled_before_import @f66dd90f -->
**What happened.** When `import cash` ran, a function of yours memoised
with `functools.lru_cache` or `functools.cache` already held results: it
was imported and called ahead of cash. The message names the memo (up to
three of them) and points at its definition. It is shown once, at the
import. Only module-level memos in your own modules are looked at.

**Why it matters.** cash watches file reads from `import cash` on. A file
the memo read before that was read where cash could not see it, and later
calls are served from the memo and read nothing. A cached function that
gets its data from the memo records no file, so an edit to that file
returns the old result with no other warning.

**What to do.** Import `cash` before the modules that call the memo, or
pass the file's path as an argument (`load_cfg("config.yaml")`) from inside
the cached function.

**When it is safe to ignore.** When the memo reads no file (it computes
from its arguments), or no cached function uses it.

### KEY-LOOP-VAR-CHANGED {#key-loop-var-changed}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/control_structures/loop_target_change.py:target_changed_before_cached_work @1d8505cf, cash/notebook/control_structures/for_handler.py:ForLoopHandler._warn_target_changed @e307b4b5 -->
**What happened.** A `for` loop that cash runs pass by pass changes its loop
variable in place (`q.append(...)`, `q[0] = ...`, `q += ...`, `q.n = ...`)
before a statement of the same pass that cash caches: a call of yours or of a
library, or a binding that reads the variable. The message names the cell, the
line that changes the variable and the line of the cached work. It is shown
once per loop, when the loop first runs, and read from the loop's text alone.

**Why it matters.** Each pass is keyed on the loop variable as the `for`
binds it. The change comes after that, so it is not in the key: two passes
whose values were equal when bound share one cached result, and the second
gets the first's answer, on the first Run All too.

**What to do.** Make the value that tells the passes apart part of the `for`
target (`for i, q in enumerate(items):`): only names the `for` binds reach
the key of each pass. If there is no such value, put `# @cash:no-cache` on a
line of its own above the statement the message names.

**When it is safe to ignore.** When the passes never start out equal (each
`q` differs when bound), or the cached work does not depend on the change.

### KEY-NATIVE-READ-UNSEEN {#key-native-read-unseen}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/tracking/reader_patches.py:_NATIVE_READERS @41501bff, cash/tracking/reader_patches.py:_note_native_read @a6420ce4, cash/tracking/file_tracker.py:FileAccessTracker.note_native_read_unseen @ecf28e99, cash/decorator/file_deps.py:never_fresh_reads @344e3283 -->
**What happened.** Your code read a file through a library that opens it in
compiled code: `cv2.imread` or `cv2.imreadmulti`, `netCDF4.Dataset`, DuckDB's
`read_csv`, `read_json`, `read_parquet`, `from_csv_auto` or `from_parquet`,
`pyogrio.read_dataframe`, `read_arrow`, `open_arrow` or `read_info` (which
`geopandas.read_file` calls), `fiona.open`, or `osgeo.gdal.Open`, `OpenEx` or
`OpenShared`. On Linux and Windows the [native file
hook](known-limitations.md#reads-through-a-loader-cash-cannot-see) sees that
open. Where it is off (on macOS, or with `CASH_NATIVE_FILE_HOOK=0`) nothing
does. The message names the reader, the file and the line that called it. A
cached function's call is not stored, nor a notebook statement's: an entry
holding a file nobody can check would never be served. It runs again every
time, and the next call's miss says `not stored last time: <reader> read
<file> in compiled code, which cash cannot check`.

**Why it matters.** The function or statement gets no speed-up from cash.
Nothing stale is served: with the file missing from the entry, a hit would
have handed back the old result after the file changed.

**What to do.** For a cached function, name the file with
`file_depends_on=`, with every file the reader takes with it (a shapefile's
`.dbf` and `.shx`): cash then checks them by content, and the call is cached
again. In a notebook, move the read into a function cached that way, or leave
it: the statement's result is right.

**When it is safe to ignore.** When the call or statement is cheap.

### KEY-NETWORK-READ {#key-network-read}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/decorator/purity_checks.py:PurityChecks.surface_purity @045afef4, cash/analysis/purity_policy.py:DECORATOR_POLICY @44b8bc03, cash/effects.py:MODULE_CALLS @635ceceb -->
<!-- claim: cash/analysis/purity_visitor.py:_opens_tracked_database @1205d3ff -->
**What happened.** The function fetches from a server (`requests.get`,
`httpx.get`, `urlopen(url)`) or queries a database (`cur.execute("SELECT
...")`, `pd.read_sql`). A query over a SQLite file the function opens itself
is not reported: that file is tracked. Writes (`requests.post`, `INSERT`) are
[IMPURE-SIDE-EFFECTS](#impure-side-effects) instead.

<!-- claim: cash/decorator/purity_checks.py:PurityChecks._report_observed_network @23e868ea -->
A fetch the source does not name (`requests.Session().get(url)`, a client
library) is caught when the first call runs:
the message then lists the `socket connect` and the line of yours that led to
it. A remote file a reader opened by URL (`pd.read_csv("s3://...")`) is not
reported: it is tracked by its ETag.

**Why it matters.** The answer is an input the key cannot see. The first
answer is stored and served to every later call.

**What to do.** Say how old an answer may be:

```python
import cash
import requests

@cash.cache(ttl=3600)            # an hour at most
def rates():
    return requests.get("https://api.example.com/rates").json()
```

A `ttl=` silences this warning. Under `strict=True` the call raises unless a
`ttl=` is set.

**When it is safe to ignore.** When the answer never changes for the arguments
you pass, such as a fetch by pinned version.

**Silencing it.** Per line: `# @cash:assume-safe`. Per block:
`with cash.assume_safe():`. Whole function: `@cash.cache(assume_safe=True)`,
or a `ttl=`. See [Silencing one
code](#silencing-one-code).

### KEY-OPAQUE-CALLABLE {#key-opaque-callable}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/decorator/code_args.py:is_user_code_carrier @937e4653, cash/install_paths.py:is_user_module @c8e57159, cash/decorator/user_code.py:is_user_code_object @5b5cb232 -->
**What happened.** A function, class or object from your own code reached a
cached call (as an argument or a default), and cash could not hash its code.
The typical case is a class of yours whose behaviour comes from a compiled
function, such as `__call__ = staticmethod(abs)`. Library callables do not
trigger it, and neither do compiled library objects and their methods
(`re.compile(p).match`, a lock, a stream), wherever they are reached.

**Why it matters.** Editing that code will not invalidate the entry.

**What to do.** If the result depends on it, name the wrapped function with
`depends_on=[my_fn]`. If it does not, mark the type with
`cash.opaque(TheType)` (or `@cash.opaque` on a class you own), which silences
this code for every object of that type.

**When it is safe to ignore.** When the compiled code it runs cannot change
under you, as with a builtin such as `abs`.

**Silencing it.** No waiver silences this code: not `# @cash:assume-safe`,
`with cash.assume_safe():` or `assume_safe=True`. `cash.opaque(TheType)`
does. See [Silencing one
code](#silencing-one-code).

### KEY-READ-UNRECORDED {#key-read-unrecorded}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/tracking/io_watch.py:_failed @f0b3769c, cash/tracking/file_tracker.py:FileAccessTracker.note_tracking_failed @7ebdf6cd, cash/decorator/file_deps.py:never_fresh_reads @344e3283 -->
**What happened.** Your code read a file, and cash's own code that records
the read raised an error. The message names the file, or the event when
there is no file, and the error. A cached function's call is not stored, nor
a notebook statement's: an entry holding a read nobody can check would never
be served. It runs again every time, and the next call's miss says `not
stored last time: cash failed to record <the read> (<error>), so it cannot be
checked`.

**Why it matters.** The function or statement gets no speed-up from cash.
Nothing stale is served: with the read missing from the entry, a hit could
have handed back the old result after the file changed.

**What to do.** Nothing in your code. Please report the error, with the
message, so cash can record that read.

**When it is safe to ignore.** When the call or statement is cheap.

### KEY-READS-NOT-KEPT {#key-reads-not-kept}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/tracking/read_credit.py:IDLE_READS_PER_CODE @8c252123, cash/tracking/read_credit.py:note_untracked_read @9aa7ff86, cash/decorator/file_deps.py:FileDeps.credit_remembered_reads @e51e9bab -->
**What happened.** A helper of the cached function read files while no
cached function was running, more of them than cash remembers for one
function (4,096), and this call reached the helper without the helper
reading a file. The message names the helper. The result was returned but
not cached, and the next call's miss says so.

**Why it matters.** A helper that keeps what it read (`functools.lru_cache`,
a module dict) hands a later call its data without reading again. cash
credits the cached call with the files the helper read earlier, so an edit
to one of them recomputes. Past the number it remembers, cash can no longer
say which file the helper handed over, and an entry stored with no file
would be served after the file changed. So the call runs every time
instead.

**What to do.** Pass the path the helper reads to the cached function as an
argument: a path the call was given is still matched against the files cash
remembers. Or call the helper only from inside cached functions, where each
read is recorded with the call that made it.

**When it is safe to ignore.** When the call is cheap, or the helper keeps
nothing between calls and the cached function did not call it this time.

### KEY-SOURCE-CHANGED {#key-source-changed}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/loaded_code.py:loaded_code_matches_disk @b9b7f6e5, cash/decorator/function_identity.py:warn_source_changed_since_load @767f9eca -->
<!-- claim: cash/loaded_code.py:_pyc_proves_unchanged @42e99e55 -->
**What happened.** A file holding a cached function or a helper was edited
after this process imported it, or the import loaded bytecode compiled from an
earlier save of it. The process runs the old code.

<!-- claim: cash/decorator/function_identity.py:OwnSourcePins.pin_own_source @58ac0174 -->
**Why it matters.** cash keys that code by what is actually running, so
results in this process are correct, and they are not reused after a restart
on the new code.

**What to do.** Restart the process to run the new code. A deploy that copies
files before restarting a service triggers this.

If the warning says the code ran from cached bytecode (`.pyc`), a restart
does not help: Python is loading bytecode from an earlier save. The `.pyc`
records the file's modification time in whole seconds and its size, so an
edit that keeps the size and lands in the same second, or that a copy put the
old modification time back on (`cp -p`, `tar`, `rsync -t`), looks current.
Save the file again, or delete its `__pycache__` entry; compiling with
`--invalidation-mode checked-hash` closes the gap. cash still keys every such
run by the old code, so the new code's first run recomputes.

**When it is safe to ignore.** Always, for correctness. Look into it if you
did not expect the file to change.

### KEY-STALE-CASH-KEY {#key-stale-cash-key}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/cash_key.py:KeyCheck._check @58df7e73, cash/decorator/cash_key.py:content_digest @85326417 -->
**What happened.** A class's
[`__cash_key__`](tutorials/feature-guides/custom-hashers.md#cash-key)
returned the same key for two objects holding different data. cash reads an
object's content in the background the first time it is keyed by
`__cash_key__` in a process, and compares it with what the same key stood for
before, in this run or an earlier one. The warning points at the
`__cash_key__` method.

**Why it matters.** The key is the object's whole identity, so results
computed from the first object's data are served for the second. That is a
wrong answer, not a slow one.

**What to do.** Make `__cash_key__` return something that changes whenever
the data does: a version you bump, a content id, or the source file's path
with its modification time.

<!-- test:skip reason="fragment: names a type or helper the page does not define" -->
```python
class Dataset:
    def __cash_key__(self):
        return (self.path, os.path.getmtime(self.path))
```

Then clear the results stored under the old key with `f.cache_clear()` on the
cached functions that took the object.

<!-- claim: cash/decorator/cash_key.py:content_digest @85326417 -->
**When it is safe to ignore.** When the difference is state that never
changes a result: a lazily filled memo, a load timestamp, a handle. cash
compares every attribute it can pickle, so such an attribute set before the
first cached call differs between runs. Turn the check off with
`check_cash_keys=False` if that is the case for your class.

### KEY-UNHASHABLE-ARG {#key-unhashable-arg}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/runtime.py:KeyBuilder.resolve @3e7101e2 -->
**What happened.** An argument could not be hashed, so no key could be built.
The message names the type, says the value is nested in a container, or says
it is nested too deeply to key: deeper than pickle follows, such as a long
linked list. A value a cached `functools.partial` binds counts as an argument
too. The call ran uncached.

<!-- claim: cash/decorator/arg_hashing.py:ArgHasher.unhashable_attribute @fa9cf9cb -->
When the argument is an object and one of its attributes is the reason (a
lock, a client or a logger an instance holds), the message names the
parameter and that attribute, and the fix line names the attributes that are
left to key on:

```text title="Output"
[KEY-UNHASHABLE-ARG] @cash.cache on app.Model.predict: the argument `self`, of type Model, could not be hashed: its attribute `_lock` (lock) cannot be hashed, so this call and every call like it does not cache.
  Fix: if Model is your own class, give it a __cash_key__(self) method that returns what identifies an instance and leaves `_lock` out, such as `def __cash_key__(self): return (self.weights, self.name)`; otherwise register a hasher with cash.register_hasher(Model, ...), or pass the argument by a hashable value.
```

It is also shown for an argument that is an `object()` or an instance of an
empty class that no module-level name or class attribute holds
(`f(x, object())`). Such a value
holds nothing, so only which one it is tells it from another, and cash keys
it by the name that holds it. Assign it to a module-level name
(`MISSING = object()`) and pass that, or pass a string or an enum member.

**Why it matters.** Every call with that argument recomputes. Nothing stale
is served.

**What to do.** For a class of yours, give it a
[`__cash_key__`](tutorials/feature-guides/custom-hashers.md#cash-key) method
that returns what identifies an instance. If the message names
`__cash_key__()` itself, that method raised or returned something cash cannot
hash; make it return a string, a number or a tuple of them. For a type you
don't own, register a hasher, or pass something hashable in its place (a
connection string, not a connection):

<!-- test:skip reason="fragment: names a type or helper the page does not define" -->
```python
class DatabaseSession:
    def __cash_key__(self):
        return self.database_url

# or, for a class you can't change:
cash.register_hasher(DatabaseSession, lambda s: s.database_url)
```

For a `functools.partial` of a closure or `lambda`, or a library's closure,
pass a module-level function and give the captured values as arguments
([Code you pass as an argument](decorator-limitations.md#code-you-pass-as-an-argument)).

**When it is safe to ignore.** When you do not need that call cached.

### KEY-UNHASHABLE-CAPTURE {#key-unhashable-capture}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/closure_fold.py:unhashable_capture @429b92fb, cash/decorator/closure_fold.py:ClosureFold.key_function_part @8a3ebd6c -->
**What happened.** The function, a helper it calls, or its `key=` function
is a closure that reads a captured variable whose value could not be hashed
-- an object holding a lock, a socket or a file handle -- or the `key=`
function is a callable object whose state could not be hashed. The call was
not cached. The message names the variable or the object's type.

The same goes for what any callable the call reaches was built with: the
instance a captured or passed bound method belongs to, the arguments of a
`functools.partial`, the values a function passed as an argument captured
(also under a partial), and data stored on a function.

<!-- claim: cash/decorator/class_data.py:_unhashable_annotation @acfaaaec -->
It is also shown when the function reads a class's annotations
(`typing.get_type_hints(Cfg)`, `Cfg.__annotations__`) and a value in them,
such as an `Annotated[float, Positive()]` marker, could not be hashed.

**Why it matters.** The function is not cached while it captures that value.
Keyed without it, a change to what the value carries (a setting on a config
object) would have served the old result.

**What to do.** Pass what the function needs as an argument, capture only the
plain values it reads (`weight = settings.weight` in the factory), or register
a hasher for the type.

**When it is safe to ignore.** When you do not need that call cached.

### KEY-UNHASHABLE-DEFAULT {#key-unhashable-default}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/closure_fold.py:ClosureFold._defaults_unhashable @4a8f48ad, cash/decorator/closure_fold.py:HelperIdentity.identity @17b720a0, cash/decorator/code_surface.py:CodeSurface._unpicklable_identity @8212071f, cash/decorator/code_surface.py:CodeSurface._unpicklable_member @d99f0517 -->
**What happened.** A parameter default of the function, of a helper it
calls, or of a function or class passed to it, could not be hashed, so the
call was not cached. The same goes for a callable class attribute with no
code of its own (a callable object holding a lock, a `functools.partial` of
a builtin) on a class that reaches the call. The message names the type.

**Why it matters.** The function is not cached for any caller, including
those that pass the argument.

**What to do.** Move the value out of the signature (build it in the body, or
require it), or register a hasher for its type. `def load(session=Session())`
is the classic case. When the parameter does not change the result (a
connection, a lock, a logger), leave it out of the key with `ignore=` or
`cash.Ignore`: its default is left out with it, as are all defaults under
`key=`.

**When it is safe to ignore.** When you do not need the function cached.

### KEY-UNHASHABLE-GLOBAL {#key-unhashable-global}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashImpurityWarning</span>

<!-- claim: cash/decorator/globals_fold.py:GlobalsFold.fold_read_globals @cb57665a -->
**What happened.** The function (or a helper) reads a module global that
could not be hashed, so it was left out of the key.

<!-- claim: cash/decorator/global_values.py:GlobalValues.carried_global_hash @7c01ff48, cash/decorator/global_values.py:GlobalValues.carried_state_digest @c837fc0f -->
The global can also be a callable that carries something cash cannot hash:
a library object's method kept under a name (`GET_OBJECT = s3.get_object`,
`PLOT = ax.plot`, `SUBMIT = pool.submit`), a `functools.partial` over a
generator, a `joblib.Parallel`, an object of your class holding a lock or a
session. The callable's code or name is still keyed and the call is still
cached. The message says which part was left out: the object a method is
bound to, a partial's arguments, or the callable's attributes. You see it
once per function and global.

<!-- claim: cash/decorator/key_values.py:SYNC_TYPES @fe64ee04 -->
A method of a lock or an event (`ACQUIRE = LOCK.acquire`), a logger's
methods, a stream's `write` and `flush`, and a list's `append` do not give
this warning: no result is computed from what those objects hold.

**Why it matters.** Changing that global will not invalidate the entry. For
a client method this means a client built with another region, endpoint or
account is served the entries of the first one.

**What to do.** Have the function read what the result depends on (a
connection string, not a connection), pass the value as an argument, or
register a hasher for its type.

**When it is safe to ignore.** When the global is set once at import and never
changed: a client, a logger, a compiled pattern.

**Silencing it.** Per line: `# @cash:assume-safe` on the line that reads the
global. Per block: `with cash.assume_safe():` around that line.
`assume_safe=True` on the decorator does not silence this code; filter it by
code if you must. See [Silencing one code](#silencing-one-code).

A waiver on the line does not reach a callable called by its bare name
(`SUBMIT(job)`, `PAR(tasks)`): for those, filter the code.

### KEY-UNTRACKABLE-DEP {#key-untrackable-dep}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/purity_checks.py:PurityChecks._warn_untrackable @f9cd7b17, cash/decorator/registry.py:FunctionRegistry.refresh_helper_bindings @00da10db -->
**What happened.** The function, or a helper it calls, picks the code it runs
by a name known only at run time: `getattr(module, name)()`,
`globals()[name]()`, `vars(module)[name]()`,
`importlib.import_module(name)`, `sys.modules[name]`,
`operator.attrgetter(name)`, `eval`, `exec` or `compile`. The message names
the line. The function runs uncached, and so does every cached function that
calls it.

<!-- claim: cash/decorator/code_trace.py:build @e1b236f1, cash/decorator/code_trace.py:verify @172e50c7, cash/decorator/refusal_verdicts.py:REPROBE_EVERY == 20 -->
A lookup by name (`getattr(module, name)`,
`importlib.import_module(name)`, `__import__(name)`) is cached instead: cash
records the code the call ran and what each lookup found, and serves a later
call only while all of it is unchanged. This warning then comes only when that
record cannot be checked again, and says why: the call ran a function that has
side effects or reads the clock, changed a global that code reads in place
(`heapq.heappush(HEAP, x)`: a hit would not change it again), a function no
name finds, a value too big to digest, or it left a thread running.
When it is a function no name finds, later calls with the same code and
argument types run uncached without building their key, in later processes
too; one in 20 is keyed and checked again. Not for a function built from a
string while the call ran (a library's compiler, as numba's is, building it
once per compile): the next call may not build it, so it is keyed and
checked as any other.

<!-- claim: cash/decorator/runtime.py:CallRunner._refuse_unrecorded @fce552d1, cash/decorator/runtime.py:KeyBuilder.carried_code_digest @22413734 -->
The same warning comes for a call that was handed code (an object whose
methods it calls, a function passed in) that calls helpers of yours, when
nothing recorded what the call ran (it returns an iterator, whose code runs
after the call, or another tool holds the monitoring ids) and cash could not
read that code either. Normally such an entry is stored with a digest of all
the code its arguments carry and the helpers it calls, which every lookup
builds again; only when that fails does the call run uncached.

<!-- claim: cash/analysis/helper_walk.py:HelperWalk._note_decided_at_run_time @33512d71 -->
With `CASH_TRACE=0` the same warning names an
`isinstance(x, Kind)` or `issubclass(c, Kind)` that Kind's own metaclass
answers with an `__instancecheck__` or `__subclasscheck__` of yours: what it
reads, such as a set its `register()` fills, is state the class keeps, and no
key holds it. With tracing on, the record of what the call ran covers it.

<!-- claim: cash/notebook/statement/processor.py:StatementProcessor._tell_looked_up_by_string @ed87cf4c -->
In a notebook, a statement whose function looks names up this way, and whose
trace cannot follow the lookup (`m = importlib.import_module(name)`, then
`m.scale(x)`), runs every time: the warning comes once per statement.

**Why it matters.** cash cannot tell from the source which code that name
lands on, so an edit to it, or to a global it reads, would not change the key.
Nothing stale is served: the call is not cached.

**What to do.** Call the function by name, or pass the function itself in as
an argument, where its code reaches the key. A module-level table of
functions (`STRATEGIES[name](data)`) is keyed too; see
[Dispatch tables](decorator-limitations.md#dispatch-tables).

**When it is safe to ignore.** When the function is cheap enough to run every
time.

**Silencing it.** Per line: `# @cash:assume-safe` on the line the message
names. Per block: `with cash.assume_safe():`. Whole function:
`@cash.cache(assume_safe=True)`. Each of these caches the function anyway, and
an edit to the code the name lands on is then not noticed. `strict=True`
raises `CashImpureFunctionError` instead. See [Silencing one
code](#silencing-one-code).

## Notebook {#notebook-codes}

Warnings only a notebook gives: about the cells above or below the one you run,
or a statement cash runs every time to stay safe. Every code here starts `NOTEBOOK-`.

| Code | Applies to | Meaning |
|---|---|---|
| [NOTEBOOK-ANALYSIS-BUDGET](#notebook-analysis-budget) | notebook | working out how to key a statement took longer than caching it could save; it ran uncached |
| [NOTEBOOK-ANALYSIS-FAILED](#notebook-analysis-failed) | notebook | a safety check raised; the statement ran uncached |
| [NOTEBOOK-BAILOUT](#notebook-bailout) | notebook | an internal error; the cell ran uncached |
| [NOTEBOOK-CALLABLE-UNREAD](#notebook-callable-unread) | notebook | a function the statement calls or hands over cannot be read, so it runs every time |
| [NOTEBOOK-MEMO-UNREAD](#notebook-memo-unread) | notebook | a `functools.cache` memo the statement filled or read holds more answers than cash checks, so it runs every time |
| [NOTEBOOK-MEMO-SHARED](#notebook-memo-shared) | notebook | an answer the statement put into a `functools.cache` memo is held outside its outputs too, so it runs every time |
| [NOTEBOOK-CELL-SYNTAX](#notebook-cell-syntax) | notebook | an earlier cell does not parse |
| [NOTEBOOK-CELL-UNPLACED](#notebook-cell-unplaced) | notebook | the cell run is not in the saved notebook and no cell id places it, so the cells above it were not checked |
| [NOTEBOOK-CHANGED-BELOW](#notebook-changed-below) | notebook | a cell re-run on its own reads a value rebuilt without the in-place change, or the new binding, a cell below made |
| [NOTEBOOK-CLASS-KEPT](#notebook-class-kept) | notebook | a class's own state a cell changes could not be put back for a re-run, and another cell changes it too |
| [NOTEBOOK-FAILED-CELL](#notebook-failed-cell) | notebook | a cell raised part way, and a name it changed is not what a plain run leaves |
| [NOTEBOOK-FILE-ROUNDTRIP](#notebook-file-roundtrip) | notebook | a file written in this session is read back, so the read reruns after every write |
| [NOTEBOOK-FORWARD-READ](#notebook-forward-read) | notebook | the cell reads a name only a cell below binds, so it runs uncached |
| [NOTEBOOK-IDENTITY-HELD](#notebook-identity-held) | notebook | a value finds another object by a weak reference or an id(), or the notebook points into what a loop changes, so the statement runs every time |
| [NOTEBOOK-INPUT-UNBUILT](#notebook-input-unbuilt) | notebook | an input the cell's own cache entry was to rebuild was not, so the statement ran on the old value, unstored |
| [NOTEBOOK-ITEMS-UNREAD](#notebook-items-unread) | notebook | an item of a container too big to look through is read by an index cash cannot tell, while a class of yours has a special method with effects, or an iterator, or an object found by its name, may sit in it: the statement runs every time |
| [NOTEBOOK-LOOKUPS-UNSEEN](#notebook-lookups-unseen) | notebook | what a statement finds by a lookup as it runs (a logger by its name) cannot be watched here, so it is not checked |
| [NOTEBOOK-MAGIC-STALE](#notebook-magic-stale) | notebook | a name a shell command or magic bound is kept, though it would bind it differently now |
| [NOTEBOOK-NO-LIVE-READER](#notebook-no-live-reader) | notebook | cells above are read from the saved file, so an unsaved edit there is not seen |
| [NOTEBOOK-NOT-FOUND](#notebook-not-found) | notebook | the notebook's cells cannot be read; cells above the one you run are not re-checked |
| [NOTEBOOK-REDUCE-WROTE](#notebook-reduce-wrote) | notebook | a value's own `__reduce__` or `__getstate__` changes other values, so cash does not pickle it, and the statement is not stored |
| [NOTEBOOK-RELOAD-STATE](#notebook-reload-state) | notebook | a reload or restart dropped state cells set on a module, and cash cannot rebuild it |
| [NOTEBOOK-REPAIR-GAP](#notebook-repair-gap) | notebook | a statement above the cell, re-run to bring it up to date, failed, would read a value from below, or would leave the cell an earlier value because cash left out a statement it needs, so the cell runs as written, uncached |
| [NOTEBOOK-REPAIR-MODULE](#notebook-repair-module) | notebook | a statement above the cell, run to bring it up to date, changed one of your modules, which a later Run All changes again |
| [NOTEBOOK-SAVEFIG-SKIP](#notebook-savefig-skip) | notebook | a `plt.savefig` was not re-run |
| [NOTEBOOK-SERVED-VIEW](#notebook-served-view) | notebook | a write into a pandas table served from the cache did not reach a NumPy array taken from the table before it |
| [NOTEBOOK-SETTING-ABOVE](#notebook-setting-above) | notebook | a statement the cell builds on read a setting a cell above it changed after it ran |
| [NOTEBOOK-SHARE-UNCHECKED](#notebook-share-unchecked) | notebook | not every variable sharing an object with a statement's outputs was found in time |
| [NOTEBOOK-SHARED-KEPT](#notebook-shared-kept) | notebook | a value a variable below shares is kept as it is for a cell re-run on its own |
| [NOTEBOOK-THREAD-ALIVE](#notebook-thread-alive) | notebook | a thread the cell started still runs after the cell ended |
| [NOTEBOOK-UNSEEN-WRITES](#notebook-unseen-writes) | notebook | code of yours that ran in a statement changes something cash did not see the statement reach, so the run is not stored |
| [NOTEBOOK-WORK-RUNNING](#notebook-work-running) | notebook | a thread or process a statement left running has not finished, so cells run rather than be served |

### NOTEBOOK-ANALYSIS-BUDGET {#notebook-analysis-budget}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/analysis/analysis_budget.py:analysis_budget_seconds @0a25bb39, cash/notebook/statement/processor.py:StatementProcessor._tell_past_budget @aa3c92a2, cash/notebook/statement/processor.py:StatementProcessor._settle_budget @ffbe1a5a -->
**What happened.** To key a statement, cash reads what it can run: the
functions and methods of the objects it hands to a call, however deep in
them, and, after it ran, which other variables share its outputs. Over a big
graph of your own objects (20,000 agents each holding a strategy function)
that reading took longer than the statement's budget: four times what the
statement took the last time it ran, at least half a second. cash stopped
reading. The message names how long the statement ran. It is shown once per
statement, and only for a statement that took a tenth of a second or more:
for a quicker one, caching would not have mattered. It is shown too when a
statement calls a chain of more than 256 of your functions, each calling the
next: cash stops following the chain, and takes each of your functions that
changes what its closure holds as one the statement may call.

<!-- claim: cash/tracking/lookups_seen.py:_note_object @6ee35af6, cash/tracking/lookups_seen.py:_warn_past_budget @5513f5a3, cash/notebook/statement/processor.py:StatementProcessor._noting_budget @50e66598 -->
It is shown, once per session, when checking the objects a statement finds
by their names as it runs (loggers, each found by its name: see
[what is checked](known-limitations.md#an-object-found-by-a-lookup-cash-does-not-see))
took longer than that budget, counted over that checking alone. cash stops
checking them, and the statement runs every time; what it binds is not
keyed by its value then.

**Why it matters.** The statement runs every time and is not stored. What it
binds is keyed by its value, as a `# @cash:no-cache` statement's is: a cell
below that reads it is served from the cache only when the value is the
same. What its calls were handed could change any local module's state or
the process's working directory or environment; cash takes the modules as
changed and watches the process. The result is correct.

**What to do.** Nothing, usually: the statement measures itself as it
runs, and its next budget follows. To cache it, hand the call the function
and the values it needs rather than an object graph that holds them, or
move the work into a function decorated with `@cash.cache`.

**When it is safe to ignore.** When the statement is quick enough to run
every time.

### NOTEBOOK-ANALYSIS-FAILED {#notebook-analysis-failed}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/analysis/cacheability_decision.py:analysis_failed @4056357f -->
**What happened.** A check that decides whether a statement may be cached
raised an error: the scan for calls it must not cache, or the analysis of the
functions it calls, of what they write and of what they read from the
environment or the clock. The message names the check and the exception.

**Why it matters.** cash cannot tell whether a cache hit would be safe, so the
statement runs every time and is not stored. The result is correct.

**What to do.** Nothing in your code needs to change. Please report the
exception as a bug. The warning is shown once per check and error type.

<!-- claim: cash/analysis/cacheability_decision.py:_unanalysed_callee_reason @8331ae1d, cash/notebook/lineage_formula.py:unkeyed_code @0ee90712, cash/notebook/lineage_formula.py:unanalysed_callees @b411aa4e -->
When the check that failed is the analysis of a function the statement
calls, cash does not know what that function reads from the environment or
the clock. If you know it reads no clock and makes no fresh id, put
`# @cash:assume-safe` on the statement, or on the function's `def` line: the
statement is then cached. The function's code and the code it calls are still
in the key, so an edit to either runs the statement again, and a changed
environment variable the function read does too. The message says when the
waiver cannot help: the function belongs to a module with no `.py` file, or
the module built it from text its file does not hold. cash cannot tell when
such code changes, so the statement runs every time with or without the
waiver.

**When it is safe to ignore.** When the statement is cheap to run.

### NOTEBOOK-BAILOUT {#notebook-bailout}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

**What happened.** cash hit an internal error while processing the cell,
stepped aside, and let IPython run it normally. The message names the
exception.

**Why it matters.** The result is correct, but nothing from this cell was
stored, and cells below lose the lineage they would have inherited.

One cause is not a fault: a statement nested too deep for cash to analyse, such
as a sum of several hundred terms, an `elif` chain of several hundred branches
or as many chained method calls. Python runs it, and so does the cell; the
message then says "nested too deep" instead of naming an exception. While
such a statement is in the notebook, the cells that cash checks it for run
uncached.

**What to do.** Re-running is safe. Please report the exception as a bug.
Restarting the kernel often clears it. For a statement nested too deep, write
the long expression in parts (a sum over a list, a loop, a lookup in a dict).

**When it is safe to ignore.** When it happens once. If it repeats on the same
cell, that cell is never cached.

### NOTEBOOK-CALLABLE-UNREAD {#notebook-callable-unread}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/statement/processor.py:StatementProcessor._warn_callable_unread @647d181d, cash/analysis/mutation_effects.py:statement_effects @bcb998ba -->
**What happened.** The statement calls or hands over a function whose
source cash cannot read (one made by `exec`, or a lambda from a library),
or one it can tell only by running code: what a call of yours returns
(`functools.partial(add, pick(lists))(1)`), an argument unpacked with `*`.
cash cannot tell what that function changes, so the statement was not
stored. The message names the callable. It is shown once per statement.

**Why it matters.** Your results are correct: the statement runs every
time, as plain Python runs it.

**What to do.** Hand over a function defined in the notebook or in a
module, by its name, so cash can read it.

**When it is safe to ignore.** When the statement is cheap.

### NOTEBOOK-MEMO-UNREAD {#notebook-memo-unread}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/statement/processor.py:StatementProcessor._warn_memo_unread @77028361 -->
**What happened.** The statement called a helper memoised with
`functools.cache` or `functools.lru_cache`, and that memo holds more answers
than cash checks (4,096). A served statement must leave the memo as a real
run would, so cash compares every answer it holds; past the limit it does
not, and the statement was not stored. The message names the memo and how
many answers it holds, and says the statement *fills* it when the statement
made the helper compute new answers, or *reads* it when it only looked
answers up. It is shown once per statement. A statement that
empties the memo before any call of it (`f.cache_clear()` first) is stored
however many answers it holds, so it does not get this warning for that
memo. Nor does a cell of only `def` and `class` statements that calls no
memo: defining a function that calls `f.cache_clear()` does not call it.

**Why it matters.** Your results are correct: the statement runs every
time, as plain Python runs it. Only the time is lost.

**What to do.** Keep the memo smaller (`functools.lru_cache(maxsize=4096)` or
less), or cache the helper with `@cash.cache` instead of `functools`.

**When it is safe to ignore.** When the statement is cheap.

### NOTEBOOK-MEMO-SHARED {#notebook-memo-shared}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/statement/processor.py:StatementProcessor._warn_memo_answer_held @7ad1059f -->
**What happened.** The statement's run made a helper memoised with
`functools.cache` compute an answer, and that answer is an object something
outside the statement's outputs holds too: most often a variable the helper
returns as it is (`return table`). cash stores what a run puts into a memo
with the outputs and puts it back on a hit; here the memo would get a copy,
and a change made through that variable would no longer reach the memo's
answer. So the statement was not stored. It is shown once per statement.

**Why it matters.** Your results are correct: the statement runs every
time, as plain Python runs it. Only the time is lost.

**What to do.** Return a new object from the helper (`return list(table)`),
or copy the answer before keeping it elsewhere.

**When it is safe to ignore.** When the statement is cheap.

### NOTEBOOK-CELL-SYNTAX {#notebook-cell-syntax}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashUpstreamSyntaxWarning</span>

<!-- claim: cash/notebook/upstream/notebook_vetting.py:NotebookVetter._warn_broken_upstream_cells @9f38dbd3 -->
**What happened.** An earlier cell in the notebook has a syntax error. The
message gives its number (counting code cells from the top, not the `[7]`
execution count) and quotes its first line.

**Why it matters.** cash skips that cell, so cells that use its output are no
longer invalidated when it changes.

**What to do.** Fix the cell, then re-run it and the cells below that use it.
If it is not code, delete it or make it a markdown cell.

**When it is safe to ignore.** When nothing below uses that cell.

### NOTEBOOK-CELL-UNPLACED {#notebook-cell-unplaced}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/upstream/checker.py:UpstreamChecker._warn_unplaced @88641af4, cash/notebook/upstream/checker.py:UpstreamChecker._find_current_cell_index @d6e58b10 -->
**What happened.** Before a cell runs, cash finds it among the notebook's
cells, by the cell id the editor sends or, without one, by its text. It found
neither: the cell is new or edited and not saved yet. A whitespace-only line,
line endings and a trailing newline do not count as a difference. The message
names the names the cell reads.

**Why it matters.** cash did not check the cells above this one, so an edit
above that has not run since does not reach it: the cell computes on the
values in memory, not on what a run from the top gives it.

**What to do.** Save the notebook (`Ctrl+S`) and run the cell again.

**When it is safe to ignore.** When nothing above the cell changed since it
last ran. It is shown once for each cell text.

### NOTEBOOK-CHANGED-BELOW {#notebook-changed-below}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/upstream/mismatch_classifier.py:MismatchClassifier._reject_read_only_input @4c2a23d5, cash/notebook/upstream/changed_below.py:warn_changed_below @6cef43a5, cash/notebook/upstream/changed_below.py:held_objects @31b2cf0e -->
**What happened.** You re-ran a cell on its own, and a cell below it had
changed one of its inputs in place (`s.iloc[0] = 1e9`, `rows.append(r)`).
cash gives the re-run the input as the cells above leave it, as a run from the
top does: it rebuilt the value, so the cell computed without the change below,
and the variable no longer holds that change. The message names the variable,
the cell below and its statement. When the cell reads the variable through a
function that holds it (`def draw(k, rows=BIG)`, a closure cell, a `partial`),
it names the function too, and says "may hold" when the function holds more
than cash looks through. It is also shown for a variable the cell does not
read that cash rebuilt to make one it does (`played`, rebuilt to rebuild
`hist = run(played)` after an edit to `run`). When the cell below bound the
variable anew instead (`lines = lines2`, `s = s * 2`), the message says it
"binds anew": the re-run reads the value the cells above make, not the one
that cell made. When the re-run then raises (a parse on the lines the cell
below would have split), the warning is shown with the error. It is shown
once per cell, variable and statement.

**Why it matters.** Plain Jupyter would run the cell on the changed value.
Here the result is the one a run from the top gives, and the change the cell
below made is gone until that cell runs again, so a cell further down that
expects it reads the value without it.

**What to do.** Run the cell below again to apply its change. For the cell
you re-ran to see the change, move the change (or the binding) into a cell
above it.

**When it is safe to ignore.** When you want the value as a run from the top
leaves it, and will run the cells below again.

### NOTEBOOK-CLASS-KEPT {#notebook-class-kept}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/upstream/stale_values.py:StaleValueGuard._class_state_at_start @b9ba2ca0, cash/notebook/upstream/class_state.py:ClassState.put_back @b3b3a5bc, cash/analysis/mutation_effects.py:_object_protocol_effects @b6b366d6 -->
**What happened.** You re-ran on its own a cell whose constructor or method
calls change an attribute of the class itself (`Widget.count += 1` in
`__init__`, a registry the class appends to), and another cell changes that
class too, or a method changes it through its object (`type(self).count += 1`).
Re-running the class definition would undo the other cell's change, or leave
the objects made before it on the old class, so cash saves the class's attributes where the cell starts and puts
them back before a re-run. Here they could not be saved or put back: their
estimated size is over 64 MiB, or a value cannot be copied (a lock, an open
file). So cash kept the class as it is: the cell's change applies again on
top of the one it made last time, as in a plain re-run. The message names the
cell, the class and the reason. It is shown once per cell and class.

**Why it matters.** The class holds both runs' changes (a counter counts the
cell's objects twice), which no run of the notebook from the top gives.

**What to do.** For the value a run from the top gives, run the notebook from
the top, or from the cell that defines the class.

**When it is safe to ignore.** When the class's state is meant to accumulate,
or applying the change twice does not change the result (adding to a set).

### NOTEBOOK-FAILED-CELL {#notebook-failed-cell}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/upstream/simulator.py:NotebookSimulator._warn_failed_run_left @961fa468, cash/notebook/ipython/cell_executor.py:_owed_by_skips @fb2193e4 -->
**What happened.** A cell raised part way through, and a name it changed is
not what a run of the cells from the top gives. The message names the cell
and the variables. It comes in two cases.

A cell above raised part way, say in a loop filling `tot` or in a function
it calls that fills `tot` (`proc.fill(tot, data)`), and the cell you
ran reads `tot`, or something built from it since (`final = {... tot ...}`).
No run of the cells gives those values: the lines before the error leave
`tot` empty, and the whole cell raises. So cash keeps them as they are, as a
plain kernel does: it does not run the lines before the error again, re-run
the cells between or restore them from the cache. A name built from them that
is not in memory (after a restart) stays undefined.

Or the cell you ran raised. Running it, cash had skipped or restored some of
its lines up front, by the values the whole cell ends with. When a line
before the error sets a name that a line at or after it sets again, cash runs
that earlier line once more after the error, with the lines it reads from, so
the name holds what a plain run leaves. Here it could not: the line is a loop
or branch, or it reads a value from before the cell that a later line of the
cell replaced. Those names hold the values the end of the cell gives them
until something rebuilds them; a cell below that reads them rebuilds them
first.

**Why it matters.** The cell you run sees values that a run from the top
would not give it. They are the values the kernel holds, which is what you
see without cash, but a result built from them is not the notebook's result.

**What to do.** Fix the error and run the cell that raised again, then the
cells below it. A name the cell changes and also reads starts that run from
what the cells above give, as after a run that went through, not from what
the failed run left: the cell ends at the value a run from the top gives.

**When it is safe to ignore.** While you are still looking into the error.

### NOTEBOOK-FILE-ROUNDTRIP {#notebook-file-roundtrip}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/notebook/file_round_trips.py:FileRoundTrips._find_round_trips @4bda0d68, cash/notebook/file_round_trips.py:MIN_COST_S == 1.0 -->
**What happened.** A statement read a file that another statement wrote
earlier in this kernel session, and it ran again because that file changed
since it last read it. One cell writes `report.xlsx`, a later one opens it
again, formats it, saves it and reads it back to check it. The message names
the file, the statement that wrote it and the one that read it back. It is
shown once per file per session, and only when the read and the statements
that ran on what it read took a second or more.

**Why it matters.** Every write gives the file new bytes, even when the data
is the same (an Excel file stores the time it was saved), so the statement
that reads it runs again after every write, and so does everything computed
from what it read. Nothing from the read down can come from the cache.

**What to do.** Keep the data in a variable (a DataFrame) and pass that to
the next step instead of reading the file back; write the file once, as the
last step. For a formatting pass, format while writing (through the
`ExcelWriter`'s workbook) instead of loading the saved file again.

**When it is safe to ignore.** When reading the file back is the point,
such as a check that the saved file opens. A file an earlier session wrote,
such as a checkpoint read after a restart, never gives this warning.

### NOTEBOOK-FORWARD-READ {#notebook-forward-read}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/notebook/upstream/notebook_vetting.py:NotebookVetter._refuse_forward_references @a173133d, cash/notebook/ipython/upstream_phase.py:UpstreamResolution._step_aside @6a859690 -->
**What happened.** The cell reads, at module level, a name that only a later
cell binds (`y = x + 1` above `x = 10`). It works now because that cell already
ran, so the cell runs as plain Jupyter runs it, on the value in memory, but
uncached. The message names the variable and the cell that binds it. A name
used inside a `def` does not count; a decorator, default argument or base class
does.

**Why it matters.** A run from the top raises `NameError` at this cell, and a
cached result would stand for an order of cells the notebook does not have.

**What to do.** Move the binding above this cell, or move this cell below it.

**When it is safe to ignore.** Never for long: the notebook does not run from
the top.

### NOTEBOOK-IDENTITY-HELD {#notebook-identity-held}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/statement/identity_holders.py:identity_held_reason @01f1bbb9, cash/notebook/statement/processor.py:StatementProcessor._warn_identity_held @a5aa8bda, cash/notebook/statement/processor.py:_pointed_into @3af0c4e3, cash/notebook/statement/processor.py:StatementProcessor._id_held_outputs @2fa51507, cash/notebook/call_unit.py:CallUnit._spells_a_held_id @0f2c661d -->
**What happened.** A value the statement binds finds another object by
identity, not by holding it: a weak reference (`wr = weakref.ref(p.child)`,
a `WeakValueDictionary`) to an object the value does not hold, or an `int`
equal to the `id()` of an object the notebook holds (`reg = {id(p.seen):
'seen'}`). Restored from the cache, such a value would point at the object
as it was stored, while the cell that builds `p` binds a new one: the weak
reference finds nothing, and the `id()` matches nothing. So cash did not
store the statement. The message names the variable and says which of the
two it holds. Lists, tuples, dicts, sets and deques (a subclass's items
and its attributes, a named tuple's fields), integer and structured NumPy
arrays, pandas frames, series, indexes and arrays, `array.array`, a
`functools.partial`'s arguments, the attributes of an `argparse.Namespace`,
and the attributes and slots of your own objects and of a `SimpleNamespace`
are looked through, and an `id()` turned into text counts as one, alone
or anywhere inside a longer text (`hex(id(x))`, `'k' + str(id(x))`,
`f"run-{id(x)}"`, an object's default `repr`): a run of 7 or more digits,
or `0x` and 5 to 16 hexadecimal digits. In a statement whose code, or a
function of yours it calls, reads `id` or `repr`, so is an address glued to
other digits (`'v2' + str(id(x))`, `hex(id(x)) + 'ff'`), and the value is
also keyed by what it holds: what a later statement or call builds from it
runs again once the object is a new one (after a restart, or when the cell
that builds `p` runs again), as in plain Python, rather than being served
with the old address. A call cash caches inside a statement is not kept
when its code reads `id` or `repr` and its result holds such an `id()`.
Another library's object is not looked
inside: a value holding one next to an `id()` or a weak reference runs
every time too, since that object could hold one as well. So does a value
of more than 200,000 objects, one whose `id()` could be of an object
below more than 200,000 the notebook holds, or one that raises while cash
looks through it. It is shown once per statement.

A loop that changes an object in place (`p.update(i)`) is not restored
into it either when the notebook holds a weak reference to, or the `id()`
of, an object inside it, or holds a container of more than 10,000 items
that holds anything but numbers, strings and the like or tuples of them, which cash does not
look inside: a restore would hand those copies. Nor is an array the loop
only assigns into (`out[i] = v`) bound to its stored copy when the notebook
holds a weak reference to it or its `id()`. The loop runs every time, and
the message names the variable the loop changes.

**Why it matters.** Your results are correct: the statement runs every
time, as plain Python runs it.

**What to do.** Keep the object itself rather than a weak reference or its
`id()`, or build the registry in the same cell as the objects it points at.

**When it is safe to ignore.** When the statement is cheap.

### NOTEBOOK-INPUT-UNBUILT {#notebook-input-unbuilt}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/statement/processor.py:StatementProcessor._not_rebuilt @9d766463 -->
**What happened.** A cell run again on its own reads a variable it also
changes (`w -= 1`), and that variable no longer holds what the cells above
give it. cash found this statement's own cache entry, which puts that
variable back as it should be, and left the variable for it; then the entry
could not be used after all. The statement ran on the value the variable
holds now. The message names the variable.

**Why it matters.** The result is not what a run from the top gives (`w -= 1`
applied twice). cash does not store it, so nothing wrong is served later.

**What to do.** Run the cells above that build the variable, then this cell.

**When it is safe to ignore.** Never for the value it computed; the cache is
not affected.

### NOTEBOOK-ITEMS-UNREAD {#notebook-items-unread}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/analysis/handed_callables.py:_warn_too_big @70d49368, cash/analysis/handed_callables.py:special_classes_exist @3c3026c8, cash/analysis/handed_callables.py:ITEM_TYPES_AT == 100_000, cash/notebook/statement/processor.py:StatementProcessor._tell_items_unread @6eef6fc6 -->
**What happened.** A statement, or a function of yours it calls, reads an
item of a list, tuple or dict by an index cash cannot tell (`lst[i] + 1`),
and the container holds more than 100,000 items, too many to look through
for objects of your classes. A class of yours has a special method that
changes something outside its objects (`__add__` appending to a global
list), so the operator may run it. The message names the container. It is
shown once for each.

<!-- claim: cash/tracking/lookups_seen.py:_note_value @9465af19, cash/tracking/lookups_seen.py:_warn_too_big @347ff5b1, cash/tracking/lookups_seen.py:_note_held @b2dec90d, cash/tracking/lookups_seen.py:_note_within @97329058, cash/tracking/lookups_seen.py:_on_return @de684c47 -->
It is shown too, once for each, when a statement, or a function of yours it
calls, reads a dict, list or tuple through a module (`mod.ROWS`,
`logging.Logger.manager.loggerDict`) that holds more than 100,000 items in
all, at any depth, too many to look through for an object found by its
name, such as a logger, that an item read by C may find. The statement runs
every time. So it is when a library's function the statement calls returns
such a container (the message names `what <function>() returns`), and when
a property or method of your class reads an object a module holds
(`mod.STORE.level()`) that holds more than 100,000 items in all. Numbers,
strings and containers of only those are not counted: they are read at
once.

It is also shown, once per statement, when a statement reads an item of a
container by an index or method cash cannot follow (`[f(h[k]) for k in
keys]`), and the container holds more objects than cash reads to rule out
an iterator or stream in it, which a cache hit would not advance.

**Why it matters.** Served from the cache, the special method would not
run, and what it changes would not change. Cash runs the statement every
time instead and does not store it.

**What to do.** Read the item by a constant index or key, or keep objects
of such classes, or iterators and streams, in a smaller container.

**When it is safe to ignore.** When what the special methods change does
not matter to any cell: put `# @cash:assume-safe` on the statement.

### NOTEBOOK-LOOKUPS-UNSEEN {#notebook-lookups-unseen}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/tracking/lookups_seen.py:arm @621f5c02, cash/tracking/lookups_seen.py:_warn_unseen_once @9e53c78b, cash/tracking/lookups_seen.py:_install @4d05da47 -->
**What happened.** cash cannot watch what a statement finds as it runs:
other tools hold the monitoring tool ids cash asks for (5 and 2).

**Why it matters.** An object that pickles by its name, such as a logger,
can be found without a variable holding it:
`seen = logging.getLogger("app").level`. Such an object is not checked. After
another cell changes it (`logging.getLogger("app").setLevel(10)`), the
statement is served the value it read before.

**What to do.** Bind the object to a variable in a cell of its own
(`log = logging.getLogger("app")`) and read it through that variable: a
variable's objects are always checked. Or run
without another tool holding both ids.

**When it is safe to ignore.** When no statement reads a logger, or another
object found by its name, that a later cell changes. It is shown once per
session, at the first statement that calls something or reads an attribute.

<!-- claim: cash/tracking/lookups_seen.py:_cannot_follow @bd2b3dc1, cash/tracking/lookups_seen.py:_follow @77c614ba -->
**It is also shown**, once for each read, when a statement reads through a
module an attribute that compiled code decides, and then attributes of what
it gives (`mod.local.log.level`, with `local` a `threading.local()`): cash
cannot look at what it gives without running that code, so the statement
runs every time instead of being served. Python's own attributes, slots and
numpy's array attributes are read, and need no warning. **What to do:** bind
what it gives to a variable in a cell of its own and read that.

### NOTEBOOK-MAGIC-STALE {#notebook-magic-stale}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/upstream/simulator.py:NotebookSimulator._warn_stale_magic @777a3665 -->
**What happened.** The cell reads a name that a shell command or a line magic
above binds or changes (`files = !ls`, `res["out"] = !cmd`, `%sx cmd`), and
that command has not run since something it reads changed (a name, or a file
or folder its line read in Python: `!wc -l {max(glob.glob('logs/*.log'))}`),
or the name is not in memory at all (after a restart). The message names the variable and quotes
the command's line. A `%time`, `%timeit` or `%prun` line is not one of them:
it runs Python, and cash runs it again with the Python above it, as a run from
the top does.

**Why it matters.** cash rebuilds what a cell above would compute, but it never
runs a shell command or any other magic for you, and rebuilding the name from
the Python before it would drop what the command did. So the cell runs on the
value the name holds now, which is not the one a run from the top would give
it; a name that is gone raises NameError.

**What to do.** Re-run the cell the message names, then this cell.

**When it is safe to ignore.** When the change above does not affect what the
command computes.

### NOTEBOOK-NO-LIVE-READER {#notebook-no-live-reader}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/server_discovery.py:warn_no_live_reader_once @675af5d0 -->
**What happened.** Before a cell runs, cash checks the cells above it. It
read them from the saved notebook file, because no live reader sends it the
cells as they are in the editor: neither cash's JupyterLab extension, nor VS
Code's backup, nor Colab. That is the case in the classic Notebook, PyCharm,
or a JupyterLab whose server does not have the extension installed.

**Why it matters.** An edit you have not saved is checked as the code saved
before it. Run a cell below an unsaved edit and cash answers for the old
code, the way it would if you had not edited at all.

**What to do.** Save (`Ctrl+S`) before running a cell below an edit. Or use
JupyterLab with the `cash-live-cells` extension (installed with `pip install
cash-lib` in the environment that runs JupyterLab), VS Code or Colab.

**When it is safe to ignore.** When you save before running, or run cells
top to bottom. It is shown once per session, for the first cell you run after
a pause; a Run All, papermill or nbconvert run does not show it.

### NOTEBOOK-NOT-FOUND {#notebook-not-found}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/server_discovery.py:warn_notebook_not_found_once @b331a2de -->
**What happened.** cash could not read this notebook's cells, so before a
cell runs it does not re-check the cells above it. Each statement is still
cached and restored by its own code and inputs.

**Why it matters.** If you edit a cell and then run a cell below it without
re-running the edited one, cash does not run the edited cell first. Re-running
the edited cell, and then the cells after it, recomputes what the edit changed,
as without the warning.

**What to do.** Nothing under papermill, nbconvert or CI: there is no Jupyter
server to ask. In JupyterLab or VS Code, restart the kernel; if it persists,
close and reopen the notebook.

**When it is safe to ignore.** In a run that executes the notebook top to
bottom once. It is shown once per session.

### NOTEBOOK-REDUCE-WROTE {#notebook-reduce-wrote}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/statement/reducer_writes.py:refuses @899c820d, cash/notebook/statement/reducer_writes.py:_decide @dea98a7c, cash/notebook/statement/processor.py:StatementProcessor._move_what_reducers_wrote @457595bf, cash/notebook/statement/reducer_writes.py:_handed_to_libraries @be072955, cash/decorator/store.py:_store_error @150ddaae, cash/kept_state.py:reducers_run @8e0732c4 -->
**What happened.** cash pickles a statement's values to hash and store
them, and pickling runs the value's own `__reduce__`, `__reduce_ex__`,
`__getstate__` or `__getnewargs__` (or a reducer you registered with
`copyreg`). One of yours changes other values when it runs: it writes a
global (`df.at[3, 'o'] = ...`), hands one to a function of yours that
changes it, or changes the object being pickled. Plain Python never runs it there, so
cash does not run it either: it does not pickle the value, as it does not
pickle one that cannot be pickled. The message names the class. The
statement was not stored. A reducer whose code reaches no variable of the
notebook (a counter in its own module the notebook does not import) runs
as before, with no warning; what it reaches is found by object, so a
module's list the notebook holds under another name counts, and so does
the module itself when the notebook reads the list through it
(`len(rmod.SEEN)`). A helper that edits a fresh copy it is handed
(`_drop(self.__dict__.copy(), keys)`), or the `__init__` of a new object
it builds (`State(self.rows)`), changes nothing of yours.

cash does not run one it cannot read either (its source is not there), nor
one that hands a list, dict or array the notebook holds to a library call
(`np.copyto(ARR, 5)`): what those change cannot be told. A number, string,
class or function handed on, a builtin that only reads (`len`, `map`,
`iter`), and the functions of `itertools`, `math`, `json` or `copy` are
not counted. Those cash finds
out about only after they ran (the class could not be named) count every
variable as changed, and the message says so.

Outside a notebook with cash on, or after `%cash_off`, cash's pickles run
every reducer, as before. So do those of a `@cash.cache` function, in a
notebook too: it always stores its result, and storing it, or handing back
a stored one, runs the reducer as any pickle of it would. The rule above is
for the notebook's own statements. When a reducer run that way changes a
variable of the notebook, plain Python would have left it alone: the
warning names the variables it changed, and they count as changed, so the
cells reading them run again.

**Why it matters.** Your results are correct: the variables hold what
plain Python leaves in them. The statement runs again every time, and a
statement that hands the value on (`ws = [w, 1]`) is not stored either.

**What to do.** Have the reducer only read: build the state it returns
from the object (`state = self.__dict__.copy()`, then drop keys from
`state`), and change other values in the statement that needs them.

**When it is safe to ignore.** When the statement is cheap.

### NOTEBOOK-RELOAD-STATE {#notebook-reload-state}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/module_invalidator.py:ModuleInvalidator._schedule_state_rebuild @c5b71672, cash/notebook/upstream/checker.py:_warn_state_not_rebuilt @a1d9ad27, cash/notebook/upstream/checker.py:_warn_unheld_state @93fa96ae -->
**What happened.** You edited one of your modules, so cash reloaded it, or
you restarted the kernel. Either way the module holds its file's values, not
what cells set on it (`mylib.K = 7`, `mylib.CONFIG["k"] = 7`,
`mylib.set_k(7)`). cash rebuilds that state at the next cell you run, from
the statements that set it, as it rebuilds a variable. Here it cannot: no
name in the notebook sees the module, neither the module itself nor
something imported from it (the cells set it through another module:
`outer.mylib.set_k(7)`), or, after a reload, cash does not know the
notebook's cells ([NOTEBOOK-NOT-FOUND](#notebook-not-found)) or where the
cell you ran is among them. The message names the module, and after a
restart the statement.

**Why it matters.** The module holds the file's values for what those
statements set, not the ones the notebook set, until they run again.

**What to do.** Run the cells that set it again. To have cash rebuild it
next time, `import mylib` in a cell above the statements that set it.

**When it is safe to ignore.** When you removed what the statements set on
purpose and no cell reads it any more.

### NOTEBOOK-REPAIR-GAP {#notebook-repair-gap}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/notebook/upstream/replay.py:StatementReplay._failure @e96a67b5, cash/notebook/upstream/reexecution_planner.py:ReexecutionPlanner._unclosed_read @ea5b2914, cash/notebook/upstream/reexecution_planner.py:ReexecutionPlanner._overwritten_read @febd2a4c, cash/notebook/upstream/reexecution_planner.py:ReexecutionPlanner._reopen_drawn_inputs @9261f967, cash/notebook/upstream/reexecution_planner.py:ReexecutionPlanner._failing_import_left_out @8ffec13c, cash/notebook/upstream/checker.py:UpstreamChecker._put_back @38708141, cash/notebook/ipython/upstream_phase.py:UpstreamResolution._step_aside @6a859690, cash/notebook/upstream/reexecution_planner.py:ReexecutionPlanner._writes_what_was_defined_again @11388d44, cash/notebook/upstream/replay.py:StatementReplay._defined_again_gap @e35826e2, cash/notebook/upstream/reexecution_planner.py:ReexecutionPlanner._reads_a_setting_changed_since @76861b13, cash/notebook/upstream/reexecution_planner.py:ReexecutionPlanner._calls_on_a_global_changed_below @c77a7f9b -->
**What happened.** To give the cell what a run from the top gives, cash re-ran
statements above it, and one of them failed because cash did not re-run first
a statement above it that sets what it reads, or because it pickled a value
holding a function or class that a cell below it defined again: pickle finds
it by its name, which now holds the new one. Or, found before anything ran,
one of them would have read a name as a statement further down leaves it,
not as a run from the top has it there, or would have left the cell a name
that a statement further down writes anew, or would have read an open file,
a generator or an iterator that had already been read and that no statement
above makes again, or would have written to a file a value holding a function
or class that a cell below it defined again, or would have run past an import
above that cannot be found (a package that is not installed, a name the module
does not have), where a run from the top stops, or would have read an
environment variable that a cell below it changed since the statement ran
(it would no longer read what a run from the top reads there), or would
have called a function reading a global that a cell below it changed in
place since (`CFG['k'] = 0` under `t = add(6)`, or a `set_k(0)` doing
it in its body), so cash re-ran
nothing. The message names
both statements. Cash put back every name the repair had rebound and ran the cell
as written, on the values in memory, uncached.

**Why it matters.** The cell's result is what plain Jupyter gives, which can
differ from a run from the top when a cell above was edited.

**What to do.** Run the cell the message names and the cells below it, or
Restart & Run All. When the message names an import that fails, fix that
import (install the package, correct the name) first. Otherwise please report
it: it is a gap in cash's plan.

**When it is safe to ignore.** When the cells above have not changed since
they last ran.

### NOTEBOOK-REPAIR-MODULE {#notebook-repair-module}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/upstream/repair_notices.py:warn_repair_changed_modules @3ccabb54, cash/notebook/upstream/repair_notices.py:ran_statements @636bf268 -->
**What happened.** You ran a cell on its own, and to bring what it reads up
to date cash ran a statement above it that changes one of your modules: it
sets data on the module (`lib.FACTOR = 7`) or calls a function that does
(`a = lib.note(8)`, `note` appending to a list the module holds). The
message names the statement, its cell and the module. It is said for a
statement whose code ran, not one served from the cache.

**Why it matters.** The module keeps the change. A plain kernel running the
cell alone runs nothing above it, so a later Run All starts from the module
as the file leaves it; after cash's repair it starts from the changed
module, and runs the statement again on top of it. With `import lib` |
`a = lib.note(8)` | `print(a)`, running the last cell alone and then Run All
prints 2 where plain Python prints 1, as plain Jupyter does after a second
Run All.

**What to do.** For what a run from the top gives, restart the kernel and run
the notebook from the top. Run the cells in order rather than a cell below
alone when a cell above changes a module.

**When it is safe to ignore.** When running the statement twice leaves the
module as running it once does (setting the same value again).

### NOTEBOOK-SAVEFIG-SKIP {#notebook-savefig-skip}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/upstream/figure_writes.py:FigureWriteGuard._warn_orphaned_write @74b1d56c -->
**What happened.** While re-running earlier statements, cash skipped a
`plt.savefig(path)` whose figure was not being redrawn. The file on disk is
unchanged.

**Why it matters.** Running it without the drawing would save a blank figure
over your chart.

**What to do.** To rewrite the image, re-run the cell that draws the plot. To
avoid this, save through the figure object:

<!-- test:skip reason="fragment: names a type or helper the page does not define" -->
```python
fig, ax = plt.subplots()
ax.plot(xs, ys)
fig.savefig("chart.png")
```

**When it is safe to ignore.** Almost always: the figure did not change, so the
file on disk is the one you want.

### NOTEBOOK-SERVED-VIEW {#notebook-served-view}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/statement/served_frame_writes.py:ServedFrameWrites._warn @980e2815, cash/backends/frame_sharing.py:views_left_behind @ece653dd -->
**What happened.** A statement wrote into a pandas table served from the
memory tier (`y.iloc[0] = 100`), while a NumPy array taken from the table
before the write (`v = y.to_numpy()`, `y.values`) was still held. A served
table shares its memory with the cache's copy, so pandas copied the column
before writing it, and the array kept the old values. In plain Python,
with no other table sharing the column, pandas writes it in place and the
array sees the write. The write is counted as it is made, and the warning
shown at the end of its statement, naming the variables that still hold
such an array (an array taken inside a function and gone by then is
counted too, unnamed). It is shown once per statement each time the cell
runs. A table read from disk, as after a restart, is your own and never
gets this warning.

**Why it matters.** Code that reads the array after the write (`v[0]`)
gets the old value where plain Python gets the new one.

**What to do.** Take the array after the write, or copy the table where it
is served (`df = df.copy()`) and take the array from the copy.

**When it is safe to ignore.** When the code does not read the array after
the write, or the array would not have changed anyway: when another table
shared the column (`y = df["t"]` with `df` still held), plain Python copies
it too. cash counts who reads the table's memory, not which column or which
table, so it also warns for an array of another column the write leaves
alone, or of another hit of the same cached result: an array keeps no trace
of which hit or column it was taken from.

### NOTEBOOK-SETTING-ABOVE {#notebook-setting-above}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/upstream/repair_notices.py:settings_changed_above @452420aa, cash/notebook/upstream/repair_notices.py:warn_setting_changed_above @0801807c, cash/notebook/upstream/checker.py:UpstreamChecker._warn_settings_changed_above @adc35a21 -->
**What happened.** A statement the cell builds on read a setting (an
environment variable, or data on one of your modules) before a statement in
a cell above it changed that setting: you ran the reader before the setting
above it, or edited the setting and ran it again. cash re-ran the reader for
the cell on the new value, as a run from the top reads it. The message names
the reader, the setting and the statement that changed it. It is said once
per reader, setting and cell.

**Why it matters.** The cell gets what a run from the top gives, not what a
plain kernel clicked in the same order gives. With `os.environ["M"] = "9"`
above `os.environ["M"] = "1"` above `x = [mode()]`, the reader run before
the second setting, and `x.append(5)` below, the cell gives `[1, 5]`, as Run
All does, whether the reader's result was stored or not, and again each time
you run it. A plain kernel keeps what the reader gave on the old value and
gives `[9, 5]`.

**What to do.** Run the notebook from the top, or from the cell that changes
the setting down, so every cell reads it as a run from the top does. See
[A setting on your module or the environment, run out of order](known-limitations.md#a-setting-on-your-module-or-the-environment-run-out-of-order).

**When it is safe to ignore.** When the reader's result does not depend on
the value that changed.

### NOTEBOOK-SHARE-UNCHECKED {#notebook-share-unchecked}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/statement/processor.py:StatementProcessor._record_shared_object_edges @24c0cabb, cash/notebook/shared_objects.py:referring_names @bfeafe7e, cash/notebook/statement/processor.py:StatementProcessor.record_structure_share_edges @7ac0bc53 -->
**What happened.** After a statement ran, cash looked for the other variables
that hold an object of its outputs, or are held in one (`data = raw`,
`config = {"features": features}`), so that a later change through either
name re-runs the cells reading the other. The search takes at most twice
what the statement took (at least a second; for what a loop, `if` or `try`
block changed, checked once when the block ends, at least a tenth of a
second), and it ran out of time, or past a holder that is not a variable (a
function default, a library object) met more objects than it follows,
before it was sure it had found them all. The message names the outputs. It
is shown once per statement.

**Why it matters.** A later change made in place through a variable it
missed (`raw.append(x)`) does not re-run the cells that read the outputs,
or the other way round, and they keep their cached results.

**What to do.** If a later cell changes these objects in place through
another name, rebind instead (`raw = raw + [x]`), or re-run the cells that
read them yourself.

**When it is safe to ignore.** When nothing below changes these objects in
place, through any name.

### NOTEBOOK-SHARED-KEPT {#notebook-shared-kept}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/upstream/stale_values.py:StaleValueGuard._kept_for_partner_below @6f16072b -->
**What happened.** You re-ran on its own a cell that changes a value in place
(`history.append(x)`), and a cell below makes another name share that value
(`log = history`, `cfg = {"features": features}`). cash normally rebuilds the
value as the cells above leave it before such a re-run, so the change is not
applied twice. Here it kept the value as it is: the cell's change applies again
on top of the one it made last time, as in a plain re-run.

**Why it matters.** A rebuilt value would be a new object under the cell's own
name only. The name below would keep the old one, and from then on a change
made through either name would no longer reach the other, which no run of the
notebook from the top does.

**What to do.** For the value a run from the top gives, run the notebook from
the top, or from the cell that creates the value.

**When it is safe to ignore.** When the cell's change is meant to accumulate,
or applying it twice does not change the result (`s.add(x)` on a set).

### NOTEBOOK-THREAD-ALIVE {#notebook-thread-alive}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/background_threads.py:BackgroundThreads.cell_ends @f75a995c, cash/notebook/background_threads.py:user_code_of @65db4b5c, cash/notebook/statement/processor.py:StatementProcessor._left_work_running @8eb714bc -->
**What happened.** A cell started a thread and finished while the thread
was still running. The message names the cell, the thread and the function
it runs. Only a thread that runs your own code counts: a pool's idle
workers or a library's helper thread run the library's code and are left
out. It is shown once per cell.

**Why it matters.** What the thread changes after the cell finished (a list
it fills, a file it writes) is outside cash's view. cash does not store the
statement that left the thread running, nor a statement that reads a
variable the thread's function can reach (a global it names, an object its
closure holds) until a statement binds that variable again: those run every
time. A cell above that is re-run can still see the changed values.

**What to do.** Join the thread before the cell ends (`t.join()`), or have
it hand back its result (`future.result()` with `concurrent.futures`) in the
cell that uses it.

**When it is safe to ignore.** When the thread changes nothing a cell reads,
such as a progress display or a server you query from outside the notebook.

### NOTEBOOK-UNSEEN-WRITES {#notebook-unseen-writes}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/statement/processor.py:StatementProcessor._refuse_unseen_writes @ac167d12, cash/notebook/statement/unseen_writes.py:unseen_writers @2c9a3e07, cash/notebook/statement/unseen_writes.py:own_writes @6e4e16cd, cash/notebook/statement/unseen_writes.py:writers_without_a_trace @72423468 -->
**What happened.** A function of yours ran while a statement ran, on a path
cash does not read from the statement's text, and it changes something the
statement does not name: `Vec.__add__` appending to a global list, run by
`s + 1` on a column of `Vec` objects, or a function changing a variable of
the function it was made in. The message names the function and what it
changes.

cash reads which functions ran from the run itself,
and the warning is shown once for each function. Without that record
(`CASH_TRACE=0`, or a debugger holding
`sys.monitoring`), cash reads the special methods of your classes whose
objects the statement reaches, and the functions of yours it reaches whose
text cannot be read (`f.__code__` swapped for code compiled from a string),
and the warning is shown once for each statement. That reading sees what a special method's own text changes and
what it changes through a method of a global; it does not follow the
functions it calls (see [known limitations](known-limitations.md)). A special
method set on a class after the class was made (`Vec.__add__ = lambda ...`)
gets its own message without a record: cash cannot see an edit to it, so
the statement runs every time. A function whose text cash cannot read (one
made by `exec`, or in a `%%time` cell, whose text IPython does not keep) is
said to change "what its unreadable text changes", and the statement runs
every time; define it in a cell or a module of its own.

<!-- claim: cash/notebook/statement/unseen_writes.py:unreadable_changers @30f79103, cash/analysis/helper_code.py:unseen_reads @5688ee75, cash/notebook/statement/processor.py:StatementProcessor._tell_unreadable_changers @99f0aa70 -->
Such a function is let through only when its compiled code shows it changes
nothing and reads nothing a key misses: it reads no attribute, imports
nothing, and calls nothing but its arguments and builtins such as `len`.
`exec("def helper(x):\n    return x + os.environ['MODE']", ns)` reads an
attribute, so a statement calling it runs every time, waived or not, and a
changed `MODE` is not served its old value. The message then says what it
"reads or changes" cannot be told. On a statement that carries
`# @cash:assume-safe`, the fix does not offer the waiver again: it says that
a waiver cannot cover a function whose code cash cannot read, and that the
fix is to define the function in a cell or a file.

Without that record, a value too big to look through (more than 20,000
objects to open, two million items of lists, dicts and arrays of objects to
look into, or ten million items in all) could hold an object of any of your
classes: then every class of yours that has such a special method and an
object alive counts, and the message says the value was too big. Numbers,
strings and arrays or tables of numbers are not looked into, and nor are
lists, tuples, dicts and sets that hold only them (a JSON record), or rows of
one of your classes that hold only them, after the first of each class; their
items are only counted, up to those ten million. Should cash fail to look through what a
statement reads at all, the statement runs every time and the message says
that instead.

A finalizer that runs during the statement (`weakref.finalize(obj,
LOG.append, x)`, a weak reference's callback) counts as such a function. When
what changes things ran only inside a garbage collection, which may be
collecting what earlier work left behind, there is no warning: the statement
is not stored, and its next run collects that garbage first and is stored
unless a finalizer still runs inside it.

Once a statement was not stored for a function, a later run of it that did
not call that function (a `functools.cached_property` it filled the first
time, a hash Python 3.14 keeps in a tuple) is not stored either, while the
function is still defined: after a restart it would run again.

The same warning names a statement that writes into an object no name in
its text leads to: `globals()[name][7].x = -3`, `ns['points'][7].x = -3`
with `ns = globals()`, or `f('x', -3)` with `f =
functools.partial(setattr, points[7])` made in a cell above. Cash cannot
tell which variable changes before the statement runs, so it takes every
variable as changed: what reads any of them after it runs again.

<!-- claim: cash/tracking/process_registries.py:snapshot @fd77ee11, cash/notebook/statement/processor.py:StatementProcessor._refuse_process_registries @b6065ef9, cash/tracking/process_registries.py:registering_imports @f4d937d7, cash/decorator/runtime.py:CallRunner._refuse_registries @631605a3 -->
It names, too, a statement that registers something with the process, in
its own text or in a function or library it calls: `atexit.register(flush)`,
`signal.signal(...)`, `sys.excepthook = hook`, `sys.setprofile(...)`,
`sys.addaudithook(...)`, `warnings.simplefilter(...)`,
`logging.getLogger("lib").addHandler(h)`, `copyreg.pickle(...)`,
`codecs.register(...)`, `sys.path.append(...)`, `os.environ[...] = ...`,
`os.chdir(...)`, `plt.style.use(...)`, `np.seterr(...)`,
`calendar.setfirstweekday(...)`, `time.tzset()` or a change to
`decimal`'s context. No variable holds what it changed: a statement served
from the cache would not register it again, and after a restart it would
never be registered. A call cash keeps across statements is not kept for
the same reason. Once a statement has changed one, it is not stored on a
later run either, also when that run finds it already as the statement
sets it (`setLevel(10)` on a level that is 10): it still sets it, which a
served statement would not. It is said the second time a statement changes
it: a library that sets itself up once a process on first use (tqdm's
monitor, made with the first bar) changes it only the first time. A module
a library imports on the way that registers something (`pkg.sub` reached
through the package's `__getattr__`) is imported again when the statement
is served.

**Why it matters.** Served from the cache, the statement would not run the
function, so the change would not happen. Cash runs the statement every
time instead and does not store it.

**What to do.** Name what the function changes in the statement: pass it in
and return it (`calls = add_all(s, calls)`).

**When it is safe to ignore.** When the change does not matter to any cell
(a counter for a log, a debug list): put `# @cash:assume-safe` on the
statement, and cash stores it.

### NOTEBOOK-WORK-RUNNING {#notebook-work-running}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashWarning</span>

<!-- claim: cash/notebook/statement/processor.py:StatementProcessor._warn_work_running, cash/notebook/statement/processor.py:StatementProcessor._left_work_running, cash/notebook/statement/thread_reach.py:ThreadReach.still_running -->
**What happened.** A statement started a thread (`threading.Timer(0.5,
write).start()`) or a process (`subprocess.Popen(...)` it did not wait for)
and returned while it still ran. Until it ends, cash runs every statement
rather than serve it from the cache. The message names the thread's function
or the process's command. It is shown once for each.

**Why it matters.** What the work writes can land while the cells after it
run. Served from the cache, `time.sleep(1.0)` waiting for a timer's write
took no time, and the read below it ran before the write. Run instead, the
cells do what they do without cash; they are served again once the work has
ended.

**What to do.** Wait for the work where its result is needed (`t.join()`,
`p.wait()`).

**When it is safe to ignore.** When the work writes nothing a cell reads, such
as a server or a monitor: put `# @cash:assume-safe` on the line in the cell
that starts it (the call, if it starts in a function, as in `go()  #
@cash:assume-safe`), and cash serves cells while it runs.

## Randomness {#random-codes}

A cached value that randomness makes non-reproducible. Every code here starts `RANDOM-`.

| Code | Applies to | Meaning |
|---|---|---|
| [RANDOM-HELD-GENERATOR](#random-held-generator) | notebook | a cell re-run on its own draws from a generator held by an object, from where it stands |
| [RANDOM-REPLAYED](#random-replayed) | notebook | a restored value is an earlier random draw |
| [RANDOM-SEED-NONE](#random-seed-none) | notebook | `seed(None)` cannot refresh cached values |
| [RANDOM-STREAM-UNRESTORED](#random-stream-unrestored) | notebook | a draw starts from where the stream stands, not where a run from the top has it |
| [RANDOM-UNSEEDED](#random-unseeded) | both | a draw from an unseeded source is not reproducible |

### RANDOM-HELD-GENERATOR {#random-held-generator}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashRandomnessWarning</span>

<!-- claim: cash/notebook/statement/held_generators.py:HeldGenerators.before_run @57d870a1, cash/tracking/randomness/detect.py:attribute_draws @aafad2aa -->
**What happened.** You ran a cell on its own (again, or not right after the
cell above it), and a statement in it draws from a generator reached through
an attribute: `c.rng.normal()` with `rng` a class attribute, `mod.rng`,
`f.rng`, or `self.rng.normal()` in a method of yours the statement calls. The
generator is the one the statement drew from last time, and it has moved on
since. cash does not put such a generator back where a run from the top has
it, so the draw continues from where the last run left it. The message names
the cell, the statement and the generator, once per statement.

**Why it matters.** The numbers differ from the ones a run from the top
gives. A generator held in a variable (`rng.normal()`), or by an object the
re-run rebuilds (`self.rng` set in `__init__`), is put back, and does not warn.

**What to do.** Draw from such a generator in the cell that creates it, or
hold it in a variable and draw from that. For the numbers a run from the top
gives, run the notebook from the top.

**When it is safe to ignore.** When the draw only needs to be random, not the
same as a run from the top.

### RANDOM-REPLAYED {#random-replayed}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashRandomnessWarning</span>

<!-- claim: cash/notebook/upstream/rng_rewind.py:RngRewind._opts_out_of_rng_rewind @494a3663 -->
**What happened.** A restored value came from an unseeded random source (a
named call such as `np.random.normal()`, or an estimator fitted with
`random_state=None`). You are seeing an earlier draw.

**Why it matters.** Re-running the cell will not change the value, which is
easy to mistake for stability.

**What to do.** For a fresh draw every run, put `# @cash:no-cache` on a line of
its own above the statement. For a reproducible value, seed the source. To
keep it frozen on purpose, add `# @cash:allow-random`.

**When it is safe to ignore.** When holding the value steady is why you cached
it. Not when you are measuring how much a result varies.

### RANDOM-SEED-NONE {#random-seed-none}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashRandomnessWarning</span>

<!-- claim: cash/notebook/statement/randomness.py:StatementRandomness.warn_entropy_reseed @23925b73 -->
**What happened.** A statement called `seed(None)` (`np.random.seed(None)`,
`random.seed()`), asking for a new random stream every run. Cached values
below it cannot follow.

<!-- claim: cash/notebook/statement/processor.py:StatementProcessor._refuse_entropy_seed @02888d14 -->
The statement itself is never stored, and a plot holding it is never shown
from the cache: it runs every time, wherever in it the seed comes, inside a
function it calls and after draws from a fixed seed included.

**Why it matters.** New draws and restored values from the old stream appear
side by side with nothing to tell them apart.

<!-- claim: cash/notebook/upstream/rng_rewind.py:RngRewind._opts_out_of_rng_rewind @494a3663 -->
**What to do.** If the values below must follow the new stream, put
`# @cash:no-cache` on a line of its own above them. If you want them
reproducible, seed with a fixed number instead.

**When it is safe to ignore.** When nothing cached depends on that stream.

### RANDOM-STREAM-UNRESTORED {#random-stream-unrestored}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashRandomnessWarning</span>

<!-- claim: cash/notebook/upstream/rng_rewind.py:RngRewind._warn_not_restored @b1e4daf3 -->
**What happened.** A cell, or a statement above it that cash runs again to
bring it up to date, draws from a seeded global stream (`np.random`,
`random`, `torch`). Cash puts such a stream where a run from the top has it
before the draw: by a position it recorded, by the position a restored
result left, or by running a bare `seed(...)` call again (a call of a
function of yours that only seeds counts as one, see
[Randomness](known-limitations.md#randomness)). Here it had none
of these: the statement above that moved the stream last also does other
work, and cash does not run it again for the stream alone. The draw starts
from where the stream stands now.

**Why it matters.** The numbers drawn can differ from the ones a run from the
top gives, and so can everything computed from them.

**What to do.** Run the notebook from the top. To make the cell independent
of the draws above it, seed the stream in the cell, before it draws.

**When it is safe to ignore.** When the values drawn do not matter, only that
they are random.

### RANDOM-UNSEEDED {#random-unseeded}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashRandomnessWarning</span>

**What happened.** A statement or a cached function draws from an unseeded
random source.

**Why it matters.** The value is not reproducible. A cached draw is frozen: the
first result is returned from then on, and clearing the cache or running on
another machine gives a different frozen value.

<!-- claim: cash/tracking/randomness/state.py:capture_rng_state @cdfa39c0, cash/tracking/randomness/detect.py:RandomnessDetector.analyze_code @4890c3ec -->
In a notebook, a draw too cheap to cache is frozen too when it comes from the
`random`, `numpy.random` or `torch` stream, because cash rewinds those streams
before a re-run. A cheap draw from a generator held in a variable
(`rng = np.random.default_rng()`) is not rewound, so it changes on every run.
The message for a generator draw says both.

**What to do.** Seed the source (`random_state=42`, `np.random.default_rng(0)`)
for a stable, reproducible value. Or accept the frozen value and silence the
warning, as below.

<!-- claim: cash/notebook/upstream/rng_rewind.py:RngRewind._opts_out_of_rng_rewind @494a3663, cash/notebook/statement/randomness.py:StatementRandomness.warn_unseeded @3c947b08 -->
In a notebook: for a fresh draw every run, put `# @cash:no-cache` on the
statement, on the line above it or at the end of its line. It turns off the
rewind as well as caching, and the statement no longer raises this warning.
`# @cash:allow-random` only silences the warning.

<!-- claim: cash/decorator/rng.py:RngWatch.warn_unseeded_randomness @22361a8b -->
With `@cash.cache`: the check runs when the decorator is applied, once per
function, and reads only that function's source. A draw from the global
`random` or `numpy.random` stream is not reported when a seed of that stream
is already in force, wherever it was set (module level, before `import cash`);
a seed set later, before the call, is keyed too, and the message says so. A `seed=None` parameter passed on to the
generator warns for calls that leave it out; pass `seed=i` per replicate. To
keep the frozen value, use `@cash.cache(allow_random=True)`. For a fresh draw,
do not cache the function.

<!-- claim: cash/decorator/rng.py:unseeded_library_calls @58bff1eb -->
A library call that draws inside its own compiled code warns too when the
function passes it no seed: `train_test_split(X)`, `KFold(shuffle=True)`,
`make_classification()`, an estimator such as `SGDClassifier()` or
`RandomForestClassifier()`, and `df.sample(3)`. Pass `random_state=0`
(`seed=0` in polars). A `.sample()` on one of the function's parameters
(`seed.sample(xs, k)` with a `random.Random` passed in) draws from the
argument, which is keyed by its state, so it does not warn; a DataFrame passed
in that draws from numpy's global stream is reported when the call runs. An estimator that uses its seed only with some settings
warns only when the call picks them: `Ridge()` is silent, `Ridge(solver='sag')`
warns. When cash cannot read the setting (a variable, or `PCA()`, whose
`svd_solver='auto'` picks by the data's shape), the message says what the draw
depends on rather than that one happened.

<!-- claim: cash/notebook/statement/randomness.py:StatementRandomness._warn_hidden_unseeded @4f7660a1 -->
In a notebook the same library calls warn when a statement makes them without
a seed (`df.sample(100)`, `train_test_split(X)`), as does a statement that
calls one of your functions which builds its own unseeded generator
(`rng = make_rng()` with `return np.random.default_rng()`) and an anonymous
generator (`z = np.random.default_rng().normal()`). A pandas or scikit-learn
call left at `random_state=None` draws from numpy's global stream, so after
`np.random.seed(0)` it is reproducible and does not warn; a polars call does.

<!-- claim: cash/decorator/rng.py:RngWatch.warn_observed_draw @4bad64b0, cash/notebook/statement/randomness.py:StatementRandomness.flag_observed_hidden_draw @71b1e7ff, cash/tracking/randomness/lineage.py:unseeded_streams @4c50325a -->
A draw that neither the function's source nor the statement's shows is caught
as it happens: cash compares the global streams (Python's `random`, numpy's
`np.random`, and torch's default generator when torch is imported) before and
after a computed call or statement. If one moved and no seed stands behind it,
the message says, for example, that the call "drew from numpy's global random
stream without a seed". That covers a helper or a library deep inside the call:
a scikit-learn transformer left at `random_state=None` inside a
`ColumnTransformer` a helper builds, which subsamples large data from numpy's
stream. A seed counts when it was set before the call, by the caller, or inside
the call before the draw (`np.random.seed(0)`, `random.seed(0)`,
`torch.manual_seed(0)`); `seed(None)` does not, and in a notebook neither
does a seed that only a cell below set, on an earlier run. Some library code takes a
number from the stream and then does not use it (scikit-learn's `SVC()` and
`Lasso()` take one for settings they are not using), so the message says the
value is frozen if the result depends on that draw. A returned estimator left
at `random_state=None` is judged by its own settings, as above. With
`@cash.cache` this is said on a computed call, once per function. A generator the code makes for itself
without a seed (`np.random.default_rng()` in a helper) moves no global stream,
so this check cannot see it; for that, see
[CACHE-NONDETERMINISTIC](#cache-nondeterministic).

**When it is safe to ignore.** When any fixed value will do: an exploratory
split, a demo, a smoke test. Not when the number goes into a report or a test
assertion.

## Remote files {#remote-codes}

Checking whether a remote file changed. Every code here starts `REMOTE-`.

| Code | Applies to | Meaning |
|---|---|---|
| [REMOTE-FRESHNESS-COST](#remote-freshness-cost) | both | checking remote files costs more than it protects |
| [REMOTE-SIZE-ONLY](#remote-size-only) | both | a remote file is tracked by size alone |
| [REMOTE-STATE-UNREADABLE](#remote-state-unreadable) | both | a remote file's state could not be read |

### REMOTE-FRESHNESS-COST {#remote-freshness-cost}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/remote_source.py:VALIDATION_WARN_RATIO == 0.5, cash/remote_source.py:VALIDATION_WARN_FLOOR_SECONDS == 0.25, cash/remote_source.py:VALIDATION_WARN_ABSOLUTE_SECONDS == 2.0 -->
**What happened.** Checking whether remote files (`s3://`, `gs://`,
`https://`) changed took more than two seconds, or more than half of the
compute it protects (ignoring checks under a quarter of a second).

**Why it matters.** Each check is a network round trip on the hit path, so hits
are slower than they look.

**What to do.** If the object cannot change, use
`RemoteFileDataSource(url, immutable=True)` or a version-pinned URL
(`?versionId=`, `#generation=`), which needs no request. If it changes
rarely, raise `remote_revalidate_max_age_seconds`; a change then goes unseen
for that long.

**When it is safe to ignore.** When the object can change and a stale answer
would hurt: then the check is what you pay for.

### REMOTE-SIZE-ONLY {#remote-size-only}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/remote_source.py:_warn_weak_token @d860c31b -->
**What happened.** The store gave no ETag, version id or last-modified time
for a remote file, or for some of the objects under a prefix or glob you read,
so cash tracks them by size alone.

**Why it matters.** A same-size edit does not change the key, so the old
result is served.

**What to do.** Pin a version in the URL (`?versionId=...`,
`#generation=...`), or write a `DataSource` whose token you control (see
[Data sources](api/data_sources.md)).

<!-- claim: cash/remote_source.py:_listing_token @fe6b3d29 -->
**When it is safe to ignore.** When each object is written once and never
rewritten in place. For a prefix or a glob, such as a folder of dated
partitions, the objects' names are tracked too, so a new or removed partition
still changes the key.

### REMOTE-STATE-UNREADABLE {#remote-state-unreadable}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/remote_source.py:RemoteFileDataSource._warn_failure @5387d68e -->
**What happened.** Reading a remote file's state failed. The message names
the URL and the exception. cash recomputed rather than serve an unchecked
result.

**Why it matters.** While it lasts, every call recomputes and leaves an entry
no later call can reach. It warns once per URL and error type.

**What to do.** Read the exception: usually expired credentials, a permissions
change, or network trouble. A 404 means the URL is wrong or the object was
removed. Caching resumes by itself once access works.

<!-- claim: cash/remote_source.py:addressing_options @3d914602, cash/remote_source.py:read_options @269a4b73 -->
The check goes to the store the read did: a reader's `storage_options=` (or
an fsspec `filesystem=`) is used for it. Only the part that names the store
(endpoint, region, profile, `anon`) is written into the entry; credentials are
kept in memory. So in a later process whose credentials come only from
`storage_options`, the first check can fail with this warning, and the call
recomputes once in each new process. Put the credentials in the environment or
a profile to avoid that.

**When it is safe to ignore.** For a short blip on a cheap function.

## Storing results {#store-codes}

The call succeeded, but its result was not written. Every code here starts `STORE-`.

| Code | Applies to | Meaning |
|---|---|---|
| [STORE-CHUNK-FAILED](#store-chunk-failed) | decorator | one chunk of an iterator failed to write |
| [STORE-CODE-CHANGED](#store-code-changed) | decorator | code changed on disk during the call; not stored |
| [STORE-CODE-SWAPPED](#store-code-swapped) | decorator | a function's code is replaced in memory during every call; not stored |
| [STORE-DEFAULT-CHANGED](#store-default-changed) | notebook | a call changed its callee's default (a memo default); not stored |
| [STORE-FAILED](#store-failed) | both | the backend refused the write |
| [STORE-IDENTITY-HELD](#store-identity-held) | decorator | the result holds the `id()` of a live object, or a weak reference; not stored |
| [STORE-INPUT-CHANGED](#store-input-changed) | decorator | an input file changed during the call; not stored |
| [STORE-LOCK-FAILED](#store-lock-failed) | decorator | the per-key lock failed; ran without it |
| [STORE-MEMO-STALE](#store-memo-stale) | decorator | a memo the call reaches may have handed over data from a file or global since changed; not stored |
| [STORE-METADATA-INVALID](#store-metadata-invalid) | decorator | a stored entry's metadata is unreadable |
| [STORE-PARTS-SHARED](#store-parts-shared) | decorator | two parts of the result share memory a hit would split; not stored |
| [STORE-PARTS-UNCHECKED](#store-parts-unchecked) | both | the result was too big to look through in time for a function sharing a part of it; not stored |
| [STORE-REF-UNSUPPORTED](#store-ref-unsupported) | notebook | the value holds a variable's object in a form cash cannot keep as a reference (a bound method); not stored |
| [STORE-RESULT-WRITTEN](#store-result-written) | both | a table kept uncopied was written past pandas after its store; entry dropped |
| [STORE-STATE-CHANGED](#store-state-changed) | decorator | a global the key read, or a process setting, changed during the call beside other threads; not stored |
| [STORE-WORK-RUNNING](#store-work-running) | both | work it handed to a thread or thread pool still ran when it returned; not stored |
| [STORE-UNTRACKED-SOURCE](#store-untracked-source) | decorator | a cached function it calls has a dynamic source that cannot be pickled; kept in RAM only |

### STORE-CHUNK-FAILED {#store-chunk-failed}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/runtime.py:CallRunner._chunks_are_intact @45d209eb -->
<!-- claim: cash/decorator/runtime.py:CallRunner.compute_with_lock @b4c5c8c2 -->
**What happened.** A chunk of a large iterator result failed to write. The
message names the chunk, the backend and the exception.

**Why it matters.** cash treats an entry with a missing chunk as absent, so
every call recomputes until a write succeeds.

**What to do.** Call `f.cache_clear()`, then fix the cause: a full disk,
permissions, or an item that cannot be serialized.

**When it is safe to ignore.** Not for long: the function recomputes on every
call.

### STORE-CODE-CHANGED {#store-code-changed}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/file_deps.py:FileDeps.code_moved_since_keyed @74117bb6, cash/decorator/registry.py:FunctionRegistry.code_functions @f4899cd2 -->
**What happened.** A file holding the function, a helper, or a cached function
it depends on changed on disk during the call, in code this call runs. The
result was returned but not stored.

**Why it matters.** Worker processes started now import the new code, so the
result may mix old and new code. Storing it could serve a wrong result later.

**What to do.** Restart the process. If you are not editing the code,
something is replacing files under a running job, such as a deploy.

**When it is safe to ignore.** Once, while you edit a helper during a run.

### STORE-CODE-SWAPPED {#store-code-swapped}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/runtime.py:CallRunner._code_swapped @f4b2721a, cash/code_swaps.py:FoldedCode.swapped @ad14a04b -->
**What happened.** The `__code__` of a function the key folded was set anew
while the call ran, on this call and the one before it. The key is built
before the body runs, so it described the code from before. The result was
returned but not stored.

Some decorators do this once: networkx's `argmap` starts each function it
decorates as a stub and puts the real code in place on its first call. That
first call is not stored, and its miss reason says so; the next call keys the
code that is there now and is stored. The warning comes only when the code is
replaced on every call, so no call is ever stored.

**Why it matters.** An entry stored under a key of the old code is found by
every later process that starts with that code, however the code that
actually ran has changed since.

**What to do.** Set the function's code once, before the first cached call,
or pass the function in as an argument.

**When it is safe to ignore.** When the function is cheap enough to run on
every call.

### STORE-DEFAULT-CHANGED {#store-default-changed}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/notebook/call_unit.py:CallUnit._changed_a_default @cc60d350 -->
**What happened.** A call in a cell changed a default of the function it
calls, or of a helper it reaches: `def fib(n, memo={})` filling `memo`, or
`def add(x, log=[])` appending to `log`. The result was returned but not
stored. The warning names the function and the default, once for each.

**Why it matters.** A cache hit runs no code, so the default would stay as
it was, and whatever reads it later would see something else than a plain
run gives. So the call runs every time, and so does the statement it is
in: stored, the statement would be served and skip the call.

**What to do.** Nothing, if the call is cheap. Otherwise pass the value in
(`fib(n, memo)`), or keep what it gathers in a global the cell defines,
which a hit puts back.

**When it is safe to ignore.** When the call is cheap, or the default is a
memo nothing else reads.

### STORE-FAILED {#store-failed}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/store.py:ResultStore.store @68588b08 -->
**What happened.** The result was computed, but writing it to the cache
failed. The message names the backend and the exception. Whatever the
exception, the call returns its result; a failed write never fails the call.

**Why it matters.** Your result is correct. If it happens every call, the cache
does nothing.

**What to do.** Read the exception. Common causes: a full disk, no write
permission on `cache_dir`, a value that cannot be pickled (a socket, a file
handle), or on Windows a file held open by another process.

In a notebook, a value can also hold a function from before its cell ran
again with different code: a pipeline built on `column_ratio`, and the cell
defining `column_ratio` edited and run since. A stored copy could only load
the `column_ratio` defined now, so the value is not stored. Run the cells
that build it again. When the cell ran again with the same code, the value is
stored, and a hit holds the function the name holds when it is read. So
does a function whose defaults hold functions whose cells ran again with
the same code (`def ensemble(c, tsps=(greedy, rep))` after the cells
defining `greedy` and `rep` ran again).

**When it is safe to ignore.** A one-off on a cheap function.

### STORE-IDENTITY-HELD {#store-identity-held}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/purity_checks.py:PurityChecks.refuses_identity_held @d9e2e1ff, cash/notebook/statement/identity_holders.py:returned_identity_reason @f10802ab -->
**What happened.** The result finds an object by its identity: it holds the
`id()` of an object that is alive, either as a number (`return id(x)`,
`{id(x): "x"}`) or spelled in text (`'k' + str(id(x))`, `f"run-{id(x)}"`,
`hex(id(x))`, an object's default `repr`, `<Q object at 0x7f...>`), or it
holds a weak reference to an object outside it. The object is one the result
itself, the call's arguments, or the function's closure, defaults or module
globals hold. The result was returned but not stored. The same check keeps
such a value out of a notebook's cache
([NOTEBOOK-IDENTITY-HELD](#notebook-identity-held)). A result cash cannot
finish looking through is stored as before, with
[CACHE-IDENTITY-UNCHECKED](#cache-identity-unchecked).

**Why it matters.** An address is only good in the process that took it,
while the object lives. A cache hit in another process would hand back the
old process's number or text, where running the function gives the
object's current one; a hit in this process could name an object that is
gone. A weak reference served from the cache finds nothing, or a copy.

**What to do.** Return the object itself, or a name or key of your own for
it (a counter, a field it holds), instead of its `id()` or its default
`repr`. Give the class a `__repr__` of its own if the text is what you
need. If the id is the point, do not cache the function.

**When it is safe to ignore.** When the function is cheap: it runs every
time, which is what plain Python does. A number that only happens to equal
an object's address is refused too; that is rare, since it must be a
multiple of 8 inside the memory the process uses.

### STORE-INPUT-CHANGED {#store-input-changed}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/file_deps.py:FileDeps.inputs_moved_during_call @7d2264c0, cash/tracking/file_tracker.py:FileAccessTracker.inputs_changed_since_read @e2677c93 -->
<!-- claim: cash/tracking/file_tracker.py:FileAccessTracker._digest_now @4364ed7d, cash/tracking/file_dep_snapshot.py:snapshot_file_deps @c3b72772 -->
<!-- claim: cash/notebook/statement/store.py:StatementStore.inputs_moved @87cc6dbf, cash/notebook/statement/processor.py:StatementProcessor._post_execute @a8c3dc59 -->
=== "Decorator"

    **What happened.** A file the function read changed before it returned.
    The result was returned but not stored.

=== "Notebook"

    **What happened.** A file the statement read changed before it
    finished, another process replacing it, say. The statement's value is kept for this
    run but not stored, and the statements below it that use the value are
    not served from what they stored for it; the next run reads the settled
    file. The warning comes once per statement.

**Why it matters.** Nobody can say which version of the file the result came
from, so storing it could serve a stale result later.

<!-- claim: cash/tracking/file_tracker.py:FileAccessTracker.add_tracked_remote @cb846d56, cash/tracking/file_dep_snapshot.py:remote_token_as_read @88b2cc72 -->
A remote object (`s3://`, `https://`) replaced while the call runs does not
give this warning. Its entry holds the validator the store gave before the
read, so the next call finds another one and recomputes
([Remote objects](tutorials/feature-guides/custom-file-sources.md#remote-objects-tracked-by-the-stores-own-validator)).

<!-- claim: cash/tracking/file_tracker.py:FileAccessTracker.created_by_block @edb2ba0e, cash/tracking/file_tracker.py:FileAccessTracker.get_accessed_files @5c8d904e, cash/tracking/read_events.py:_on_mkdir @309b5321 -->
A file the function creates itself (opened for writing, in a directory it made
with `tempfile.TemporaryDirectory`, `mkdtemp` or `os.mkdir`, or by
`tempfile.mkstemp`) is its own output while the function runs: writing a
scratch file, reading it back and removing it caches normally. A file it
created and read that is still there when it returns is an input from then on,
checked against its content at that moment: a "download if missing, then read"
loader runs again when the file is replaced or deleted. A folder that was already
there is not one the function made, so `os.makedirs(d, exist_ok=True)` leaves
the files under `d` inputs.

<!-- claim: cash/tracking/file_tracker.py:FileAccessTracker.note_entry_changed @dbbf9b49 -->
A folder the function or statement listed (`os.listdir`, `glob`,
`Path.iterdir`, `os.walk`) counts too: a file landing in it or leaving it
before the call returns means the listing was of a folder that is no longer
there. A folder in which the call itself writes, makes, removes or moves an
entry is left out, as its own output moves the folder too and cash cannot tell
the two apart; a file arriving from outside while such a call runs is not
caught.

**What to do.** Usually nothing: the next call or run caches normally. If it
fires on every run, the function or statement probably reads a file and then
writes to it. Split the read from the write:

<!-- test:skip reason="illustrative: the point is the split, not a value" -->
```python
@cash.cache
def summarise(path):
    return build_summary(pd.read_csv(path))  # reads only

summary = summarise("state.csv")
summary.to_csv("state.csv")  # the write happens outside
```

**When it is safe to ignore.** When another process was writing the file and
has finished.

### STORE-LOCK-FAILED {#store-lock-failed}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/backends/_base.py:CacheBackend.lock @2c1d7483 -->
**What happened.** cash could not take the per-key lock that stops two
callers computing the same thing at once, and went ahead without it.

**Why it matters.** Concurrent calls with the same arguments may each compute
the result. Nothing becomes wrong.

**What to do.** Read the exception: a Redis timeout, a stale lock file, a full
disk, or a filesystem where locking does not work.

**When it is safe to ignore.** When nothing runs concurrently.

### STORE-MEMO-STALE {#store-memo-stale}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/store.py:ResultStore._refusal @2a0c2dc2, cash/decorator/file_deps.py:FileDeps.credit_remembered_reads @e51e9bab, cash/decorator/memo_watch.py:glance @874ac576 -->
**What happened.** A memo the call reaches handed it data from before
something it depends on changed, and the result was returned but not
cached. The message names what changed. It is one of:

- A function the cached function calls read a file earlier in this
  process, did not read it during this call, and the file has changed
  since. The same holds for the function under `@cash.cache` when it is a
  `functools.lru_cache` itself.
- A `functools.lru_cache` (or `functools.cache`) function the call reaches
  answered it, and a global that function reads changed while the memo held
  answers. For the function under `@cash.cache` itself, anything its entry
  recorded counts: the entry for those arguments was found and could not be
  served, and the memo answered instead.

**Why it matters.** cash takes such a function for a memo
(`functools.lru_cache`, a module dict) that handed the call what it read
or computed before. That data is from the old file or the old value, so a
result stored against them as they are now could be wrong in a fresh
process.

**What to do.** Clear the memo (`cache_clear()`) when the file or the
global changes, or pass the path or the value to the function as an
argument, so the memo keys on it and each call's read is recorded. If the
function keeps nothing between calls, read the file inside the cached call,
where cash records the read.

**When it is safe to ignore.** When the call is cheap and the warning is
rare.

### STORE-METADATA-INVALID {#store-metadata-invalid}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheIneffectiveWarning</span>

<!-- claim: cash/decorator/reporting.py:Notices.metadata_invalid @9f8589db -->
**What happened.** cash found an entry but could not read its metadata, so it
treated the entry as missing and recomputed.

**Why it matters.** Little: one recompute per entry.

**What to do.** Nothing for a one-off. If it keeps appearing, run
`f.cache_clear()`. Usual causes: an entry from another cash version, or an
interrupted write.

**When it is safe to ignore.** Usually. Look into it if it persists after
`cache_clear()`.

### STORE-PARTS-SHARED {#store-parts-shared}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/result_parts.py:split_by_a_hit @9b1fd97b, cash/closure_sharing.py:closures_sharing @dd301eb1 -->
**What happened.** The result holds two parts over the same memory: two
numpy arrays whose data overlap, such as `return a, a[2:5]`, a numpy
array and a polars or pandas frame made over it, such as
`return a, pl.Series(a)`, or, on pandas 2 without copy-on-write, a table
and one of its columns, `return df, df["x"]`. The parts are looked for in
tuples, lists, dicts, named tuples and object attributes, slots included.
The message names both parts. The result was returned but not stored.
Arrays that share a base but no element, such as
`X, y = data[:, :-1], data[:, -1]`, are stored, and so is one array
returned twice. So is a pair no one can write through: two read-only
arrays, or a read-only array from a frame that never writes it, such as
`return df, df["y"].to_numpy()` under polars or pandas copy-on-write.
The same holds for a result holding a function whose closure holds another
part of it, `return arr, lambda: arr`: the function cannot be pickled, so a
hit keeps it as it is and copies `arr`.

**Why it matters.** On the first run a write to one part, `a[2] = -1`,
shows in the other too. A cache hit hands the two back as separate copies,
so from then on it would not, and code that relies on it would silently
change behaviour.

**What to do.** Return a copy of one of them (`a[2:5].copy()`,
`pl.Series(a.copy())`) if the two need not share. If they must share, the
function cannot be served from the cache.

**When it is safe to ignore.** When the function is cheap: it runs every
time, which is what the code means.

### STORE-PARTS-UNCHECKED {#store-parts-unchecked}

<span class="md-tag cash-warning-path">both</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/closure_sharing.py:closures_sharing @dd301eb1, cash/closure_sharing.py:closure_check_budget @f0cbe2b2 -->
**What happened.** Before storing a result, cash looks through it for a
function whose closure holds another part of it, `return arr, lambda: arr`
(see [STORE-PARTS-SHARED](#store-parts-shared)). The look takes at most
twice what the function, call or statement took, and at least a second. It
ran out of time before it had seen the whole result, so the result was not
stored. The message names the time it had.

**Why it matters.** A function past where the look stopped could close over
another part of the result. A cache hit would copy that part and keep the
function as it is, so the two would no longer share it. Not storing keeps
the run exactly as it is.

**What to do.** Nothing, if the work is cheap: it runs every time. To have
it cached, return a smaller result, or its data without the objects that
hold functions; in a notebook, bind the large data and the objects holding
functions in separate statements.

**When it is safe to ignore.** When the work is cheap enough to run every
time.

### STORE-REF-UNSUPPORTED {#store-ref-unsupported}

<span class="md-tag cash-warning-path">notebook</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/notebook/statement/store.py:_warn_not_stored @a2caeda8 -->
**What happened.** A statement's value holds the object of another
variable, and cash keeps such a value with a reference to that variable in
its place, so a hit holds the variable's object as it is then and not a
copy. Here the value holds it in a form that cannot be rebuilt around a
reference: a bound method, `hooks = {'add': results.append}`, is rebuilt
as `getattr(results, 'append')`. The message names the variable it could
not be rebuilt around. A value whose own pickling fails is STORE-FAILED, as
it is without such a variable. The statement ran but was not stored.

**Why it matters.** Your result is correct. The statement runs again every
time.

**What to do.** Nothing, for a correct result. To have it cached, hold the
variable itself (`hooks = {'target': results}`, called as
`hooks['target'].append(5)`) rather than its method.

**When it is safe to ignore.** When the statement is cheap.

### STORE-RESULT-WRITTEN {#store-result-written}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/backends/memory_backend.py:InMemoryBackend._written_after_store @076b263c -->
**What happened.** Under pandas copy-on-write, cash keeps a big pandas table
of numbers and dates without copying it, with a digest of its data. The
data was written after the store past pandas: through `df["x"].array[i] =
...`, a writeable `to_numpy()`, or a numpy array the table was made over.
The entry was dropped, and the next call computes the value again. The
warning comes once per entry.

**Why it matters.** Nothing wrong is served: the changed data is never
handed out. But if the write happens after every call, the value is never
served from the cache.

**What to do.** Write through pandas (`df.loc[i, "x"] = ...`), which copies
before it writes, or write a copy of the result.

**When it is safe to ignore.** When it happens once.

### STORE-STATE-CHANGED {#store-state-changed}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/runtime.py:CallRunner._inputs_moved_check @3600e131, cash/decorator/runtime.py:KeyBuilder.ledger_now @e7d3ef24 -->
**What happened.** A global, a class attribute or other program state the
function's key read changed while the call was running: another thread
reloaded a config, say. The result was returned but not stored. The check
runs only while other threads are running, not counting cash's own (or for
a coroutine function).

<!-- claim: cash/decorator/runtime.py:CallRunner._refuse_registries @631605a3, cash/tracking/process_registries.py:changed_by @4e1146d2 -->
The same code is used when a setting the process keeps (a logger's level, a
warnings filter, `sys.path`, the working directory, an interpreter hook)
changed while the call was running and other threads were running too: cash
cannot tell whether the function or one of those threads changed it. That
call is not stored. If the setting changes again during the next call that
runs the function, cash takes the change as the function's own and reports
[IMPURE-OBSERVED-EFFECTS](#impure-observed-effects).

**Why it matters.** The key was built from the old value and the body may have
used the new one, so storing it could serve the wrong result to every later
call with the old value. A setting the function itself makes would be skipped
by a hit.

**What to do.** Nothing, if the state was changed on purpose: the next call
keys on the new value and caches normally. If calls overlap a writer all the
time, pass the value in as an argument. If the function makes the setting
itself, make it outside the cached function.

**When it is safe to ignore.** Once, after a reload, or when another thread
made the setting.

### STORE-WORK-RUNNING {#store-work-running}

<span class="md-tag cash-warning-path">both paths</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/file_deps.py:FileDeps.work_outlived_call @0f141a00, cash/tracking/reader_patches.py:_patch_thread_pool_submit @bc00fd4f, cash/tracking/reader_patches.py:_patch_thread_start @1b59e2a1, cash/tracking/file_tracker.py:FileAccessTracker.__exit__ @2fb104a9 -->
**What happened.** The function handed work to a `ThreadPoolExecutor`
(`submit`, `map`) or started a `threading.Thread`, and returned while some of
it was still running: it never waited for the future or joined the thread,
and did not close the pool with `with`. The result was
returned but not stored. A cached call inside a notebook cell is not stored
either; the warning is the decorator's.

**Why it matters.** That work runs on after the call, past the moment cash
records which files the call read: a file it reads from then on is in no
fingerprint, and what it puts in the result after the store is not in the
entry. A result filled from a file this way was served with the file's old
content after the file changed.

**What to do.** Wait for the work before returning: `future.result()`,
`concurrent.futures.wait(futures)`, `with ThreadPoolExecutor() as pool:`, or
`thread.join()`.
Work that is cancelled before it starts does not count.

**When it is safe to ignore.** When the work changes nothing the result holds
and reads nothing the result depends on, such as a log upload; the call then
runs each time.

### STORE-UNTRACKED-SOURCE {#store-untracked-source}

<span class="md-tag cash-warning-path">decorator</span> <span class="md-tag cash-warning-class">CashCacheStoreFailedWarning</span>

<!-- claim: cash/decorator/store.py:ResultStore._unpicklable_source_refusal @176a0ddd, cash/decorator/dynamic_sources.py:recorded_sources @d682f3a6 -->
**What happened.** The function calls a cached function whose
`dynamic_depends_on=` returned a `DataSource` that cannot be pickled. This
function's entry keeps such sources so a lookup can ask them whether they
changed, and a later process could not. So the result is kept in memory for
this process only, and not written to disk. With a backend that has no RAM
tier, it was returned but not cached.

**Why it matters.** The next process recomputes this function (with no RAM
tier, every call does); the cached function it calls is still served from its
own entries. Nothing stale is served. A source that pickles does not warn: its
copy is kept in the cache, in the entry or beside it
([Cached functions that call it](tutorials/feature-guides/dynamic-dependencies.md#cached-functions-that-call-it)).

**What to do.** Make the source picklable: keep no open connection, lock or
client on it, and open what `state_token()` needs inside it. Or call that
function outside this one and pass its result in as an argument.

**When it is safe to ignore.** When this function is cheap next to the one it
calls, or the script runs once.

## Related

- [Exceptions and warnings](api/exceptions.md): the warning classes, and
  filtering many codes at once by class.
- [Seeing what cash did](how-it-works/inspecting.md): `explain()` and the
  other ways to ask why a call hit or missed.
- [Annotations](annotations.md): `# @cash:assume-safe` and the other
  `# @cash:` directives.
- [Configuration](getting-started/configuration.md): the settings the
  `CONFIG-` codes are about.

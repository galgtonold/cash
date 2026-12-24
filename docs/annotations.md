---
search:
  boost: 2
---

# Annotations

!!! info "Applies to: notebook"
    Notebooks with `%cash_on`. The reference for every `# @cash:` comment.

An annotation is a comment on or just above a statement that changes how cash
treats that statement. [Controlling caching](tutorials/feature-guides/controlling-cache-behavior.md)
shows when to reach for each one; this page is the reference.

## At a glance

| Directive | Effect |
|---|---|
| [`# @cash:persist`](#cashpersist) | Store the result on disk, even if it is too cheap to be stored otherwise. |
| [`# @cash:no-cache`](#cashno-cache) | Run the statement every time. Wins over every other directive. |
| [`# @cash:ttl=N`](#cashttln) | Treat the stored result as expired after `N` seconds. |
| [`# @cash:allow-random`](#cashallow-random) | Silence the unseeded-randomness warning. Does not change caching. |
| [`# @cash:assume-safe`](#cashassume-safe) | Cache the statement despite a side effect that is harmless to skip. |
| [`# @cash:no-cache-calls`](#call-level-caching-default-and-cashno-cache-calls) | Stop caching the calls inside the statement. |

<!-- test:skip reason="illustrative: train_model, fetch_quotes and data are the reader's own" -->
```python { .nb-cell }
# @cash:persist
features = build_features(data)  # on disk: survives a restart

# @cash:ttl=300
quotes = fetch_quotes("AAPL")  # fetched again after five minutes
```

## Where to put them

<!-- claim: cash/analysis/annotations.py:parse_annotations_in_range @27219e63 -->
- **Above the statement.** cash reads the comment lines directly above a
  statement, walking up until a blank line or a line of code. Plain comments in
  between are fine; a blank line ends the search.
- **At the end of the line.** `x = expensive()  # @cash:persist` works too.
- **On a loop or `if` header.** The directive applies to every statement in the
  block. Inside the block, it applies to the statement below it only. A `while`
  or `with` block, or a `for` with `break`, `continue` or an `else:` block, runs
  as one unit, so a directive anywhere inside it applies to the whole block.
- **At the top of a cell.** `no-cache` and `no-cache-calls` in the cell's first
  comment lines apply to every statement in the cell. They do not reach a `for`
  or `if` block that comes after another statement; put the directive directly
  above that block. The other directives apply to the first statement only.

<!-- test:skip reason="illustrative: contrasts directive placement" -->
```python { .nb-cell }
# @cash:persist
# builds the lookup table used below
# @cash:ttl=3600
table = build_table(raw)  # persist and ttl both apply

# @cash:persist

model = train(table)  # not applied: the blank line breaks it
```

<!-- claim: cash/analysis/annotations.py:CacheAnnotation.merge @d7783f49 -->
When several directives reach one statement, they combine: each flag applies if
any of them sets it, and the last `ttl=` wins. `no-cache` beats `persist` and
also switches off the caching of calls inside the statement.

<!-- claim: cash/analysis/annotations.py:ANNOTATION_PATTERN @412c3ce1, cash/analysis/annotations.py:parse_annotation_line @58513e3e -->
Spelling: `@cash:` must be lower case; the directive name may be any case, and a
space after the colon or around `=` is fine (`# @cash: persist`, `# @cash:ttl = 60`).
Several directives may share a line (`# @cash: no-cache  # @cash: assume-safe`).
The notebook, the decorator and the runtime checks read them the same way. An
unknown name warns once with
[`ANNOT-UNKNOWN-DIRECTIVE`](warnings.md#annot-unknown-directive) and suggests the
right spelling (`nocache` → `no-cache`).

## Directives

### `# @cash:persist`

Stores the result on disk even when it took less than the 0.1 s that disk storage
normally needs, so it survives a kernel restart. It skips every floor and gate of
the [cost model](cost-model.md); only a storage tier's size cap still applies.
The check for other variables holding its outputs' objects, which is otherwise
cut to what the statement took, gets at least a second.
Results that took longer than 0.1 s are usually on disk already.
`%cash_persist on` does the same for every statement.

### `# @cash:no-cache`

<!-- claim: cash/analysis/cacheability_decision.py:cacheability_verdict @354d50b1, cash/notebook/statement/processor.py:NO_CACHE_REASON @68873902 -->
The statement runs every time and nothing is stored, including the calls inside
it. The badge shows an `EXECUTED` row; run again, its reason reads `marked
# @cash:no-cache, so it runs every time`. A statement below that reads its
result is cached as usual and computed again when the value changes.

Use it for what cash cannot see for itself: a read whose answer must be fresh
every run (a GET for a live price), a helper with an effect hidden from cash, or
a helper that reads the clock. You do not need it for file writes, POSTs,
`datetime.now()` or a change to a process setting (`np.seterr`) written in the
statement: cash already runs those every time. A plot is drawn again
whenever its inputs or matplotlib's settings change. See [What gets cached](notebook_caching_api.md#what-gets-cached).

`no-cache` also gives a random draw a fresh value each run; see
[Randomness](known-limitations.md#randomness).

`no-cache` acts only on the runs that carry it and deletes nothing. If the
statement was cached before you added it, removing the directive brings that
stored value back, which is intended: the statement is cached again, and a
value already stored is used. To replace the stored value, run the statement
once with `# @cash:ttl=0`, which treats it as expired and computes it afresh,
or clear the notebook's entries with
[`cash clear --function notebook`](cli.md#cash-clear-path-all).

### `# @cash:ttl=N`

The stored result expires `N` seconds after it was written; the next run
computes it again. `N` is a whole number of seconds with no unit; `ttl=0` means
it is always expired. It overrides the default from `%cash_on ttl=N`.

A value cash cannot read (`ttl=5m`, `ttl=-30`, `ttl=`) is ignored with an
[`ANNOT-TTL-INVALID`](warnings.md#annot-ttl-invalid) warning, and the statement
keeps its normal caching. Write `# @cash:ttl=300` for five minutes.

### `# @cash:allow-random`

Silences the `RANDOM-UNSEEDED` and `RANDOM-REPLAYED` warnings for the statement.
The value is still cached and replayed. To get a new draw every run, use
`no-cache`. See [Randomness](known-limitations.md#randomness).

### `# @cash:assume-safe`

<!-- claim: cash/analysis/cacheability_decision.py:cacheability_verdict @354d50b1, cash/analysis/annotations.py:leading_cell_annotation @0d279828 -->
cash runs a statement with a side effect every time, and it judges effects by
name: it cannot tell a POST that creates an order from a POST that runs a search.
`assume-safe` tells it the effect is harmless to skip, so the statement is cached
and a hit returns the stored answer without sending the request:

<!-- test:skip reason="illustrative: needs a live endpoint" -->
```python { .nb-cell }
hits = session.post(SEARCH_URL, json=query).json()   # @cash:assume-safe
```

<!-- claim: cash/notebook/statement/processor.py:StatementProcessor._refuse_process_registries @b6065ef9 -->
It also waives a change to a setting the process keeps outside any variable
(`np.seterr`, `atexit.register`, `plt.style.use`,
`sys.setrecursionlimit`), which otherwise makes the statement run every
time: a hit, or a restarted kernel, leaves the setting unmade, so use it only
when that does not matter. A statement that sets a logger's level still runs
every time, since it changes the logger, an object cash cannot store, and so
does an environment write. In a `@cash.cache` function the comment waives a
change to a process setting made on its line, or anywhere in the function
when it is on the `def` line
([which settings](how-it-works/decorator-path.md#side-effects)). It waives effects only: a statement that reads the
clock or calls `input()` still runs every time, and so does one that
changes in place an object cash cannot store. It applies to its own
statement, even at the top of a cell. Add `# @cash:ttl=N` when the answer
can go stale.

<!-- claim: cash/analysis/cacheability_decision.py:_unanalysed_callee_reason @8331ae1d, cash/notebook/lineage_formula.py:unkeyed_code @0ee90712 -->
It also caches a statement that calls a function of yours cash could not
analyse ([`NOTEBOOK-ANALYSIS-FAILED`](warnings.md#notebook-analysis-failed)).
Without the analysis cash does not know whether the function reads the clock
or makes a fresh id, so the statement runs every time; the comment on the
statement, or on the function's `def` line, accepts whatever it reads. The
function's code and the code it calls stay in the key, so an edit still runs
the statement again, and so does a changed environment variable the function
read. One case stays uncached with the comment too: a function of a module
that has no `.py` file, or that the module built from text its file does not
hold. cash cannot tell when such code changes, and the comment cannot cover
code cash cannot see.

<!-- claim: cash/analysis/annotations.py:get_statement_annotations @7fbe4d48, cash/analysis/annotations.py:is_assume_safe_block @e4c86526 -->
In a cell, use this comment rather than `with cash.assume_safe():`, the form
made for `@cash.cache` functions. A `with` block runs as one statement, so
wrapping lines in it caches them as one unit instead of one by one. It then
waives the whole block, as the comment would anywhere inside it.

### `# @cash:no-cache-calls` { #call-level-caching-default-and-cashno-cache-calls }

<!-- claim: cash/notebook/call_unit.py:CallUnit._entry_for @8af6be51 -->
cash also caches the expensive **calls inside** a statement, by default and with
no directive. That is what keeps work cached where the statement itself cannot
be: in `results.append(compute(x))` the append runs every time, but `compute(x)`
is served from the cache. `no-cache-calls` turns this off for a statement, a
block (on its header) or a cell (at its top).

A call is cached when it does not read the statement's own target:

| Statement | Cached call |
|---|---|
| `s += compute(x)` | `compute(x)` |
| `out.append(compute(x))` | `compute(x)` |
| `rows.append(dict(t=t, v=compute(t)))` | `compute(t)` |
| `total = load(p).sum()` | `load(p)` |
| `s = merge(s, x)` | none: the call reads `s` |
| `df.sort_values(inplace=True)` | none: the change is the work |

A call's key is the function and the values it receives, so a reordered loop or
the same call in another cell is served too. Inside a comprehension each element
is part of the key. Builtins, classes and method calls (`model.predict(x)`) are
not cached this way. Each call site gets a `sub-call` line under its statement,
and the badge lists the functions under `intercepted calls:`, tagged
`[intercepted]`:

```text title="Output"
    sub-call compute(x): 2/3 hit
  intercepted calls:
    compute() [intercepted]: counted in the sub-call lines above (0.402s)
```

<!-- claim: cash/notebook/call_unit.py:_time_to_probe @62963b23 -->
A call made many times in one statement, as in a comprehension, is watched as
it goes. Once its first calls show that caching it costs far more than the
call itself, or that none of its results is kept (each runs under
`call_cost_floor_seconds`), the rest of that statement's calls run plain.
Past 50 calls the verdict is checked again on the next few calls, which are
still served from the cache and stored in it.

The statement around a cached call is then stored only for its own work; see
[a statement around a cached call](cost-model.md#a-statement-around-a-cached-call).

<!-- claim: cash/notebook/statement/call_routing.py:CallRouting.current_call_ttl @2d43c3de, cash/notebook/statement/call_routing.py:CallRouting.current_call_persist @acb22cc8 -->
The statement's `ttl=`, `persist` and `assume-safe` apply to the calls inside it,
and `no-cache` switches them off.

<!-- claim: cash/notebook/call_entries.py:CallEntries.storable @2adf0997, cash/notebook/call_entries.py:reached_objects @76728b32, cash/notebook/shared_objects.py:view_bases @051bf79b -->
A hit hands back a copy of the stored result. So a call is not cached, and
runs every time, when its result has to be the very object it is:

- it is, or holds, one of its arguments or an object inside one
  (`return d`, `return {"model": model}`);
- it is, or holds, a global the function reaches (`return MODELS[1]`,
  `return {'model': MODEL}`, a lazily built `global _DATA`), a class
  attribute (`return Config.items`), a bound method of a global
  (`return LOG.append`), or a NumPy view of any of these
  (`return arr[i:i+3]`, `return np.split(arr, 2)`);
- something else holds it and cash cannot tell what (a library object, a
  cache of the function's own);
- it is a matplotlib figure or axes, an open file or a generator, a
  function that keeps a count or a log in its closure, or a
  `functools.cache` memo.

With a copy, writes through the result would no longer reach the original.

<!-- claim: cash/notebook/call_unit.py:CallUnit._run_miss @d6093a97, cash/notebook/call_unit.py:_globals_hold_an_argument @6dc97f29 -->
!!! warning "A cached call skips effects cash cannot see"
    cash does not serve a call from the cache when it sees the function change
    an argument, rebind a variable of its closure, draw random numbers, write
    a file or change a process setting (a logger's level, `np.seterr`), and
    it restores a change the function makes to a global or to a
    list, dict or set its closure holds; a call that leaves one of its
    arguments in such a global (`KEPT.append(x)`) is not served either, since
    the restored copy would not hold the argument itself. Any other effect is
    skipped on a hit. Use
    `no-cache-calls` on the statement, or mark the function [`@stateful`](tutorials/feature-guides/controlling-cache-behavior.md#stateful-helpers),
    when you are not sure.

## Common mistakes

<!-- test:skip reason="illustrative: each directive here is misplaced or misspelled" -->
```python { .nb-cell }
# ignored: @cash: must be lower case
# @Cash:persist
model = train()

# @cash:persist

# ignored: a blank line breaks the link
model = train()

model = train()
# @cash:persist
# ^ applies to the statement below, not the one above

# typo: warns ANNOT-UNKNOWN-DIRECTIVE, then ignored
# @cash:perist
model = train()
```

## Related

- [Controlling caching](tutorials/feature-guides/controlling-cache-behavior.md):
  when to reach for each directive, with worked cells.
- [Magic commands](magics.md): the notebook-wide switches, such as
  `%cash_on ttl=N` and `%cash_persist`.
- [Warnings](warnings.md#annot-codes): what `ANNOT-TTL-INVALID` and
  `ANNOT-UNKNOWN-DIRECTIVE` mean.
- [Writing cache-safe cells](known-limitations.md): what cash cannot see in
  a cell, and the directive that covers it.

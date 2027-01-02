# Knowing when *not* to cache

!!! info "Applies to: both paths"
    Anyone who wants to know why cash warned about a function or refused to cache a statement.

Some results should not simply be replayed: the code changed a value in place,
or it did something besides computing a value, such as writing a file or
sending a request. The two engines handle this differently.

=== "Decorator"

    The decorator caches and warns. A function that writes a file or sends a
    request is cached like any other, with an
    [`IMPURE-SIDE-EFFECTS`](../warnings.md#impure-side-effects) warning, and a
    hit skips the effect. Network reads get a
    [`KEY-NETWORK-READ`](../warnings.md#key-network-read) advisory that `ttl=`
    silences. A body that picks code from a run-time value (`eval`, `exec`,
    `getattr(obj, name)()`, `importlib.import_module`) runs uncached with
    [`KEY-UNTRACKABLE-DEP`](../warnings.md#key-untrackable-dep), except a
    lookup by name, which is cached on a checked record of
    the code it ran. [How `@cash.cache`
    decides](decorator-path.md#side-effects) has the details, and the
    [decorator guide](../decorator.md#side-effects) covers `assume_safe`.

=== "Notebook"

    The notebook refuses. A statement that changes a variable it does not
    produce, or that writes files, sends requests, reads the clock or asks for
    input, is not cached: it runs every time, and the badge says why. The rest
    of this page explains how cash decides. The full list of what is cached,
    refused or keyed is in the [notebook guide](../notebook_caching_api.md#what-gets-cached).

Unseeded randomness is the exception on both paths: it is cached, and a cached
draw keeps its first value.

## In a notebook

### Try it: will this statement be cached?

Click a statement to see the verdict and the reason. The dot next to each one
gives the verdict:
<span class="cash-cc-dot ok" style="display:inline-block"></span> cached,
<span class="cash-cc-dot warn" style="display:inline-block"></span> cached
with a warning,
<span class="cash-cc-dot no" style="display:inline-block"></span> not cached.
The sections below explain each rule.

<div class="cash-cacheability-checker" markdown="0">
  <table>
    <thead><tr><th>Statement</th><th>Verdict</th></tr></thead>
    <tbody>
      <tr><td><code>df = pd.read_csv('data.csv')</code></td><td>Cached — the file is tracked</td></tr>
      <tr><td><code>result = df.groupby('k').sum()</code></td><td>Cached — nothing is changed in place</td></tr>
      <tr><td><code>total += 1</code></td><td>Cached — the change is the statement's own output</td></tr>
      <tr><td><code>data.append(4)</code></td><td>Not cached — changes a variable it does not produce</td></tr>
      <tr><td><code>del lookup['stale']</code></td><td>Not cached — a deletion with no output</td></tr>
      <tr><td><code>x = np.random.randn(100)</code></td><td>Cached + warning — unseeded</td></tr>
      <tr><td><code>model.fit(X, y)</code></td><td>Cached — with the variables that hold the model</td></tr>
      <tr><td><code>df.to_parquet('out.pq')</code></td><td>Not cached — writes a file</td></tr>
      <tr><td><code>r = requests.post(url, json=payload)</code></td><td>Not cached — sends a request</td></tr>
      <tr><td><code>r = session.post(url, json=payload)</code></td><td>Not cached — the same request through a client object</td></tr>
      <tr><td><code>r = requests.get(url)</code></td><td>Cached — a read</td></tr>
      <tr><td><code>tenant = os.getenv('TENANT')</code></td><td>Cached — the value is part of the key</td></tr>
    </tbody>
  </table>
</div>

### The mutation problem

A stored value is a snapshot. If a statement changes a value in place, the
snapshot and the live object drift apart:

<!-- test:skip reason="illustrative pseudo-code (Cell 1/Cell 2 separators)" -->
```python
# Cell 1
data = [1, 2, 3]      # stored: [1, 2, 3]

# Cell 2
data.append(4)        # data is now [1, 2, 3, 4]; the stored copy is not
```

<!-- claim: cash/analysis/mutations.py:MutationVisitor @d40e7655, cash/analysis/mutations.py:MUTATING_METHODS @d047b7a6 broad="the table lists every pattern the visitor detects" -->
What decides the verdict is whether the statement also *produces* the variable
it changed. If it does, the change is a new version of that variable: it is
stored, its lineage advances, and the statement caches. If it changes some
other variable, there is nothing to store the new version under, so the
statement is not cached.

| Pattern | Example | Verdict |
|---------|---------|---------|
| Augmented assignment | `total += 1` | Cached: `total` is the statement's output |
| Item or attribute store | `d['k'] = v`, `obj.attr = v` | Cached: `d` or `obj` is the output |
| pandas in place | `df.dropna(inplace=True)` | Cached: `df` is the output |
| Known mutating method | `data.append(4)`, `d.update(o)`, `lst.pop()` | Not cached, unless cash can write the new state back ([below](#method-calls)) |
| Other method call that changed its object | `bus.on(fn)` | Not cached, unless cash can write the new state back ([below](#method-calls)) |
| Estimator fit | `model.fit(X, y)` | Cached: `model` is the output, with the variables that hold it |
| `del` of an item or attribute | `del d['k']`, `del p.x` | Not cached, unless cash can write the new state back ([below](#method-calls)) |
| numpy `out=` | `np.add(a, 1, out=a)` | Not cached, unless cash can write the new state back ([below](#method-calls)) |

<!-- claim: cash/analysis/mutations.py:selfref_inplace_write_vars @c8102f53 -->
A variable that comes into the cell from above and is changed in place is
first put back to its value at the start of the cell when you re-run the cell,
so the change is not applied twice. The statement is then served from the
cache under the rules below. See
[mutating an object created in an earlier cell](../known-limitations.md#mutating-an-object-created-in-an-earlier-cell).

#### Method calls

<!-- claim: cash/analysis/mutation_effects.py:classify_receivers @f428906a, cash/analysis/argument_writers.py:_ARGUMENT_WRITERS @bdf661c3, cash/notebook/upstream/reexecution_planner.py:_handed_to_an_undecided_call @cb2f46bf, cash/analysis/mutations.py:KNOWN_PURE_METHODS @abbc2ea0, cash/analysis/mutations.py:chain_is_pure @404cc05d, cash/analysis/mutations.py:_TopLevelCallCollector._bare_call @6775632d, cash/analysis/mutation_effects.py:captured_call_receivers @1dbabbf4, cash/analysis/namespace_effects.py:call_arguments @81bdad6f -->
A method call has no assignment target, so cash classifies its object:

- **Not a change.** A call on a module (`np.mean(x)`, `time.sleep(1)`), a call
  that only writes a file from the object (`df.to_csv(path)`), and methods on
  the known-pure list (`head`, `describe`, `mean`, `groupby`, `plot`, ...).
  A chain that passes through a pure method is pure, because what follows acts
  on the new object: `df[mask].groupby("hour").size()` leaves `df` alone, and
  so does polars' `raw.group_by("host").len().sort("host")`. A `sort` whose
  result is used (`out = raw.sort("ts")`, `raw.sort("ts").head()`) is the kind
  that returns a new object, not `list.sort`. A
  module setting such as `plt.style.use(...)` or `pd.set_option(...)` counts
  as changing the module, so it is replayed after a restart. One that also
  changes a setting the process keeps outside any variable, as
  `plt.style.use(...)` changes matplotlib's `rcParams` and `np.seterr(...)`
  NumPy's error handling, is never stored either: it runs every time
  ([what gets cached](../notebook_caching_api.md#what-gets-cached)). A `set_*` call
  that changes the variable it is handed (`nx.set_node_attributes(G, ...)`)
  changes that variable, not the module.
- **Always a change.** Any call on a live matplotlib `Figure` or `Axes`, or
  passing one to a call (`df.plot(ax=ax)`, `draw(axes[0], df)`), draws on it.
  A call that fits an estimator (`fit`, `fit_transform`, `fit_predict`, ...)
  changes the estimator, even in `X = vec.fit_transform(texts)`. These
  statements run every time.
- **Observed.** Anything else is fingerprinted before and after the call. A
  DataFrame, an array, or a collection of more than 200 items or holding one
  is not fingerprinted on every statement, so it cannot be proved unchanged
  and counts as changed. Each variable passed by name to a
  bare call (`im.add_qc(df)`) is fingerprinted in full the same way, and so is
  a variable handed to a library function documented to change it, whether
  or not its result is kept and also through a `functools.partial`
  (`x = heapq.heappop(heap)`): `heapq`'s `heappush`, `heappop`, `heapify`,
  `heapreplace` and `heappushpop`, `bisect.insort`, `random.shuffle`,
  NumPy's `copyto`, `put`, `putmask`, `place`, `fill_diagonal` and
  `np.random.shuffle`, and a container's method called through its class
  (`list.sort(xs)`). Before such a statement has run, a cell below it run
  alone runs it first, as Run All does, and the same for a bare call cash
  cannot prove only reads what it is handed
  (`struct.pack_into(">I", buf, 0, 7)`). So is
  the object of a call whose result is kept (`history = net.fit(X)`) the first
  time the statement runs, unless cash knows its methods: a builtin container,
  a frame, an array or a random generator. A method a builtin container does
  not have is called on what it holds (`r = rs[0].up()`), and the container is
  fingerprinted then. One that cannot be fingerprinted
  counts as changed. A variable handed to a function of your own (one defined
  in the notebook or in a module of your project), or to a method of a class of
  your own, is fingerprinted wherever the call is: `summary =
  add_features(df)`, `out = m.go(df)`, `r = work(s.d)` (the whole of `s`),
  `rs = [work(d) for d in ds]` (all of `ds`), and so are the items a
  comprehension or `map` calls a method on (`[r.update(tax=1) for r in
  records]`, `map(lambda r: r.update(tax=1), records)`: all of `records`), what
  a comprehension or a lambda hands to a library function
  (`[heapq.heappush(h, x) for x in xs]`: `h`), and a global that a function of
  your own, or a method of one of your classes, hands to one (`def push(x):
  heapq.heappush(H, x)`: `H`). So is a variable whose attribute is read
  through a getter of your own, a `property` or a `functools.cached_property`
  (`s = {lazy.total}`: `lazy`), as reading it runs your code on the object,
  and a `cached_property` stores its answer there. An object that
  cannot be fingerprinted, such as a database connection or one holding a
  lock, is taken as only read by a call whose result is kept (`rows =
  fetch(conn)`, `r = f([conn])`), or every statement over a connection would
  run every time. It counts as changed when the statement keeps nothing
  (`bump(state)`, `list(map(lambda s: s.inc(), [state]))`), and when a lambda
  or a comprehension in the statement calls a method on it or on its items,
  whether or not the result is kept (`rows = [c.fetch() for c in conns]`,
  `r = list(map(lambda c: c.read(), handles))`): such a statement runs every
  time. A
  statement whose record says it changed nothing is fingerprinted again when it
  runs on inputs not seen before in the session. There one that cannot be
  fingerprinted, such as a database connection, does not count as changed. A
  library function whose result is kept (`m = np.mean(arr)`) is not watched,
  unless the call asks it to write into what it is handed: an `out=`,
  `inplace=` or `overwrite_*=` argument that is not `False` or `None`
  (`m = np.median(a, overwrite_input=True)` sorts `a` in place).
  When the statement is nothing but that call (`y = f(x)`), its fingerprints
  and the cached call's own check of its arguments share one full read of
  each argument before the call and one after it, and a DataFrame that
  provably has not changed since it was last read is not read again.

A decorator is classified as the call it is. `@reg.add("x")`,
`@show.register(Kind)` or `@app.route("/x")` above a `def` or `class` calls a
method on `reg`, `show` or `app`, and that object is decided like the object
of the call written out; a function used as a decorator (`@register`) is a
function the statement calls. A method called on a plain function, such as
`register` on a `functools.singledispatch` function, always counts as changing
it: what it registers is kept inside the function, where a fingerprint does
not show it. `@cache.cache` on a `Cash()` of your own is not a change.

A changed object gets a new lineage from the statement, so everything
downstream of it misses. Restoring it by binding the name to a copy would
leave every other reference to the object with the unchanged original, so
the statement is cached only when cash can write the stored state back into
the object itself:

<!-- claim: cash/rewrite_in_place.py:refusal @abbcccec, cash/rewrite_in_place.py:shape_change @9ecf321f, cash/notebook/statement/mutation_routing.py:MutationRouting._store_in_place @b4f1f1e6 -->
- **Stored with the object's new state.** A NumPy array (not of objects), a
  pandas DataFrame or Series that keeps its index, columns and dtypes (a
  Series of a NumPy dtype, not pandas' `str` or another extension dtype), or
  a list, dict or set of numbers, strings and the like.
  `W, H = fit_nmf(X, k)` with `fit_nmf` writing into `X` is stored with `X`
  as the call left it. A hit hands back `W` and `H` and writes that state
  into the object `X` is bound to now, which keeps its identity: another name
  for it, or a view of the array, sees the change, as after a plain run. The
  hit happens only when `X` holds what it held when the entry was stored
  (that is part of the key) and has the same shape.
- **Not cached, runs every time.** Any other object (an object of your
  class, a fitted model, a list of lists, an array of objects), a frame the
  statement gave a new column or a new index, an object a container or
  another stored variable holds, and an array that shares memory with
  another variable stored with it.

<!-- claim: cash/value_hash.py:CHANGE_CHECK_BUDGET_S == 0.5, cash/value_hash.py:CHANGE_CHECK_RUN_ON == 2.0, cash/value_hash.py:CHANGE_CHECK_STRETCH == 3.0, cash/value_hash.py:_Check.ask @acbf75d6, cash/notebook/statement/input_change.py:_budget_cut @caef3c88 -->
A check of a value outside the fingerprints above (its content hash after it
is bound or restored, before and after a statement that may change it) gets
half a second. A value that takes longer to read, such as a big openpyxl
workbook, counts as too costly to read: it is not read again, and every
statement that may change it counts as changing it. When cash knows what the
value pickled to (from its last full read, or from the entry it was
restored from), a check past half a second that is on course to finish
within a second runs on, for up to a second and a half, so a networkx graph
that hashes in 0.4 s is read in full on a busy machine too. A statement that
misses because of such a check names it: `input changed: G (G's check for a
change in place gave up after 0.5s, too costly to read, so it counts as
changed)`.

Inside a loop or `if`/`try` body, the loop or branch as a whole owns the
changes its body makes, and an `if` or `while` owns what its condition
changes whichever branch runs (`if opts.pop("debug", False):`). Drawing on
a `Figure`/`Axes` and fitting an estimator still run every time there.

An accumulator loop (`out = []`, then `for e in it: out.append(slow(e))`) does
not cache as a statement, but the expensive call inside it does, so a re-run
reuses every element already computed. `out = [slow(e) for e in it]` assigns
its result and caches as a whole.

A bare `model.fit(X, y)` is cached like an assignment of the fitted model; see
[Fitting models](../notebook_caching_api.md#fitting-models).

### Side effects

<!-- claim: cash/effects.py:METHOD_VERBS @343aee1e, cash/effects.py:is_open_write_mode @fa37e14b, cash/effects.py:MODULE_CALLS @635ceceb -->
cash spots side effects from the statement's source, without running it. So:

- A call counts under whatever name it was imported: `run(cmd)` after
  `from subprocess import run`, `sp.check_output(cmd)` after `import
  subprocess as sp`, `post(url)` after `from requests import post`.
  `urlopen(Request(url, data=..., method="POST"))` is judged by the request
  written in it.
- `open(p, "w")` counts, but `open(p, mode)` does not, because the mode is
  only known at run time (a write it makes is seen as it runs, below).
- Write methods are matched by name on any object: `obj.save(x)` counts even
  on an object cash knows nothing about, while `obj.write_thing(x)` does not.
  `rename` and `replace` are left off the list, because `str.replace` would
  match them. Writers that write from native code are on it too, as no
  `open()` shows them: polars `write_parquet` / `write_csv` / `sink_*`,
  pyarrow `write_table`, `np.savetxt`, `to_netcdf`, `save_model`.
- Reads are not side effects: `requests.get(url)`, `open(p)` for reading and a
  literal `SELECT` query cache normally. Writing to the console
  (`sys.stdout.write`) counts as a `print`, not a file.
- A call to a function of yours whose body writes a file counts as a write
  (`save(fig, "chart.png")`), whether it is defined in the notebook or in a
  module of your project (`helpers.save(fig, "chart.png")`), and so does one
  that writes through another of your functions, one handed to a call
  (`map(save, figs)`, `s.apply(save)`), and one that appends (`open(p, "a")`,
  an experiment log): a log started afresh above and read back below would
  lose the rows a hit skips. Put `# @cash:assume-safe` on the statement when
  the write may be skipped, or on the write in your function to cover every
  caller (a call counter, a debug log). A function of an installed
  package is not looked into, and neither is a method called on an object
  (`report.build()`): put `# @cash:no-cache` on such a statement.

<!-- claim: cash/notebook/statement/processor.py:StatementProcessor._kept_writes_reason @b133b2f3, cash/notebook/write_observer.py:kept_writes @c1f82a30 -->
- In your function, deleting, moving or creating a file or folder by name
  counts too (`p.touch()`, `p.unlink()`, `os.remove(p)`, `shutil.move(a, b)`,
  `os.makedirs(d)`). A write on a handle passed in (`f.write(...)`) does not,
  since it may be a buffer in memory.
- A statement seen writing a file as it ran is not stored either, whichever
  library wrote it (`np.savetxt`, `np.savez`, `joblib.dump`,
  `gzip.open(p, "wt")`, `os.open`), and neither is a cached call inside it,
  so it runs every time. That covers a folder moved into place
  (`tmp.rename(dest)`) and an append your own code makes
  (`open(p, mode)` or `os.open(p, os.O_WRONLY | os.O_APPEND)` in a helper); an append made inside a library (a log
  handler) is left to the check of the source above, and so is a file
  removed again before the statement finished (a temporary file). A waiver
  on the write's way keeps it cacheable: `# @cash:assume-safe` on the line
  that writes or on a line calling the writer (or on its `def`),
  `with cash.assume_safe():` around either, or `@pure` on the function that
  writes. A waiver on another line, or `@pure` on a function that only made
  an argument, does not.
<!-- claim: cash/notebook/write_observer.py:_note_effect @dd83f9b8, cash/notebook/write_observer.py:_on_http_send @450d3f8f -->
- A statement seen starting a program, or sending a request that is not a
  `GET`, `HEAD` or `OPTIONS`, is not stored either, when your own code did
  it: a cell or a function of yours calling `subprocess`, `os.system`,
  `requests`, `urllib3` or `urllib`, however the call is reached
  (`getattr(sp, "run")(cmd)`, `session.request("POST", url)`,
  `urlopen(req)` with a request built in another cell). A program or a
  request a library makes for its own use (`platform.processor()` asking
  `uname`, a client refreshing its token) is not counted, and neither is a
  client that does not send through Python's `http.client` (`httpx`,
  `aiohttp`). The same waivers apply as for a write.
- A statement that starts worker processes or threads, itself or in a
  function of yours it calls (`ProcessPoolExecutor`, `multiprocessing.Pool`,
  `joblib.Parallel`, `ThreadPool`, `threading.Thread`), is not stored either:
  what the work sent there writes is not seen, so it runs every time.
  `ThreadPoolExecutor` runs its tasks where they are seen, and
  `# @cash:assume-safe` on the statement, or on the line that starts the
  workers, caches it anyway.

<!-- claim: cash/analysis/code_analyzer.py:_forbidden_call @57270636, cash/notebook/lineage_formula.py:statement_environment_component @5a647f0c -->
A statement that reads the clock (`time.time()`, `time.perf_counter_ns()`,
`datetime.now()`), makes a
fresh id (`uuid.uuid4()`), reads random bytes from the system (`os.urandom()`,
`secrets.token_hex()`) or asks for input (`input()`, `getpass.getpass()`)
runs every time too. A statement that reads an environment variable by name
(`os.getenv("TENANT")`) or the working directory (`os.getcwd()`,
`Path.cwd()`, or a relative path made absolute with `os.path.abspath(p)` or
`Path(p).resolve()`) is cached, with a digest of the value in its key. So is a read inside a function of your own the statement calls,
in a cell or in a local module, however deep; a read inside an installed
package is not seen.

When a side effect is harmless to skip, put `# @cash:assume-safe` on the
statement: it is cached, and a hit skips the call. It waives side effects
only; a change in place, the clock and `input()` still make the statement run.

<!-- claim: cash/analysis/file_effects.py:statement_write_repeatability @fb314da9 -->
A statement that wrote a file is re-run when a later statement reads that file
and it is out of date. cash tells repeatable writes (`to_parquet`, `savefig`,
which replace the file) from appending ones (`open(p, "a")`,
`to_csv(p, mode="a")`), so rebuilding does not duplicate rows in an
append-mode log.

### A memoised helper

<!-- claim: cash/notebook/helper_memos.py:put_back @fded59a4 -->
A `@functools.cache` helper keeps the answers a statement's run made it
compute, and a later call of the helper finds them without running its
body. So a statement that filled such a memo is stored with the key and
answer pairs it put in, pickled in one graph with its outputs, and a hit
puts them back into the live memo at the statement's place: the memo then
holds what the run left, and an output that was one of its answers is the
very object the memo holds. The hit happens only while the memo holds what
it held when the run began and lacks every key the run computed, or,
for a helper that provably computes from its arguments alone, holds them
as a run would find them. The full
rules, and what still runs every time, are in
[Known limitations](../known-limitations.md#a-helper-memoised-with-functoolscache).

### Unseeded randomness

<!-- claim: cash/tracking/randomness/detect.py:RANDOM_FUNCTIONS @5801a3eb, cash/tracking/randomness/detect.py:RandomnessDetector.is_seeded @9ff99734 -->
cash spots draws from `random`, `numpy.random`, `torch` and
`tensorflow.random`. An unseeded draw is cached with a
[`RANDOM-UNSEEDED`](../warnings.md#random-unseeded) warning, and the first
value is kept on every re-run. Once a module is seeded with `seed()`, its later
draws are reproducible and do not warn. A generator object
(`rng = np.random.default_rng()`) counts as seeded only if it was built with a
seed; seeding `np.random` says nothing about it.

<!-- claim: cash/tracking/randomness/state.py:capture_rng_state @cdfa39c0 -->
A draw too cheap to cache is held too when it comes from the `random`,
`numpy.random` or `torch` module stream: before a re-run, cash rewinds those
streams to where the cell started, so the draw repeats. cash does not rewind a
generator held in a variable, so a cheap draw from an unseeded `rng` changes on
every run.

<!-- claim: cash/notebook/statement/randomness.py:StatementRandomness.warn_unseeded @3c947b08 -->
`# @cash:allow-random` silences the warning and changes nothing else.
`# @cash:no-cache` on the statement draws fresh on every run, with no warning.
The badge marks the row `seed`, `random` (a seeded draw) or `unseeded`. A cached fit of an estimator with
`random_state=None` warns the same way.

### Values that cannot survive a round trip

<!-- claim: cash/notebook/statement/derivation_edges.py:is_uncacheable_alias @03635f4a, cash/analysis/cacheability_decision.py:identity_coupled_reason @77bfb1cc, cash/notebook/borrowed_memory.py:borrowed_memory_names @ce6d2942 -->
Three kinds of value are refused after the statement runs, because restoring
a copy would break them: a view of another variable (a numpy slice, a pandas
`groupby` object), which would come back detached from its base; a frame or
array that keeps its data in another variable's memory without a copy
(`x = df["a"].to_numpy()`, `s = pl.Series(arr)`), which would miss a later
write to that variable; and a matplotlib `Figure`/`Axes`, which would come
back detached from pyplot. Such a statement runs every time, which costs
little: making a view is fast. A
numpy view counts wherever it sits, also inside a list, tuple or dict
(`parts = np.split(a, 2)`), and its base counts as another variable's whenever
something besides the view holds it: a name, a dict (`w = data['x'][2:5]`), an
attribute or another view. A view of an array only it holds
(`np.arange(10).reshape(2, 5)`) is cached. So is an object that keeps, deeper
inside it, a view of a variable's data (a fitted `KNeighborsRegressor` keeps
`y.to_numpy()`): cash records which variable the view belongs to and builds it
on that variable's data again when it restores the object.

## Related

- [Notebook guide](../notebook_caching_api.md#what-gets-cached): the full table
  of what is cached and what runs every time.
- [Controlling caching](../tutorials/feature-guides/controlling-cache-behavior.md):
  directives that change the verdict for one statement.
- [`@cash.cache` guide](../decorator.md#side-effects): side effects and
  `assume_safe` on the decorator.
- [Writing cache-safe cells](../known-limitations.md): patterns cash cannot
  see.

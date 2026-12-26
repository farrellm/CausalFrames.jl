# CausalFrames.jl — Design

CausalFrames represents time-series tables: tabular data with a non-decreasing
`time` column. Data is described *lazily* as a pipeline and evaluated by
streaming chunks from operator to operator. A time window (`Context`) plus a
pipeline gives a `CausalFrame` via `load` (the only operation that holds the
whole window in memory), an iterator of frames via `stream`, or nothing via
`scan`, which runs the pipeline for its side effects.

```julia
using CausalFrames, Dates

p = readcsv("ticks.csv";
        types = Dict(:time => DateTime, :bid => Float64, :ask => Float64)) |>
    filterrows(r -> r.bid > 0) |>
    addcolumns(r -> (; mid = (r.bid + r.ask) / 2))

frame = load(Context(DateTime(2026, 1, 1), DateTime(2026, 2, 1)), p)
```

## Core types

### `Context{T}`

A time window with fields `start::T` and `stop::T`, `start <= stop` enforced
at construction. `T` is anything ordered (`isless`): `DateTime`, `Date`, `Int`
ticks, `Float64` seconds, ….

### `CausalFrame{T}`

A materialized table, **opaque**: it is one or more time-disjoint DataFrame
chunks (the chunks a pipeline streamed, wrapped without copying), and users
never touch them directly.

Invariants, checked at construction:

- every chunk has a `:time` column with element type `<: T`;
- all chunks share their column names (element types may differ;
  `DataFrame(cf)` promotes on concatenation);
- time is non-decreasing within and across chunks;
- a float time is never `NaN`, and never `-0.0` (see "Float times");
- all times lie in the **closed** interval `[start, stop]` (see "Interval
  semantics").

The public constructors validate all of this, including an O(n) sortedness
scan, because they accept arbitrary DataFrames. `load` and `stream` use an
internal trusted constructor (the `Trusted` token) instead: the chunk protocol
already guarantees the invariants (sources validate their input, transforms
preserve order), so they keep only O(1)-per-chunk guards — cross-chunk order and
window bounds — which still catch a misbehaving hand-rolled source. Any other
construction site must use the validating path.

#### Float times

`isless` orders `NaN` after every number, `Inf` included, so `issorted` passes a
column ending in `NaN`, while every `<`, `<=` and `>=` downstream reads it as
unordered: a window bound skipped the whole chunk, and a clip read it as a time
past the window and ended the source (issue #162). A float time is therefore
refused wherever times enter the package: the file sources' shared clip
(`clipchunk!` and the `sort` path's `gatherchunk!`), `readtable` on both its
paths, `settime` (both variants) and the `CausalFrame` constructor, each an
`ArgumentError` naming the source. A `Context` bound cannot be `NaN` either,
since `start <= stop` fails. The check (`timefault`, one barrier for both
`NaN` and `-0.0`) costs no scan where the
column is already known non-decreasing, checked or vouched for (`checkorder =
false`): sorted `NaN`s trail, so the last value decides. A concrete non-float
column is never looked at. Transforms derive times only from these (`lag`
adds an offset `widenstart` has checked), so they need no check of their own;
a hand-rolled source is trusted, and `checkchunk` still rejects a `NaN` first
or last time, since every comparison with it fails.

Nor is a stored float time `-0.0`. `==` makes it `+0.0`'s equal, and the cycle
logic (`sortcycles`, `foldcycles!`) groups times by `==`, while `isless` orders it
first, and the clips, order checks and binary searches use `isless`. The
mismatch let `sortcycles` emit an unsorted column, and a shared
`summarizecycles` run merge a `-0.0` and a `+0.0` row into one at `-0.0`, which
the later reader's clip then dropped (issue #163). Rather than move every `==`
on times to `isequal` (which would make the two zeros different times, and
leave the next `==` to reintroduce the bug), the same entry points rewrite
`-0.0` as `+0.0`, and `Context` its bounds, so `==`, `isequal` and `isless`
agree on every stored time. A column whose zeros interleave out of `isless`
order is in order once rewritten, and is accepted. The rewrite is into a copy
(and, in the `CausalFrame` constructor, a private index), so neither a caller's
vector nor its DataFrame is ever written, and only a column holding a `-0.0`
pays for it; finding one (`timefault` again) is a binary search where the column is
known sorted, for the run its zeros of both signs form, then a scan of that run
alone: a vouched-for column (`checkorder = false`) may be sorted only as
numbers, its zeros interleaved. The conversion to the context's time type can
round a tiny negative time to `-0.0` (`-1e-60` in a `Float32` context), so the
sources, which convert after the check, rewrite a float column again when it
changes type (`storetimes`). Arithmetic
on stored times cannot make a `-0.0` (`x + y` is `-0.0` only when both are), so
transforms need no rewrite; a hand-rolled source emitting `-0.0` is not
corrected and must not.

Public access:

- the Tables.jl interface, as a **column-access** table. `Tables.columns`
  materializes a copy, and Tables.jl's row fallback iterates those columns.
  `Tables.schema(cf)` needs no row scan (names from the first chunk, eltypes
  promoted across chunks) and matches `DataFrame(cf)`. `Tables.partitions(cf)`
  yields one copied partition per chunk; an empty frame yields the zero-row
  frame `DataFrame(cf)` would;
- `DataFrame(cf)`, which concatenates the chunks into a copy;
- `context(cf)`, `nrow(cf)`, `names(cf)`.

### `CausalPipeline`

A lazy description of how to produce data: conceptually a function
`Context -> single-pass lazy iterator of DataFrame chunks`, time non-decreasing
within and across chunks and no chunk empty. Concretely it is a node of a DAG:
its run function (`(ctx, inputs) -> iterator`, stored type-erased so a
node's type never depends on its operator or nests its inputs' types: one
concrete `CausalPipeline` type, compiled once), the pipelines it
reads, the context it reads each one over, and two flags saying whether its
rows depend on where the context starts or stops. Evaluation plans the whole
DAG first, so one upstream read by several operators runs once for all of
them when that is exact (see "Shared runs"). The public constructor,
`CausalPipeline(run; startfree, stopfree, rescans)` with `run(ctx)`, builds a
source (`rescans`: every run reads it from its beginning, which matters only
when it is both `startfree` and `stopfree`, see "Planning");
nothing outside the package reaches a pipeline's inputs. Nothing runs until
the iterator is consumed, by one of:

- `load(ctx, p) -> CausalFrame`: drains the iterator into a frame wrapping the
  chunks without copying. An empty result gives a zero-row frame with only
  `:time`.
- `stream(ctx, p) -> iterator of CausalFrames`: one frame per chunk (see
  "Causality and streaming").
- `scan(ctx, p) -> nothing`: drains the iterator, discarding every chunk, to
  run a pipeline for its side effects (such as `writecsv`).
- `runchunks(ctx, p) -> iterator of DataFrames`: the iterator itself, for code
  building on the package: a source whose `run` serves another pipeline, or a
  loop draining one with progress. It is what the other three consume, so it
  makes none of their checks, copies nothing and doesn't look ahead. Its chunks
  may share columns with a source's table or another reader, so they must not
  be mutated. A pipeline's `run` field is private.

Each also has a curried form (`load(ctx)` returns a function of the pipeline),
so a chain can end in its own evaluation: `p |> transform(args) |> load(ctx)`.
The two-argument form is primary. `load` and `scan` share the O(1) guards in
`checkchunk`; `stream` applies the same guards as it places sub-context
boundaries.

## Operators

- **Sources** take ordinary arguments and return a `CausalPipeline`.
- **Transforms** are curried: `filterrows(pred)` returns a
  `CausalPipeline -> CausalPipeline` function, so `source |> transform(args)`
  chains. Each also has a pipeline-first form, `filterrows(p, pred)`, a thin
  wrapper over the curried one.

| Operator | Kind | Semantics |
|---|---|---|
| `emptyframe()` | source | no rows, only `:time` |
| `concatenate(ps...)` | source | the pipelines end to end, in time order, with identical columns (see "Concatenation") |
| `merge(ps...; batchsize)` | source | the pipelines interleaved by time, with the union of their columns (see "Merging") |
| `clock(interval; batchsize)` | source | rows at `start, start + interval, …` before `stop`, only `:time`, in chunks of `batchsize` |
| `readtable(table; columns, time, checkorder, sort, closed, skipmissing)` / `readtable(frame; closed, checkcontext)` | source | an in-memory table or frame (see "Tables as sources") |
| `readcsv(path; columns, types, time, rename, delim, sort, chunkbytes, closed, skipmissing)` | source | a CSV file, `String` columns unless typed, read in chunks of about `chunkbytes` bytes (see "Resolving the time column", "Missing times", "Sorting a file source") |
| `readparquet(path; columns, time, rename, sort, sortrows, closed, skipmissing, backend)` | source | a parquet file through DuckDB or Parquet2, skipping data outside the window (see "Parquet I/O") |
| `readjls(path; closed)` | source | a file written by `writejls` (see "JLS I/O") |
| `writecsv(path; queue, ...)` | transform | pass-through CSV sink (see "CSV output") |
| `writeparquet(path; queue, rowgroupsize, backend, ...)` | transform | pass-through parquet sink (see "Parquet I/O") |
| `writejls(path; queue)` | transform | pass-through `Serialization` sink (see "JLS I/O") |
| `filterrows(pred)` | transform | keep rows where `pred(row)` |
| `addcolumns(f)` | transform | append the `NamedTuple` `f(row)`, whose names must be new: never `time` (so the time invariant needs no re-validation), nor an existing column |
| `selectcolumns(selectors...)` / `dropcolumns(selectors...)` / `reordercolumns(selectors...)` | transform | keep, drop, or move to the front the matching columns (see "Column selectors") |
| `summarize(ss; key)` | transform | the whole window, emitted at `stop` |
| `summarizecycles(ss; key, keyset)` | transform | each cycle (run of rows sharing a time) |
| `intervalize(clock, ss; key, keyset, closelast)` | transform | each interval `[bₖ, bₖ₊₁)` between clock ticks, at `bₖ₊₁` (see "Interval summarization") |
| `summarizewindows(clock, lookback, ss; key, keyset)` | transform | `[τ - lookback, τ)` at each clock tick `τ` (see "Window summarization") |
| `addsummarycolumns(ss; key)` | transform | append the running summary after each row |
| `addrollingcolumns(windows, ss; key, from)` | transform | append summaries over named trailing windows (see "Rolling windows") |
| `asofjoin(right; key, tolerance, strict, leftprefix, rightprefix, righttime)` | transform | append the latest right row at or before each row (see "As-of join") |
| `lookupjoin(table; key, unmatched, leftprefix, rightprefix)` | transform | append the row with the same key from a table without time (see "Lookup join") |
| `lag(offset)` | transform | move every row `offset` later (see "Lead and lag") |
| `warmup(lookback, f)` | transform | run `f` over `[start - lookback, stop)` and drop the rows before `start` (see "Warm-up") |
| `settime(spec)` | transform | recompute `:time`; rows may only move later (see "Retiming") |
| `head(n)` | transform | the first `n` rows, then stop pulling (see "Truncation") |
| `lastrow(; key)` | transform | the last row per key, retimed to `stop` (see "Last row") |
| `sortcycles(by; rev)` | transform | stably sort the rows of each cycle (see "Sorting within a cycle") |
| `forwardfill(selectors...; key, tolerance)` / `fillmissing(specs...)` | transform | fill `missing` with the last value or a constant (see "Filling") |
| `applymodels(models; column, key, tolerance, strict, name, operation)` | transform | append predictions from the latest fitted model (see "Model fitting (MLJ)") |
| `addpredictions(clock, lookback, model, predictors, response; key, name, operation, verbosity)` | transform | refit on a trailing window at each tick and predict (see "Model fitting (MLJ)") |
| `modelreports(; column, name)` | transform | replace each fitted model with its report (see "Model fitting (MLJ)") |
| `sharing(force)` | transform | pass through, forcing the readers of the result to share one run (`true`) or each run their own (`false`); see "Shared runs" |

Row functions (`pred`, `f`) receive a row supporting `row.name` and
`row[:name]`, including `row.time`. Transforms iterate the concretely typed
rows of a column table behind a per-chunk function barrier — never
`DataFrameRow`s, whose column access is type-unstable — so a row function
compiles to direct field access, like a summarizer's `update!`.

Every transform taking `key` validates it the same way: at construction
(`keycolumns`), the key must be a name (`Symbol` or string) or a collection of
names, which must be distinct and may not include `:time`,
since a key of `:time` would overwrite the emitted time; on the first chunk
(`checkkeycolumns`), each key column must be present in the input. To key on
the time, copy it into a column of its own with `addcolumns`.
The other names and specs a constructor takes (summarizers, window and fill
names, model predictors) are checked at construction too: a name is a `Symbol`
or a string, and anything else is an `ArgumentError`, never turned into a name.

Names are lowercase, with no camelCase and no shadowing of Base functions
(`filter`, `empty`, `count`, `sum`, `join`).

## CSV output

`writecsv(path)` is a *transparent pass-through*: it writes each chunk as it
flows by and yields it downstream unchanged, so it can sit anywhere in a
chain, not only at the end. Combined with `scan` it persists a stream
without ever materializing the window.

Writing must not stall the pipeline on disk I/O, so it happens on a
background task (`Threads.@spawn`) fed by a bounded `Channel{DataFrame}` of
depth `queue` (default 1). The pipeline blocks only when the writer falls
more than `queue` chunks behind, and once at the end to join it. The writer
holds one file handle for the whole run and flushes after each chunk, so an
interrupted run still leaves a complete prefix on disk; `append` is false
only for the first chunk, which is what makes `CSV.write` emit the header
exactly once. The channel is `bind`ed to the task, so a writer failure
closes it with the exception and the pipeline task sees it at the next
`put!` rather than deadlocking on a full queue. The other direction is
handled too: a run that fails (upstream, in the sink's own schema check, or in
the writer) passes through `SinkGuard`, which closes the channel with the
run's exception and joins the writer before rethrowing. The writer drains the
queued chunks, then stops with that exception and closes its file, so a failed
run leaves a complete CSV prefix and no task or file handle behind (a parquet
file gets no footer). Only a stream abandoned without an error still leaves
the writer waiting.

This is the one place chunk ownership is shared, and it needs care. A
consumer owns the chunk it is handed, and several operators use that licence
to mutate the chunk's *column index* in place (`asofjoin`'s `prefixleft!`,
which `lookupjoin` shares; `addrollingcolumns`' `assembleempty`; `settime`'s
symbol form, which drops the old `:time` and renames another column onto it),
which would race the writer reading the same DataFrame on another task. Column
*vectors*, by contrast, are never mutated in place: every operator builds new
ones. So the writer keeps the original chunk and downstream gets
`DataFrame(c; copycols = false)`, a private index over the same vectors,
O(ncols) per chunk.

The file is truncated when the run starts and finalized when the stream is
*exhausted*, via `chunkmap`'s once-only `flush`. Abandoning a `stream`
part-way therefore leaves the last chunks unwritten; `scan` is the entry
point when the file is the only thing wanted. A stream with no rows yields an
empty file (there is no chunk to take a header from), which `readcsv` reads
back as an empty stream. Keyword arguments pass through to `CSV.write`, except
`append`/`header`/`writeheader`/`partition`/`compress`, which the transform
controls itself and rejects eagerly.

## Parquet I/O

Parquet support is **optional**: DuckDB and Parquet2 are weak dependencies
behind package extensions, so a CSV-only user pays nothing for them, and CSV
itself stays a hard dependency, being both the flagship source and the backbone
of the precompile workload. **Either backend alone is enough** — each serves
both directions — but each direction has a preference, and `backend`
(`:auto`, `:duckdb`, `:parquet2`) forces the choice:

| Operator | Preferred | Fallback |
|---|---|---|
| `readparquet` | DuckDB: a filtered streaming query, one result chunk (≤ 2048 rows) at a time | Parquet2: one row group per chunk, skipped by its own statistics |
| `writeparquet` | Parquet2: one row group per `rowgroupsize` buffered rows, written as the stream flows by | DuckDB: chunks staged in a temp table, written by one `COPY` at the end |

The preferences follow what each library does well. Reading wants a *filtered*
scan: the context window becomes a `WHERE` clause on the time column, and
DuckDB skips the row groups **and pages** whose statistics put them outside it
(`DBInterface.prepare(con, sql, DuckDB.StreamResult)` plus
`Tables.partitions`). The Parquet2 reader gets the coarser half of that itself,
comparing each row group's recorded time min/max against the window
(`ColumnStatistics`) and skipping the group undecoded, or ending the scan once a
group starts at or past `stop`. Writing wants the opposite — an incremental
*writer* — which Parquet2 has and DuckDB does not: DuckDB cannot append row
groups to a parquet file, so its sink stages the stream in a temporary table
(spilled to its temp directory under memory pressure) and writes the file with
one `COPY`. That fallback therefore gives up the bounded-memory property the
Parquet2 sink shares with `writecsv`; `rowgroupsize` also becomes a hint there,
since DuckDB rounds it up to its 2048-row vector size.

Skipping never changes results, whichever reader does it. Rows are clipped
again on arrival by the same `clipchunk!` the CSV source uses, so a file whose
writer recorded no statistics, or one whose time column cannot be identified,
simply reads more of itself. Two cases fall back to a full scan by
construction: a `time` function, which is opaque to both readers (they still
stop at the first time past the window), and a `rename` that leaves no unique file
column mapping to `:time` — `timesourcename` returns `nothing` rather than
guess. As with `readcsv`, sortedness is only checked in the chunks actually
read, so a violation inside a skipped row group goes unreported. With
`closed = true` both skips move with the window: DuckDB's `WHERE` bounds the
time with `<=` rather than `<`, and a Parquet2 row group starting exactly at
`stop` is read rather than ending the scan — skipping it would be a wrong
answer, not a slower one. DuckDB's `WHERE` also drops null times, so without
`skipmissing` a null in a named time column goes unreported there while
Parquet2 raises it: error coverage, like sortedness, differs between the
readers, but successful results do not. `OR col IS NULL` would surface them,
but it defeats the row-group skip, making every default read ~7x slower even
of a file with no nulls (`notes/duckdb-null-pushdown.md`). A `NaN` time is
the same case: SQL orders `NaN` after every number, so the pushed-down `<` (or
`<=`) at `stop` drops it, where Parquet2's clip raises it; the rows DuckDB returns
are the ones Parquet2 would if it didn't.

Backend selection resolves twice: eagerly at construction, so a missing backend
is reported where the operator was typed, and again inside `run(ctx)`, so a
backend loaded after the pipeline was built still counts. The run-time
resolution is one dynamic call per run, handing a `Val` to `parquetproducer` /
`parquetsink`, whose per-backend methods live in the extensions.

One in-memory DuckDB database is created lazily per process and a connection
opened per run — a connection is single-consumer, and a pipeline may be run
more than once (a self-join over different contexts of a `closed` read). The
reader closes its results, prepared statements and connection as soon as the
read ends, however it ends: run dry, past the window, failed, or abandoned by
its reader (`head`). The DuckDB sink closes its connection, and with it
its temporary staging table, once the `COPY` is done or has failed. The Parquet2 reader holds
no file open: the file is memory-mapped, and the mapping, which the chunks read
may alias, is released by the garbage collector.

Both sinks reuse the CSV sink's `ChunkSink` (bounded `Channel{DataFrame}`,
background task, `bind`ed so a writer failure surfaces at the next `put!`, the
first-chunk column check, and the `DataFrame(c; copycols = false)` hand-off);
only the write loop differs. Holding chunks, to fill a row group or to stage
the whole output, is safe under the same contract: column *vectors* are never
mutated in place. Chunks are only ever merged, never split, so
`rowgroupsize = 1` writes one row group per incoming chunk.

The one semantic difference from `writecsv`: **a parquet file is only valid
once finalized**. The footer (or, for DuckDB, the whole file) is written when
the stream is exhausted, so there is no usable prefix on disk mid-run and
abandoning a `stream` part-way leaves an unusable file; `scan` is the entry
point when the file is the point. Both sinks truncate the file when the run
starts, as `writecsv` does (the DuckDB sink explicitly, since otherwise it
touches the file only at the final `COPY`, and a failed run would leave the
previous one's file looking current). A stream with no rows yields a valid file
of zero rows and one `time::Int64` column under either sink (DuckDB cannot read
a parquet file with no columns at all), which both readers return as an empty
stream. Keyword arguments pass through to `Parquet2.FileWriter`, where
`compute_statistics` defaults to `["time"]` so that files written here carry the
statistics the readers skip by; the DuckDB sink understands `compression_codec`
(mapped onto `COPY`'s `COMPRESSION`, and it records statistics of its own) and
rejects the other, Parquet2-specific options rather than silently dropping them.
The codec must be one of `:zstd`, `:snappy`, `:gzip` or `:uncompressed` (as a
`Symbol` or a string, in any case); only that validated constant is written
into the `COPY` statement, never the caller's text. Both checks run when
`writeparquet` is called with a backend resolving to DuckDB (the optional
`checksinkoptions` hook), and again when the run starts, since `:auto` may
resolve differently by then.

## Sorting a file source

`readcsv` and `readparquet` take `sort = true` for files not stored in time
order — a parquet file written by a query without `ORDER BY` is the usual case.
It has `readtable`'s meaning: a stable sort by time, since rows sharing a
timestamp form a cycle and their order within it is data, applied at the source
where it costs no causality. The source's output obeys every invariant; only the
reading changes.

A sort cannot stream, so everything that relies on the file's order is dropped
from that read: the order check, the binary-searched clip and the early stop at
the first time `>= stop`. `gatherchunk!` is `clipchunk!`'s counterpart for it —
the same `resolvechunk!` (rename, keep `columns`, resolve `:time`, find
the present rows), then a scan (`windowrows`, typed on the
raw time vector) keeping the in-window rows of each file chunk. Once the file is
exhausted, `sortgathered` concatenates them, applies `stableperm` unless they are
already in order, and emits the lot as **one chunk**. Memory therefore scales
with the rows in the window, plus one file chunk, never with the file. Chunks
are gathered in file order, so stability across them is file order too.

Where a reader can do better, it does. DuckDB takes the sort into the query as
`ORDER BY <time>, file_row_number` beside the window's `WHERE`, and the sorted
result streams through the ordinary `clipchunk!` loop, early stop included.
One sort over the window would hold every row in it, every column: on a file
stored by key, not time, the window is the whole file, and an 81.7M-row file
(10 columns, four of them wide strings) was OOM-killed at 7 GB, DuckDB's
`memory_limit` notwithstanding. So a window holding more than `sortrows` rows
(a `count(*)` under the window's `WHERE` decides, scanning only the time
column) is cut at DuckDB's `approx_quantile`s of the time into slices of about
`sortrows` rows, each its own `WHERE … ORDER BY` query, run lazily once the
previous one is drained, all through one prepared statement (two when
`closed`, whose last slice alone includes `stop`). DuckDB then holds one slice
at a time; the same file
read in 1 GB, one scan of its time column per slice. That scan is why the
slices are capped at 1024: past `1024 * sortrows` rows they grow rather than
multiply. Slices are half-open, so
rows sharing a time never straddle a boundary and the order stays stable;
quantiles that collapse onto one time just leave fewer slices. A fractional
quantile (of a floating or `DECIMAL` column) is floored into an integer
context, since a cut need only fall inside the window. Quantiles DuckDB cannot
take, or none of which the context's time type can hold, leave one slice, so
one sort holds the window again: that is the out-of-memory case slicing
exists for, so it warns rather than passing silently. Only the conversion
failing (`slicebound`) or DuckDB's own errors are caught there. `file_row_number` is there because
DuckDB's `ORDER BY` is not stable: it is the reader's virtual column, left out of
`*`, and the tiebreak that makes the order the file's. Pushdown needs a nameable
time column and that tiebreak, so a `time` function, an untraceable `rename`, or
a file with a column of its own named `file_row_number` (which shadows the
virtual one) sends DuckDB down the gather-and-sort path instead. So does a
window DuckDB cannot bind or compare with the column (a `Rational` context, say):
the unfiltered re-run is gathered rather than ordered in SQL, since an `ORDER BY`
without the window would sort the whole file. Parquet2 always
gathers; its statistics still skip row groups wholly outside the window, but
under a sort a group at or past `stop` does not end the scan.

A `sort = true` read raises no order error, and none is checked separately: the
output is sorted by construction. The within-timestamp half of an `ORDER BY` —
secondary sort keys — is not a source option, here or in `readtable`: it needs no
source, since reordering rows that share a timestamp never moves one in time, and
so it is the transform `sortcycles` (see "Sorting within a cycle").

## Resolving the time column

The three sources that resolve their own times — `readcsv`, `readparquet` and
`readtable` over a table or `DataFrame` — share one set of rules and one
implementation: `timecolumn` finds the time column and `checktimes` rejects
textual times, under both `resolvetime!` (file chunks, resolved in place) and
`sourcetimes` (tables, whose times are copied out):

- `time` is `nothing`, a `Symbol` or a function, checked when the operator is
  called (`checksourcetimespec`), so the per-chunk resolution (`timecolumn`,
  typed on `Nothing` or `Symbol`, or a function) never sees anything else.
- `time = :name` when the source also has a `:time` column is an error, never a
  silent overwrite: which column the user meant is ambiguous.
- A textual time cannot be ordered against the window and is an error, whether
  it came from a column or from a `time` function. The message names the way
  out: fix the function, or (CSV only) type the column through `types`.
- Data errors name their source the same way — "CSV file x.csv", "parquet file
  x.parquet", "jls file x.jls", or "table" — through `sourcename`, and every
  message is built only on the error path, never per chunk.

## Choosing columns

`readcsv`, `readparquet` and `readtable` (over a table, not a frame) take
`columns`, the columns to read, named after `rename`, as `selectcolumns`
would name them downstream. The point is the work never done: CSV.jl's
`select` leaves the others unparsed, DuckDB's `SELECT` list leaves them unread
and unsorted, Parquet2 decodes only the kept columns of each row group, and
`readtable` copies only the kept columns of the window's rows. The motivating file was 81.7M rows whose four wide
string columns nobody downstream wanted, and every one of them went through a
sort. One predicate decides for every source, `keepscolumn` (the name, after
`rename`, is listed or is the time column, or is `:time` beside a `Symbol`
`time`), behind the file readers' `readscolumn`, and `keepcolumns!` applies the same
rule to every chunk inside `clipchunk!`/`gatherchunk!`, so the result is the
same whether or not the reader could push it down. `keepcolumns!` is also
where a listed column the file lacks is refused.

The time column is always read: `:time`, or the column `time` names. Listing
`:time` names the output's time column, so `sourcecolumns` drops it from the
list. A file `:time` beside `time = :ts` is still read, listed or not, so that
it clashes as it would without `columns` rather than vanishing silently. A `time` function sees only the columns read, so it must list
what it reads. With nothing listed it reads no file column at all, yet must
still see every row, and a zero-column DataFrame has none: so whenever no
file column is kept, every reader reads the file's first column anyway
(`keptfilecolumns`, applied to the header that `readcsv` reads first, since
CSV.jl's `select` sees one column at a time), the chunk's rows are counted
before `keepcolumns!` drops it, and the function is mapped over that many
empty rows. `readtable` knows its row count, so it needs no carrier. The columns keep the file's order; reordering is
`reordercolumns`' job.

## Missing times

A time that is `missing` has no place on the time axis, so every source that
resolves its own times — `readcsv`, `readparquet`, `readtable` over a table or
`DataFrame` — refuses one by default, with an error naming the way out:
`skipmissing = true` drops those rows instead. Where the missing times come
from does not matter: a blank cell in a typed CSV time column, a null in a
parquet one, a `Union{Missing,T}` table column, or a `time` function returning
`missing`. A frame, and so `readjls` and `readtable(frame)`, never holds one,
its time eltype being `<: T`.

The check sits right after the time is resolved and before everything that
orders it — the order check, the clip, the sort — in one typed barrier,
`presentrows`, shared by `clipchunk!`, `gatherchunk!` and both `readtable`
paths. It returns `nothing` unless a time is missing — decided on the eltype
alone when it admits no `Missing`, so a typed column pays nothing — and
otherwise the indices of the present rows, which the clip composes with its
window (`present[lo:hi]`) so a chunk holding some missing times costs one copy
of its in-window rows, never a delete-then-slice. As with sortedness, a
missing time is only detected in the chunks actually read: one past the early
stop, or in a skipped row group, goes unreported.

Without the check a missing time would fall through to whatever it broke:
`missing` sorts last, so mid-chunk it would fail the order check with a
misleading message, at the end it would read as a time past the window and be
silently dropped by the early stop, and in a `DataFrame` it would reach a
boolean test as a `TypeError`.

## JLS I/O

`writejls` and `readjls` persist a stream through Julia's `Serialization`
stdlib. They exist because the other two formats are *typed*: CSV writes a
value's printed form and parquet encodes only its own column types, so a column
holding arbitrary Julia values — a fitted model, a `NamedTuple` — has no round
trip through either. A JLS file stores whatever the chunks hold. `Serialization`
is a stdlib already in the sysimage, so this costs no dependency weight.

The format is a header record `(format = :CausalFramesJLS, version = 1)`
followed by one serialized `DataFrame` per chunk. Each record is its own
`serialize` call, so records carry no back-references to one another and the
reader can `deserialize` them one at a time. The header, a `NamedTuple` of a
`Symbol` and an `Int`, serializes stably across Julia versions, so a foreign
file or a future format version is reported as such rather than as an opaque
deserialization failure.

The sink is the shared `ChunkSink` with a write loop that serializes and
flushes each chunk. Like `writecsv`, and unlike the parquet sinks, it has a
usable prefix mid-run; a stream with no rows leaves a header-only file, which
reads back as an empty stream. The source is a `CSVProducer`-shaped
`JLSProducer` that deserializes one record per pull and hands it to the shared
`clipchunk!` (with no `time` or `rename`: the file was written from a stream,
so its `:time` is already resolved), stopping at the first time past the
window. There is no index to seek by, so a read costs the file's prefix up to
`stop`, as CSV's does. The reader closes the file when it stops, whether at the
first time past the window, at the end of the file, on any error it raises, or
when its reader abandons it (`head`; see "Shared runs"). A `for` loop over
`stream` that `break`s has no such hook in Julia's iteration protocol, so its
file is closed only when the `IOStream` is garbage collected.

Three caveats, all of them `Serialization`'s: a file is readable only by a
compatible Julia and compatible versions of the packages whose types it holds;
deserialization can construct arbitrary types, so a file must be trusted; and
an interrupted run leaves every complete record readable while its truncated
last record is reported as an `ArgumentError` rather than a bare `EOFError`.
JLS is a persistence format for a pipeline's own outputs, not an interchange
format; `writecsv` and `writeparquet` are that.

## Tables as sources

`readtable` lifts in-memory data into a pipeline. It is a source like any other
— each run clips to the context's `[start, stop)` and converts `:time` to the
context's time type — on three paths that share one clip rule (`windowbounds`)
and differ in *when* the per-table work runs and in what is copied.

- **Any Tables.jl table.** Each run walks `Tables.partitions(table)` through a
  `CSVProducer`-shaped `TableProducer`, one chunk per partition. Per partition,
  `sourcetimes` resolves the time — `time` works as for `readcsv`: `:time`, a
  column renamed where it stands, or a per-row function behind `maptime` — and
  `tablerows`, the function barrier typed on the time vector and the context's
  time type, checks the order (within the partition and against the previous
  one's last time), binary-searches the window, and returns the rows to keep.
  Only those rows are copied, one column at a time, so a narrow window over a
  large table costs the window rather than the table, and a loaded frame never
  aliases the caller's vectors — which the caller may still mutate, since a
  pipeline is lazy and may run more than once. As for the file sources, reading
  stops at the first partition holding a time past the window.
- **An `AbstractDataFrame`.** The same resolution, done once when `readtable` is
  called, into a private column index over the caller's vectors
  (`DataFrame(df; copycols = false)` — O(ncols), and the rename never reaches
  `df`). A run is then the frame path over that one chunk: two binary searches
  and one `getindex`, with no per-run order scan, time function or `Tables.jl`
  dispatch, which matters most for pipelines run many times (a self join, a
  `stream`, `addrollingcolumns(; from)`). Errors the generic path raises at run
  time are raised by `readtable` itself. The copy rule survives: while the chunk
  aliases the caller's vectors every run slices, even over the whole window, and
  only once a `sort` has permuted the rows into copies of its own do
  whole-window runs share them. The price of resolving eagerly is that mutating
  the DataFrame's values while the pipeline is in use is unsupported — the order
  check has already run.
- **A `CausalFrame`.** Its chunks already satisfy every invariant, so nothing is
  resolved or checked. A binary search over the chunks' first and last times
  picks those that meet the window, and `clipframechunk` hands each on — a chunk
  wholly inside as `DataFrame(c; copycols = false)`, a private index over the
  frame's own vectors, a partial one as a slice. Sharing is sound for the reason
  the CSV sink's hand-off is: consumers may mutate a chunk's column index, but no
  operator mutates a column vector in place, and the frame never exposes its
  chunks. The frame method accepts only `closed` and `checkcontext`; `time`,
  `sort` and `checkorder` would have nothing to act on.

Two rules are particular to frames. A frame knows its rows only over its own
context: outside it the data is *unknown*, not absent, and yielding no rows
there would pass missing data off as an empty stretch — so a run over a context
not within `context(frame)` is an `ArgumentError`, and `checkcontext = false`
clips to whatever the frame holds instead. And a frame may hold rows exactly at
its `stop` (`summarize` emits there), which the half-open clip would drop:
`closed = nothing`, the frame default, closes the window exactly when the run's
`stop` equals the frame's, so `load(context(f), readtable(f))` reproduces `f`,
while every narrower window stays half-open and so still tiles.

`closed = true` opts in to `[start, stop]`, as it does on the file sources (see
"Interval semantics"), legal because frames tolerate the closed interval. `sort = true` sorts stably (rows sharing a
timestamp are a cycle, and their order within it is data); a partitioned table is
concatenated to sort it, and a table already in order skips the permutation.
`checkorder = false` skips the order scans: the caller vouches for the order, and
`load`'s O(1) `checkchunk` guards are all that remain.

## Column selectors

`selectcolumns` and `dropcolumns` project a stream onto a subset of its
columns, and `reordercolumns` permutes them. All three are variadic, and each
selector is one of:

- a column name — a `Symbol` or an `AbstractString`;
- a `Regex`, matched against the column name with `occursin`;
- a predicate, called with the column name as a `String` (the DataFrames
  `Cols(f)` convention, and what makes `startswith("px_")` work directly);
- recursively, any collection of those.

For the two **projections**, a column matches when *any* selector matches it;
`selectcolumns` keeps the matches and `dropcolumns` keeps the rest, both in the
**input's own column order**, never the selectors'. Selecting nothing is legal
(the result is a `:time`-only stream); a projection that keeps every column
passes its chunks through untouched.

`reordercolumns` is the one operator that reads the selectors as an *order*.
It moves the matching columns to the front in the **selectors' own order**,
every unmatched column following in the input's order — so a reorder names only
the columns it cares about and never has to re-list the schema. Three rules
follow from ordering by the selectors rather than matching against them:

- nested collections are **flattened in place**, so `reordercolumns([:a, :b])`
  orders as `reordercolumns(:a, :b)` does. A collection is punctuation, not a
  group;
- a `Regex` or predicate contributes every column it matches, among themselves
  in the input's order — a pattern says which columns, not which order;
- a column matched by more than one selector is placed by the **first** of
  them, and appears once.

A reorder that asks for the order the chunk already has passes it through
untouched, exactly as an all-keeping projection does.

- **`:time` is implicit.** It is always kept, whatever the selectors say, and
  a `Regex` or predicate matching `"time"` is ignored rather than obeyed.
  Naming it outright in `dropcolumns` is an `ArgumentError`, raised eagerly
  at construction — the `addcolumns` rule that a row function may not return
  a `time` key, from the other direction. `reordercolumns` pins it **first**
  and rejects naming it the same way: it is the one column whose position is
  not the caller's to choose, so a request to place it elsewhere would be a
  lie rather than a no-op.
- **A named column absent from the data is an `ArgumentError`**, so a typo
  fails rather than silently selecting nothing. A `Regex` or predicate
  matching nothing is not an error. Requesting zero selectors, or a selector
  that is neither a name, a pattern, a predicate, nor a collection, is an
  `ArgumentError` at construction.

The work is per column, not per row: a chunk is projected — or permuted — with
`df[!, keep]`, which shares the column vectors rather than copying them (the
chunk is owned, as in `addcolumns`). Resolving the selectors is memoized per
run against the column names it was resolved from, so a stream whose schema
never moves — the norm — runs the selectors and the validation once, on its
first chunk, while a schema that does move is re-resolved and re-validated
rather than projected through a stale column list.

Ordering needs one primitive the projections do not: matching asks only whether
*any* selector matched, so it can walk the spec in any order and stop early,
while `reordercolumns` must visit every leaf, in the order written. Hence
`foreachselector` beside `foreachliteral` — the same recursion, but visiting
the pattern and predicate leaves rather than skipping them.

## Truncation

`head(n)` emits the first up to `n` rows of the stream and then stops. Stopping
is the whole point, and it is why `head` is the one transform not built on
`chunkmap`: `chunkmap`'s `advance` loops until upstream returns `nothing`, so a
`step` returning `nothing` only *skips* a chunk. A `head` built that way would
still read the entire file.

Instead `head` returns a `ChunkSource` over a mutable `HeadProducer`, which
drives the upstream iterator itself through a `PullCursor`, with the
pull-to-pull state in fields rather than in reassigned closure captures (which
would be boxed). The cursor's untyped `state` field costs one dynamic `iterate`
dispatch **per chunk**, never per row, and the pulled chunk carries a
`::DataFrame` annotation (the chunk protocol guarantees it), so `produce()`
still infers `Union{Nothing, DataFrame}`.

A chunk that fits entirely under the remaining budget is passed on untouched
(the chunk is owned and column vectors are never mutated in place, so the
"keeps everything, so no copy" rule `filterchunk` and `clipchunk!` follow
applies); only the chunk that spends the budget is sliced. `head(0)` builds the
upstream pipeline but never iterates it, so a generator source is never
advanced. `n` must be non-negative, rejected eagerly at construction.

`head` is **causal** — rows pass through unchanged and in order — but
**stateful**: its row budget spans the whole window. Concatenating the frames of
`stream(ctx, p |> head(n))` therefore still equals `load(ctx, p |> head(n))`
(`stream`'s one chunk of lookahead calls `produce()` once more, which returns
`nothing` without touching upstream), while the chunk-concatenation property
over *split* contexts does not hold: `head(n)` over `[a, b)` and over `[b, c)`
yields up to `2n` rows where the whole window yields `n`. It is stateful in
exactly the sense `summarize` is.

One known limitation. The sinks finalize in `chunkmap`'s once-only `flush`, and
`head` abandons its upstream, so a sink placed *upstream* of `head` never
finalizes: its channel is never closed, its writer task blocks forever holding
an open file, and the file is left unfinished. This is the "abandoning a
`stream` part-way" hazard, reachable here from a fully drained `load`.
Truncate first: `p |> head(n) |> writecsv(path)`, never the reverse. `head`'s
`abandon!` does reach the sink, which passes it upstream but does not finalize
its own file: that would have to decide whether a file cut short by `head` is a
valid result.

## Concatenation

`concatenate(ps...)` is the **n-ary** combinator: it runs the pipelines one
after another over the same context and emits their chunks end to end, the
time-wise concatenation of their outputs. It is not curried — every argument
is a `CausalPipeline`, so a curried form would be indistinguishable from a
direct one, and there is no uncurried/curried pair to provide. Zero pipelines
gives `emptyframe()`, the identity of concatenation.

Two preconditions, both the caller's to satisfy and both checked as the chunks
flow by (O(ncols) per chunk, nothing per row):

- **Time order.** The pipelines must be passed in time order; a chunk whose
  first time precedes the last time already emitted is an `ArgumentError`
  naming the two pipelines. Equal times across a boundary are fine: the
  output only has to be non-decreasing. Within one pipeline the chunk protocol
  already guarantees this, but checking every chunk is as cheap and turns what
  `load`'s `checkchunk` would report as a generic cross-chunk violation into a
  message naming the pipeline that is out of place.
- **Identical columns.** Chunks must carry the same column names in the same
  order as the first chunk seen, the same rule the sinks apply in
  `sinkchunk`. Element *types* may still differ between pipelines, exactly as
  they may between the chunks of one pipeline: `DataFrame(cf)` promotes on
  concatenation.

There is no interleaving here: the point of `concatenate` is that the streams
are already disjoint in time, so no pipeline has to be looked at until the
previous one is done. Streams that do overlap are `merge`'s business (see
"Merging"), which pays for the interleaving with a chunk of lookahead per
pipeline. Each pipeline is evaluated over the **whole** context
`[start, stop)` and clips itself, so overlapping windows are caught by the
time-order check rather than silently reordered.

The mechanism is the `ChunkSource` producer `ConcatProducer`, in the shape of
readcsv's `CSVProducer`: per-run state in fields rather than reassigned
closure captures, with the untyped fields (the pipeline index and its
`PullCursor`) touched per chunk, never per row. A pipeline's `run(ctx)` is
called only once the previous one is exhausted, which keeps the chain as lazy
as its parts: a chain of file sources holds one file open at a time.

Causality is trivial: rows pass through unchanged and in time order, so
output at time `t` still depends only on input rows at time `≤ t`.

## Merging

`merge(ps...)` is the other **n-ary** combinator, and the counterpart to
concatenation: it runs the pipelines *concurrently* over the same context and
interleaves their rows by time. Like `concatenate` it is a source and is not
curried, for the same reason — every argument is a `CausalPipeline`. Unlike
`concatenate` there is no zero-argument form: a bare varargs method would also
capture the `merge()` call, and `merge` is `Base.merge`, extended here for our
own type rather than shadowed by a new name (the arguments are all
`CausalPipeline`s, so this is a method extension, not piracy). `emptyframe()`
is the identity of merging; one pipeline is that pipeline.

- **Union schema.** The pipelines need not have the same columns. The output
  carries `:time` first and then their columns in the order the pipelines
  introduce them; a row from a pipeline that lacks a column carries `missing`
  there, so a merged column of `T` materializes as `Union{Missing, T}`. A
  pipeline's own names are fixed by its first chunk, and a later chunk that
  renames or merely reorders them is an `ArgumentError` naming that pipeline —
  concatenate's `checkconcat!` rule. A pipeline producing no chunk at all over
  the window contributes no columns, exactly as an empty right stream
  contributes none to an as-of join: schemas are data-driven everywhere here,
  and with no chunk there is no schema to take.
- **Order.** The emission key is `(time, argument index)`, lexicographic, so
  rows at equal times go out in argument order — all the tied rows of the
  first pipeline, then the second's — and each pipeline's own row order is
  preserved. This is the same tie convention as concatenate's "equal times
  across a boundary are fine, stream order decides".

The union schema has to be settled before the *first* chunk goes out, because
a frame's chunks must all carry the same column names. So the first pull runs
every pipeline and buffers one chunk from each — which the merge needs anyway
to know whose row comes first, so nothing is pulled that the first block would
not have pulled. Thereafter each pipeline is one chunk ahead at most. That is
the cost of interleaving: `merge` holds `n` sources open at once and `n`
chunks resident, where `concatenate` holds one.

The mechanism is a `ChunkSource` producer over one `MergeCursor` per pipeline:
the buffered chunk, the row reached in it, and the lazily refilled iterator
behind it. The cursors sit in a `Vector{MergeCursor{T}}` rather than a tuple:
selection indexes them at run time, and the only field the ordering touches
(`times`, the chunk's time column in the context's time type) is concrete.

Rows are claimed a **piece** at a time, never a row at a time. Each step picks
the cursor with the smallest key and claims from it the longest run of rows
that stays below the runner-up's key — one
`searchsortedfirst`/`searchsortedlast` on an already-sorted vector, and no data
movement at all: a piece is just the chunk, a row range into it, and the
cursor's union-position-to-column map. The winner and the runner-up are
distinct cursors and equal head times imply the winner has the smaller index
(it would not have won otherwise), which is what makes the run non-empty and
every step productive.

Pieces accumulate until `batchsize` rows are claimed (`clock`'s knob, same
default) and are then materialized together, one allocation per output column,
each row copied exactly once. Without the batching, two streams alternating row
by row would emit one chunk per row; without the deferral, rows would be copied
twice, once into a per-piece frame and again to concatenate them. The column's
element type is the promotion of the pieces' own, with `Missing` wherever a
piece's input lacks the column. The type is a runtime value, so the filling
sits behind a function barrier where the output column is concrete; the
offsets ride in a reused mutable `CopySpan` rather than as loose `Int`
arguments, because the copy is a dynamic call, which would box each of them.

A batch that is a single piece covering a whole buffered chunk skips the copy
entirely: the chunk is owned and column vectors are never mutated in place, so
its columns are adopted as they are, and a chunk that already carries the union
schema goes downstream untouched. A pipeline that dominates a stretch of time
therefore passes through free of charge — only genuine interleaving copies.

Causality holds in the ordinary sense: an output row at time `t` carries
exactly one input row's values at `t`, plus `missing` in the columns that
pipeline does not have. The lookahead is at other cursors' head *times*, which
are `≥ t`, and it decides ordering only — never a value. Chunk concatenation
holds row for row, with the one caveat it shares with an as-of join's empty
right stream: a pipeline with no rows in a sub-window contributes no columns
*there*, so merging two halves of a window separately can give two frames with
different schemas even though their rows concatenate correctly.

## As-of join

`asofjoin(right; ...)` is the first **binary** operator: the curried
transform closes over a second pipeline, so `left |> asofjoin(right)` joins
two streams. Each left row is joined to the most recent right row whose time
is not after the left row's time (`strict = true`: strictly before). Every
left row is kept; the right table's value columns are appended with element
type `Union{Missing, T}` and are `missing` where no right row qualifies.
Among right rows sharing one time, the last in stream order wins. The right
`time` column is dropped unless `righttime` names an output column to
receive the matched row's time.

- **Keys.** With `key` (a column name or collection, present in both
  tables — validated on each side's first chunk) rows join per unique key
  value, exact-matched with `isequal`. The key columns appear once in the
  output, taken from the left row, never prefixed. `time` may not be a key.
- **Tolerance.** With `tolerance` a match additionally requires
  `time - rtime <= tolerance` (inclusive; checked per left row against the
  stored right row, never by eager eviction). The right pipeline then runs
  over the widened context `[start - tolerance, stop)` (`widenstart`), so
  lookback near the window start is fully covered; the time type must support
  `T - tolerance` yielding a time and `T - T` comparable to `tolerance`
  (numbers and `Dates` types do). Without `tolerance` the right pipeline sees
  only `[start, stop)`, so left rows near `start` may find no earlier right
  row. Negative tolerance is rejected at run time, generically, via
  `start - tolerance <= start`.
- **Prefixes.** `leftprefix` / `rightprefix` rename that side's non-time,
  non-key columns to `"{prefix}_{name}"`. Output names must be unique after
  prefixing — checked once, when both schemas are first known — so a
  no-prefix self join fails deterministically.
- **Self join.** `p |> asofjoin(p; rightprefix = "prev", strict = true)`
  gives previous-row semantics. Both sides read `p`, which runs once for both
  (see "Shared runs"): over the same context without a tolerance, over the
  widened one with it when `p` is `startfree`, and twice otherwise.
- **Empty right stream.** A right stream producing no chunks over the
  (widened) window passes left chunks through unchanged apart from the
  `leftprefix` rename: no right columns, no `righttime`. Schemas are
  data-driven everywhere in this package, and with no right chunk there is
  no right schema to emit (or validate against).

The implementation is a single-pass two-pointer merge: a `chunkmap` over the
left stream pulls right chunks on demand — the right pointer advances per
left *row* — keeping the most recent admitted right row per key. The store's
key and row types are concrete NamedTuple types derived from the promoted
right schema (widened when a later chunk changes it, as the summarizer states
are), and the per-row merge sits behind a function barrier. `strict` and
`tolerance` ride in type parameters
(`strict` as the comparison function `<` vs `<=`), so neither costs a per-row
branch.

The store is a `Dict{K, Int}` of slot numbers over a `Vector{V}` of rows,
rather than the `Dict{K, V}` it reads as — see "Representing a match" below.

## Forward join (acausal)

`futurejoin` is the forward-looking mirror of `asofjoin`: it joins each left
row to the **earliest** right row whose time is not before the left row's time
(`strict = true`: strictly after), with `missing` where none qualifies. It is
**acausal** — a row emitted at time `t` looks at right rows with time `>= t` —
so it is the one operator that deliberately breaks the causal invariant, and
it lives in the `CausalFrames.Acausal` submodule (`src/acausal.jl`), reached
only through `using CausalFrames.Acausal` and never re-exported from the top
level. Everything the top-level module exports stays causal.

It mirrors `asofjoin`'s full API (`key`, `tolerance`, `strict`, `leftprefix`,
`rightprefix`, `righttime`, curried + uncurried forms) and its streaming
machinery — a `chunkmap` over the left stream pulling right chunks on demand,
type-unstable setup once per right chunk, the per-row merge behind a function
barrier — with three inversions:

- **Match and tie-break.** The comparator `after` (`>` or `>=`) rides in a
  type parameter, and its negation is the discard test. Among right rows
  sharing the earliest qualifying time, the **first** in stream order wins
  (`asofjoin` keeps the last).
- **Context widening.** With `tolerance` the match requires
  `rtime - time <= tolerance` and the right pipeline runs over the widened
  context `[start, stop + tolerance)` (`widenstop`, the mirror of
  `widenstart`; an explicit guard rejects negative tolerance, which the
  `Context` constructor would accept). Without `tolerance` the right sees
  only `[start, stop)`, so left rows near `stop` may find no later right row
  (mirror of `asofjoin` near `start`).
- **Buffering.** Because the match is the *earliest* qualifying right row,
  the store is a `Dict{K, KeyBuffer{V}}` of per-key FIFOs (append on pull,
  logical pop-front by advancing a `head`, amortized compaction of the dead
  prefix)
  rather than one row per key. Rows are held until a left
  row consumes or outruns them, and confirming that a key has no future match
  drains the right stream, so worst-case memory is O(number of right rows) —
  the price of looking forward. `matches` stores copied row values, not buffer
  indices, so compaction never invalidates an emitted match (see "Representing
  a match" below).

Nothing of the driver is duplicated. `asofjoin`, `applymodels` and
`futurejoin` share one join engine in join.jl — `JoinConfig` (whose `op` names
the operator in every error message), `JoinState`, `pullright!`,
`matchchunk!`, `joinchunk!`, `checknames` and `assemble` — and differ only in a
direction singleton carried by the config: `Backward` picks the `SlotStore`
and `joinsegment!`, while the submodule's `Forward` extends `newstore`,
`widenstore` and `segment!` with the `KeyBuffer` store and `futuresegment!`,
and `joincmp` and `rightcontext` with its comparison and forward-widened right
window, so everything forward-looking stays in `Acausal`. One constructor,
`jointransform`, builds both `asofjoin` and `futurejoin` from those methods.

## Representing a match

Both joins accumulate one match per left row and turn them into columns when
the chunk is assembled. The obvious representation, a
`Vector{Union{Missing, V}}` over the right row type, costs a **heap
allocation per matched left row** whenever `V` is not an `isbitstype`, which
any `String` or `Missing`-admitting right column causes. Julia stores `V`
inline in a `Vector{V}` but not in a `Vector{Union{Missing, V}}`, which is a
boxed-reference array unless *every* member of the union is isbits.

So a match is a `Vector{V}` of rows plus a `Vector{Bool}` mask. Slots for
unmatched rows are left **undefined** rather than set to a sentinel, so
`matchcolumn` reads them only where the mask allows, and `convertmatches`
copies only those slots when a schema widening rebuilds a half-filled buffer
mid-chunk.

The store must avoid the same box. `futurejoin`'s holds *mutable*
`KeyBuffer`s, so a lookup answers with a pointer. A store holding rows by
value, as `asofjoin`'s `Dict{K, V}` would, has `get` materialize
`Union{Nothing, V}`, boxing the same way. Hence `SlotStore`, a `Dict{K, Int}`
of slot numbers over a `Vector{V}`: an `Int` is isbits, so the lookup is free
and the row is read back inline. Admission claims a slot with `get!`, so it
costs one hash whether or not the key is new, and memory stays O(distinct
keys).

The rows must be *copied* into the match buffer rather than referenced by
index: `asofjoin` overwrites a key's slot when a later right row arrives, and
`futurejoin` compacts its per-key FIFOs, so an index recorded earlier in the
chunk would silently change meaning.

## Lookup join

`lookupjoin(table; key, unmatched, leftprefix, rightprefix)` joins each row to
the row of an in-memory Tables.jl table with the same key. The table has **no
time column** — one is an `ArgumentError` pointing at `asofjoin`, and a
`CausalFrame` is refused the same way — so it holds over every window: the join
is causal at every row whatever the context, and nothing needs widening.

A lookup table is not a stream, so it is never clipped to the window, and a
table with no rows still has a schema to append. (An `asofjoin` against a
constant-time stream would lose every row once the constant fell outside the
window.)

- **Keys.** `key` is required and must be present in both — the table's checked
  at construction, each input chunk's on arrival. Keys match with `isequal`
  and are not converted (the `KeySet` rule: an `Int` key finds a `Float64`
  one, `missing` finds `missing`). Key columns appear once, from the input row.
  A key repeated in the table is an `ArgumentError` at construction: a
  many-to-one join keeps the output row for row with the input, and a duplicate
  is far likelier a mistake than a request to multiply rows.
- **Unmatched rows.** `unmatched = :missing` (default) appends `Union{Missing, T}`
  columns. `:error` throws on the first unmatched key and `:drop` removes the
  row; both keep the table's own `T`, since every emitted row has a match. The
  element types follow from the keyword alone, never from whether a chunk
  happened to match, so the schema stays data-independent.
- **Prefixes.** `leftprefix` / `rightprefix` as for `asofjoin`, with the same
  uniqueness rule: the table's output names are checked at construction, the
  input's on every chunk.
- **Copying.** Each table column is `collect`ed when `lookupjoin` is called.
  `readtable`'s DataFrame path keeps a reference instead, but the index here is a
  derived structure a caller's mutation would silently invalidate, and lookup
  tables are small. Output columns are always new vectors.

The implementation is a stateless `chunkmap`. Construction builds a
`LookupJoin{K,C,KN,M}`, captured by the closures so each chunk's call is
statically dispatched: a `Dict{K,Int}` from key to table row (`K` the table's key
NamedTuple type), the value columns as a concrete NamedTuple, and `unmatched`
resolved to a singleton mode type. Per chunk, `lookuprows!` fills a
`Vector{Int}` of table rows, 0 for no match, behind a function barrier. Only
`Int`s are stored, so a non-isbits key costs nothing per row (see
"Representing a match"). Each value column is then gathered in one typed pass
(`gathermissing`, or plain `col[rows]` in the strict modes). `:drop` slices the
chunk only when some row is unmatched.

Having no state, `lookupjoin` keeps the chunk-concatenation property over split
contexts, which neither as-of join does.

## Lead and lag

`lag` and `lead` shift every row in time by a fixed `offset`, changing only the
`:time` column and passing all others through. They are the standard
time-series lead/lag: the value observed at time `t` is the input's value at
`t - offset` for `lag` (the backward-looking, lagged view) and at `t + offset`
for `lead` (the forward-looking view). Both are stateless `chunkmap`s — no
buffering, no per-key store — and a constant shift preserves the non-decreasing
order, so no re-sort is needed.

The one subtlety is the window math. Because `load`/`stream` reject any chunk
time outside `[start, stop]`, the upstream pipeline is run over an
*oppositely-shifted* context so the shifted output lands back in `[start, stop)`:

- `lag(offset)` (`t -> t + offset`) runs upstream over `[start - offset,
  stop - offset)` and adds `offset`. Output at `t` depends only on input at
  `t - offset <= t`, so it is **causal**, lives in `src/retime.jl`, and is
  exported. `lagcontext` mirrors the shared `widenstart`.
- `lead(offset)` (`t -> t - offset`) runs upstream over `[start + offset,
  stop + offset)` and subtracts `offset`. Output at `t` depends on input at
  `t + offset > t`, so it is **acausal** and lives in the `CausalFrames.Acausal`
  submodule alongside `futurejoin`, never re-exported. `leadcontext` mirrors
  `lagcontext`, guarded by `widenstop`.

Both require the time type to support adding and subtracting the offset (numbers
and `Dates` types do), reject a negative `offset` when the pipeline runs (the
guard `widenstart`/`widenstop` use, since a negative shift would flip the
causality contract), and treat `offset == 0` as the identity. The shared
`shiftchunk!`/`shifttime` (broadcast add behind a function barrier) lives in
`src/retime.jl` and is imported into the submodule; `lead` shifts by
`-offset`.

## Warm-up

Every stateful transform restarts at its context's first row, so loading
`[a, c)` differs from concatenating `[a, b)` and `[b, c)`. A recursive
indicator's state, a running `Mean`, a `forwardfill` and a `Bars(n)` window all
start cold at `b`. Loading a wider context by hand and truncating does not fit
inside a pipeline, so `warmup(lookback, f)` is a transform of transforms: it
runs `f(p)` over `[start - lookback, stop)` and drops output rows with
`time < start`.

- **Causality.** The widened context only *adds* earlier input, so output at
  `t` still depends only on input at or before `t`: `warmup` is causal and
  exported.
- **Construction.** `f(p)` is built once, when `warmup` is applied; anything but
  a `CausalPipeline` is an `ArgumentError` there. Each run then calls
  `f(p).run` over the widened context, so a transform inside `f` that widens
  further (`addrollingcolumns`, `lag`, `asofjoin`, a nested `warmup`) widens
  the already-widened context and nesting needs no code.
- **Nesting.** `warmup(x, warmup(y, f))` equals `warmup(x + y, f)`. The nested
  form runs `f(p)` over `[(start - x) - y, stop)` and drops rows before
  `start - x`, then before `start`. The inner drop is subsumed by the outer
  one, and `stop` is the same, so `f` sees the same input and the same rows
  survive. Two conditions apply. Each `warmup` checks its own `lookback`,
  so a negative part is an error even when the sum is non-negative, which is
  right, since a negative inner lookback would look ahead. The subtraction must
  also be associative, which floating-point rounding and calendar periods break:
  from `2026-03-31`, `Day(1)` then `Month(1)` lands on Feb 28, while the
  compound `Day(1) + Month(1)` applies the month first and lands on Feb 27.
  Each form is still correct; they differ only in where the lead-in begins.
- **The drop.** Only rows before `start` are dropped, never rows at `stop`:
  the widened context keeps `stop`, so `f(p)` is bounded as it would be
  without the warm-up, and a transform's rows at `stop` (`summarize`'s) are
  legal output. Rows at exactly `start` are kept. `dropleadin!` slices only
  the chunk straddling `start`, copying it rather than `deleteat!`ing, since
  column vectors may be shared (the `writecsv` hand-off argument); whole
  lead-in chunks become `nothing` and `chunkmap` skips them. Times are
  non-decreasing, so once a chunk reaches `start` a per-run flag passes every
  later chunk untouched. `forwardfill`'s `tolerance` shares the same step.
- **`lookback`.** It goes through `widenstart`, so a negative one is rejected
  when the pipeline runs (`warmup lookback must be non-negative, got -1`),
  `0` is the identity, and `nothing` widens nothing. A `closed = true` source
  changes only the upper bound, so the widened lower bound is inclusive
  either way.
- **Streaming.** The emitted chunks all lie in `[start, stop]`, so `stream`
  tiles `[start, stop)` exactly as without `warmup`, and its frames
  concatenate to `load`.

`f` sees the lead-in as input, not only as state: `summarize` and `lastrow`
fold it and `head` counts it. That is the definition, and it is why the
restored property depends on what `f` remembers. If `lookback` covers it,
loading `[a, b)` and `[b, c)` under `warmup` and concatenating the results
equals loading `[a, c)`:

- exactly, for finite memory: time windows, `forwardfill` with a `tolerance`,
  and `Bars(n)` once `lookback` spans `n` rows of every key (a bar count has no
  time span, and sources read only forward, so the caller picks the time);
- to decay tolerance, for recursive states;
- never, for a path-dependent state (a windowless cumulative `Sum`, `head`), or
  for output aligned to the context's start (`clock` ticks, and so
  `intervalize` and `summarizewindows`), whose grid moves to
  `start - lookback`.

## Retiming

`settime(spec)` is the general form of the constant shift: it recomputes `:time`
per row rather than moving every row by the same amount. `spec` is either a
`Symbol` — that column *becomes* `:time`, taking over the position it already
occupied, and the old `:time` disappears — or a per-row function whose result
overwrites `:time` in place. These are `readcsv`'s two `time =` modes, applied
mid-stream. Either way the result is converted to the context's time type and
the chunk is re-clipped to `[start, stop)`. A textual result (by `istextual`, so
`Union{Missing, String}` too) or a `missing` one is an `ArgumentError` before
conversion, which would otherwise fail with a bare `MethodError`; `settime` has
no `skipmissing`, since dropping rows is `filterrows`'s job.

It ships as a causal/acausal pair, the same split as `lag`/`lead`:

- `settime` (`src/retime.jl`, exported) requires every row's new time to be
  at least its old one, so a row may only move later. Output at `t` then depends
  only on input at some `t' <= t`: **causal**.
- `CausalFrames.Acausal.settime` drops that requirement, so rows may move
  earlier and the output at `t` may carry what the input held later: **acausal**,
  and clipped at both ends of the window.

The acausal variant is the one exception to the submodule's export rule. Both
modules would otherwise export `settime`, and Julia makes a name exported by two
`using`d modules an error to use unqualified — so `using CausalFrames.Acausal`
would break the *causal* `settime` for everyone, including someone who only
wanted `futurejoin`. It is therefore defined in `Acausal` but left out of its
`export` list, reached as `CausalFrames.Acausal.settime`. That is strictly more
quarantined than the rule requires, which suits an escape hatch.

Three **independent** validity checks, all raised when the pipeline runs, none
implying another:

1. every row's new time is at least its old one (causal variant only);
2. the resulting column is non-decreasing within the chunk;
3. it does not step back across a chunk boundary.

(1) does not imply (3): with `spec = :x`, chunk 1 `time=[1,2], x=[5,9]` and
chunk 2 `time=[3,4], x=[6,7]` pass (1) and (2) in both chunks yet emit
`5, 9, 6, 7`. Nor does (1) imply (2) — a forward-only map can still reorder rows
within a chunk — and (2) implies neither, since mapping every row to `start` is
sorted, boundary-safe, and backward. So `settimechunk!` carries a `prevtime`
across chunks the way `clipchunk!` does.

`settimechunk!` is shared with the acausal variant as `shiftchunk!` is shared
with `lead`; the two differ only in a `causal::Bool` and the operator name used
in messages, one branch per chunk. It can't reuse `resolvetime!`, which renames
onto `:time` without dropping the existing one (which DataFrames rejects) and
words its errors for the file sources' `path`/`what`; only `maptime` is shared.
The per-row causality check is an explicit loop behind a function barrier over
two concretely typed vectors, since `all(new .>= old)` would allocate a
`BitVector` per chunk and lose the row index the message wants.

**The window is not widened.** `lag`/`lead` slide their upstream window because
their shift is a constant known before any data is read (`lagcontext` /
`leadcontext`). `settime`'s shift is per-row and data-dependent, so upstream runs
over `[start, stop)` unchanged and only rows *already in the window* can be
retimed. A row whose *original* time lies outside `[start, stop)` but whose *new*
time would lie inside it is never seen: for the causal variant that means rows
before `start` that would move into the window; for the acausal variant,
additionally rows at or after `stop` that would move back into it. The same fact
costs `settime` the chunk-concatenation property — loading `[a, c)` is not the
concatenation of loading `[a, b)` and `[b, c)`, because a row retimed across `b`
is clipped away by the first evaluation and never offered to the second. Only the
`prevtime` guard crosses chunks, so streaming still equals loading. If you need
the out-of-window rows, widen the context yourself; nothing can infer how far.

`settime(:time)` is legal and leaves the values alone, but it still re-clips, so
a row sitting exactly at `stop` (which frames tolerate and `summarize` emits)
is dropped. It is not special-cased into a true no-op, which would make it
behave differently from `settime(r -> r.time)`.

## Rolling windows

`addrollingcolumns(windows, ss; key, from)` is the second binary operator:
it keeps every input row and column and appends, for each named window, each
summarizer's value columns computed over that row's trailing window.
`windows` maps window names to look-backs — a NamedTuple
(`(m5 = Minute(5), h1 = Hour(1))`), a single pair, or a collection of
pairs — and each summary column is the window name prefixed onto the
summarizer's usual output name: `m5_price_sum`. A row at time `t`
summarizes the rows with time `s` satisfying `s <= t` and
`t - s <= lookback`, inclusive on both ends (the `asofjoin` tolerance
convention, not the sources' half-open one) — so under self-summarization
the row itself, and every row sharing its timestamp, is in its own window.

- **The summarized stream.** By default the summaries are computed over the
  pipeline being augmented itself: the transform is a node reading its input
  twice, once over the widened context (below) for the summaries and once
  over `ctx` for the output rows. The plan shares the two (see "Shared runs")
  whenever that is exact: always without a time look-back, and with one when
  the input is `startfree`, the output side then dropping the rows before
  `start` as `warmup` does. A run per side would compound under chaining —
  each stage running its input twice makes a chain of d stages run its source
  2^d times (issue #98: 14 stages over a 24k-row input took 11.5 minutes).
  An input whose rows depend on where its run starts (an earlier `Bars`
  stage, a `forwardfill` without tolerance, a `clock` or `head`) runs once
  per side, so the output rows are exactly the input's over `ctx`;
  `sharing(true)` on the input shares the widened run anyway, and the output
  then shows the values that saw pre-`start` history (#99's former default).
  A shared run's tee queues only the chunks one side is ahead by, and the
  lead-in is not among them: before the output side pulls at all, the
  summarized side reads the whole lead-in (whenever the context widens,
  shared or not), admitting each row into the windows and evicting against
  the newest admitted time (every output row is at or after it). The tee
  drops the lead-in from the output side's view as it passes, so the queue
  holds at most the chunk straddling `start`, and the lead-in costs only the
  rows the windows keep, at their stored width. Pulling an output chunk first
  would have the tee queue the whole lead-in, a look-back of chunks at the
  input's full width, before the windows could drop any of it.
  `benchmark/peakmemory.jl` measures it. `from` names a different pipeline to
  summarize instead, often one built from the input, which the plan shares
  the same way. Either way summarized rows relate to output rows by time (and
  key) only, never by row identity. A `Bars` window makes the output depend
  on where the run starts (it counts rows back from it), so such a stage is
  not `startfree`.
- **Context extension.** The summarized pipeline runs over the widened
  context `[minimum over windows of start - lookback, stop)`, so the first
  output row already sees a full look-back of history. Look-backs are never
  compared to *each other* (mixed `Minute`/`Hour` look-backs need not be
  comparable) — the widened starts all live in the time type, where the
  earliest is found, and a negative look-back is rejected at run time,
  generically, via `start - lookback <= start` (the `asofjoin` precedent).
  Zero look-back is legal: the window holds exactly the rows at time `t`.
- **Keys.** With `key` (a column name or collection, present in both
  inputs — validated on each side's first chunk) each row's window holds
  only the summarized rows sharing its key value, matched with `isequal`.
  `time` may not be a key.
- **Empty windows.** A window holding no rows — under a short look-back on
  a sparse stream, or a key never seen — yields the summarizers' empty
  values, so an output column's element type is the field-wise promotion of
  the summary value type with the empty value's (`Min` over an `Int` column
  gives `Union{Missing, Int}`). A summarized stream producing no chunks
  yields the empty values everywhere; with no chunk there is no schema to
  type states from, so those columns are typed from the configs alone.
- **Names.** The prefixed output names must not collide with the input's
  columns, nor with each other — distinct window names do not guarantee the
  latter (window `:a` with output `:b_x_sum` collides with window `:a_b`
  with output `:x_sum`), so uniqueness is checked over the full window ×
  output cross product, at construction time.
- **Bar counts.** A look-back may instead be `Bars(n)` (an exported type,
  `n >= 1` checked by its constructor): the window at a row at time `t` holds
  the last `n` summarized rows with time `<= t` under the row's key. Technical
  indicators are defined this way ("a 20-bar mean"), and on irregular data or
  data with gaps no time look-back is equivalent. `Bars` and time windows mix
  freely in one call.
  - *Ties.* Rows sharing a timestamp are admitted together, as under time
    look-backs, so with a tie the last `n` rows at or before `t` include the
    tied rows after the current one. That is per-row bar semantics only when
    times are unique per key, and the docstring says so.
  - *Partial windows.* A window holding fewer than `n` rows emits `missing`
    for **every** output, even `Count` and `Sum`, whose empty value is `0`:
    TA-Lib's lookback convention, and the only honest value of an `n`-bar
    statistic before `n` bars exist. This departs from time windows, where a
    partial window is just a smaller one. A `Bars` window's columns are
    therefore `Union{Missing, T}` for every summarizer, the summary type
    promoted field-wise with an all-`missing` row (`missingfields`, the empty
    values' promotion path); with no summarized chunks they are all `missing`.
  - *Context.* A bar count has no time span, so it does not widen the
    summarized context: the first `n - 1` rows of each key are `missing`.
    Time look-backs in the same call still widen it, and since the call
    summarizes one stream, a `Bars` window counts those earlier rows too.
    Reading further back is a job for [`warmup`](#warm-up), not a guess at
    how far `n` rows reach.
  - *`from`.* The count is over the summarized stream's rows under the key,
    not the augmented stream's.
  - `summarizewindows` rejects `Bars` with an `ArgumentError`: nothing needs
    it there yet, and its windows are half-open in time by definition.

The implementation is a `chunkmap` over the augmented stream that pulls
summarized chunks on demand (the `asofjoin` machinery). Times are
non-decreasing, so windows slide forward monotonically: per window and key,
rows enter in stream order and expire for good, oldest first. The window
algorithm is chosen **per accumulator**, not per call (`tiers.jl`). The
expanded prototype tuple is partitioned into tiers from the realized states,
so the weakest structure in a call slows only its own summarizers:

- **Running tier — `GroupSummarizer`s.** Each window keeps per-key running
  states (a `Dict` from key to state tuple plus a live-row count). Admitted
  rows are `update!`d in, and a per-window eviction head over the shared row
  buffer `downdate!`s rows as they age out, oldest first: O(1) amortized per
  row per window. The states are the summarizers' *windowed* states
  (`freshwindowed`), which for most summarizers are their ordinary ones; `Min`,
  `Max`, `First`, `Last` and `CountDistinct` slide a windowed state of their own
  (see "Structured subtypes"). A key's group is deleted when its last row
  leaves, and retired to a pool that the next group of any key reuses zeroed,
  so an absent key *means* an empty window, and it emits the empty values
  (`Mean` over an empty window is `missing`, never `0/0`). The floating-point
  sum accumulators use compensated summation and count nonfinite terms instead
  of folding them in (see "Summarizers"), so eviction is clean: a window
  recovers exactly once a `NaN` or `±Inf` row ages out, and finite values carry
  only the compensated round-off rather than the usual sliding-sum drift. A
  state may still ask, after a `downdate!`, to be refolded from the window's
  live rows (the co-moment does once a dominant row has left; see "Dependent
  summarizers"), and the tier then rebuilds that key's group from them.
- **Monoid tier — the other `MonoidSummarizer`s.** Each key keeps its rows
  and, per look-back, a Two-Stacks Lite queue of `combine!`d partial state
  tuples (`monoidqueue.jl`). The queue's raw half is the key's stored rows,
  shared by its windows, and its front is a vector of suffix combines over an
  older run of them, `front[j]` folding rows `j` through the run's end, with
  one `back` state folding every row since. A window is `front[lo] ⊕ back`
  for its oldest live row `lo`: order-preserved for order-sensitive states,
  since the front's rows all precede the back's. Expiry only advances `lo`,
  by the kernel's exact membership predicate `t - s <= lookback`, never a
  rearrangement of it. Once `lo` passes the front, the next query flips the
  live rows into a new front (one `update!` and one `combine!` per row) and
  zeroes the back, skipping rows that expired while in the back. Each row is
  folded into the back once and flipped at most once per window, so the cost
  is O(1) amortized per row and per query, with no allocation once a front
  has grown to its window. A query never reads a partial covering a row
  before `lo`, which is what makes an expired absorbing row (`missing`,
  `NaN`) harmless. A pushed row also expires the key's windows against its own
  time: every later query is at or after it, so this only moves expiry
  earlier, and a key that is never queried keeps only its windows' rows. The
  dead prefix is dropped once it is half the key's rows. The queues own their
  rows, so a call mixing the monoid tier with another tier stores its rows
  twice, once there and once in the shared buffer. Each front slot is a whole
  suffix's combined state, so a state that grows with its rows (a sorted
  vector, a set) takes O(window²) memory and flip work, where the segment tree
  took O(window · log window). No built-in pays this: the only built-in on this
  tier is `Product`, whose state is one scalar (a `BigInt` column excepted, its
  suffix products growing in bits), and every built-in group is invertible, so
  it slides on the running tier. Only a custom monoid, or a custom group
  reporting `isinvertible == false`, with a growing state can hit it.
- **Re-fold tier — everything else.** Each output row folds *fresh* states
  over its window's buffered rows, from that window's eviction head: one
  `update!` per in-window row per window. The always-correct baseline, and the
  oracle the other tiers are differentially tested against.
- **No tier — stateless states.** A state with no fields (every dependent
  summarizer's) folds nothing, so it needs no per-key copy: one instance
  serves every window and reads its dependencies' values at emission.

A `Bars` window reuses every tier; only membership changes. Each key keeps a
ring (`RowRing`) of its newest `n + 1` rows for the longest bar count, and a
row leaves a `Bars` window on **admission**, when a push takes it `n + 1` rows
deep: the running tier `downdate!`s it there (still oldest first, since each
key's ring is in stream order), the monoid tier's queue for the window holds
the key's last `n` rows (its `lo` is set by count, and the key's rows are
kept from the earliest `lo` among its windows), and the re-fold tier folds the
ring's newest `n`. A group's live count, the key's stored row count or the
ring's length below `n`
reports the window as `nothing`, the empty window, and the window's empty row
is all `missing`. The shared buffer holds rows only for time windows (a `Bars`
window's eviction head sits at its end, so it never pins rows, and a call with
only `Bars` windows keeps none). A widening rebuilds the rings and queues from
each key's longest suffix among the old tiers (its ring, its queues' live
rows, its buffered rows), since each is a suffix of that key's stream. The windows'
value types now differ, so the kernel peels each window's look-back, empty
row and value vector together. Measured over the benchmark's source, `Bars(100)`
costs what the matching `w25` time window does (6.0 against 5.7 ms running,
3.8 against 4.0 ms on the monoid tier), except keyed on the running tier (10.6
against 8.4 ms), where each row also looks up its key's ring.

At emission, each window takes its running group, its queue's fold and its
re-fold states for the row's key, splices them back into topological order by
a compile-time permutation (`mergestates`), and runs the ordinary
`summaryvalues` over the result, so a dependent reads dependencies from any
tier. Every tier holds the same rows per key, so any one of them decides
whether the window is empty. A call whose summarizers share one structure
compiles to the single-algorithm kernel: an absent tier's structure is
`nothing`, and its code disappears.

Measured over the benchmark's 100,000 rows (four per time unit, 100 keys),
choosing per accumulator rather than giving the whole call its weakest
summarizer's algorithm matters: an OHLC-style `[First, Max, Min, Last, Mean,
Std]` takes 15 ms at a 250-unit look-back against 52 ms through the monoid
tier alone (28 ms at 5 units). That figure predates the tier's two-stack
queues, when it was a per-key segment tree (O(log window) per query, with
log₂(window) combines per row to keep its ancestors current). The switch
halved the tier's own benchmarks (`Product` at a 25-unit look-back, 8.0 →
4.0 ms; `Bars(100)`, 7.7 → 3.8 ms; a keyed lead-in, 33 → 17 ms with peak
live memory 12.2 → 8.7 MiB).

On the queues, forcing each group onto the monoid tier still loses at
runtime, with one exception (`notes/extremes-monoid-tier.md`, 200,000–300,000
rows, ns per row end to end):

- **`CountDistinct`:** 8–42× slower, its set copied into every front slot.
- **The order statistics and `MeanAbsDev`:** 1.4–3.7× slower.
- **The co-moments:** `Std` about 1.7×, `Correlation` 2.4×.
- **The sums:** 10–60% slower.
- **The exception, the deque extremes** (`Min`, `Max`, `First` and the
  arg-extremes): 0–30% *faster* on the queue when they run alone, with
  identical output. They keep their deques anyway. In the common mixed call
  (OHLC above) the queue gains only 0–15% at runtime, and the call compiles
  both tiers' per-type machinery instead of one, which costs 9–17% of its
  first-call compile time. A queue-only call compiles what a running-only one
  does.

The partition is re-derived from the realized states whenever they are built
or widened. A widening that produces an accumulator defeating `downdate!`
(`isinvertible`) moves that accumulator from the running tier to the monoid
tier mid-stream; the queue recovers a poisoned window once the offending row
expires, where such a running state never could. The sum family, though,
counts `NaN`, `±Inf`, and `missing` terms rather than folding them in (see
Summarizers), so those widenings stay running and recover on expiry there.
No built-in accumulator becomes invertible by widening, so built-ins only
demote; a custom state that promotes gets a buffer gathered from the queues
(`monoidbuffer`). A widening rebuilds every tier from the live rows (the
buffer, or the previous queues for a monoid tier that already existed): rare,
O(live), and
correct for every transition, and the new types force a rebuild anyway. In
every tier the type-unstable setup happens once per chunk and the per-row work
sits behind one concretely typed kernel; only the (possibly heterogeneous)
look-backs peel vararg-style, the per-window tables and value vectors being
homogeneous and indexable type-stably.

## Interval summarization

`intervalize(clock, ss; key, keyset, closelast)` is the third binary operator: a
**clock** pipeline supplies interval boundaries and the data stream is
summarized over them, the same summarizer machinery as `summarize`, dropping
the input columns. Everything after `clock` mirrors `summarize`. It relates to
`summarizecycles` as a caller-chosen grid relates to the data's own
timestamps: it is that fold with the close trigger changed from "the timestamp
changed" to "a clock boundary was crossed".

- **Boundaries.** The clock's `:time` column gives `b₀ < b₁ < … < b_K` (only
  `:time` is read; other columns are ignored, and clock order is trusted to
  the chunk protocol). Each complete interval `[bₖ, bₖ₊₁)`, half-open like the
  sources' `[start, stop)`, is summarized and emitted at its **end** `bₖ₊₁`.
  This is causal: the summary at `bₖ₊₁` folds only rows with
  time `< bₖ₊₁`. Input rows before `b₀` fall in no interval and are dropped.
- **Keyless is a regular grid.** Every complete interval emits exactly one
  row, an empty one included with the summarizers' identity/missing values
  (`emptyvalue`), so an output column's element type is the field-wise
  promotion of the summary value type with the empty value's (the
  `addrollingcolumns` empty-window rule, via the shared `promotedvaluetype`).
  A data stream producing no chunks still emits the whole empty grid, typed
  from the configs alone.
- **Keyed is sparse.** Unseen keys cannot be emitted causally, so each
  interval emits one row per key present in it, sorted by key (the
  `summarizecycles` / `closecycle!` convention); an empty interval emits
  nothing.
- **Keyed with a declared `keyset` is dense.** Every complete interval emits
  every declared key, in declared order, the keys without rows with the empty
  values — the keyless grid once per key, a data stream with no chunks
  included (see "Declared key sets").
- **The trailing partial** `[b_K, stop)` after the final boundary is emitted
  only when `closelast` (timestamped at `stop`, which frames tolerate);
  otherwise its rows are dropped. An empty clock produces no output.

The implementation is a `chunkmap` over the data stream that pulls clock
boundaries on demand. The type-unstable pull (the clock iterator and its
DataFrame column accesses are opaque, as `asofjoin`'s right stream is) is
confined to the driver: before folding a chunk it fills a concrete `Vector{T}`
of boundaries up to just past the chunk's last time, so the per-row fold
kernel takes that typed vector and stays dispatch-free (JET-checked). The
buffer carries the open interval across chunk boundaries and is trimmed to the
current interval's begin; the `SummaryFold` from the summarize transforms is
reused whole (schema promotion, state building and widening — a widening
carries the open interval's accumulated state, exactly as `summarizecycles`
does across a cycle boundary).

## Window summarization

`summarizewindows(clock, lookback, ss; key, keyset)` separates *when* a summary is
taken from *what* it covers: a clock pipeline supplies the ticks, and at each
tick `τ` the rows in the trailing window `[τ - lookback, τ)` are summarized and
emitted at `τ`, dropping the input columns. It sits between two neighbours.
`intervalize` samples at ticks but covers only the gap since the previous tick;
a look-back equal to a regular clock's spacing reproduces it at every tick
after the first. `addrollingcolumns` covers a trailing window but emits a row
per row of the stream it augments, and its keys must be present on both sides,
which a bare clock cannot supply. `summarizewindows` fills that gap, per-key
windows sampled at clock ticks; fitting a model per key at every tick is the
motivating case (see "Model fitting (MLJ)").

- **Windows** are half-open: they include `τ - lookback` and exclude `τ`
  itself. That is `intervalize`'s convention, and it is what makes a summary
  emitted at `τ` fold only rows strictly before it. (`addrollingcolumns`'
  windows include their own row's time instead, because there the row *is* the
  observation being annotated.) The input runs over `[start - lookback, stop)`
  (`widenstart`, with its non-negativity check), so the first tick already
  sees a full window, and the clock over `[start, stop)`.
- **Keyless is a regular grid.** Every tick emits one row; an empty window
  emits the summarizers' empty values, so element types widen through the
  shared `promotedvaluetype`. No data at all still emits the whole grid, typed
  from the configs.
- **Keyed is sparse, with a vanish row.** Each tick emits one row per key with
  rows in its window, sorted by key, plus one row of empty values for every key
  that had rows at the previous tick and has none now. The key is then
  forgotten until it returns. Pure sparsity (`intervalize`'s rule) would leave
  a consumer that tracks the latest row per key — an `asofjoin`, or
  `applymodels` — holding that key's last summary forever. The vanish row is
  the one extra row that lets it see the summary go empty, without the
  ticks × keys cost of emitting every key ever seen at every tick. "Present at
  the previous tick" is decided from what was *emitted*, not from what was
  admitted, so a key whose rows arrive and age out between two ticks (a
  look-back shorter than the spacing) emits nothing at all.
- **Keyed with a declared `keyset` is dense.** Every tick emits every declared
  key, in declared order, a key with an empty window with the empty values. That
  makes the vanish row redundant, and the previous tick's keys go untracked;
  a data stream with no chunks still emits the ticks × keys grid (see
  "Declared key sets").

The mechanism is `intervalize`'s driver over `addrollingcolumns`' bookkeeping.
A `chunkmap` over the data stream pulls ticks on demand through
`chunks.jl`'s `IntervalCursor`. Before each chunk it fills a concrete
`Vector{T}` of pending ticks up to just past the chunk's last time (the
cursor's `pullpast!`, which `intervalize` fills its boundaries with too), so the
per-row kernel never touches the clock. For each row at time `s`, every pending
tick `τ ≤ s` is closed first — the row belongs to no window of a tick at or
before it — and then the row is admitted into a buffer of concretely typed
rows (`storerowtype`, `rowat`) with an eviction head. Closing `τ` advances the
head past the rows with `τ - time > lookback`. Flush drains the clock and
closes the remaining ticks against the buffer as it stands.

The window algorithm is chosen per accumulator, by `addrollingcolumns`' tiers
(`tiers.jl`), and re-derived whenever the states are built or widened:

- **Running**, for the `GroupSummarizer`s whose realized windowed states are
  `isinvertible`. Per-key `RunningGroup`s live in a `Dict` (keyless is the key
  `(;)`, the `rolling.jl` precedent); they are `update!`ed on admission and
  `downdate!`ed on eviction, oldest first, and a group is deleted with its last
  row (retired to a pool for reuse), so presence means rows in the window.
  Cost: O(1) amortized per row, plus a key sort per tick into a reused scratch
  vector.
- **Monoid**, for the other `MonoidSummarizer`s: `addrollingcolumns`' per-key
  two-stack queues (`monoidqueue.jl`), with one window. A row is folded into
  the key's back state on admission; at each tick every key's queue expires to
  the window start with the exact membership predicate, a key whose window
  has emptied is dropped (so presence means rows in the window, as in the
  running tier), and each survivor's window is its front suffix combined with
  its back, flipping first when the front is used up. Cost: O(1) amortized
  per row, about two `update!`s and one `combine!`, plus O(1) per key per
  tick. The queue holds one state tuple per live row, plus the rows.
- **Re-fold** otherwise. At each tick the live rows are folded into per-key
  states drawn from a `GroupTable`'s pool, emitted, and retired back —
  `closecycle!`'s protocol — at O(window) per tick. This is the path `FitModel`
  takes, and the differential-test oracle for the others.
- **No tier** for stateless (dependent) states, as in `addrollingcolumns`.

Measured over the benchmark's million rows with 1,000-unit ticks (when the
monoid tier was still a segment tree, rebuilt as windows slid and synced at
each tick), splitting a mixed call across tiers beats running it all on the
tree: the OHLC-style set
above takes 100 ms keyless and 159 ms keyed at a 5,000-unit look-back, against
127 ms and 267 ms, and 96 ms against 238 ms keyless at a 20-unit look-back
(shorter than the tick spacing, where a tree rebuilds at every tick); `Last`
alone takes 21 ms against 34 ms. The exception is keyless `[Min, Max]` alone,
about 55 ms on the deques against 46 ms on a tree (7–20% across sessions): the
deque's `update!` and `downdate!` cost 8.6–10.2 ns per tracker and row (a
`pop!` and a `push!` on each of two vectors, and the counters), where a tree
leaf and its share of the tick's recombination cost 3.1–3.6 ns, and the tree's
rebuilds and window-start searches win back only part of that. Keyed, the
deque wins (about 99 ms against 106 ms), since a hundred trees each rebuild
and search, so no heuristic chooses between them. The two-stack queues that
replaced the trees cost what a lazily synced tree did here (`Product` alone,
26.5 against 25.8 ms, within noise: about two `update!`s and one `combine!`
per row against one of each, with no rebuilds or searches) while allocating
an eighth as often (21,000 allocations against 176,000), so the mixed-call
comparisons stand. The `[Min, Max]` exception has grown. A keyless `Max`
alone on the queue takes 0.69–0.88 of its deque time at 50- and 1,000-unit
look-backs over `clock(10)` (`notes/extremes-monoid-tier.md`). It still
keeps the deque, because moving it would make the mixed calls compile two
tiers (see `addrollingcolumns` above). Keeping the deque's values
and sequence numbers in one vector for isbits values, halving its pushes and
pops, is the obvious next optimization. The buffer is compacted at every
tick's eviction (and rolling's after every row), so it stays near the window's
size rather than growing through a whole chunk.

Presence means rows in the window in every tier, so the first tier present
(running, then monoid, then re-fold) supplies the keys a tick emits, and the
others are looked up by key; each emitted row merges the tiers' states back
into topological order, as `addrollingcolumns` does. The row buffer is kept
only when the running or re-fold tier is present.

A widening that defeats `isinvertible` moves only that accumulator to the
monoid tier mid-stream, as in `addrollingcolumns`. Every widening rebuilds the
tiers from the live rows: running groups replay the buffer, queues replay the
previous queues' rows (or the buffer, if there were none), and the re-fold
table starts
empty, since it is filled only at ticks.

`summarizewindows` is **causal**: a row emitted at `τ` folds only rows with time
`< τ`. It is **stateful** in the usual sense, so streaming equals loading,
while split contexts do not compose: ticks realign to each context's start,
and the vanish rule depends on the previous tick.

## Declared key sets

Keyed output from `summarizecycles`, `intervalize` and `summarizewindows` is
sparse by necessity — a causal operator cannot emit a key it has not seen yet —
but the key set is often known up front, and the consumer wants a cell per
close and key, empty cells included: SQL's `keys LEFT JOIN data`. Without a
declaration that takes one upstream pipeline per key, `merge`d back together.
`keyset` declares the keys and makes keyed output **dense**.

- **Every close emits every declared key, in declared order** — every cycle,
  complete interval (and the `closelast` partial), or tick. A key with no rows
  gets the summarizers' empty values, so element types widen through
  `promotedvaluetype` exactly as on the keyless grid: dense keyed output is
  that grid once per key. Conversely, the keyless grid of `intervalize` and
  `summarizewindows` *is* dense output, over one declared key, the empty
  `(;)` (`nokeyset`), so the two share their kernels; that key's lookups
  compile away. Declared order rather than key order leaves the order
  to the caller and skips a per-close sort; a sorted declaration reproduces the
  sparse order.
- **The declaration fixes the key type.** The key columns take their element
  types from `keyset` (a value per key for a single key column, a tuple or
  named tuple per key for several), not from the data, which is what lets a
  data stream with no chunks still emit the whole grid (`intervalize`,
  `summarizewindows`; `summarizecycles` then has no cycles and emits nothing).
  Data keys are matched by `isequal` and `hash`, so an `Int` key column matches
  a `Float64` declaration.
- **An undeclared key is an error.** A row the transform folds whose key is not
  in `keyset` throws an `ArgumentError`. Dropping it would let a typo in the
  declaration lose data silently (`filterrows` first drops on purpose), and
  emitting it sparsely would make the key type data-dependent again. Rows the
  transform discards regardless — before the first boundary, past the clock's
  last tick, in a trailing interval without `closelast` — are not checked.
- **No vanish row.** `summarizewindows` emits every declared key at every tick,
  so the row marking a key's window going empty is redundant, and the previous
  tick's keys go untracked.

`summarizecycles` and `intervalize` keep a `DenseGroups` in place of the
`GroupTable`: a state tuple per declared slot, built once, and a `folded` flag
per slot. A row pays one lookup in the `KeySet`'s `Dict{K,Int}`, what the
sparse table's lookup costs, and a close (`closedense!`) is an indexed walk over
the slots that emits them all and zeroes only the folded ones — no sort, no
table churn, no pool. `summarizewindows` keeps its tiers' structures, whose
presence-means-rows-in-the-window invariant is exactly what the dense emission
reads (`emitdense!`, a lookup per declared key per tick in the first tier
present). When that primary tier is the running or the monoid tier, the
declaration is checked only where a key's group or queue is made, so a key's
later rows pay nothing for it; re-fold groups only at ticks, so when it is the
primary it checks each admitted row. The undeclared paths pass `nothing` for
the key set, and the checks dispatch away.

## Model fitting (MLJ)

Four exports put MLJ models inside pipelines:

- `FitModel`, a summarizer that fits a model to the rows it folds and emits a
  `FittedModel`;
- `applymodels`, which predicts a stream from a table of fitted models;
- `addpredictions`, the two composed over a rolling window;
- `modelreports`, which turns a table of models into a table of their fit
  reports.

**The dependency.** MLJ is reached through MLJModelInterface alone, a weak
dependency behind `ext/CausalFramesMLJModelInterfaceExt.jl` (see
`ext/CLAUDE.md`). It is the interface every model package implements, so
loading any MLJ model loads the extension, and it is small and pure Julia
(ScientificTypesBase and StatisticalTraits beyond stdlibs): measured on Julia
1.12, `using MLJModelInterface` after `using CausalFrames` — the package and
the extension together — takes about 0.01 s, against about 1 s for
CausalFrames itself. MLJBase is not a dependency: machines bring
Distributions, CategoricalArrays and dozens more packages, and the model-level
API (`fit`, `predict`, the data front-end `reformat`, `save`/`restore`) needs
none of them. Model *implementations* generally do need MLJBase, for
`MLJModelInterface.matrix` and friends, which is why users load `using MLJ`,
but that weight is theirs to choose. One naming consequence: MLJ (like
MLJModelInterface) exports the scientific type `Count`, so alongside it the
summarizer is written `CausalFrames.Count()`; renaming an existing export to
dodge a downstream package is not worth the breakage. As with parquet,
`src/models.jl` names no MLJ type: the extension implements five hooks whose
fallbacks live there (`ismodel`, `fitmodel`, `predictmodel`,
`savefitresult`, `restorefitresult`).

**`FitModel`** buffers the rows it folds — one concretely typed vector per
predictor and one for the response, typed from the input schema as every state
is — and fits at `value` time. A fit's cost therefore follows the host: once
per window under `summarize`, per interval under `intervalize`, per tick and
key under `summarizewindows`.
- Its output name, predictors and response are type parameters, and `value`
  builds a `NamedTuple{(N,),Tuple{FittedModel{P,M}}}` explicitly. The column
  type is thus concrete even though the fit is opaque. A `FittedModel`'s
  `fitresult` and `report` are `Any`, but they are touched once per fit and
  once per prediction group, never per row.
- It is a plain `Summarizer`, neither monoid nor group — a fit neither combines
  nor inverts — so windowed transforms re-fold for it.
- `fresh!` empties the buffers in place, keeping their capacity for the next
  window. That is safe only because `value` hands the model *copies*: a model
  that keeps its training table (a nearest-neighbour model, say) would
  otherwise see it overwritten by the next window. The copy is O(window) per
  fit, which the fit dwarfs.

**`applymodels`** is `asofjoin`'s machinery with a different assembly. The
models pipeline, narrowed to its model and key columns, is the right side of
the as-of store: `JoinState`, `pullright!`, `matchchunk!` and `joinsegment!`
are unchanged, and `JoinConfig` carries the operator's name for error messages.
- Once a chunk's matches are known, its rows are grouped by model identity (an
  `IdDict` typed at a function barrier), and each distinct model is applied
  once, to views of its rows' predictor columns — one dynamic call per model
  per chunk.
- The results are scattered into one `Union{Missing, E}` column, with `E`
  promoted across the groups.
- The predictor names come from the `FittedModel`'s type, so a model table read
  back from disk is self-describing.
- One deliberate departure from `asofjoin`: a models stream with no rows still
  appends the prediction column, all `missing`, because the caller names that
  column rather than the data supplying it.

**`addpredictions`** is `p |> summarizewindows(clock, lookback, FitModel(...);
key)` feeding `applymodels(...; strict = false)`, and its causality argument is
the composition's. Errors name `addpredictions` rather than the operators it is
built from, and its internal models column has a reserved name, so
a key may be called `:model` (issue #170). A model emitted at tick `τ` was fit on rows in
`[τ - lookback, τ)`, and a row at `t ≥ τ` uses it, so every training row is
strictly earlier than every row it predicts. That is why the windows are
half-open, and why the match need not be strict. Keyed, the vanish row of
`summarizewindows` carries a `missing` model, so a key with no rows in its
latest window is predicted `missing` rather than by a stale model; keyless, an
empty window's `missing` summary does the same. One thing causality cannot
check: the response must be observable at its row's time. A response built by
looking ahead (`Acausal.lead`) makes the whole construction look ahead, and is
the caller's explicit opt-in. Both the fitting and the predicting side read the
input, a diamond the plan shares (see "Shared runs"): one run over the
look-back's widened context, the predicting side dropping the lead-in, unless
the input depends on where its run starts, when each side gets its own.

**`modelreports`** replaces the model column with each fit's report. It is the
third value `MMI.fit` returns, normalized as MLJBase's `report(mach)`
normalizes a freshly fit machine's — `MLJModelInterface.report` over the fit
report alone, which lives in MLJModelInterface itself — so the two agree
exactly: an empty report becomes `nothing`, and a model overloading `report` is
honoured. (A machine's report also merges the reports of operations run since,
which a fit-time table cannot hold.) It is row-wise and stateless, and a
`missing` cell stays `missing`. The report stays one column rather than being
splatted into its fields: a chunk's column names must be fixed before its rows
go out, and the fields are unknown until a model has been fit, so a keyless
stream opening on empty windows would have nothing to name them from.
`addcolumns` extracts fields.

**Persistence.** `FittedModel` defines `serialize`/`deserialize` on its own type
(so not piracy) that route the fitresult through `savefitresult` and
`restorefitresult` — MLJ's `save`/`restore`. Models wrapping foreign resources
therefore survive `writejls`, and a model table read back with `readjls` feeds
`applymodels` and `modelreports` directly.

## Last row

`lastrow(; key)` folds the whole window the way `summarize` does — one pass per
chunk, nothing emitted until the input is exhausted, everything produced in
`chunkmap`'s once-only `flush` — but keeps rows rather than summaries. The output
schema is the input's **exactly**: every column, in its own position, `:time`
included.

- **Keyless** emits exactly one row, the stream's last. An input with no rows
  emits nothing at all — the asymmetry with keyless `summarize`, which always
  has an identity summary to fall back on. There is no "identity row".
- **Keyed** emits one row per distinct key value, each that key's last row,
  sorted by key (the `sortedgroups` convention shared with `summarize` and
  `closecycle!`). `time` may not be a key and key columns must be unique, both
  rejected eagerly; the key columns are checked against the first chunk.

Every emitted row is **retimed to `stop`**, which is what makes sorting by key
legal: the chunk protocol demands non-decreasing times, and equal times satisfy
it whatever the row order. Frames tolerate the closed interval `[start, stop]`,
so emitting there is allowed — `summarize` already does it. The consequence is
that the original timestamp is lost; the composable recovery is
`addcolumns(r -> (; t0 = r.time))` upstream, rather than a magic extra column.

The per-key store is join.jl's `SlotStore`, not a `GroupTable`: a `Dict{K,Int}`
of slot numbers over a `Vector{V}` of concretely typed rows, with `V` and `K`
built by `storerowtype`/`storekeytype` from the promoted input schema, and rows
read with `rowat`/`keyat`. The reasoning is "Representing a match" applied
unchanged: a `Dict{K,V}` can only answer `get` as `Union{Nothing,V}`, which
Julia heap-boxes whenever `V` is not isbits, and `lastrow` does a dict
operation *per row*, so one `String` column would cost one box per row. A
`Dict{K,DataFrame}` of one-row slices would dodge the box only because a
DataFrame is already a pointer, at the cost of a whole DataFrames `Index` plus
a one-element vector per column per key.

What `lastrow` does *not* need is the join's `found` mask: every slot a key
claims is written the same instant, so the store is never half-filled and a
widening (the join's own `widenstore`) is a plain `convert(Vector{V}, slots)`
rather than `convertmatches`, rebuilding only the dict's keys since slot
numbers don't move. Because the store is one concretely typed
vector, the flush builds the output through `rowsdataframe` over it directly:
no `vcat` of per-key frames, and so no `cols = :union` question and no promotion
pass. Element types may drift chunk to chunk, as everywhere else, and the store
tracks the promotion; column *names* may not, because the row type is fixed by
them, so a chunk whose names differ in content or in order is an `ArgumentError`
rather than an opaque `convert` failure later.

The keyless path skips the store entirely — the chunk's last row *is* the last
row so far, so it costs O(ncols) per chunk and nothing per row. Routing it
through a `K = @NamedTuple{}` store would unify the code at the price of a hash
per row for no benefit, so the fold branches on the key tuple's emptiness the way
`summarize` branches on `keyed`.

`lastrow` is **causal** — a row emitted at `stop` folds only rows with time
`<= stop` — and **stateful** in the `summarize` sense: streaming equals loading
(its stream is a single frame over `[start, stop]`), while split contexts do not
compose, since each half emits its own last row per key.

## Sorting within a cycle

`sortcycles(by; rev)` stably reorders the rows of each cycle — a maximal run of
rows sharing one timestamp — and nothing else: every row keeps its time, so the
output is non-decreasing by construction and needs no order check. It is the
within-timestamp half of an SQL `ORDER BY time, ...`, the half the sources'
`sort` deliberately does not take (see "Sorting a file source"), and what makes
a `Count` keyed on a copy of the time a rank (no transform takes `key = :time`).

- **Keys.** `by` is a column name (`Symbol` or `AbstractString`), a collection of
  names compared lexicographically, or a per-row function returning the key (a
  tuple compares lexicographically). Names are normalized to a tuple of `Symbol`s
  at construction, where an empty collection or anything that is neither a name,
  a name collection nor a function is an `ArgumentError`; a named column the data
  lacks is an `ArgumentError` at run time. `:time` is not special-cased — keying
  on it reorders nothing.
- **Order.** Stable, so equal keys keep stream order, and by `isless`, so
  `missing` sorts last. `rev` reverses the whole order, `missing` first included;
  a mixed direction is a function negating a numeric key. There are no per-key
  `rev` pairs: the function form covers the numeric case, and a descending
  text key is too rare to justify a second spelling.

The mechanism is a `chunkmap` whose one piece of state is the **open cycle**: the
trailing cycle of the last chunk is held back, because the rest of it may be in
the next one. Each chunk then emits every cycle known to be complete — its prefix
before its own trailing cycle, prefixed by the held-back pieces when the chunk
closes them. A chunk whose last time equals the open time is entirely that cycle
and is appended as a piece, uncopied. The pieces are a `Vector{DataFrame}`,
concatenated once when the cycle closes, so a cycle spread over many chunks costs
O(rows), where re-concatenating per chunk would be quadratic. Their column
names must match, checked per piece, since a changed schema can't be
concatenated into one cycle; element types promote on concatenation.
Flush emits the last cycle.

Nearly every chunk closes the cycle the previous one held back, so the emission
is built without concatenating the held-back tail onto the chunk, which would
copy every chunk twice. The closed cycle (the held-back pieces plus the chunk's
leading rows at that time, concatenated — a cycle's worth of rows) and the
chunk's own complete cycles are each sorted into a `SubDataFrame` view — over the
range when already in order, through the permutation otherwise — and the one or
two views are materialized together, one copy per emitted row. That copy is
unavoidable: the held-back tail means the emitted chunk is never the input chunk.

The keys are resolved once per sorted range — views of the named columns, or
`maptime`'s one pass of the function over views of the range, so the held-back
cycle is not keyed twice — and handed with a view of the time column to
`cycleperm!`, the function barrier. It walks the cycles of the range and, for
each longer than one row, first checks it for order (one pass over the index
range) and only then sorts that stretch of the permutation with Base's stable
algorithm, comparing key tuples read straight from the columns. The permutation
is allocated only when a cycle is found out of order, so an in-order stream
allocates nothing there; measured, Base's stable sort allocates no scratch either,
for four-row cycles or a single 100,000-row one. `rev` is resolved into a
concrete `Base.Order` at construction, so the comparison specializes on the
direction rather than branching on a `Bool`.

`sortcycles` is **causal** — a cycle is reordered using only its own rows, all at
its own time — and **stateful** across chunks, so streaming equals loading. It is
the one stateful operator that keeps the chunk-concatenation property over split
contexts: a split at `b` sends every row at `b` to the later half, so no cycle is
ever divided between two evaluations.

## Filling

`missing` enters a pipeline from three places — the schema union `merge`
builds, an `asofjoin` that found no right row, and a nullable parquet column —
and two transforms resolve it.

`fillmissing(specs...)` replaces `missing` with a per-column constant, given as
pairs, `NamedTuple`s, collections of either, or any mix. It is
row-wise and stateless: a chunk is the whole context it needs. It is also the
one transform whose output element type *narrows*, to
`promote_type(nonmissingtype(T), typeof(value))` — every `missing` is
replaced, so admitting `Missing` afterwards would be a lie. Every other type
computation in the package only ever widens (`promotetypes`,
`promotedvaluetype`), so this is deliberately its own rule and not a shared
helper. A named column whose type admits no `Missing` is left untouched rather
than copied.

`forwardfill(selectors...; key, tolerance)` replaces `missing` with the
column's last non-missing value. It keeps the `Union{Missing, T}` element type,
because the rows before a column's first value — and the rows past
`tolerance` — genuinely stay missing.

The carried state is one cell per **(key, column)**, not one row per key: a
forward fill is column-independent, so `:a` may carry from row 3 while `:b`
carries from row 7, and `lastrow`'s whole-row store cannot express that. A
cell is *updated* in place, so it is a mutable struct, and that settles the
store: a plain `Dict{K, NamedTuple}` of cells, not the `SlotStore`
[Representing a match](#representing-a-match) argues for. That store exists
because a `Dict{K, V}` of immutable rows answers every lookup as
`Union{Nothing, V}` and boxes it whenever `V` is not isbits; a lookup of a
mutable cell already answers with a pointer, as with `futurejoin`'s
`KeyBuffer`. A cell is typed at the column's
*non-missing* type, so gaining `Missing` mid-stream does not disturb it, and
the `seen` flag keeps "nothing carried yet" distinct from a column holding
`missing`, exactly as `TrackState`'s does.

A selected column whose promoted type admits no `Missing` has nothing to fill.
It gets no replacement column at all — `nothing` in the kernel's group tuple,
which folds the write away at compile time — and passes through untouched.

`tolerance` is decided per output row, against the time of the row the carried
value came from; a stale value is declined, never evicted, which is
`asofjoin`'s rule and for the same reason (a value too old for this row is not
too old for a row that shares its time). As there, `tolerance` widens the input
context to `[start - tolerance, stop)` so rows near `start` can be filled from
before the window — and, as there, without a `tolerance` there is no finite
amount to widen by, so the input sees only `[start, stop)`. The widening is the
one thing `forwardfill` must undo: `load` rejects a chunk beginning before
`start`, so the pre-window rows update the cells and are then clipped away, by
the `dropleadin!` step [`warmup`](#warm-up) uses.

Element types may move from chunk to chunk, as everywhere else, and the cells
track their promotion. The *set* of columns being filled may not: it fixes the
cell tuple's names and hence the store's type, so a chunk that changes it is an
`ArgumentError` rather than an opaque `convert` failure later — `lastrow`'s
rule, narrowed to the columns that matter here.

`forwardfill` is **causal** — the value at time `t` came from a row with time
`<= t` — and **stateful** in the streaming sense: concatenating its streamed
frames equals loading the window, while split contexts do not compose, since
the second half starts with nothing carried. With a `tolerance`, wrapping it in
`warmup(tolerance, forwardfill(…))` restores them exactly.

A *backward* fill would be acausal, and would have to buffer output rows until
the next non-missing value arrived — a `HeadProducer`-shaped operator in the
`Acausal` submodule, not a `chunkmap`. It is deliberately not provided.

## Summarizers

A summarization is split in two: a subtype of `Summarizer` holding only the
**configuration**, and a subtype of `SummarizerState` holding the **running
state**. The configuration is immutable and carries the column to summarize as
a *type parameter*, so the output column names it implies are known to the
compiler. The state is built from the input columns' element types, which is
what makes an output column's element type a consequence of the input schema
rather than an accident of the values it happens to hold.

The interface, extended by concrete subtypes (unexported — extend
`CausalFrames.fresh` etc.):

- `emptyvalue(s) -> NamedTuple` — the summary of no rows; also where the
  transforms read a summarizer's output column names before any data is seen;
- `fresh(s, intypes) -> SummarizerState` — a zero state, typed for input
  columns whose element types are given by `intypes` (a NamedTuple mapping
  column name to element type, mirroring `update!`'s row access: `update!`
  reads `row[column]` where `fresh` reads `intypes[column]`);
- `fresh(st) -> SummarizerState` — a zero state of the same concrete type,
  which is how the transforms get per-key-group and per-cycle states without
  re-consulting the schema;
- `fresh!(st) -> SummarizerState` — optional (defaults to `fresh(st)`); zero
  `st` in place and return it. Purely an optimization, and callers must use
  the returned value, so a state that cannot be zeroed in place simply returns
  a new one. It matters because the transforms zero a state tuple per cycle,
  per interval, per window query, and per window per row: see "Reusing state"
  below;
- `update!(st, row)` — fold one row (map-like, as for row functions) into the
  state; a summarizer reads whichever columns it needs, so multi-column
  summarizers need no special support;
- `value(st) -> NamedTuple` — the current summary; a summarizer may produce
  **several values**, and the NamedTuple's keys are the output column names
  and its value types the element types of the columns produced. Only ever
  called on a state that has folded at least one row;
- `value(st, vals) -> NamedTuple` — optional (defaults to `value(st)`);
  receives in `vals` the already-computed values of every summarizer earlier
  in topological order; see "Dependent summarizers" below;
- `widenstate(st, intypes) -> SummarizerState` — optional (defaults to `st`);
  see "Element types across chunks" below;
- `dependencies(s) -> Tuple` — optional (defaults to `()`); the summarizers
  whose values `s` reads in the two-argument `value`; see "Dependent
  summarizers" below;
- `inputcolumns(s) -> Union{Nothing,Tuple}` — optional (defaults to
  `nothing`, any column): the columns besides `:time` that `s`'s states read
  from a row, a row term counting under its name; every built-in declares
  them, a dependent one as `()`. `addrollingcolumns` and `summarizewindows`
  store the rows they summarize, and keep only `:time`, the keys and the
  union of the declared columns, so `fresh` sees only their types; one
  `nothing` keeps every column. The other summarizing transforms read lazy
  column-table rows, which touch only the columns a state reads, so they
  ignore it. A stored row is a NamedTuple of every kept column: an unread
  column costs a copy per row, and an unread `Union{Missing,T}` column makes
  the row type non-isbits, so every stored row is boxed. Projecting them out
  made one `Bars(14)` stage about 3x faster with a single such column, and
  over 25x with 128 of them; a chain of stages pays that cost at every
  stage, since each adds a `Union{Missing,T}` output column (issue #98: 8 chained stages over 131
  columns went from 6.7 s to 0.28 s);
- `combine!(dest, a, b)` — required of a `MonoidSummarizer`'s states (see
  "Structured subtypes" below): overwrite `dest` with the state that folding
  `a`'s rows and then `b`'s rows into a fresh state would produce. The laws:
  combination is associative, a `fresh` state is the identity on either
  side, and callers guarantee that every row folded into `a` precedes every
  row folded into `b` in stream order — which is what lets the
  order-sensitive `First`/`Last` combine. All three states are of the same
  concrete type, and `dest` may alias `a` or `b`, so implementations read
  their inputs before writing;
- `freshwindowed(s, intypes) -> SummarizerState` — optional (defaults to
  `fresh(s, intypes)`): the state a sliding window slides, which the window
  transforms `update!` as rows arrive and `downdate!` as they leave. A
  `GroupSummarizer` whose ordinary state cannot remove rows implements it
  instead. The windowed state needs `fresh`, `fresh!`, `update!`, `downdate!`,
  `value` (of the ordinary state's type) and optionally `isinvertible`; it is
  never combined or widened, since only the running window tier holds one and
  a widening rebuilds that tier from its rows;
- `downdate!(st, row)` — required of a `GroupSummarizer`'s windowed state:
  remove `row`, the **oldest** row still folded, the inverse of its `update!`.
  This is a strengthening of the plain "remove a previously folded row" a
  group inverse would be, and it is the callers' side of the contract: every
  caller evicts in the order it folded (the running tiers of
  `addrollingcolumns` and `summarizewindows` evict `buffer[head]`, and a key's
  group sees its rows in buffer order). A state may rely on it — the
  age-weighted sum knows the evicted row's weight, and the windowed trackers
  know the row is at their front — and every future caller must keep it;
- `isinvertible(st) -> Bool` — optional (defaults to `true`): whether
  `downdate!` actually inverts `update!` for the windowed state's realized
  accumulator type. The sum family keeps `NaN`, `±Inf`, and `missing` terms
  out of the running total and counts them, so they stay invertible; a state
  that folds an absorbing value past recovery returns `false`, and the window
  transforms fold that summarizer through the monoid tier's two-stack queues
  instead.

Beside the interface, `barwindow(s, n, intypes)` builds a state over the last
`n` rows for a summarizer whose own state needs a trailing window,
`barinputcolumns(s)` gives the columns such a window reads, and
`barterms(s; hoistedby)` its row terms, for the optional
`rowterms(s) -> NamedTuple` hook (defaults to `(;)`) to hoist; see "Count
windows inside a state" below.

Output column names are deterministic, formed by suffixing the column name:
`Sum(:x)` produces `:x_sum`, `Min(:x)` produces `:x_min`, and `SumPower(:x, 2)`
and `Moment(:x, 2)` carry their exponent in the suffix to produce
`:x_sumpower_2` and `:x_moment_2`; `Count()` reads no column and produces
`:count`. A row term is named like a column (`Sum(:r => f)` produces `:r_sum`;
see "Row terms"). `LinearRegression` is the one summarizer that departs from the
suffixing rule: it emits several columns, some of them model-level rather than
per-input, and takes an optional `name` prefixing all of them (see below).

Concrete summarizers provided, for an input column of element type `T`:

| Summarizer | Output column | Output type | Value over no rows |
|---|---|---|---|
| `Count()` | `:count` | `Int` | `0` |
| `CountDistinct(column)` | `:x_countdistinct` | `Int` | `0` |
| `Sum(column)` | `:x_sum` | `sum` of `T` | `0` |
| `SumPower(column, n)` | `:x_sumpower_2` for `n = 2` | `sum` of `T^n` | `0` |
| `Product(column)` | `:x_product` | `prod` of `T` | `1` |
| `DotProduct(a, b)` | `:a_b_dotproduct` | `sum` of `Ta * Tb` | `0` |
| `AgeWeightedSum(column)` | `:x_ageweightedsum` | `sum` of `T` | `0` |
| `Moment(column, n)` | `:x_moment_2` for `n = 2` | `sum` of `T^n` over `Int` | `missing` |
| `Mean(column)` | `:x_mean` | `sum` of `T` over `Int` | `missing` |
| `Variance(column; corrected)` | `:x_variance` | division result | `missing` |
| `Std(column; corrected)` | `:x_std` | `sqrt` of the variance | `missing` |
| `Skewness(column; corrected)` | `:x_skewness` | `Float64` for integers, else `float(T)` | `missing` |
| `Kurtosis(column; corrected)` | `:x_kurtosis` | `Float64` for integers, else `float(T)` | `missing` |
| `Covariance(a, b; corrected)` | `:a_b_covariance` | division result | `missing` |
| `Correlation(a, b)` | `:a_b_correlation` | division result | `missing` |
| `LinearRegression(predictors, response; intercept, name)` | `:n`, `:r2`, `:stderr`, `:intercept_beta`, `:intercept_tstat`, and `:x_beta`/`:x_tstat` per predictor | `Int` for `:n`, the division result for the rest | `0` for `:n`, `missing` for the rest |
| `Quantile(column, p; interpolation)` | `:x_quantile_50` for `p = 0.5`, one per `p` | `Float64` for integers (linear), `T` (nearest rank) | `missing` |
| `Median(column)` | `:x_median` | as linear `Quantile` | `missing` |
| `PercentRank(column)` | `:x_percentrank` | `Float64` | `missing` |
| `MeanAbsDev(column)` | `:x_meanabsdev` | as `Mean` | `missing` |
| `WindowValues(column)` (unexported) | `:x_windowvalues` | the state itself, borrowed | `missing` |
| `SortedValues(column)` (unexported) | `:x_sortedvalues` | the state itself, borrowed | `missing` |
| `CoMoment{a,b}()` (unexported, internal) | `:a_b_comoment` | `Float64` for integers, `Float16` and `Float32`, else as `Ta * Tb` | `0` |
| `CentralMoments{c}()` (unexported, internal) | `:x_centralmoments` | the triple `(m2, m3, m4)` of `float(T)`, `Float64` for `Float16`/`Float32` | `missing` |
| `Min(column)` | `:x_min` | `T` | `missing` |
| `Max(column)` | `:x_max` | `T` | `missing` |
| `MinIndex(column)` | `:x_minindex` | `Int` | `missing` |
| `MaxIndex(column)` | `:x_maxindex` | `Int` | `missing` |
| `MinWithIndex(column)` | `:x_min`, `:x_minindex` | `T`, `Int` | `missing` |
| `MaxWithIndex(column)` | `:x_max`, `:x_maxindex` | `T`, `Int` | `missing` |
| `First(column)` | `:x_first` | `T` | `missing` |
| `Last(column)` | `:x_last` | `T` | `missing` |
| `FitModel(model, predictors, response; name, verbosity)` | `:model`, or `name` | `FittedModel{P,M}` | `missing` |

`FitModel` is the one summarizer whose value is not a statistic but an object:
an MLJ model fit to the rows folded, buffered at the input's own types and fit
when the summary is emitted. It needs the MLJ extension, and its design is in
"Model fitting (MLJ)".

`LinearRegression` emits a block of columns: for `K`
predictors, `:n`, `:r2`, `:stderr`, then `:intercept_beta`/`:intercept_tstat`
with an intercept, then a `:p_beta`/`:p_tstat` pair per predictor in order —
`2K + 5` columns, or `2K + 3` without an intercept. An optional `name` prefixes
all of them, which is how two regressions coexist in one call; without it they
collide on `:n`, `:r2` and `:stderr` and the name-keyed deduplication rejects
them. The statistics share one element type; `:n` is the `Count` dependency
renamed, `Int` and never `missing`. No rows gives `missing` statistics and
`n = 0`; a `missing` input gives `missing` statistics and the honest count; a
rank-deficient system (collinear predictors, or `n ≤ K`, `n ≤ K + 1` with an
intercept) gives `NaN` rather than raising, as `Correlation` does for one row;
and with no residual degrees of freedom the coefficients and `:r2` are exact
while `:stderr` and the t statistics are `NaN`. Without an intercept `:r2` is
the uncentered R², as is conventional.

`Min`/`Max`/`First`/`Last` produce the input column's element type verbatim;
all four are backed by one shared state type, parameterized by the combining
function, and slide one shared windowed state (see "Structured subtypes").

`MinIndex`/`MaxIndex` give *where* the extreme is, as the number of rows since
it (`0` for the newest row) — an absolute row number means nothing in a stream —
so they are `Int` whatever the column. This is the basis of Aroon and TA-Lib's
`MININDEX`/`MAXINDEX`. Of tied extremes the most recent wins, and `NaN` and
`missing` are extremes as they are for `Min`/`Max`, so their position is
reported until they leave the window. `MinWithIndex`/`MaxWithIndex` emit the
extreme and its index from one state, which is the point of them: `Max` and
`MaxIndex` side by side fold two (deduplication is by output name, and nothing
fuses them behind the caller's back), and `Max` with `MaxWithIndex` collide on
`:x_max`. All four share an ordinary state, `IndexState` — the extreme, its
rows-since and the count of rows folded, which `combine!` shifts the older
side's position by, the newer side winning ties — and slide the `Min`/`Max`
deque, which already numbers its rows; a type parameter picks which of value,
index or both `value` reports. Measured over a million rows on one thread,
`MaxWithIndex` against `Max` and `MaxIndex` is 51 against 66 ms in a 25-unit
`addrollingcolumns` and 36 against 53 ms in a 5000-unit `summarizewindows`:
less than half, since emitting the columns costs the same either way. The index
parameter left `Min` and `Max` within run-to-run noise.

TA-Lib (at `2aa8eb0`) isn't one rule to match. `ta_AROON.c` takes the most
recent of tied extremes, as here. `ta_MAXINDEX.c`/`ta_MININDEX.c` take the newest
tie as a row arrives (`>=`) but the oldest when they rescan after the extreme
leaves the window (`>`), so which tie they report depends on history; no
associative summarizer can reproduce that, and these don't.
`Sum` and `SumPower` produce the element type `Base.sum` would: small signed
and unsigned integers widen (`Int32` sums to `Int64`, `Bool` to `Int64`,
`UInt8` to `UInt64`), everything else keeps its type (`Float32` sums to
`Float32`). Their accumulator is built at that width up front, so the fold is
a plain `+` that cannot overflow the way accumulating in the input's own type
would. `Product` is the same story with `Base.prod`'s widening and a `*` fold.

The whole sum family (`Sum`, `SumPower`, `DotProduct`) is backed by one
shared state, `AccumState`, whose storage is plain or compensated (below) and
which is parameterized by a *term functor* (the same idiom as the
`Min`/`Max`/`First`/`Last` state's combiner, applied to the folded quantity):
the functor's type names the family and its input
columns (`ColumnTerm{:x}`, `PowerTerm{:x}`, `PairProductTerm{:a,:b}`), its
fields carry runtime config (`SumPower`'s exponent), and `update!` inlines
it statically. Every term is formed *in the accumulator's widened type* —
`SumPower` raises the widened value to the power, `DotProduct(a, b)`
multiplies widened values — so a per-row power or product cannot overflow
the way computing it in the input columns' own types would.

Carrying the exponent in a field is what makes `PowerTerm` the slow one: `^`
cannot specialize on a runtime value, so every row pays a general power where a
move or a multiply would do. `SumPower(c, 1)` and `SumPower(c, 2)` therefore
borrow the terms that hold their exponent in the *type* — `ColumnTerm{c}` and
`PairProductTerm{c,c}` — which is worth roughly 3× on the fold, and matters
well beyond `SumPower` itself since `Moment(c, 2)` depends on the squared power
sum. This is
an implementation detail: the output column keeps its own name and the
accumulator type is unchanged (`powertype(T, 1) === sumtype(T)` and
`powertype(T, 2) === dottype(T, T)`), so no schema changes. The term value is
bit-identical to `x^n` at `n = 1` and for integers; at `n = 2` over floats
`x * x` is the correctly rounded square, which the runtime `^` can miss by 1
ULP for inputs whose square lands near underflow (how often depends on the
CPU's FMA support, so the tests bound the difference rather than asserting
where it falls). That doesn't disturb what the compensated storage relies on,
since it classifies NaN and ±Inf *terms* and carries the sign of zero, and no
nonfinite or signed-zero case differs. `notes/sumpower-terms.md` records the
measurements.

When the realized accumulator type is a fixed-precision float (a non-BigFloat
`AbstractFloat`), the sum accumulators (`Sum`, `SumPower`, `DotProduct`) switch
to compensated storage, a `Compensated` in place of the plain total (the
storage type is a parameter of the one state, and every fold operation
dispatches on it): Kahan-Babuška-Neumaier summation over the finite terms
only, with `NaN`, `+Inf`, and `-Inf` terms counted in separate `Int` fields
rather than folded in. The classified term is the folded one — the value after
`SumPower`'s power, the per-row product for `DotProduct` (so `Inf * 0.0` counts
as a `NaN` term). `value` reconstructs the IEEE result `Base.sum` would produce
(any `NaN`, or infinities of both signs, gives `NaN`; one infinity sign gives
that infinity; otherwise the compensated total), at the same declared element
type as the plain state, so nothing downstream can tell the representations
apart. Keeping nonfinites out of the running pair is what makes `downdate!` a
clean inverse for rolling windows: subtracted naively, a `NaN` absorbs and an
evicted infinity leaves `Inf - Inf = NaN` behind. BigFloat is excluded because
compensation buys nothing at arbitrary precision and a non-isbits compensated
pair would allocate on every row.

Compensation has a limit under a window, though: the compensation term is a
plain float, so once it holds the round-off of a term far larger than the
rest, it loses whatever lies far below that, and the loss stays after the term
has gone (issue #97; pandas GH#52407's `3e-16` among values down to `1e-73`
left a `Bars(3)` sum off by 4e-4, and the windows that should have read
`2e-51` read `0`). So the *windowed* float sum state (`freshwindowed`) stores
a `Tracked` instead, the `Compensated` plus `peak`, its largest finite
`|term|`, and `mag`, a plain `Σ|term|` over the live finite terms (the sum
itself may cancel to near zero), and asks to be refolded from the window's
live rows once `peak` exceeds `2^10 · mag`, as the co-moment does (see
"Dependent summarizers", which describes the refold). Only the windowed state
tracks: on every path, it cost `summarize` 8-24% and the running sums 11%,
for folds that never remove a row.

A `Missing`-admitting column gets the same treatment for `missing` that the
compensated storage gives nonfinites: a type flag `M` on the state holds the
accumulation at the *non-missing* type and counts the `missing` terms in an
`Int`, folding only present terms in (without the flag the count stays zero
and every test of it compiles away).
`value` returns `missing` while that count is positive and the ordinary
reconstructed total otherwise, at the declared element type `Union{Missing, A}`.
The count subtracts away under `downdate!`, so the accumulator stays invertible
and a rolling window recovers on the running path once the missing row expires
(no demotion to the monoid tier).
The accumulation field is never itself `Union{Missing, …}`; only the `value`
return is. `widenstate` carries the whole representation across schema
promotions — plain→compensated storage (an `Int` column promoted to float),
and, when `missing` first appears, onto the counting path (missings start at
zero, the existing total carried) — by rebuilding the state for the new types
and carrying the accumulator across with `widenacc`.

A column whose element type is exactly `Missing` has no non-missing type to
accumulate at (`sumtype(Missing)` and `prodtype(Missing)` are `Missing`), so
the sum family, `CoMoment`, `AgeWeightedSum` and `Product` fold it into a `MissingState`
instead. That state only counts rows, its value is always `missing` (the output
column is `Missing`, as `Base.sum` of such a column is), and a fresh one is
still the identity. When a later chunk widens the column, `widenstate` builds
the ordinary state for the new type and hands it that count as its `missing`
terms, so a window still holding those rows stays `missing` until they leave.

`AgeWeightedSum(column)` is the sum family's one accumulator that the term
functor cannot express, because its update reads its own running total: it
folds `Σₖ k·yₖ`, where `k` is the row's age in rows (`0` for the newest). With
`Sum` and `Count` that gives the linearly weighted moving average,
`(n·Σy − Σk·y) / (n(n+1)/2)`, and least squares on the row number, as
fieldless dependents. Its state carries its own count `n` and `S₁ = Σy`
beside `S₂ = Σk·y`, since a state cannot read a sibling's: a new row adds `S₁`
to `S₂` (every row ages by one) and then joins `S₁` at weight `0`;
`downdate!`, handed the oldest row by the law above, takes back its weight
`n − 1`; and `combine!` ages `a`'s rows by `b`'s count,
`S₂ = a.S₂ + a.S₁·b.n + b.S₂`. It uses the sum family's representations: an
exact plain state for integers, and for fixed-precision floats Neumaier
compensation over `S₁` and `S₂`, with `S₁`'s counters classifying each raw
`NaN`/`±Inf` input once. The products `(n − 1)·y` and `a.S₁·b.n` enter `S₂`
error-free (an fma two-product, its error added to the compensation): a rounded
weight would lose the same error on every slide of a flat series, so a windowed
sum drifted linearly with the number of rows slid (issue #94). `S₂`'s nonfinite
terms are `S₁`'s less the newest row's, whose weight is `0`, so a nonfinite
value contributes nothing until a later row ages it (a weight of zero is exact,
not IEEE's `0·Inf = NaN`), and a window recovers once it leaves. A `missing` input is counted as the sum
family's state counts it, through the same type flag `M`.

A dominant finite row is another matter (issue #97). `S₁`'s compensation
loses what lies far below that row's round-off, as the sum family's does, and
`S₂` adds `S₁` on every row, folding the loss in again each time: a `1e16`
spike left a `Bars(5)` age-weighted sum 76% wrong after it had gone, and
GH#52407's tiny values read `0`. So the windowed state (`freshwindowed`, a
type flag `W`) keeps the largest finite `|y|` and a plain live `Σ|y|` and asks
to be refolded once the first exceeds `2^10` times the second, as the sums do.
That costs the windowed state about 7% (`Bars(100)`, 55 against 59 ns/row) and
the ordinary one nothing.

The sums are unshifted, so the centred cross term of a fit on the row number,
`Σk·(y − ȳ) = S₂ − S₁·(n − 1)/2`, cancels when the spread is small against the
level: each read-back value is rounded at the level's scale (issue #157,
relative error 3e-6 for a spread of `1e-5` at `100`). A shifted form, folding
`Σk·(y − K)` and `Σ(y − K)` and recentring as `CoMoment` does, was proposed
and not built: the row number is a column away (a running `Count`), and
`Covariance`, `Correlation` and `LinearRegression` on it already fold the same
term from a shift, accurate to about `1e-16` on that series. The Recipes
page's "Regressing on the row number" shows the form; it skips `missing` rows
where `AgeWeightedSum` is `missing`. A second shifted state would duplicate the
co-moment's recentring and refold machinery, and its compile time, for no
accuracy the co-moment lacks.

`CountDistinct` is the one summarizer that departs from both of the rules
above, and the one whose state is not O(1). It holds a `Set` of the values it
has seen, so folding `n` rows costs O(distinct) memory rather than a few fields
— the reason its docstring says so, since nothing else in the package makes a
caller think about the cardinality of a column. And a `missing` does not poison
it: `missing` is pushed into the set like any other value and the output column
is `Int`, never `Union{Missing, Int}`. The distinction is that the poisoning
rule exists because a total with an unknown term is unknowable, which a
*count of distinct values* never is — you know exactly how many distinct things
you saw, `missing` among them. `count(DISTINCT x)`'s null-skipping is a
`filterrows` upstream.

It is a group through its windowed state. The ordinary state's `Set` combines
(set union is a lawful monoid) but cannot remove a row: whether the row's value
still appears elsewhere in the window is unknowable from the set. The windowed
state counts the rows per distinct value in a `Dict{T,Int}` instead and drops a
value when its count reaches zero, so a sliding window costs O(1) per row where
the monoid tier would copy a set on every combine (7.2 ms against 239 ms over
the benchmark's 100,000 rows at a 25-unit look-back, measured on its former
segment tree. On the two-stack queues it is still 8–42× slower:
`notes/extremes-monoid-tier.md`). The two stay separate
because the count costs the folds that never remove a row: incrementing a count
through the public `Dict` API hashes twice per row, which measured 1.4–1.7×
slower than `push!` on a Set over a million-row fold (1.62× for 100 distinct
`Int`s, 1.39× for 100,000, 1.71× for 1,000 `Float64`s, 1.56× for 100
`String`s). A single-hash increment needs `Base`'s non-public `ht_keyindex2!`,
so `summarize`, `intervalize` and the cycle folds keep the `Set`.

The order statistics are the other summarizers whose state is not O(1). One
accumulator, `SortedValues(column)` (unexported, but documented so an outside
summarizer can depend on it), keeps the column's values in a sorted `Vector`,
and `Quantile`, `Median` and `PercentRank` are fieldless dependents reading it.
A sorted multiset is a lawful group: an insert is undone by deleting one copy,
and two multisets merge, so every order statistic of a window stays on the
running tier at a binary search plus a memmove per row (`insert!`/`deleteat!`
shift the shorter side), never a re-fold. It is O(window) memory per key, as
the windowed `First` is. It is a sorted `Vector` rather than a balanced tree or
skip list, which keeps it cache-friendly and dependency-free. Measured with
`addrollingcolumns` of `Quantile(:x, 0.5)` over 200,000 random `Float64` rows,
single-threaded:

| window (rows) | 10 | 100 | 1,000 | 10,000 | 100,000 |
|---|---|---|---|---|---|
| `Quantile`, ns per row | 149 | 186 | 278 | 741 | 5,500 |
| `Sum`, ns per row | 67 | 48 | 48 | 50 | 50 |
| re-fold, ns per row | 411 | 4,915 | — | — | — |

The memmove only dominates past about ten thousand rows, where a tree would pay
off; that is unmeasured, since indicator windows are far shorter.

Its value is the state itself, *borrowed* as `queuestates`' scratch is:
dependents read it within the emission
and the projection drops it, so emitting allocates nothing — and requesting it
as an output column would alias one state across every row, which its
docstring forbids. `combine!` merges into a scratch vector and swaps it in, so
`dest` may alias either input.

`missing` and NaN are counted rather than stored, as the sum family counts
them, so the vector is totally ordered by `isless` (±0.0 stay distinct; equal
values are `isequal`, so which copy `downdate!` removes does not matter). A
`missing` in the rows gives `missing` and a NaN gives NaN — `Statistics.median`'s
propagation, where `Statistics.quantile` raises — and both recover once their
row leaves a window.

`Quantile(column, p)` takes one probability or several, one output column each
named by its percentage to twelve significant digits (`:x_quantile_2_5` for
`0.025`); several `Quantile`s of a column share the accumulator by the
name-keyed deduplication. `interpolation = :linear` is `Statistics.quantile`'s
default type 7, written out rather than called because `quantile(v; sorted =
true)` still scans the whole vector for NaN and `missing` per call; it follows
Statistics 1.11.5's `fma` form, which older Statistics releases differ from in
the last bit. `:nearestrank` is TA-Lib's `PERCENTILE` (at its pin `2aa8eb0`):
the `k`-th smallest value for the smallest `k` with `k/n ≥ p`, which TA-Lib
computes as `ceil(P·n/100)` in exact integer arithmetic. `ceil(p·n)` in floating
point would be one rank high where `p·n` rounds up across an integer (`0.07 ·
100`), so the rank is corrected until `k/n`, correctly rounded, is compared with
`p` directly — equal whenever the exact ratio is `p`'s decimal. Like `Variance`'s
`corrected`, the interpolation is not part of the name. `Median(column)` is the
linear quantile at `0.5` under its own name.

`PercentRank(column)` is `count(v < newest) / (n − 1)`: TA-Lib's `PERCENTRANK`
compares the newest value strictly against the `N` rows before it and scales by
100, so this is that divided by 100 over a window one row longer, and Excel's
`PERCENTRANK.INC`. A single row is `0/0 = NaN`, as a one-row corrected
variance is. It reads the newest value from `Last(column)`, which is a group
through its windowed state, so a call containing it stays on the running tier.

`MeanAbsDev(column)` is the mean absolute deviation about the mean,
`Σ|x − mean| / n`. That is Excel's `AVEDEV`, TA-Lib's `AVGDEV` and the
deviation in TA-Lib's `CCI`. It cannot be a group of its own: the deviations
are taken from the current mean, so every row's term changes whenever a row
enters or leaves. It is instead a dependent over `Mean` and the window's
values, and it stays on the running tier. Each emission scans the values once,
a sum of `abs(v − mean)` in an `@simd` loop, which is O(window) per row. TA-Lib pays
the same cost, and an indicator's window is short. The mean is the compensated
`Mean`, so the deviations are taken from the correctly rounded centre, not a
drifting running sum. `missing` and NaN propagate as for the order statistics.

The scan needs every value but not their order, so the values come from their
own accumulator, `WindowValues(column)` (unexported, documented like
`SortedValues`), rather than from the sorted one. It keeps them in arrival
order in a `Vector` with a moving head: `update!` appends, and `downdate!`
advances the head, which the oldest-first law makes exact, compacting once the
dead prefix is half the vector. Both are O(1) amortized, where the sorted
vector pays a binary search and a memmove per row. `missing` and NaN are
counted, not stored, as `SortedValues` counts them; its value is the state
itself, borrowed. Measured with `addrollingcolumns` over 200,000 random
`Float64` rows:

| window (rows) | 14 | 100 | 1,000 |
|---|---|---|---|
| `Mean`, ns per row | 72 | 79 | 64 |
| `MeanAbsDev` over `SortedValues`, ns per row | 175 | 205 | 413 |
| `MeanAbsDev` over `WindowValues`, ns per row | 98 | 86 | 180 |

The cost is a second O(window) copy of the column in a call that also has an
order statistic of it. A sorted vector would earn its keep only with prefix
sums, which would make the deviation O(log n); `SortedValues` keeps none.

`Sum`, `SumPower`, `Product`, `DotProduct`, and `CountDistinct` have an
identity element, so they summarize no rows as `0` (`Product` as `1`). The
others do not, and yield `missing` instead — reachable only
through a keyless `summarize` of an empty input, since every key group and
every cycle folds at least one row before emitting. That case is answered by
`emptyvalue` and is also the one case with no type to speak of: the chunk
protocol never yields an empty chunk, so an input with no rows carries no
schema and no state is ever built for it. `SumPower(column, 1)` produces
`:x_sumpower_1`, deliberately distinct from `Sum(column)`'s `:x_sum`, so the
two never collapse under the name-keyed deduplication described below.

### Element types across chunks

A column's element type may differ from one chunk to the next (`Int` in one,
`Float64` in the next). The summarization transforms therefore track the
promotion of every input type seen so far and call `widenstate` when it
changes, rebuilding a state for the wider type and carrying its accumulated
value over. Summaries emitted before the
widening keep the narrower type, which frames already tolerate (see "Core
types"), and `DataFrame(cf)` promotes them on concatenation.

### Typing and performance

The two properties are the same mechanism. Because a state's fields are
concrete, `value(st)` returns a concretely typed NamedTuple, so the rows the
transforms collect are concretely typed, so `DataFrame` receives a known
Tables.jl schema and builds typed columns directly — there is no conversion
pass over the output.

The transforms exploit this with a **function barrier** per chunk. The
type-unstable setup — reading the schema, building or widening the states,
turning the chunk into a column table — happens once per chunk; the folding
kernels then take concretely typed arguments (a *tuple* of states, never a
`Vector{Summarizer}`; a `GroupTable{K,S}` of key groups with both parameters
concrete, the key names carried in a `Val`) and specialize, so the per-row
work compiles to direct field access with no dispatch or boxing. Folding a
million rows allocates on the order of kilobytes.

Keys are typed by their columns, not by their values. Every keyed store — a
`GroupTable`, a join's or `lastrow`'s `SlotStore`, a rolling or window
transform's groups — is keyed by `storekeytype` of the promoted schema, and
each row's key is built straight into its columns' types (`keyat` over a
column table, `keyvalues` over a row). A key column typed
`Union{Missing,String}` thus gives keys of that field type whether a row holds
a string or `missing`: a key typed from its values would be narrower than the
store's, and converting it on every lookup allocates per row (issue #114).
For the same reason keys are ordered by `keyisless`, which compares field by
field, rather than through the tuple of their values, which is not inferred
for a `Union` field.

Base hashes a `NamedTuple` through that same tuple, so from four fields with
one admitting `missing` (two on Julia 1.10) every lookup in a plain `Dict`
allocated a tuple and two boxed hashes (issue #116). Every keyed store is
therefore a `KeyDict`: a `Dict` storing each key wrapped in a package-owned
`Key`, whose `hash` and `isequal` go field by field, so each field's `Union`
splits. The wrapper stays inside the dictionary — keys go in and come out
as plain NamedTuples — so emission and ordering never see it (only the
`KeyError` of a lookup on an absent key, an internal bug, shows it; a clean
one would cost a second hash per lookup).
`isequal` and `hash` agree across NamedTuple types with the same names, so a
lookup key of narrower or numerically different types (an `Int` against a
`Float64` key) still finds its entry without conversion; only an insert
converts, a no-op for keys built in the store's type, and as Base's `Dict` does
it refuses a conversion that changes the key (a `Float64` into a `Float32`
field), which would otherwise merge distinct keys. Keys compared outside a
store, as the refold and window-close scans do, go through the same
field-by-field `keyisequal`.

One consequence worth knowing: more than about 32 summarizers in a single
call — counting hidden dependencies after expansion — exceeds Julia's tuple
inference limits, and the fold degrades to dynamic dispatch. It stays
correct, just no longer specialized. The window transforms hold one tuple per
tier, which only helps, but still merge them into the whole topological tuple
at emission.

### Reusing state

A state tuple is *zeroed*, never rebuilt, wherever that happens more often than
once per chunk. States are small mutable structs, so building one per cycle or
per row is a heap allocation per summarizer on the hottest paths there are:
`summarizecycles` closes a cycle per timestamp, `intervalize` an interval per
boundary, and `addrollingcolumns` queries a window per row per window. `fresh!`
is what makes that free, and the four places that use it are `foldcycles!`,
`closedense!` (the declared-key cycle and interval close, the keyless interval
grid's too, which zeroes only the slots that folded rows), the monoid tier's
queues, and the re-fold window kernel.

Three structures own reusable scratch rather than allocating it per use:

- a monoid-tier queue (`PartialQueue`) holds the scratch state tuple its
  query combines into, so `queuestates`' result is **borrowed**: valid until
  that window's next query, which is all its callers need, since they read it
  straight through `summaryvalues` (when the back is empty the result is the
  front's own suffix, equally borrowed). Its front vector grows only when a
  flip needs more slots, and every later flip zeroes and refills the same
  state tuples, so a steady window allocates nothing; the key's rows are
  compacted in place once the dead prefix is half of them;
- the re-fold window kernel threads one state tuple through its window
  recursion for a whole segment;
- a `GroupTable` — the per-key state tuples of the keyed transforms — carries a
  reused key-ordered emission buffer and a pool of retired state tuples, so
  closing a cycle neither collects a fresh vector to sort nor leaves the next
  cycle to rebuild a state tuple per key. `summarize` and `addsummarycolumns`
  never close their table and leave both buffers empty. The window
  transforms' running tier pools its retired groups the same way, which
  matters because a windowed tracker owns vectors: a key whose window empties
  and refills reuses them rather than growing new ones.

A retired or borrowed tuple is only ever handed out again after `fresh!`, and
by then `summaryvalues` has copied the values it held into the emitted row.

### Prototypes and deduplication

The summarizing transforms take one summarizer or a collection, plus an
optional `key` giving a separate summary per key value (emitted sorted by key,
or in declared order under a `keyset`; see "Declared key sets"). They treat the given summarizers as *prototypes*: they only ever
mutate `fresh` copies, one per key group (and, for `summarizecycles`, per
cycle). Before running, prototypes are **deduplicated by configuration**:
identical configurations (`isequal`, or one immutable type equal field by
field, since Base's `isequal` falls back to `==`, whose own fallback `===`
would tell apart two equal `Vector` fields) with the same output names
collapse to one shared instance.
Two different configurations never share a name (issue #149):

- The *requested* summarizers emit their own names, which must be pairwise
  disjoint, so two that share one (`Variance(:x)` and `Variance(:x; corrected
  = false)`, or `Max(:x)` and `MaxWithIndex(:x)`) are an `ArgumentError`
  naming the transform, never a silent choice of one. The requested names must
  additionally be distinct from `:time` and the key columns.
- A *hidden* dependency keeps its names unless a requested summarizer, or a
  hidden dependency met earlier in topological order, already claims one. It
  is then **renamed** to private names (`#dep#i#name`), and the summarizers
  depending on it read it there, so a wrapper's dependencies (a test's
  `Opaque(Count())`) beside the plain `Count()`, or a custom dependent over
  `Variance(:x; corrected = false)` beside a requested `Variance(:x)`, fold
  apart and each reads its own. A summarizer reading a name resolves it to
  its nearest dependency declaring it, breadth first, so one reading its
  dependency's dependency by name (a dependent over that custom dependent,
  reading `:x_variance` too) still gets the population variance. Two different
  configurations declaring a name at a summarizer's nearest depth for it
  (`Variance(:x)` and `Variance(:x; corrected = false)` as two dependencies,
  or one under each of two dependencies) are an `ArgumentError`, since either
  could be the one it reads; this rejects such a set even when the summarizer
  reads neither. A renamed summarizer hoisting `barwindow`
  terms shares its scope with the summarizer it clashes with, so a different
  function it hoists moves apart (see "Hoisted row terms"). The rename is the internal `Scoped` wrapper,
  one type per structural supertype so tiering is unchanged, over a
  `ScopedState` that delegates every state operation; its two-argument
  `value` aliases each renamed dependency back under the name the inner
  summarizer reads, then renames the inner value's names (a value whose names
  don't change is passed on as it is). Both steps are projections built over
  the declared field types from names in type parameters, so they infer, and
  a `Union{Missing,_}` field stays one rather than being typed by its value;
  moved terms reach the window through a row view relabelling them for
  `getproperty`, so no row is copied. A fieldless
  inner state keeps the wrapper a singleton, so a renamed dependent still takes
  the derived tier. A set with no clash has no wrapper, so it compiles as
  before.

The same pass
unwraps row terms (below) at any depth, dependencies included, and collects
them by name.

### Row terms

Every summarizer constructor but `FitModel`'s takes a `ColumnSpec` wherever it
takes a column (one `ColumnSpec` per column argument, never a method per
Symbol/Pair combination): a
column name, or a *row term* `name => f`. A row term is a **virtual input
column**: `name` holds `f(row)` for each row, and the summarizer is built over
`name` exactly as over a real column, so `Sum(:mfv => f)` is `Sum{:mfv}`, emits
`:mfv_sum` by the ordinary suffixing rule, and `DotProduct(:tp => f, :volume)`
canonicalizes by `:tp` like any column name. Many sums are of a per-row
expression (a range, a money-flow volume, a typical price times volume), and
without row terms each needed an `addcolumns` step that widened every chunk
with a scratch column, leaked it into the output unless dropped, and could not
be declared by a dependent summarizer.

The constructor gets the summarizer from the names and hands it, with the
specs, to `withterms`, which returns it unchanged when no spec is a pair and
otherwise wraps it in the unexported `Termed` carrier. `Termed` forwards only
`emptyvalue`; `prototypes` strips it and returns the collected terms alongside
the prototypes, so no state, tier or kernel ever sees one, and a summarizer's
structure (`GroupSummarizer` and so on) is untouched. Because stripping happens
during expansion, a custom summarizer's `dependencies` may return a `Termed`
summarizer, which is how a downstream package declares a hidden term. A custom
summarizer may also return terms from the `rowterms(s)` hook, collected beside
its constructor's (the `Termed` carrier's) and under the same rules; it exists
to hoist a count window's inner terms (see "Count windows inside a state").

Per chunk, each summarizing transform builds its input with `terminput`: the
chunk's column table merged with one vector per term, computed behind the
`termvalues` function barrier. `f` is called on each row as a `NamedTuple` of
the input columns (`rowat`, built field by field into the row type), the row
an unhoisted count window evaluates its terms on, and one helper, `termtype`,
infers over that row type for both, so a term relying on the row being a
`NamedTuple` (`Tuple(r)`, `r[1]`, a method taking `::NamedTuple`) types and
behaves alike hoisted or not (issue #107; it once saw a `Tables.ColumnsRow`
here). Only the field set can still differ: an unhoisted window's row also
carries the call's other top-level terms (they are in its `intypes`), a
hoisted term's only the input columns, so `Tuple(r)` or `keys(r)` differs
when a call has other terms. A term's vector is typed by
`promote_op(f, rowtype)` when that is concrete or a `Union` of concrete types,
and by its values (the comprehension `addcolumns` uses) only when inference
gives up (`Any` or an abstract type, as for a closure over an untyped global).
Typed by its values, a term was data-dependent: `r -> r.x > 2 ? r.x : 1` gave
`Float64` in a chunk where every row took one branch, `Real` (boxing every
stored row) in a chunk mixing both, and its type could change between chunks,
causing needless widenings (issue #103). Inferred, it is `Union{Float64,Int64}`
in every chunk and changes only when an input column's type does. The input
types are read from the merged table, so a term widens through the ordinary
`widenstate` path. `addcolumns` stays value-typed: for a NamedTuple-returning
function, inference can give the concrete `NamedTuple{(:a,),Tuple{Any}}`, an
`Any` column where the values would narrow. It uses inference only where that
can't change a column's type: when `promote_op` gives a NamedTuple whose fields
are all concrete, every row's value has exactly that type, so `addcolumns`
writes each field straight into its own typed column (`mapcolumns`, the loop
`rowsdataframe` unzips rows with) instead of
collecting a vector of rows and splitting it, giving the columns the values
would. Any other result type (an abstract or `Union` field, a `Union` of
NamedTuples) takes the value-typed comprehension. There the names are checked
on every row, since a DataFrame built from rows takes its columns from the first
one and would drop a later row's extra field silently (issue #166); a row may
order them differently, being matched by name. The direct path
halves the per-chunk memory, and on 1M rows it cut the transform's own time by
a third (issue #144). It is also why `addcolumns` has no columnar form taking
whole column vectors: that form would be no faster, and a function over a
chunk's whole column could read rows later than the one it computes
(`x .- mean(x)`), so its output would depend on where the chunks split and
would not be causal.
Everything downstream — compensation, nonfinite and `missing` counting,
the running tier's eviction, rolling buffers — sees an ordinary column, and
`f` runs once per row however many summarizers read the term. The cost is one
vector per term per chunk, never per row. The term columns exist only in the
summarizers' input, never in a transform's output.

The row a term sees carries every input column, which has a cost on a wide
table (issue #112). When `f` inlines into `termvalues`, the compiler drops the
fields it never reads, so the row costs what the term reads. When it doesn't
(it is large, recursive or `@noinline`), every field is built for every row,
so the cost grows with the table's width. On `-t 1`, `summarize` over 100k rows
with a `@noinline` term paid 0.4 ms over an inlined one on a narrow table,
6.8 ms with 40 more `Float64` columns and 14 ms with 40 more
`Union{Missing,Float64}` ones. The cost is accepted. A lazy row wrapper would
break #107's promise that a term sees a `NamedTuple` (`Tuple(r)`, `r[1]`), and
the fields a term reads can't in general be known, since it may call
`Tuple(r)`. Each of these removed the penalty in that measurement:

- marking the term's own definition `@inline` (an `@inline` at a call inside
  it is not enough, since the row is still passed on);
- keeping the term a small function that reads its fields and passes them to a
  helper (`r -> g(r.x, r.y)`);
- narrowing the input with `selectcolumns` upstream, where the transform's
  output drops the input columns anyway (`summarize`, `summarizecycles`,
  `intervalize`, `summarizewindows`);
- computing the value with `addcolumns`, whose `Tables.rows` rows are lazy,
  then summarizing it as a real column.

The user-facing advice is in the "Row terms" section of the summarizers' API
page.

Terms are identified by name, so the same name must mean the same function,
compared with `===`: two different functions under one name are an
`ArgumentError` (`summarize row term :mfv is defined by more than one
function`), from `withterms` within one constructor or from `prototypes`
across summarizers. `===` accepts one function reused and closures of one type
with egal captures, and rejects two copies of a lambda literal, which have
distinct types; comparing types alone would silently merge closures capturing
different values. A term may not be named `:time` (checked at construction),
and a term named like an input column, key columns included, is an
`ArgumentError` on every chunk (a `haskey` per term), since shadowing a real
column would be silent. A term's function sees only the real input row, never
another term.

Dependents need nothing extra: `Mean(:x => f)` depends on `Sum(:x)` and
`Count()`, which read the virtual column registered by the `Mean`.

`FitModel` takes no row terms (a pair among its predictors is an
`ArgumentError`): its fitted model is applied by `applymodels` to a stream in
which the virtual column does not exist.

### Dependent summarizers

A summarizer may compute its value from the values of other summarizers by
implementing `dependencies(s)` — a tuple of summarizer configurations — and
the two-argument `value(st, vals)`. `Moment(:x, n)`, the `n`-th raw moment,
is the built-in example: it depends on `Count()` and `SumPower(:x, n)` and
emits their quotient. `Mean`, `Variance`, `Std`, and `Covariance` are the
statistical dependents: `Mean(:x)` is `Sum(:x) / Count()`; `Variance(:x)` is
`C / (n − corrected)` for the centred co-moment `C = Σ(x − x̄)²` and the row
count `Count()`; `Std(:x)` is its square root, read from the same co-moment;
`Covariance(:x, :y)` is the same over `Σ(x − x̄)(y − ȳ)`; and
`Correlation(:x, :y)` is that covariance over the two standard deviations,
each from its co-moment, clamped to `[-1, 1]`;
`Skewness(:x)` and `Kurtosis(:x)` read the centred sums `Σ(x − x̄)^k` up to
`k = 4` (below). Dependencies
may themselves be dependent, and the topological expansion handles that.

The co-moment is the unexported accumulator `CoMoment{a,b}`, requested only in
canonical (`isless`) order. It does **not** use the raw-sum identity
`Σab − ΣaΣb/n` over `Sum` and `DotProduct`, which cancels catastrophically
when the mean is large against the spread (issue #89: a two-row window at a
`1e8` level gave a variance of `-2.0`). Two things are lost before the
subtraction, so no summation can recover them: each `x * x` term is rounded at
the scale of `x²`, and the dependent reads `Σx²` rounded to one float. Instead
the state folds compensated sums of *shifted* values `d = x − K`,
`Σd_a`, `Σd_b` and `Σd_a·d_b`, over which the same identity is exact up to
round-off at the scale of the spread, since it is shift-invariant:

- the shifts are set from the first row folded, and the sums restart at
  exactly zero when the state empties;
- `Float16` and `Float32` fold at `Float64`: at their own precision a square
  passes `floatmax` past a deviation of 256 (`Float16`) or `1.8e19`
  (`Float32`), and the value's `n·Σd²` past a few hundred `Float16` rows,
  though the variance itself is in range. Every dependent narrows only its
  own value back to the inputs' promoted float type, so the output types are
  unchanged. The widened accumulators say what they were built for: their
  value is a `Widened{P}` (`widen.jl`), with `P` the input type folded, and a
  dependent reads the type to narrow to from its dependency values' types
  (`narrowof`, generated, so a constant). The fieldless dependent states
  therefore carry no column or type parameter for it, and need no
  `widenstate` when an input widens (issue #139); a plain dependency value
  stands for its own type. `Std` and `Correlation` read the co-moments rather than the
  narrowed `Variance` and `Covariance`, which overflow first: a `Float16`
  `[0, 512]` has a variance past `floatmax` but a standard deviation of 362;
- a float state *recentres* once more than half its rows arrived since the
  shift last moved, moving `K` to the row just folded and rewriting the sums
  (`Σd·d' − δ'Σd − δΣd' + nδδ'`). A steady window of `w` rows recentres every
  `w / 2` rows, a growing fold each time it doubles, so the shift follows a
  drifting level. It is a reparameterization of the same sums, so later
  `downdate!`s stay consistent. The target is a data value rather than the
  mean so that deviations stay exact differences of inputs: the running tier
  and a re-fold then agree exactly wherever the inputs allow (a flat window is
  exactly `0` on both), which the mean, generally inexact, breaks;
- each sum `Σd_a·d_b` is about `n·D²` for `D` the distance from the shift to
  the window, against a co-moment at the scale of the spread `s`, so a float
  state rounds nothing at the scale of `D²` (issue #91): each product
  `d_a·d_b`, and each term of the recentring rewrite, is folded error-free (an
  `fma` two-product, its rounding error added to the compensation), and the
  value reads each compensated sum as the double-double `total + comp`;
- the value is `(n·Σd_a·d_b − Σd_a·Σd_b) / n`, its leading products formed
  exactly and rounded once at the end (for integers, one rounding over an
  exact numerator). With exact sums every low part is `0`, so states agreeing
  on a zero co-moment still agree exactly. A single row's value is exactly `0`
  (after sliding, compensated `Σd²` need not equal `d·d` bit for bit, and a
  corrected one-row variance must stay `0/0 = NaN`);
- `combine!` re-expresses one side's sums at the other's shifts by the same
  expansion, and a fresh state (no rows, no shift) is its identity;
- only rows with both values present and finite are folded. A `missing` row is
  counted under the flag `M`, as in the sum family, and a NaN or ±Inf row in a
  separate count that makes the value `NaN` (as `Statistics.var` gives), so
  both evict exactly and windows keep the running tier;
- the value with `a = b` is clamped at zero, so round-off never makes a
  variance negative; integer input folds exactly, giving `Float64`.

What remains is the deviation `x − K` itself, one subtraction, exact when `x`
and `K` are within a factor of two (Sterbenz) and otherwise rounded at
`eps · D`, which costs `eps · D / s` relatively: a window of near-equal values
near zero, far from a shift on the other side of zero. Recentring more often
does not help: the rewrite is exact now, but the shift still lags the window.
`notes/variance-cancellation.md` records the measurements and the alternatives
rejected (Welford/Chan updates, error-free squares on the shared raw sums,
recentring on every row).

That rounding, and the compensation's own, are at the scale of the largest
product folded, so under a window a row far larger than the rest left a
residue once it had gone (issue #97): a `1e8` print among prices near `100`
kept a `Bars(5)` variance 500 times too large for as long as the stream ran.
The row's deviation is rounded at its own distance from the shift, and when
it is removed under a later shift it rounds differently; and a compensation
term holding a `1e16`-scale error loses what lies below it. Sliding can't
undo either, so the state asks to be **refolded** instead:

- the windowed float state (`freshwindowed`, a type flag `W`; the ordinary
  state never downdates, and tracking there cost `summarize` 8%) keeps
  `peak`, the largest `|d_a·d_b|` folded since its sums restarted, and after
  each `downdate!` asks (the internal `needsrefold`) once
  `peak` exceeds `2^10` times the window's own scale: `Σd²` for a variance,
  and `√(Σd_a²·Σd_b²)` for a covariance, from two plain (uncompensated) sums
  kept for this alone, since the co-moment itself may be near zero. A live
  row's product is part of that scale, so the state asks only once a dominant
  row has left, and what is left behind short of the ratio is at most about
  `eps · 2^10` of the scale;
- a product that overflows asks too (issue #147). Only finite rows are
  folded, so an overflow is a finite row whose product passed `floatmax`. A
  row's deviation differs between the shift it was folded under and the one
  it is evicted under, so the product can overflow at one and not the other,
  and recentring while the row is live moves the sums by overflowing
  products: the nonfinite counts need not balance, and even when they do the
  sums keep finite garbage at the row's scale, so the state stayed `Inf` or
  finitely wrong once the row had gone (a `Bars(4)` covariance kept `6.7e154`
  among values below 10). So an overflowed product sets `peak` to `Inf`,
  which sticks until the sums restart or are refolded, and the state also
  asks while a sum counts a nonfinite term or its total, or a plain square,
  is `±Inf` (a product overflowing only on eviction). While the overflowing
  row is live every eviction refolds, but that takes a spread past about
  `1.3e154`, where the variance itself overflows;
- every caller that downdates — the running tier of `addrollingcolumns`
  (`Bars` and time windows) and `summarizewindows`, and `barwindow` — refolds
  the key's group from its live rows when one of its states asks, behind a
  barrier off the per-row path. The whole group is refolded, not just the
  asking state: its `freshall!`/`updateall!` are already compiled for
  admission, and folds over only the asking states measured several times the
  kernels' compile time. A group whose states never ask (`needsrefold` is the
  constant `false` for them) compiles the check away;
- ordinary data rarely asks: over 10⁶ rows of a random walk, at most 35
  times at `Bars(5)` (its levels; 5 for its steps) and never at `Bars(20)` or
  `Bars(100)`. Cauchy-tailed steps ask on 1.4% of rows at `Bars(5)` and 0.06%
  at `Bars(100)`, each refold costing a window's `update!`s;
- the sum family (`Sum`, `SumPower`, `DotProduct`) asks the same way, against
  a plain `Σ|term|` (see "Summarizers"), and never on that random walk;
  `SumPower(x, 2)` asks as often as the variance on Cauchy steps, `Sum` 20 to
  200 times less often. `AgeWeightedSum` asks on `Sum`'s test, so as often as
  `Sum`. Both also ask once a total or `Σ|term|` is no longer finite
  (issue #161): they fold finite terms only, so that is an overflow, which
  `peak > 2^10 · Inf` never caught. A real `±Inf`/`NaN` input does not ask,
  since its counters evict it exactly; while an overflowing stretch is live
  every eviction refolds, which only `Float16`/`Float32`, or totals near
  `floatmax(Float64)`, reach;
- a sum over a column with no single float type (`Union{Int, Float64}`,
  `Real`, `Any`; also `BigFloat`) keeps a plain total, with no counters to
  take a `NaN` or `±Inf` back out, so it stayed `NaN` once such a row had
  gone. Its windowed state asks whenever that total, or `AgeWeightedSum`'s
  `S₁`/`S₂`, is not finite (issue #178), so it refolds on every eviction while
  the row is live: a cost only these columns pay. Compensating
  them would fix the type at a float, where `Base.sum` keeps the column's own
  (`3` for `Union{Int, Float64}[1, 2]`), and a concrete non-float total never
  asks, so its check compiles away.

`Skewness` and `Kurtosis` are dependents over `Count()` and the unexported
`CentralMoments{c}`, the fourth-order, one-column sibling of `CoMoment`,
valued as the centred sums `(m2, m3, m4)`, `m_k = Σ(x − x̄)^k`. Raw moments
from `Moment(x, k)` would cancel as the variance did, to the fourth power, so
it folds compensated `Σd^k`, `k = 1…4`, of shifted values `d = x − K`, with
`CoMoment`'s rules for the first shift, recentring, restarting, `missing` and
nonfinite rows, and `combine!`; the binomial expansion moves the shift. It
differs in three ways:

- it folds at `float(T)`, widened to `Float64` for integers, `Float16` and
  `Float32`: an integer fourth power overflows `Int64` once a deviation passes
  55,000, a `Float16` one past 16 and a `Float32` one past `4.3e9`, and
  `n·Σd²` overflows `Float16` past a few hundred rows. `Skewness` and
  `Kurtosis`, bounded by about `√n` and `n`, still come out in the input's
  float type, from the accumulator's `Widened` value, as above;
- the deviation `x − K` and the recentring move `δ` are exact pairs
  (`twosum`), and every power and coefficient is folded as a double-double. The
  rounding of `x − K` that the co-moment keeps (above) costs `eps · (D / s)⁴`
  at the fourth power, and a row folded under one shift and evicted under
  another rounds differently, so the residue accumulated: `6e-12` of a
  four-row kurtosis over 400 rows of a series swinging through zero, where
  Sterbenz no longer applies. With the pairs it is `1e-14` at every level,
  zero crossings included. The value evaluates the expansion
  `m4 = S4 − r(4S3 − r(6S2 − 3rS1))`, `r = S1 / n`, in double-double too,
  with `m2` from the co-moment's own `comomentvalue`;
- since a departed row then leaves only about `n · eps² · d⁴`, the windowed
  state asks for a refold once the largest `d⁴` folded exceeds `2^20` (the
  co-moment's ratio, squared) times the live `Σd⁴`. That is the co-moment's
  ratio on `|d|`, and it asks about as often: over 10⁶ rows of a random walk,
  351 times at `Bars(5)` against the variance's 213 and never at `Bars(20)`,
  and 1.1–1.6 times as often on Cauchy steps. Comparing with `2^10` itself
  asked up to 160 times as often. A window gone flat after a spread asks too,
  so its sums are exactly `0` again, as does an overflowed power, as for the
  co-moment: a `d⁴` overflows past a spread of about `1.2e77`, so while such
  a row is live every eviction refolds and the value is `NaN` (the true
  kurtosis may be in range), but once it has left the window is right again.

The statistics follow pandas' rolling `skew` and `kurt`, which is also Excel's
`SKEW` and `KURT` and TA-Lib's `KURTOSIS`: `corrected = true` (the default, as
for `Variance`) gives the sample-adjusted `G1 = g1·√(n(n−1))/(n−2)` and
`G2 = (n−1)((n+1)g2 + 6)/((n−2)(n−3))`, and `false` gives the moment
estimators `g1 = √n·m3/m2^(3/2)` and `g2 = n·m4/m2² − 3`, as `StatsBase`. The
keyword is baked into the state type, as for `Variance`. Kurtosis is the
excess (a normal distribution gives `0`). Both are `NaN` with no spread
(`m2 = 0`: a point mass has no defensible shape) and, when corrected, for
fewer than three (`Skewness`) or four (`Kurtosis`) rows, where the correction
divides by zero.

`Variance`, `Std`, and `Covariance` follow `Statistics`: a `corrected::Bool`
keyword (default `true`) selects the divisor `n − Int(corrected)`, so the
default is the unbiased `n − 1` estimator. `corrected` is baked into the state
type (not the output name), keeping the value fieldless and inferrable; it also
means a corrected and an uncorrected variant of the same column share an output
name and cannot be requested together in one call. `Std` clamps a
round-off-negative variance to zero before the square root, so folding never
raises a `DomainError`. `Correlation` takes no `corrected` keyword — the factor
cancels between the covariance and the standard deviations — and its result is
clamped to `[-1, 1]`, both matching `Statistics.cor`.

`LinearRegression(predictors, response)` is the largest dependent: the whole
ordinary-least-squares system, and every statistic drawn from it, is a function
of `Count()` and the pairwise cross products of the predictors and response.
With an intercept the normal equations are centered on the column means — the
multivariate form of the `Covariance` identity, better conditioned and one
dimension smaller than carrying a column of ones — so the cross products are
the centred `CoMoment`s (which don't cancel under a large level, as above),
`Sum(pᵢ)` and `Sum(response)` supply the means, and the intercept is recovered
as `ȳ − Σᵢ βᵢ x̄ᵢ`. Without an intercept the fit is on the raw products by
definition: `SumPower(pᵢ, 2)`, `SumPower(response, 2)` and the pairwise
`DotProduct`s. That is what makes the sharing free: two regressions over
overlapping columns fold each cross product once, and because every cross
product is requested under the canonical order described below, a regression
with an intercept also shares with a `Variance`, `Std`, `Correlation`, or
`Covariance` the user asked for separately, whichever way round the latter's
arguments are written. The system is symmetric positive semidefinite, so
it is solved by a Cholesky factorization taken with `check = false`: rank
deficiency becomes `NaN` output rather than a `PosDefException`, and the
factor's inverse supplies both the coefficients' standard errors and the
intercept's. `LinearRegression` is also the one dependent summarizer that
allocates — `K ≥ 2` builds a `K × K` workspace per emitted row — which is why
simple regression (`K = 1`) is special-cased to a closed form over scalars, the
shape that actually runs per row under `addsummarycolumns` and
`addrollingcolumns`.

### Symmetric summarizers

A summarizer whose value does not depend on the order of two column arguments
— `DotProduct(a, b)`, `Covariance(a, b)`, and every pairwise term inside
`LinearRegression` — **folds its work under one canonical argument order,
while still emitting the output column the caller asked for.** `Σab` and `Σba`
are the same number, so folding both would be duplicated per-row work; but
silently renaming the caller's column would be surprising, so
`DotProduct(:y, :x)` still produces `:y_x_dotproduct`. The canonical order is
the `isless`-sorted one, and `canonicalpair`/`canonicaldot` in
`src/summarizers/sums.jl` are the shared implementation (a dependent names the
canonical form's column by `outname`).

That splits into two cases, and a new symmetric summarizer should follow
whichever fits:

- **An accumulator** — one that folds real per-row state, like `DotProduct` —
  makes its *non-canonical* form a dependent summarizer over the canonical
  one, folding nothing itself and renaming the value. `AliasState{N,D}` exists
  for exactly this: fieldless, a member of the derived-state union, emitting
  `N` from the dependency's `D`. Its `isinvertible` and `widenstate` defaults
  are already correct, since it holds no state of its own to invert or widen.
- **Something already dependent**, like `Covariance`, needs no new layer: it
  simply names the canonical form in `dependencies` and reads it back under
  the canonical name. `Covariance(:y, :x)` produces `:y_x_covariance` from the
  one `:x_y_comoment` accumulator, which is never requested reversed at all.

Deduplication is by output name, so this composes: asking both ways in one
call, or asking one way beside a `LinearRegression` needing the same product,
costs one accumulator plus a free fieldless rename.

The rule is about argument *order*. The co-moment behind `Variance` and
`Covariance` has one representation for a squared term, `CoMoment{x,x}`, so
`Covariance(:x, :x)` shares with `Variance(:x)` too. A no-intercept
`LinearRegression` reads its raw products, squared terms included, from the
unexported canonical `CrossProduct{a,b}`: `DotProduct`'s sum folded at
`widenfold` width, as the co-moments are, so a `Float16`/`Float32` square
doesn't overflow a fit in range (issue #140). `SumPower` and `DotProduct` keep
`Base.sum`'s type, so a no-intercept fit shares with neither, only with other
no-intercept fits.

Before running, the transforms expand the requested summarizers into the
full set to fold: each one's dependencies recursively, in topological order
by a post-order depth-first walk (dependencies may themselves be dependent;
a dependency cycle, a summarizer depending on an equal configuration of
itself, is an `ArgumentError`, as is nesting deeper than 64, which bounds a
cycle that never repeats a configuration: a mutable summarizer, unequal to
every other instance, or one depending on itself with a changed field),
deduplicated by configuration as above — so a
dependency equal to a requested summarizer, or shared by two dependents, is
folded once, and one that clashes with a different summarizer's names is
renamed. The dependent's state is typically fieldless:
its `update!` is a no-op and the names it reads are baked into its type
parameters, so the two-argument `value` infers. Its value's declared type
should be computed from `vals`'s *field types* (via `Base.promote_op` over
`fieldtype(typeof(vals), name)`, as `Moment` does), not `typeof` of the
runtime result — a missing-poisoned dependency would otherwise collapse the
output column's `Union{Missing, ...}` element type to `Missing`.

At emission time, values accumulate left to right over the topologically
ordered state tuple — each state's `value` sees the values of everything
before it, which is how a dependent reads its dependencies — and the
accumulated NamedTuple is then **projected down to the requested output
names**, which ride through the folding kernels in a `Val` just like the key
names. A hidden dependency is therefore folded but never emitted (and may
even share a name with a key column or, under `addsummarycolumns`, an
existing input column); requesting it alongside the dependent emits it, in
request order, from the same shared state.

### Structured subtypes

Two abstract refinements sit between `Summarizer` and the concrete types,
declaring what a summarizer's states support beyond folding:

- `MonoidSummarizer <: Summarizer` — states combine associatively over
  adjacent, stream-ordered row ranges (`combine!`), with a `fresh` state as
  the identity.
- `GroupSummarizer <: MonoidSummarizer` — updates are additionally
  invertible (`downdate!`), modulo `isinvertible`'s per-accumulator-type
  escape hatch.

`addrollingcolumns` and `summarizewindows` select their window algorithm from
this structure (see "Rolling windows" and "Window summarization"). The classification of the built-ins:

- **Groups**: `Count`, `Sum`, `SumPower`, `DotProduct`, `AgeWeightedSum`,
  and the internal `CoMoment` and `CentralMoments` —
  subtraction is the exact inverse of addition for integer accumulators;
  float accumulators use the compensated, nonfinite-counting states (see
  above), leaving only the compensated round-off; and a `Missing`-admitting
  column counts its `missing` terms the same way, so it stays invertible
  rather than absorbing. The dependent summarizers (`Moment`, `Mean`,
  `Variance`, `Std`, `Skewness`, `Kurtosis`, `Covariance`, `Correlation`,
  `LinearRegression`) are groups too: their states are fieldless, so `combine!` and `downdate!` are
  no-ops, and the window transforms give them no tier at all — their
  effective structure is that of their dependencies.
- **Groups through a windowed state**: `Min`, `Max`, `First`, `Last`,
  `CountDistinct`, and the arg-extremes `MinIndex`, `MaxIndex`,
  `MinWithIndex`, `MaxWithIndex`. Their ordinary states have no inverse — a minimum or a set
  forgets what it would need — but combine over ordered sub-ranges (for
  `First`/`Last` *because* the ranges are ordered, which is why the law
  requires it), and fold everywhere but a sliding window at a fixed size.
  In a window they slide `freshwindowed` states instead, which the oldest-first
  law makes cheap. `Min`, `Max` and `First` share a *monotonic deque*: a new value
  first drops every value at the back it makes redundant (those `b` with
  `F(b, v)` `isequal` to `v`), so the front is always the fold of the window,
  and eviction pops the front only when the evicted row's sequence number is
  the front's. That relies on `F` selecting one of its arguments
  associatively, which `min` and `max` do under `isequal` — `NaN`, `±0.0` and
  `missing` included — as does `keepfirst` (nothing is redundant, so the deque
  is the window: O(window) memory per key). `Min` and `Max` hold between one
  value and the whole window (a monotone column). Dead front slots are
  reclaimed in place once they dominate, so a steady window allocates nothing.
  `Last` could share the deque — under `keeplast` everything is redundant, so
  it holds one value — but still pays a pop and a push on two vectors per row.
  It keeps the newest value and a count of the window's rows instead: evicting
  the oldest row changes the last value only by emptying the window, and a
  count, unlike the last row's time, tells tied rows apart. Measured, that is
  1.1–2.2 ns per row against the deque's 5.7–8.4, and 23 ms against 38 ms for a
  keyless `summarizewindows` of `Last` over the benchmark's million rows.
  `CountDistinct` counts rows per value (see above). The arg-extremes slide
  the `Min`/`Max` deque and report the front's rows-since, the newest row's
  sequence number less the front's; a tie pops the older value, so the most
  recent extreme is reported, as their ordinary state's `combine!` has it.
  Demoting the deque extremes to the monoid tier would delete
  `WindowTrackState` and runs them alone 0–30% faster. But it makes a
  mixed call like OHLC compile two tiers, at 9–17% more first-call compile
  time for 0–15% at runtime, so they stay groups
  (`notes/extremes-monoid-tier.md`).
- **Groups through a sorted multiset**: `SortedValues`, and so `Quantile`,
  `Median` and `PercentRank` (with `Last`). One ordinary state serves every
  tier: insertion and one-copy deletion invert, and a merge combines.
- **Groups through an arrival-order vector**: `WindowValues`, and so
  `MeanAbsDev` (with `Mean`). Appending inverts by advancing the head, which
  the oldest-first law makes exact, and a merge concatenates.
- **Monoids only**: `Product` — dividing a row back out fails outright at
  zero (the total is `0` regardless of what else was folded), truncates for
  integers, and compounds round-off for floats.

A custom summarizer that declares neither still works everywhere; the window
transforms re-fold it, and only it, per window.

### Count windows inside a state

Some recursive states need a trailing window of their *own* rows mid-update:
an adaptive moving average's volatility sum, a mean deviation, a
stochastic range. `addrollingcolumns` cannot supply one, since the window is
read inside another summarizer's `update!`. The unexported
`barwindow(s, n, intypes) -> SummarizerState` is extension API for that: a
state holding `s`'s states over the last `n` rows folded into it.

- **Structure.** `s`'s dependencies are expanded and deduplicated by
  `prototypes` and partitioned by `tiering`, as in the window transforms.
  Groups slide their windowed states: `update!` on admission, `downdate!` once
  a row is `n` rows old, strictly oldest first, so the `downdate!` law holds.
  The other monoids sit in a **two-stack queue** of preallocated state tuples:
  a front stack of suffix combines over an older batch of rows, and a back
  state folding the rows since. An empty front flips the back rows (still in
  the ring) into it, one `update!` and one `combine!` per row, and a value
  combines the front's top with the back once. Fieldless dependents read the
  others at `value` time. A summarizer that would need re-folding (a plain one
  with state) is an `ArgumentError`, not a silent O(n) path.
- **Rows.** A `RowRing` (`ring.jl`, the package's one ring buffer, shared with
  `Bars` windows) of `n + 1` rows, so the row leaving is still there to
  downdate after the push. Rows are stored with their row terms evaluated:
  a term's type is inferred from `intypes` (there is no chunk to take it
  from) and must be concrete or a `Union` of concrete types, and a row is
  downdated with exactly the values it was folded with. A hoisted term is
  held to the same rule over the same row type, but where its function is
  known: `barterms` wraps it in a `BarTerm`, and `termvalues` checks a
  `BarTerm`'s inferred type before evaluating it, so a term that doesn't infer
  is an `ArgumentError` on the first chunk whatever the data, never typed by
  its values (issue #108). Typed by its values, it passed while one chunk's
  rows took one branch and failed on the first chunk mixing them, far into a
  run, with a message blaming inference; the window, seeing only its
  projected row type, cannot re-infer it. Top-level terms keep the fallback
  to their values. Once its terms are
  evaluated only `s`'s expansion reads a row, so a stored row keeps just the
  terms, `:time` (which `inputcolumns` leaves out, though `update!` may read
  it) and the columns the expansion reads (all of them when one may read any),
  hoisted terms or not: a term is evaluated from the whole input row before
  the row is cut. An unread `Union{Missing,T}` column would box every stored
  row, as in the transforms' row buffers.
- **Value.** Every output is `missing` until `n` rows have arrived, the
  `Bars(n)` partial-window rule; the value type is the summary type promoted
  field-wise with an all-`missing` row (`missingfields`), the empty values'
  promotion path.
- **Nesting.** A count window runs inside an outer state's `update!` and
  `value`, which the transforms call from `updateall!` and `summaryvalues`.
  Inference limits a repeated caller-to-callee edge (its recursion
  heuristic), so the window using those same folds had its inner fold cut
  short: the embedded path dispatched and allocated per row, depending on
  what had compiled first. It has private generated folds instead
  (`barupdate!`, `barvalues`, …), whose edges never repeat the outer ones.
  `test/jet.jl` checks the embedded path through a fixture summarizer.
- **Input columns.** An outer summarizer's `inputcolumns` returns
  `barinputcolumns(s)`: the union of `inputcolumns` over `s`'s expansion, so
  the window transforms keep only the window's columns. It is `nothing` when
  one of them is, or when `s` reads a row term that is not hoisted: the window
  would evaluate the term from the rows it is handed, after the transform's
  projection, and which columns the term's function reads is opaque (probing
  it with a recording row misses branches and type-dependent paths, so that
  was rejected).
- **Hoisted row terms.** The outer summarizer `o` returns
  `barterms(s; hoistedby = o)` (the terms of `s`'s expansion, each wrapped
  in a `BarTerm` marker) from its `rowterms`, so `prototypes` collects them
  with the call's own terms:
  `terminput` evaluates them per chunk, before the projection, and checks them
  against input columns and same-named terms as any other. `barterms` keys
  each term by a reserved name scoped by `o`'s first output column,
  `#barterm#lastn#d` for a term `:d` of an `o` producing `:lastn`, which only
  the transform's evaluation of that term can produce. Built with
  `hoistedby = o`, the window then reads each term from the reserved column of
  `intypes` (one missing from it is an `ArgumentError`), stores it under its
  own name and evaluates nothing, and `barinputcolumns(s; hoistedby = o)`
  names the reserved columns.
  - The scope is the outer summarizer's because emitted names are unique
    within a call, so two outer summarizers' windows usually never share a
    term namespace. Not always: a hidden outer summarizer renamed beside a
    different one of its name (issue #149) declares the same scope, and so
    does a wrapper building its inner summarizer's window itself (the scope
    is the inner one's name) or an owner passing another summarizer as
    `hoistedby` (issue #151). So `prototypes` places hoisted terms once
    every summarizer is expanded: each reserved name keeps the first
    function hoisted under it, and a different function under it moves to a
    name of its own, `#barterm#lastn#d#2`. Every summarizer whose `rowterms`
    returned the moved function (its own window's, or a copy it forwards)
    gets a `Scoped` wrapper relabelling the moved column back for its
    window, in the input types it is built from and in every row it folds;
    one function under one name is evaluated once, however many summarizers
    hoist it. The decision is by function, not by a summarizer's name, so it
    holds whatever `hoistedby` was, and a call where no two functions share
    a name gets no wrapper. (Before #151 a renamed owner moved only the terms
    named for its own declared scope, and a forwarded copy followed by name
    and function matching, so any other scope collided as one term defined
    twice.) Unscoped, every window's terms joined the call's one
    namespace, and two windows each reading a term `:d` through a different
    function (two instances of one indicator over different columns, say)
    failed as one term defined twice, though neither window could see the
    other's. A term's function identity was rejected as the scope: a closure
    capturing different values per instance would then key the term
    differently, making the transforms' row types, and so their compiled
    kernels, distinct per instance.
  - The owner is explicit rather than inferred from a term's name being in
    `intypes`, and the column name is reserved rather than the term's own,
    for one reason: a column named after the term must never stand in for it.
    Under the term's own name, a wrapper forwarding `fresh` but not `rowterms`
    left the term unevaluated, and the window silently read a real input
    column of that name. With the reserved name, the same wrapper fails with
    the "not found" error.
  - An input column of the term's own name is an `ArgumentError`, hoisted or
    not, as in an unhoisted window, and is checked again on every widening
    (a later chunk may add one). `barinputcolumns` keeps the term's own
    name so the projection passes such a column through to be reported,
    whichever transform runs. A top-level term of the same name counts as
    such a column, so a hoisted term isn't shared with one.
  - Hoisting doesn't change how often a term runs (once per row either way).
    It buys the projection, and moves evaluation behind `termvalues`'
    per-chunk barrier.
- **Typing.** The tiers come from runtime `isinvertible` values, so the state's
  type is not inferrable from the argument types. An outer state takes it as a
  type parameter and builds it once in `fresh(s, intypes)`; `fresh`, `fresh!`
  and the per-row path are concretely typed. `widenstate` re-tiers for the new
  types (a group that stops inverting moves to the queue) and replays the ring.

Measured per row (admit and read the value) against a segment tree over the
same states (the monoid tier's structure at the time, with the head advanced
per row), with 100,000 rows:

| states | n | queue | segment tree |
|---|---|---|---|
| `Product` | 5 / 20 / 200 | 7.2 / 7.0 / 6.7 ns | 30 / 35 / 66 ns |
| `Max` (as a monoid) | 5 / 20 / 200 | 8.8 / 9.5 / 9.0 ns | 36 / 44 / 118 ns |
| `Std` (as a monoid) | 5 / 20 / 200 | 42 / 44 / 45 ns | 113 / 144 / 228 ns |

The queue is flat in `n` and 3–13 times faster, and neither allocates. That
measurement is why the transforms' monoid tier moved to the same algorithm
(`monoidqueue.jl`, over the transforms' own folds).

## Interval semantics

- **Sources** clip to the half-open interval `[start, stop)`. Adjacent
  contexts therefore tile without overlap, which is what makes chunked and
  streaming evaluation sound. The one opt-out is the `closed` keyword every
  `read*` source takes (`readtable`, `readcsv`, `readparquet`, `readjls`),
  which clips to `[start, stop]` instead; a file source defaults it to `false`,
  while a frame read back over its own context takes it by default (see
  "Tables as sources"). Closed windows over adjacent contexts overlap at the
  shared boundary, so the tiling guarantee is the caller's to give up.
- **Frames** tolerate the closed interval `[start, stop]`: intermediate
  operators may legitimately emit a row exactly at `stop` — `summarize`
  does exactly this when closing its window.

## Causality and streaming

Every operator must be **causal**: its output at time `t` may depend only on
input rows with time `≤ t` (no lookahead). Row-wise operators satisfy this
trivially; the summarization operators are causal because a summary emitted
at time `t` folds only rows with time `≤ t`.

Causality gives the *chunk-concatenation property*: for sources and row-wise
transforms, loading `[a, c)` equals concatenating the results of loading
`[a, b)` and `[b, c)`. This property is what makes chunked evaluation sound.

The deliberate exceptions are `CausalFrames.Acausal.futurejoin` (see
[Forward join (acausal)](#forward-join-acausal)), whose output at time `t`
looks at right rows with time `>= t`, `CausalFrames.Acausal.lead` (see
[Lead and lag](#lead-and-lag)), whose output at time `t` carries the input's
value from `t + offset`, and `CausalFrames.Acausal.settime` (see
[Retiming](#retiming)), whose output at `t` may carry what the input held
later. All three are quarantined in the `Acausal` submodule and never
re-exported, so opting into acausality is explicit
(`using CausalFrames.Acausal`) and everything the top-level module exports
keeps the guarantee above. `settime` goes one step further and is not exported
from the submodule either, for the name-clash reason [Retiming](#retiming)
gives.

Evaluation is streaming end to end: operators pass chunks between each other
lazily and only `load` materializes the whole window. The incremental entry
point is

```julia
stream(ctx, pipeline) # -> iterator of CausalFrames over sub-contexts
```

Chunk boundaries are **source-native**: each source picks its own batch
sizes (`clock`'s `batchsize`, `readcsv`'s `chunkbytes`); there is no time
alignment. The streamed frames' contexts tile `[start, stop)`: frame `i`
covers `[bᵢ₋₁, bᵢ)` where `b₀ = start`, `bᵢ` is the first time of chunk
`i + 1`, and the last frame's context stops at `stop`. The iterator is
single-pass and maintains one chunk of lookahead (needed to place the next
boundary).

Row-wise transforms (`filterrows`, `addcolumns`, the column projections,
`fillmissing`, `lookupjoin`, `lag`, `modelreports`) map over chunks
independently. The rest are **stateful**, carrying state across chunk
boundaries rather than restarting per chunk:

- `summarize` and `lastrow` fold the whole window and emit once, at `stop`,
  when their input is exhausted, so their stream is a single frame over
  `[start, stop]`;
- `addsummarycolumns` carries its running states, and `summarizecycles` and
  `sortcycles` the open cycle (a cycle closes when a later time arrives or the
  stream ends);
- `intervalize` and `summarizewindows` carry pending clock ticks and buffered
  rows (and, for `summarizewindows`, the previous tick's keys);
- `asofjoin`, `applymodels` (and so `addpredictions`) and `addrollingcolumns`
  carry their store or buffer of right-side rows and their position in that
  stream;
- `forwardfill` carries a value per key and column, and `head` its remaining
  row budget.

Concatenating the frames of `stream(ctx, p)` therefore always equals
`load(ctx, p)`. The chunk-concatenation property over *split contexts* does not
hold for stateful operators, with one exception: `sortcycles`, since a split at
`b` sends every row at `b` to the later half and never divides a cycle. The
remedy is [`warmup`](#warm-up), which runs a stateful transform from
`lookback` before each context so that its state is already warm at `start`.

`settime` is the odd one out: it carries only a `prevtime` for validation, so it
is not stateful in the sense above, yet it still loses the chunk-concatenation
property, for the different reason [Retiming](#retiming) gives — a row retimed
across a split boundary is clipped by the first evaluation and never offered to
the second.

## Shared runs

A pipeline is a DAG, not a tree: `asofjoin(p, p |> f)`, `merge(p, p)`, a
clock derived from the input, `addrollingcolumns` summarizing its own input
and `addpredictions` (fitting and predicting over one input) all read one
upstream through two inputs of a stage. Run per input, the upstream runs once
per path to it, and d chained diamonds run their source 2^d times (issues #98
and #105). So evaluation plans before it runs.

- **Nodes.** Every pipeline names its inputs, the context it reads each one
  over as a function of its own (`contexts`: a `lag`'s shifted window, a
  `tolerance`'s or look-back's widened start, `futurejoin`'s widened stop),
  and two flags. `startfree`: running over an earlier start and dropping the
  rows before `start` gives the rows a run from `start` gives. `stopfree`:
  likewise for a later stop and the rows at or after `stop`, so a node that
  emits at `stop` never is. An operator states whether it keeps its inputs'
  freedom, and the node's flags are that and-ed with its inputs'. The run
  function reaches input `i` only through `openinput(ins, i)`, so an operator
  cannot run a node the plan doesn't know of.
- **Planning.** `planrun` visits the nodes after everything reading them, so
  a node's requests (a context each, one per reading input) are complete when
  it is planned. Requests group into *run instances* by key: the time type
  (a source converts its rows to it), then the start unless `startfree` and
  the stop unless `stopfree`. A group whose contexts leave a gap splits there,
  into one instance per run of overlapping or touching contexts: otherwise
  `merge(q, q |> lag(20))` over `[20, 30)` would run `q` over `[0, 30)`,
  reading the gap `[10, 20)` only to drop it, and failing on any data error
  there (issue #132). Runs over disjoint windows deliver no row twice, so the
  split costs only each run's fixed setup, unless the node's own reads
  overlap again. Two runs whose input contexts overlap or touch (a look-back
  bridging the gap, as `addrollingcolumns` over a day read by
  `merge(q, q |> lag(Minute(1)))`) stay one run: apart, the node would admit
  those input rows once per run. Deeper nodes need no such check, since their
  own requests then overlap and share. Nor is a `rescans` source split
  (`readcsv`, `readjls`: no index to seek by, so every run reads its file from
  the beginning; likewise a `readparquet` whose times come from a function,
  which can't push the window down, and a generic-table `readtable` that, on
  every run, sorts, converts a row table to columns, checks the order
  (`checkorder`, the default), computes times by a function, or scans for
  missing times its schema doesn't rule out, and a `CausalPipeline` source
  declaring `rescans`): a split run would parse everything before its start
  again, and the gap is read either way. Each instance runs once over the
  union of its requests' contexts and passes its own input contexts down as
  requests. So
  equal contexts always share, and a dependent node asked for two contexts
  runs twice, each run then requesting its own inputs, which may share again
  below.
- **Trees.** A pipeline in which no node is reached twice has nothing to
  share: each node gets one request. `runchunks` checks that first
  (`istree`) and then runs it directly (`DirectInputs`), so the common case
  pays none of the plan's allocations, a fixed few microseconds that
  dominated evaluations of a single small chunk.
- **Clipping.** A lone request reads its instance's run directly. Several
  read it through a `ChunkTee`: each side's `SideClip` drops the rows before
  its start (the `warmup` lead-in drop) and from its stop on, so a side sees
  exactly the rows of a run over its own context. That is what the flags
  promise.
- **Queueing.** A side reading behind the others gets its rows from a queue,
  of `copycols = false` indexes over the pulled chunks (the `writecsv`
  hand-off argument), holding only its own kept rows: a side starting later
  queues none of the lead-in. The cost of a share is the chunks one side is
  ahead by; unshared, it is a second run. `sharing(false)` picks the run for
  readers that drift far apart (each reader then runs its whole upstream on
  its own: requests made under different `sharing(false)` runs never group),
  and `sharing(true)` shares among requests that would not otherwise (a
  dependent node's widened run, its rows then as that run gives them), as one
  run over all of them, gap or not.
- **Abandoning.** Once a run ends, or its reader abandons it, its operator
  will not pull its inputs again, so the plan abandons every input slot of
  that run, opened or not (a join's right side, the inputs `concatenate`
  never reached). A reader stopping while it still runs (`head` once its
  budget is spent) calls `abandon!` on its input itself. The tee then empties
  that side's queue and stops queueing for it, and abandons the run once no
  side is live. Without it, `merge(p |> head(2), p)` would queue all of `p`
  for the `head` side. An abandoned run also abandons its own iterator, and
  `abandon!` passes down to the source's producer, so a file source closes what
  it holds (the JLS reader its file, the DuckDB reader its connection) on the
  planned path and the direct one alike. Run directly, a node that may hold its
  inputs in its state (any but a source or a `pipetransform` operator) is
  wrapped as a planned one is, and abandons every input it opened. Every
  `abandon!` method is idempotent and harmless on an exhausted iterator, since
  a run that ends abandons itself too.

| Operator | `startfree` | `stopfree` |
|---|---|---|
| file and table sources, `emptyframe` | yes | unless `closed` (`readtable(frame)`'s automatic rule keeps it, unless `checkcontext = false`) |
| `concatenate`, `merge`, row-wise and column transforms, `fillmissing`, `sortcycles`, `lookupjoin`, `modelreports`, the writers, `lag`, `Acausal.lead`, `summarizecycles`, `sharing` | inherited | inherited |
| `clock`, `head`, `addsummarycolumns`, `settime` | no | inherited |
| `summarize`, `lastrow`, `Acausal.settime` | no | no |
| `intervalize` | no | inherited, unless `closelast` |
| `forwardfill` | inherited with a `tolerance`, else no | inherited |
| `warmup(L, f)` | as `f(p)` | as `f(p)` |
| `summarizewindows` | inherited, unless keyed without a `keyset` (vanish rows read the previous tick) | inherited |
| `addrollingcolumns` | inherited, unless a window is `Bars` | inherited |
| `asofjoin`, `applymodels` | inherited with a `tolerance`, else no | inherited |
| `Acausal.futurejoin` | inherited | inherited with a `tolerance`, else no |

A custom source (`CausalPipeline(run)`) is neither unless it says so. The flags
are tested as a property (`test/sharing.jl`): over random nested contexts, a
free pipeline's narrow load equals its wide load clipped. The promise is about
rows, not schemas, which stay data-driven: an input with no rows in a reader's
window (an as-of join's right side, a `merge` input) contributes no columns to
a run of its own, but does to a wider shared one, where the reader then sees
those columns, all `missing`.

The plan also makes the DAG's independent runs explicit. A parallel executor
could run some instances on tasks behind bounded channels without operators
changing: inputs come only through `openinput`, a run's state lives in its
instances and tees (no globals, nodes immutable), chunks may cross tasks by the
hand-off argument, `abandon!` is the cancellation hook, and pulling order
(lazy opens, the rolling lead-in) affects memory, never rows.

## Module layout

| File | Content |
|---|---|
| `src/CausalFrames.jl` | module, includes, exports |
| `src/context.jl` | `Context{T}`, and `widenstart`, the input context of every operator that reads before `start` |
| `src/frame.jl` | `CausalFrame{T}`, invariants, Tables.jl interface |
| `src/chunks.jl` | internal chunk-iterator machinery (`ChunkSource`, `chunkmap`, `PullCursor`) and the clock cursor (`IntervalCursor`, `pullpast!`) that `intervalize` and `summarizewindows` pull boundaries with |
| `src/compaction.jl` | `compactdead!`, the dead-prefix rule every head-advancing FIFO buffer shares |
| `src/share.jl` | the `CausalPipeline` node and its builders (`pipesource`, `pipenode`, `pipetransform`), `sharing`, the planner (`planrun`: requests, run instances) and the n-sided `ChunkTee` that shares a run, with `abandon!` |
| `src/pipeline.jl` | `CausalPipeline`'s public constructor, `load`, `stream`, `scan` |
| `src/sources.jl` | the stateless sources: `emptyframe`, the n-ary `concatenate`, `clock` |
| `src/sourceclip.jl` | `SourceClip` and `clipchunk!`/`gatherchunk!`, the clip every file source shares (rename, `:time` resolution, order checks, window clip) |
| `src/sinks.jl` | `ChunkSink`, the background writer every file sink shares, and `sinktransform` |
| `src/csv.jl` | the CSV pair (`readcsv`, `writecsv`) |
| `src/rowwise.jl` | the row-wise transforms (`filterrows`, `addcolumns`) |
| `src/retime.jl` | the causal time shift (`lag`) with the shared `shiftchunk!`, the context-widening `warmup` with the shared `dropleadin!`, the truncating `head` with its `HeadProducer`, and the causal retiming (`settime`) with the shared `settimechunk!` |
| `src/columns.jl` | the column projections and `reordercolumns` over one shared selector vocabulary |
| `src/merge.jl` | the n-ary time-interleaving source (`Base.merge`) and its per-pipeline cursors |
| `src/parquet.jl` | the parquet operators, their docstrings, and backend selection |
| `ext/CausalFramesDuckDBExt.jl` | the DuckDB backend: the preferred reader, the fallback writer |
| `ext/CausalFramesParquet2Ext.jl` | the Parquet2 backend: the preferred writer, the fallback reader |
| `src/jls.jl` | the `Serialization`-backed persistence pair (`writejls`, `readjls`) |
| `src/table.jl` | the in-memory source (`readtable`): the generic Tables.jl path, the eagerly resolved DataFrame path, and the frame path |
| `src/summarizers.jl` | the include list for `src/summarizers/`: the `Summarizer`/`SummarizerState` interface (`interface.jl`), the compensated float arithmetic (`compensated.jl`), the `Float16`/`Float32` widening and narrowing (`widen.jl`), one file per summarizer family (`sums.jl`, `comoment.jl`, `centralmoments.jl`, `agesum.jl`, `moments.jl`, `regression.jl`, `orderstats.jl`, `windowvalues.jl`, `extremes.jl`, `fitmodel.jl`), the derived states' no-op folds (`derived.jl`) and every built-in's `inputcolumns` (`inputcolumns.jl`) |
| `src/keys.jl` | `KeyDict`, the dictionary every keyed store uses, hashing its NamedTuple keys field by field |
| `src/summarize.jl` | folding kernels and the summarization transforms |
| `src/join.jl` | the as-of join transform (`asofjoin`) and the join engine it shares with `applymodels` and `futurejoin` |
| `src/lookupjoin.jl` | the key-only join against a timeless table (`lookupjoin`) |
| `src/lastrow.jl` | the last-row-per-key transform (`lastrow`), over the join's store |
| `src/sortcycles.jl` | the within-timestamp stable sort (`sortcycles`) and its `cycleperm!` barrier |
| `src/fill.jl` | the missing-value fills: the stateful `forwardfill` and the row-wise `fillmissing` |
| `src/ring.jl` | `RowRing`, the fixed-capacity row ring behind `barwindow` and `Bars` windows |
| `src/monoidqueue.jl` | the per-key two-stack queues behind the rolling and window monoid tiers |
| `src/tiers.jl` | the per-accumulator window tiers shared by `addrollingcolumns` and `summarizewindows`: partitioning, running groups, state merging |
| `src/barwindow.jl` | the count-window state (`barwindow`, extension API): groups slid over a ring, other monoids in a two-stack queue |
| `src/rolling.jl` | the rolling-window summarization transform (`addrollingcolumns`) and its bar-count look-back (`Bars`) |
| `src/intervalize.jl` | the interval-summarization transform (`intervalize`) |
| `src/windows.jl` | the clock-sampled trailing-window summarization transform (`summarizewindows`) |
| `src/models.jl` | the MLJ operators (`applymodels`, `addpredictions`, `modelreports`), the extension hooks and their fallbacks, and `FittedModel`'s serializer |
| `ext/CausalFramesMLJModelInterfaceExt.jl` | the MLJ hooks for `MLJModelInterface.Model`: fit, predict, save/restore |
| `src/acausal.jl` | the `Acausal` submodule: the forward join (`futurejoin`, the join engine's `Forward` store and kernel), the acausal time shift (`lead`), and the permissive retiming (`settime`, not exported even from the submodule) |
| `src/precompile.jl` | PrecompileTools workload covering the main pipeline paths |

Exports: `Context`, `CausalFrame`, `CausalPipeline`, `load`, `stream`,
`scan`, `runchunks`, `context`, `timetype`, `emptyframe`, `concatenate`, `clock`,
`readcsv`, `writecsv`, `readparquet`, `writeparquet`, `readjls`, `writejls`,
`readtable`, `filterrows`, `addcolumns`, `selectcolumns`, `dropcolumns`,
`reordercolumns`, `Summarizer`, `MonoidSummarizer`, `GroupSummarizer`,
`SummarizerState`, `Count`, `CountDistinct`, `Sum`, `SumPower`,
`AgeWeightedSum`, `Moment`, `Product`, `DotProduct`, `Mean`, `Variance`,
`Std`, `Skewness`, `Kurtosis`, `Covariance`, `Correlation`, `LinearRegression`, `Quantile`, `Median`,
`PercentRank`, `MeanAbsDev`, `Min`, `Max`, `MinIndex`, `MaxIndex`, `MinWithIndex`,
`MaxWithIndex`, `First`, `Last`, `FitModel`, `FittedModel`,
`applymodels`, `addpredictions`, `modelreports`, `summarize`,
`summarizecycles`, `intervalize`, `summarizewindows`, `addsummarycolumns`,
`addrollingcolumns`, `Bars`, `asofjoin`, `lookupjoin`, `lag`, `warmup`, `settime`, `head`,
`lastrow`, `sortcycles`, `forwardfill`, `fillmissing`.

`merge` is not in that list: it is `Base.merge`, extended for `CausalPipeline`
arguments rather than exported under a name of our own, so `using CausalFrames`
leaves the dict and NamedTuple methods alone.

`CausalFrames.Acausal` and its `futurejoin`, `lead` and `settime` are
deliberately **not** in this list: the acausal operators are reached only
through `using CausalFrames.Acausal`, so acausality is always an explicit
opt-in. The submodule's `settime` is not exported from the submodule either, so
that `using CausalFrames.Acausal` cannot shadow the causal one.

Dependencies: DataFrames, CSV, Tables, LinearAlgebra, PrecompileTools, and the
`Serialization` stdlib (see "JLS I/O"); weak dependencies DuckDB and Parquet2,
each behind a package extension (see "Parquet I/O"), and MLJModelInterface,
behind the MLJ extension (see "Model fitting (MLJ)").

Package infrastructure: `test/` runs the unit tests plus Aqua.jl quality and
targeted JET dispatch checks; `benchmark/benchmarks.jl` is a
PkgBenchmark-compatible suite over the hot paths; `docs/` is a Documenter.jl
site built and deployed by CI.

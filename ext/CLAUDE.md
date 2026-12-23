# CausalFrames.jl — package extensions

Three weak-dep extensions: the two parquet backends, then the MLJ model hooks
(last section). `CausalFramesDuckDBExt.jl` and `CausalFramesParquet2Ext.jl` are
the only code that names DuckDB or Parquet2; `src/parquet.jl` holds the API,
the docstrings and the backend-independent logic. Which backend is preferred in
which direction, and why, is in `src/CLAUDE.md`'s `parquet.jl` entry; this file
is the contract an extension implements and the traps in implementing it.

## The hook contract

Three `Val{:backend}`-dispatched methods per extension, whose generic
fallbacks in `src/parquet.jl` throw the `READHINT`/`WRITEHINT` message:

- `CausalFrames.backendloaded(::Val{:name}) = true` — how `resolvebackend`
  discovers the extension. It runs eagerly at operator construction *and*
  again per run, so a missing backend is reported where the user typed the
  operator, while one loaded afterwards still counts
- `parquetproducer(::Val{:name}, clip::SourceClip, sort, sortrows)` → a
  zero-argument callable returning the next chunk, or `nothing` at the end. The
  clip carries the path, the context window and every clip option (`time`,
  `rename`, `closed`, `skipmissing`, `columns`), plus the running `prevtime` and `done`.
  `sortrows` is only the producer's (DuckDB slices its sort by it; Parquet2
  ignores it), so it is an argument rather than a clip field
- `parquetsink(::Val{:name}, path, queue, rowgroupsize, opts)` → a `ChunkSink`
  wrapping a `chan -> writeloop(chan, ...)`. Translate options *here*, on the
  pipeline's own task, so an unsupported one is reported when the run starts
  rather than from inside the writer task
- optionally `checksinkoptions(::Val{:name}, opts)`, which `writeparquet` calls
  when it is constructed so a bad option fails at the call (DuckDB's runs
  `copyoptions`). `parquetsink` must check again: `:auto` resolves per run

## Writing a producer

- It must return only **non-empty** chunks — loop until a clip leaves rows or
  the source is done, since downstream code may assume a chunk has rows
- A producer holding a resource (DuckDB's connection) releases it as soon as
  the read ends — `clip.done`, an error, or `CausalFrames.abandon!(producer)`,
  which `head` reaches through the `ChunkSource` — idempotently, and returns
  `nothing` from then on without reopening it
- Per-pull state lives in mutable struct fields, never in reassigned closure
  captures (those get boxed). The untyped fields (the reader handle, the clip's
  `time`, `rename` and `prevtime`) are per-chunk *setup* state; per-row work
  goes through `clipchunk!`, behind a function barrier
- `clipchunk!(clip, df)` returns the clipped chunk, or `nothing` when no row
  is in the window. It carries `prevtime` across pulls itself (that is what
  catches a cross-chunk sortedness violation) and sets `clip.done` on seeing a
  time past the window. It also drops (or, without `skipmissing`, refuses)
  missing times, so a producer never handles them itself
- A producer drives it through `pullclipped!(clip, cursor, gather)`, a
  `PullCursor` over its freshly read DataFrames: that loops `clipchunk!` until
  a chunk keeps rows (`nextclipped!`), setting `clip.done` when the reader runs
  dry, or under `gather` reads the whole file into one sorted chunk
  (`gathersorted!`). The producer only opens its reader on the first call
- DuckDB's pushed-down `WHERE` drops null times silently, which is accepted:
  an `OR col IS NULL` to surface them costs the row-group skip (see
  `notes/duckdb-null-pushdown.md`). Any other pre-filter should leave them for
  `clipchunk!` to judge
- Every chunk is clipped on arrival whether or not the window was pushed down,
  which is what makes skipping a pure optimization
- `clip.columns` is pushed down too: read only the file columns
  `readscolumn(clip, name)` accepts (`keptfilecolumns`: DuckDB's
  `selectlist`, Parquet2's `rowgroupframe`, through Parquet2's own column
  `select` so its `useparallel` still governs threading). `keepcolumns!` applies
  the same rule on arrival and reports a listed column the file lacks, so a
  producer that reads more is only slower. With none accepted,
  `keptfilecolumns` names the first column anyway, to carry the row count
- Skipping must honour `closed`, the one way it could be *wrong* rather than
  slow: DuckDB's `WHERE` bounds the time with `<=`, and Parquet2's `:after`
  needs a row group's minimum strictly past `stop`, since one starting exactly
  there still holds window rows
- Under `sort = true` the file's order promises nothing, so a producer that
  cannot sort at the source uses `gatherchunk!(kept, clip, df)` (pushing
  in-window rows onto a `Vector{DataFrame}`) over *every*
  chunk and returns `sortgathered(kept, T)` as its one chunk. Nothing may end
  the scan early: Parquet2's `:after` row groups are skipped, not terminal.
  DuckDB instead sorts in SQL, tie-broken by the virtual `file_row_number`,
  and gathers only when that is impossible (a `time` function, an untraceable
  `rename`, a real column shadowing `file_row_number`, or a window it cannot
  bind, whose unfiltered re-run must not sort the whole file)
- DuckDB's SQL sort is cut into time slices of about `sortrows` rows
  (`sliceboundaries`), since one `ORDER BY` holds the whole window in DuckDB's
  memory, at most `MAXSLICES` of them, through one prepared statement (two
  when `closed`). The quantile step catches only DuckDB's errors and a
  conversion's (`slicebound`), and warns when the cuts left inside the window
  give under half the slices asked for, since each oversized slice is the
  out-of-memory sort again. An unbindable window fails in the
  `count(*)` (or, unsorted, the one streaming query), inside the bind
  fallback's `try`, which catches only DuckDB's own errors; every sorted slice
  runs lazily, outside it, each once the previous result is drained, so one
  connection serves them all and an out-of-memory sort surfaces

## Skipping never fails a read

Both backends resolve every uncertainty toward reading *more*, never toward an
error — a wrong answer is unacceptable, a slower one is fine:

- `timesourcename` returns `nothing` when the time column cannot be pinned
  down (a `time` function, an unmatched name, an ambiguous `rename`), which
  simply disables pushdown
- DuckDB catches a time type it cannot bind or compare and re-runs the query
  unfiltered (gathering in Julia under `sort`, never ordering in SQL);
  Parquet2 catches an incomparable statistic and sets `usestats = false` for
  the rest of the run
- Missing or unusable row-group statistics read as `:overlaps`

## DuckDB specifics

- One process-wide in-memory `DuckDB.DB`, created on first use behind
  `DBLOCK` and **never at precompile time**, plus a fresh connection per
  pipeline run: a connection is single-consumer, and a pipeline may be run
  more than once (a self-join reads its file twice)
- The write fallback exists because DuckDB cannot append row groups to a
  parquet file: the stream is staged in a `TEMP TABLE` (which DuckDB spills
  under memory pressure) and written by one `COPY` at the end. An empty stream
  must still leave a valid file — hence the `SELECT NULL::BIGINT AS time WHERE
  FALSE` source. Since nothing is written until that `COPY`, the write loop
  truncates `path` first, as every other sink does by opening it
- `compression_codec` is the only `writeparquet` option this backend can
  express. The rest are Parquet2's, and are rejected with an `ArgumentError`
  rather than silently dropped, since dropping would hide a deliberate request.
  The codec is checked against `CODECS` and only the matched constant is
  spliced into the `COPY`: never interpolate caller text into SQL (issue #169)
- Every streaming query of a `QueryProducer` goes through its `prepare!` and
  `execute!`, so `finishquery!` can close the open result, the statements and
  the connection (issue #168); `execute!` closes the previous, drained result,
  so a sorted read of many slices holds one at a time. The write loop closes
  its connection, which drops the temporary staging table with it.
  DuckDB.jl 2.x's `StreamResult` fetches through the deprecated
  `duckdb_stream_fetch_chunk` inside DuckDB.jl itself; nothing on our side
  avoids that warning

## Parquet2 specifics

- The sink defaults `compute_statistics = ["time"]` unless the caller set it:
  the row-group skip on read consults those statistics, so the two directions
  are coupled through the file
- Chunks are only ever merged into a row group, never split, so
  `rowgroupsize = 1` gives one row group per incoming chunk
- The file becomes readable only when `finalize!` writes the footer as the
  channel closes — there is no usable prefix mid-run
- An empty stream is written as one zero-row `time::Int64` column, matching
  the DuckDB sink, because DuckDB refuses a parquet file with no columns. That
  write turns statistics off, since Parquet2 cannot compute them over zero rows

## Infrastructure

- **No precompile workload.** `src/precompile.jl` cannot touch the parquet
  paths, because a weak dependency is not loadable at precompile time — one of
  the two documented exceptions to the root CLAUDE.md rule that a new operator
  adds a workload path (the MLJ operators, below, are the other)
- `test/runtests.jl` loads both packages for its `core` group (where
  `parquet.jl` and `models.jl` run), so `backend = :duckdb`/`:parquet2`
  covers all four read/write combinations in one process. The cases that
  depend on a backend being *absent* — no backend loaded, exactly one loaded —
  have to run in subprocesses, via `insubprocess` in `test/fixtures.jl`
- A new backend is wired in `Project.toml` under `[weakdeps]` and
  `[extensions]`, plus `[extras]`/`[targets]` so the tests can load it; the
  module name must match both the file name and the extension key

## The MLJ extension

`CausalFramesMLJModelInterfaceExt.jl` is the only code naming
MLJModelInterface. `src/models.jl` holds the operators (`applymodels`,
`addpredictions`, `modelreports`), their docstrings and the hook fallbacks, and
`src/summarizers/fitmodel.jl` holds `FitModel` and `FittedModel`. The trigger is
MLJModelInterface — not MLJ or MLJBase — because every model package depends on
it, so loading any model loads the extension.

- Five hooks, each with a method for `MMI.Model`:
  - `ismodel` → `true`. `FitModel`'s constructor consults it eagerly, and uses
    `Base.get_extension` to tell "extension not loaded" from "not a model"
  - `fitmodel` → `(fitresult, report)`, from `MMI.fit` over
    `MMI.reformat(model, X, y)...`. The report is passed through
    `MMI.report(model, Dict(:fit => report))`, which is exactly how MLJBase's
    `report(mach)` builds a freshly fit machine's; that is what makes
    `modelreports` agree with `report(mach)` (the raw fit report does not: an
    empty one is `NamedTuple()` there, `nothing` in `report(mach)`)
  - `predictmodel` → the operation (mapped from its symbol by `predictop`)
    over `MMI.reformat(model, X)...`
  - `savefitresult`/`restorefitresult` → `MMI.save`/`MMI.restore`, but only
    where a method is `applicable`: MLJModelInterface declares them with *no*
    methods (the identity fallbacks are MLJBase's), so an unconditional call
    fails for any model that does not implement them. `FittedModel`'s custom
    `serialize`/`deserialize` route through these hooks
- `using MLJModelInterface` (and `using MLJ`) re-exports the scientific types,
  whose `Count` clashes with the `Count` summarizer — tests `import` it, and
  users write `CausalFrames.Count()`
- The model-level API, never machines, so MLJBase is not a dependency even
  weakly. But without MLJBase, MLJModelInterface runs in its *light mode*,
  where `MMI.matrix`, `MMI.table` and the scitype helpers throw. Real model
  implementations call them, so users need `using MLJ`; test models must use
  `Tables.matrix` instead (see `test/models.jl`)
- `predict_mean`, `predict_mode` and `predict_median` are stubs in
  MLJModelInterface, and their `mean.(predict(...))` fallbacks live in MLJBase.
  An unsupported operation therefore surfaces as MLJ's own MethodError
- No precompile workload, for the parquet reason: the weak dep cannot load at
  precompile time, and without it no `FittedModel` exists to feed
  `modelreports` either

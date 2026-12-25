# Parquet I/O. Either optional backend serves both directions. This file holds
# the API and backend-independent logic; the package extensions give the hooks
# `parquetproducer` and `parquetsink` their per-backend methods.

const BACKENDS = (:duckdb, :parquet2)

const READHINT = "readparquet needs a parquet backend: run `using DuckDB` \
    (preferred — it pushes the context window into the reader) or \
    `using Parquet2`, adding it to the project if necessary"
const WRITEHINT = "writeparquet needs a parquet backend: run `using Parquet2` \
    (preferred — it writes row groups as the stream flows by) or \
    `using DuckDB`, adding it to the project if necessary"

# The extensions add `Val{:duckdb}` / `Val{:parquet2}` methods returning true.
backendloaded(::Val) = false

backendpackage(b::Symbol) = b === :duckdb ? "DuckDB" : "Parquet2"

# The backend an operator will use: the one asked for, else the preferred one if
# loaded, else the other. Called eagerly at construction, to report a missing
# backend where the operator was typed, and again per run (one dynamic call),
# so a backend loaded in between still counts.
function resolvebackend(request::Symbol, preferred::Symbol, hint::String)
    if request === :auto
        backendloaded(Val(preferred)) && return Val(preferred)
        other = preferred === :duckdb ? :parquet2 : :duckdb
        backendloaded(Val(other)) && return Val(other)
        throw(ArgumentError(hint))
    end
    request in BACKENDS || throw(ArgumentError("unknown parquet backend \
        $(repr(request)); expected :auto, :duckdb or :parquet2"))
    backendloaded(Val(request)) || throw(ArgumentError("parquet backend \
        $(repr(request)) was requested but is not loaded: run \
        `using $(backendpackage(request))`"))
    return Val(request)
end

# Backend hooks. These fallbacks run only when the backend is not loaded.
parquetproducer(::Val, ::Any, ::Any, ::Any) = throw(ArgumentError(READHINT))
parquetsink(::Val, ::Any, ::Any, ::Any, ::Any) = throw(ArgumentError(WRITEHINT))
# Optional: rejects `writeparquet` options the backend can't express, at the
# call. `parquetsink` must still check them, since `:auto` may resolve to
# another backend by the time the run starts.
checksinkoptions(::Val, ::NamedTuple) = nothing

"""
    readparquet(path; columns = nothing, time = nothing, rename = nothing,
                sort = false, sortrows = 1_000_000, closed = false,
                skipmissing = false, backend = :auto)
        -> CausalPipeline

A source reading the parquet file at `path`, clipped to `[start, stop)`. Column
types come from the file. Requires a backend: `using DuckDB` or
`using Parquet2`.

The file is read in chunks — a DuckDB result chunk, or one Parquet2 row group —
and data that cannot fall in the window is skipped undecoded: DuckDB pushes the
window into the reader, and Parquet2 skips row groups whose time statistics lie
outside it. Skipping needs the time to come from a column; with a `time`
function the file is scanned from the start, up to the first time past the
window.

# Arguments
- `path`: the file.

# Keywords
- `columns = nothing`: the columns to read, as for [`readcsv`](@ref); the
  others are never decoded.
- `time = nothing`: where `:time` comes from, as for `readcsv`. A `NaN` time is
  an `ArgumentError`, though DuckDB's pushed-down window skips `NaN` times
  silently, as it skips nulls; a `-0.0` time is read as `0.0`.
- `rename = nothing`: a map or a `name -> name` function applied to the column
  names before `time` is resolved, as for `readcsv`. Anything else is an
  `ArgumentError`.
- `sort = false`: stably sort the rows by time, for a file not stored in time
  order. DuckDB sorts in the query and still streams; Parquet2 (and DuckDB with
  a `time` function, a `rename` hiding the time column, or a context time type
  it cannot compare with the column) reads every in-window row and emits them
  as one sorted chunk. Without it, a decreasing time is an
  `ArgumentError`.
- `sortrows = 1_000_000`: under `sort`, DuckDB sorts the window in time slices
  of about this many rows, one query each, so it holds one slice rather than
  the window. Slices are cut at approximate quantiles of the time, and rows
  sharing a time are never split, so a slice can run larger. There are at most
  1024 slices; a larger window gets larger ones. Each slice is its own read
  of the file, pruned only by row-group statistics, so on a file not written
  in time order a smaller `sortrows` costs more reads. If the cut times
  collapse into fewer than half the slices asked for (heavy ties, or a
  floating time column spanning few values of an integer context), the
  window is sorted in those larger slices, with a warning. Unused by Parquet2.
  Must be positive.
- `closed = false`: clip to `[start, stop]` instead, keeping rows at `stop`.
- `skipmissing = false`: drop rows whose time is `missing` (a null, or a `time`
  function returning `missing`). Without it such a row is an `ArgumentError`,
  though DuckDB's pushed-down window skips null times silently.
- `backend = :auto`: `:duckdb`, `:parquet2`, or `:auto` (DuckDB if loaded).
  Naming a backend that is not loaded is an `ArgumentError`.

Unlike `readcsv`, there is no `types` (column types come from the file) and no
`delim`. Order and missing-time errors are raised only for the rows actually
read.
"""
function readparquet(path::AbstractString; columns = nothing, time = nothing,
    rename = nothing, sort::Bool = false, sortrows::Integer = 1_000_000,
    closed::Bool = false,
    skipmissing::Bool = false, backend::Symbol = :auto)
    checksourcetimespec(time, "readparquet")
    checkrename(rename, "readparquet")
    names = sourcecolumns(columns, "readparquet")
    checkpositive(sortrows, "readparquet sortrows")
    resolvebackend(backend, :duckdb, READHINT)   # eager: fail at the call site
    # times computed by a function can't be pushed down, so every run reads
    # the file from its beginning
    return pipesource(; stopfree = !closed, rescans = time isa Function) do ctx::Context
        clip = SourceClip(ctx, path, "parquet file", time, rename, closed,
            skipmissing, names)
        return ChunkSource(
            parquetproducer(resolvebackend(backend, :duckdb, READHINT), clip,
                sort, Int(sortrows)),
        )
    end
end

"""
    writeparquet(path; queue = 1, rowgroupsize = 1_000_000, backend = :auto,
                 kwargs...) -> (CausalPipeline -> CausalPipeline)
    writeparquet(p::CausalPipeline, path; ...) -> CausalPipeline

A pass-through transform writing every chunk to the parquet file at `path`, then
yielding it downstream unchanged. Requires a backend: `using Parquet2` or
`using DuckDB`. Writing happens on a background task, as for
[`writecsv`](@ref).

# Arguments
- `path`: the file, truncated when the pipeline starts running.

# Keywords
- `queue = 1`: how many chunks may wait for the writer before the pipeline
  blocks; `0` hands each chunk over directly. Must be non-negative.
- `rowgroupsize = 1_000_000`: rows per row group. Chunks are merged but never
  split, so `1` writes one row group per chunk. Must be positive. Exact under
  Parquet2; under DuckDB rounded up to a multiple of 2048.
- `backend = :auto`: `:parquet2`, `:duckdb`, or `:auto` (Parquet2 if loaded).
  Parquet2 writes each row group as it fills, holding at most `rowgroupsize`
  rows; DuckDB stages the whole output in a temporary table and writes it at
  the end. Naming a backend that is not loaded is an `ArgumentError`.
- `kwargs...`: passed to `Parquet2.FileWriter` (`compression_codec`,
  `npages`, `metadata`, …). `compute_statistics` defaults to `["time"]`, the
  statistics `readparquet` skips by. DuckDB accepts only `compression_codec`
  (`:zstd`, `:snappy`, `:gzip` or `:uncompressed`, as a `Symbol` or a string);
  under DuckDB another option or codec is an `ArgumentError`.

A parquet file is valid only once the stream is exhausted — by [`load`](@ref),
[`scan`](@ref) or a fully drained [`stream`](@ref); an abandoned stream leaves
an unusable file. An empty stream writes a valid file with no rows and only a
`time` column.

```jldoctest
using Parquet2   # or DuckDB
dir = mktempdir()
ticks = DataFrame(time = [1, 2], bid = [10.0, 10.5], ask = [10.2, 10.7])
readtable(ticks) |> writeparquet(joinpath(dir, "ticks.parquet")) |> scan(Context(0, 10))

readparquet(joinpath(dir, "ticks.parquet")) |>
    addcolumns(r -> (; mid = (r.bid + r.ask) / 2)) |>
    writeparquet(joinpath(dir, "mids.parquet")) |>
    scan(Context(0, 10))
DataFrame(load(Context(0, 10), readparquet(joinpath(dir, "mids.parquet"))))

# output

2×4 DataFrame
 Row │ time   bid      ask      mid
     │ Int64  Float64  Float64  Float64
─────┼──────────────────────────────────
   1 │     1     10.0     10.2     10.1
   2 │     2     10.5     10.7     10.6
```
"""
function writeparquet(path::AbstractString; queue::Integer = 1,
    rowgroupsize::Integer = 1_000_000, backend::Symbol = :auto, kwargs...)
    checkqueue(queue, "writeparquet")
    checkpositive(rowgroupsize, "writeparquet rowgroupsize")
    # A concretely typed NamedTuple, for the per-row-group splat.
    opts = values(kwargs)
    # eager: fail at the call site
    checksinkoptions(resolvebackend(backend, :parquet2, WRITEHINT), opts)
    return sinktransform(
        () -> parquetsink(
            resolvebackend(backend, :parquet2, WRITEHINT), String(path), Int(queue),
            Int(rowgroupsize), opts),
    )
end
writeparquet(p::CausalPipeline, path::AbstractString; kwargs...) =
    writeparquet(path; kwargs...)(p)

# The file's name for the column that becomes `:time`, or nothing when it can't
# be pinned down (a `time` function, no matching column, or an ambiguous
# `rename`). Only the window pushdown uses it, so nothing just costs a fuller
# scan.
function timesourcename(filenames::Vector{String}, time, rename)
    time isa Function && return nothing
    target = String(timetarget(time))
    matches = [n for n in filenames if renamedto(n, rename) == target]
    return length(matches) == 1 ? only(matches) : nothing
end

# Frames and pipelines

Contents: Core types, Evaluation.

## Core types

    Context(start, stop)

The time window a `CausalPipeline` is evaluated over.

#### Arguments
- `start`, `stop`: the window bounds, promoted to a common time type `T`. Any
  ordered type works (`DateTime`, `Int`, `Float64`, …); `start <= stop` is
  required, so neither may be `NaN`. A `-0.0` bound is stored as `0.0`.

Sources clip their output to the half-open interval `[start, stop)`. A loaded
`CausalFrame` may also hold rows at `stop`, since some transforms (such
as `summarize`) emit there.

---

    timetype(ctx::Context{T}) -> T

The time type of a context.

---

    CausalFrame(ctx::Context, chunks::Vector{DataFrame})
    CausalFrame(ctx::Context, df::DataFrame)

A materialized time-series table over the window `ctx`, usually obtained from
`load` rather than constructed directly.

#### Arguments
- `ctx`: the window the data covers.
- `chunks` / `df`: the data, as time-ordered DataFrames. The frame takes
  ownership of them; do not mutate them afterwards.

The constructor checks, throwing an `ArgumentError` otherwise, that every
non-empty chunk has a `:time` column with element type `<: T`, that all
non-empty chunks share their column names (element types may differ;
`DataFrame(frame)` promotes them), that time is non-decreasing within and
across chunks and never `NaN`, and that every time lies in
`[ctx.start, ctx.stop]`. A `-0.0` time is rewritten as `0.0`, in a new column.

The backing chunks are not part of the API. Read the data through the Tables.jl
interface or `DataFrame(frame)`, and query it with `context`,
`nrow(frame)` and `names(frame)`.

---

    context(frame::CausalFrame) -> Context

The window the frame was loaded over.

---

    DataFrame(frame::CausalFrame) -> DataFrame

Copy the frame into a plain `DataFrame`, promoting column element types across
chunks. A frame with no rows gives a zero-row DataFrame with only `:time`.

## Evaluation

    CausalPipeline(run; startfree = false, stopfree = false, rescans = false)
        -> CausalPipeline

A lazy description of how to produce time-series data. `run` maps a
`Context` to a single-pass iterator of DataFrame chunks whose `:time`
is non-decreasing within and across chunks. Nothing runs until the pipeline is
evaluated by `load`, `stream` or `scan`.

Build pipelines from sources (such as `clock` or `readcsv`)
and chain transforms with `|>`:

```julia
ticks = DataFrame(time = [1, 2, 3], bid = [10.0, -1.0, 10.4], ask = [10.2, 10.3, 10.6])
p = readtable(ticks) |>
    filterrows(r -> r.bid > 0) |>
    addcolumns(r -> (; mid = (r.bid + r.ask) / 2))
load(Context(0, 10), p)

# output

CausalFrame{Int64} with 2 rows over [0, 10]
 Row │ time   bid      ask      mid
     │ Int64  Float64  Float64  Float64
─────┼──────────────────────────────────
   1 │     1     10.0     10.2     10.1
   2 │     3     10.4     10.6     10.5
```

Every operator is *causal*: its output at time `t` depends only on input rows
with time `<= t`.

A pipeline read by several operators of one evaluation runs once for all of
them when that is exact; see `sharing`. The constructor builds a source
of your own. It is shared only between readers asking for the same context,
unless it declares that its rows don't depend on where the context starts or
stops.

#### Arguments
- `run`: a function `ctx -> iterator` of `DataFrame` chunks clipped to the
  context.

#### Keywords
- `startfree = false`: whether running over an earlier start and dropping the
  rows before `start` gives the rows a run from `start` gives, as for a file.
- `stopfree = false`: likewise for a later stop and the rows at or after
  `stop`. A source emitting rows at `stop` isn't `stopfree`.
- `rescans = false`: whether every run reads the source from its beginning,
  whatever the start, as a file without an index is read. Readers whose
  contexts leave a gap then share one run instead of reading it twice. It
  matters only when `startfree` and `stopfree` are both true: otherwise
  readers with different contexts never share a run.

---

    load(ctx::Context, p::CausalPipeline) -> CausalFrame
    load(ctx::Context) -> (CausalPipeline -> CausalFrame)

Evaluate `p` over `ctx` and materialize the result as a `CausalFrame`.
The only evaluation that holds the whole window in memory; the frame wraps the
produced chunks without copying them. An empty result gives a zero-row frame
with only `:time`.

The curried form ends a chain: `p |> load(ctx)` is `load(ctx, p)`.

---

    stream(ctx::Context, p::CausalPipeline) -> iterator of CausalFrames
    stream(ctx::Context) -> (CausalPipeline -> iterator of CausalFrames)

Evaluate `p` over `ctx` incrementally, yielding one `CausalFrame` per
chunk. Chunk sizes are set by the source (for example `clock`'s `batchsize` or
`readcsv`'s `chunkbytes`). Transforms carry their state across chunks, so
concatenating the streamed frames equals `load(ctx, p)`.

The frames' contexts tile the window: frame `i` covers `[bᵢ₋₁, bᵢ)`, where
`b₀ = ctx.start` and `bᵢ` is the first time of chunk `i + 1`; the last frame
extends to `ctx.stop`. The iterator is single-pass and looks one chunk ahead.

The curried form ends a chain: `p |> stream(ctx)` is `stream(ctx, p)`.

---

    scan(ctx::Context, p::CausalPipeline) -> Nothing
    scan(ctx::Context) -> (CausalPipeline -> Nothing)

Evaluate `p` over `ctx` for its side effects, discarding each chunk as it is
produced — the way to run a pipeline ending in a writer such as
`writecsv`. Chunks are validated as by `load`.

The curried form ends a chain: `p |> scan(ctx)` is `scan(ctx, p)`.

---

    runchunks(ctx::Context, p::CausalPipeline) -> iterator of DataFrames
    runchunks(ctx::Context) -> (CausalPipeline -> iterator of DataFrames)

Evaluate `p` over `ctx` incrementally, yielding the pipeline's own chunks. For
code building on CausalFrames: a `CausalPipeline` whose `run` serves
another pipeline, or a loop draining one with progress. To read data, use
`load` or `stream`.

The chunks are what a `CausalPipeline`'s `run` returns: non-empty DataFrames
whose `:time` is non-decreasing within and across chunks. Unlike `stream`, it
neither looks a chunk ahead nor copies, and it skips the checks `load` and
`stream` make of a source of your own. The iterator is single-pass. A chunk may
share its columns with the source's table or with another reader, so don't
mutate it.

```julia
ticks = readtable(DataFrame(time = [1, 2, 3], x = [1.0, 2.0, 3.0]))
logged = CausalPipeline() do ctx
    println("running over ", ctx.start, " to ", ctx.stop)
    runchunks(ctx, ticks)
end
sum(nrow, runchunks(Context(0, 3), logged))

# output

running over 0 to 3
2
```

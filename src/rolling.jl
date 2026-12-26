# The rolling-window summarization transform. The augmented stream drives a
# chunkmap and pulls the summarized stream on demand. Each accumulator's window
# algorithm follows its structure (tiers.jl): groups slide per-key running
# states in O(1) amortized per row, other monoids query per-key two-stack
# queues in O(1) amortized, and the rest re-fold the window's buffered rows in
# O(window). One kernel drives all three tiers, emitting each window from their
# states merged back into dependency order. Type-unstable setup runs once per
# chunk; the kernel takes concretely typed arguments. A `Bars` window counts
# rows instead: each key keeps a ring of its newest rows, and a row leaves the
# window when it is pushed `n + 1` rows deep, on admission rather than by time.

"""
    Bars(n::Integer) -> Bars

A bar-count look-back for [`addrollingcolumns`](@ref): the window at a row
holds the last `n` summarized rows with time at or before the row's (under
the row's key), where a time look-back holds the rows within a time span.
Until `n` rows have arrived, every output of the window is `missing`, even a
summarizer's whose empty value is not ([`Count`](@ref), [`Sum`](@ref)), so
each of its columns is `Union{Missing, T}`.

Rows sharing a timestamp are admitted together, so a row followed by rows at
the same time has them in its window: this is the last `n` rows per row only
when times are unique per key. A bar count has no time span, so it doesn't
widen the summarized input to before `start`, and the first `n - 1` rows of each
key are `missing`. A time look-back in the same call does widen it, and the
`Bars` window then counts those earlier rows too.

# Arguments
- `n`: the number of rows in the window; less than 1 is an `ArgumentError`.

```jldoctest
df = DataFrame(time = [1, 2, 4, 7], x = [1.0, 2.0, 3.0, 4.0])
p = readtable(df) |> addrollingcolumns((b2 = Bars(2), t2 = 2), Sum(:x))
DataFrame(load(Context(0, 10), p))

# output

4×4 DataFrame
 Row │ time   x        b2_x_sum   t2_x_sum
     │ Int64  Float64  Float64?   Float64
─────┼─────────────────────────────────────
   1 │     1      1.0  missing         1.0
   2 │     2      2.0        3.0       3.0
   3 │     4      3.0        5.0       5.0
   4 │     7      4.0        7.0       4.0
```
"""
struct Bars
    n::Int
    function Bars(n::Integer)
        checkpositive(n, "Bars count")
        return new(Int(n))
    end
end

"""
    addrollingcolumns(windows, summarizers; key = nothing,
                      from = nothing) -> (CausalPipeline -> CausalPipeline)
    addrollingcolumns(p::CausalPipeline, windows, summarizers;
                      ...) -> CausalPipeline

A transform appending, for each row at time `t` and each window, the summaries
of the rows with time in `[t - lookback, t]`, or of the last `n` rows under a
[`Bars`](@ref)`(n)` look-back. Columns are named `{window}_{column}`, e.g.
`m5_price_sum`. The summarized pipeline runs over a context widened by the
longest time look-back, so the first row already sees a full window.

# Arguments
- `windows`: window names and their look-backs, as a `NamedTuple`
  (`(m5 = Minute(5), h1 = Hour(1), b20 = Bars(20))`), a `name => lookback`
  pair, or a collection of pairs. Names must be unique; a time look-back must
  be non-negative and subtractable from the time type.
- `summarizers`: a [`Summarizer`](@ref) or a collection of them. Their output
  columns may not collide with existing columns.

# Keywords
- `key = nothing`: a column name or collection of distinct column names other
  than `:time`, present in both inputs. With a key, a row's window holds only
  rows with the same key.
- `from = nothing`: a pipeline to summarize instead of the input itself. Its
  rows relate to the output rows by time and key only. By default the input is
  summarized.

The summarized pipeline (the input itself, or one built from it) and the input
run once for both sides when the rows don't depend on where the run starts,
the output side dropping the rows before `start`; see [`sharing`](@ref). A
running count does depend on it. The `w2` look-back widens the summarized
context to start at 1, so the summaries sum the counts from there, while the
output rows come from their own run over `[3, 6)`, whose counts restart at 1:

```jldoctest
p = clock(1) |> addsummarycolumns(Count())
t = addrollingcolumns((w2 = 2,), Sum(:count))
DataFrame(load(Context(3, 6), p |> t))

# output

3×3 DataFrame
 Row │ time   count  w2_count_sum
     │ Int64  Int64  Int64
─────┼────────────────────────────
   1 │     3      1             6
   2 │     4      2             9
   3 │     5      3            12
```

An empty time window, including one for an unseen key, gives the summarizers'
empty values, so a column's type may widen (`Min` gives `Union{Missing, T}`).
A `Bars` window holding fewer than `n` rows gives `missing` instead.
"""
function addrollingcolumns(@nospecialize(windows), @nospecialize(summarizers);
    @nospecialize(key = nothing), from::Union{Nothing,CausalPipeline} = nothing)
    windownames, lookbacks = towindows(windows)
    isempty(windownames) &&
        throw(ArgumentError("addrollingcolumns requires at least one window"))
    allunique(windownames) ||
        throw(ArgumentError("addrollingcolumns window names must be unique"))
    keycols = keycolumns(key, "addrollingcolumns")
    protos, requested, terms =
        prototypes(tosummarizers(summarizers, "addrollingcolumns"), Symbol[],
            "addrollingcolumns")
    prefixednames = Symbol[]
    for w in windownames, n in requested
        pn = prefixedname(w, n)
        pn in prefixednames && throw(
            ArgumentError(
                "addrollingcolumns output column $(repr(pn)) appears more than once"),
        )
        push!(prefixednames, pn)
    end
    cfg = RollingConfig(windownames, lookbacks, keycols, Val(Tuple(keycols)),
        protos, Val(requested), prefixednames, terms,
        storedcolumns(protos, keycols))
    # A `Bars` window counts rows back from the run's start.
    startfree = !any(isbars, lookbacks)
    contexts = ctx -> (rollingcontext(ctx, cfg.lookbacks), ctx)
    return function (@nospecialize(p::CausalPipeline),)
        # Summarizing its own input, both sides read `p`, which the plan runs
        # once when it may (issue #105): a run per side made a chain of d
        # stages run its source 2^d times (issue #98).
        summarized = from === nothing ? p : from
        return pipenode((summarized, p); contexts, startfree) do ctx, ins
            sctx = rollingcontext(ctx, cfg.lookbacks)
            leadin = sctx.start < ctx.start ? ctx.start : nothing
            gate = LeadInGate(RollingState(openinput(ins, 1)), cfg,
                PullCursor(openinput(ins, 2)), from === nothing, leadin)
            # Through the gate, whose `cfg` is erased, so the iterator's type
            # and the per-chunk driver are the same for every summarizer set.
            return chunkmap(c -> rollchunk!(gate.rs, gate.cfg, c), afterleadin(gate))
        end
    end
end
addrollingcolumns(p::CausalPipeline, @nospecialize(windows),
    @nospecialize(summarizers); kwargs...) =
    addrollingcolumns(windows, summarizers; kwargs...)(p)

# The augmented chunks, pulled only once the lead-in is admitted: pulling one
# first would have a run shared by both sides queue the whole lead-in for the
# summarized side, at full width, before the windows could drop any of it.
afterleadin(gate) = ChunkSource(() -> pullafterleadin!(gate))

# A window's output column for the summary `n`.
prefixedname(w, n) = Symbol(w, '_', n)

# Normalized window spec: names as a Symbol tuple and look-backs as a tuple, so
# heterogeneous look-back types (say Minute and Hour) stay concrete.
towindows(@nospecialize(w::NamedTuple)) = (keys(w), values(w))
function towindows(@nospecialize(w))
    # A lone pair is wrapped, as it would iterate its name and look-back.
    ps = w isa Pair ? (w,) : iscollection(w) ? collect(w) : (w,)
    all(isnamepair, ps) || throw(
        ArgumentError(
            "addrollingcolumns windows must be a NamedTuple or name => lookback pairs"),
    )
    return (Tuple(Symbol(first(p)) for p in ps), Tuple(last(p) for p in ps))
end

# Look-backs may be of incomparable types, so the earliest widened start is
# found in the time type. A bar count has no span and widens nothing.
function rollingcontext(ctx::Context, @nospecialize(lookbacks::Tuple))
    earliest = lookbackstart(ctx, lookbacks[1])
    for j in 2:length(lookbacks)
        s = lookbackstart(ctx, lookbacks[j])
        s < earliest && (earliest = s)
    end
    return Context(earliest, ctx.stop)
end

lookbackstart(ctx::Context, ::Bars) = ctx.start
lookbackstart(ctx::Context, lb) =
    widenstart(ctx, lb, "addrollingcolumns lookback").start

isbars(lb) = lb isa Bars

struct RollingConfig
    windownames::Tuple{Vararg{Symbol}}
    lookbacks::Tuple
    keycols::Vector{Symbol}
    keynames::Val
    protos::Tuple
    outs::Val
    prefixednames::Vector{Symbol}
    terms::NamedTuple  # the row terms, from `prototypes`
    stored::Union{Nothing,Tuple{Vararg{Symbol}}}  # from `storedcolumns`
    RollingConfig(@nospecialize(windownames::Tuple{Vararg{Symbol}}),
        @nospecialize(lookbacks::Tuple), keycols::Vector{Symbol},
        @nospecialize(keynames::Val), @nospecialize(protos::Tuple),
        @nospecialize(outs::Val), prefixednames::Vector{Symbol},
        @nospecialize(terms::NamedTuple),
        @nospecialize(stored::Union{Nothing,Tuple{Vararg{Symbol}}})) =
        new(windownames, lookbacks, keycols, keynames, protos, outs,
            prefixednames, terms, stored)
end

# Per-run state. The untyped fields are per-chunk setup; per-row work sits
# behind the rollsegment! function barrier.
mutable struct RollingState
    const summarized::PullCursor  # the summarized chunks; `done` once exhausted
    snt::Any           # current summarized column table (nothing until pulled)
    spos::Int          # index of the next unadmitted summarized row in snt
    stypes::Union{Nothing,NamedTuple}  # promotion of summarized schemas seen
    tiers::Any         # RollTiers for the realized state types
    derived::Any       # derived tier's state tuple
    perm::Any          # tier permutation Val
    valtypes::Any      # per window, the output value NamedTuple type
    emptyrows::Any     # per window, its empty row: emptyvalues, or all missing
    vals::Any          # per-window value vectors for the chunk in progress
    passthrough::Bool  # the summarized stream produced no chunks at all
    checked::Bool      # augmented-side name/key validation done
    RollingState(schunks) = new(PullCursor(schunks), nothing, 1,
        nothing, nothing, nothing, nothing, nothing, nothing, nothing, false, false)
end

# The window structures for one tiering (tiers.jl), R being the stored row
# type. The buffer holds the admitted rows still inside some time window, in
# time order, with a per-window eviction head: the running tier downdates rows
# as the head passes them, and the refold tier folds each window from its head.
# A `Bars` window's head sits past the buffer's end, so it never holds rows
# there. Instead each key keeps a ring of its newest `barcap` rows (one more
# than the longest bar count, so the row leaving is still there to downdate),
# from which the running tier downdates and the refold tier folds. The monoid
# queues own their rows, so a call with only monoid and derived states keeps no
# buffer and no rings (`nothing`), nor does a call without time windows keep a
# buffer.
struct RollTiers{R,B,RG,G,MQ,SR<:Tuple,ST<:Tuple,SF<:Tuple}
    buffer::B              # Vector{R}, or nothing
    winheads::Vector{Int}  # per window, the first buffered row inside it
    rings::RG              # KeyDict{K,RowRing{R}}, or nothing
    barcap::Int            # the rings' capacity
    running::G             # NTuple{W,RunningTable{K,SR}}, or nothing
    monoids::MQ            # KeyDict{K,MonoidQueues{ST,R,T}}, or nothing
    runningprotos::SR      # the running tier's templates
    monoidprotos::ST       # the monoid tier's templates
    refoldprotos::SF       # the refold tier's templates
end

# Build the tiers for the realized types, from scratch or, after a widening,
# from the previous tiers' live rows (`rebuildbuffer`, `rebuildmonoids`). A
# widening always rebuilds rather than widening in place: rare, O(live), and
# correct for every transition, including one that demotes an accumulator from
# the running tier to the monoid tier. Type-unstable, once per run and per
# widening.
function rolltiers(@nospecialize(tg::Tiering), @nospecialize(types::NamedTuple),
    @nospecialize(keynames::Val), @nospecialize(lookbacks::Tuple),
    @nospecialize(old))
    K = storekeytype(types, keynames)
    R = storerowtype(types)
    T = types.time
    nwindows = length(lookbacks)
    anybars = any(isbars, lookbacks)
    barcap = anybars ? maximum(lb -> isbars(lb) ? lb.n : 0, lookbacks) + 1 : 0
    needbuf = !(isempty(tg.running) && isempty(tg.refold))
    if old === nothing
        buffer = needbuf && !all(isbars, lookbacks) ? R[] : nothing
        winheads = buffer === nothing ? Int[] : ones(Int, nwindows)
        rings = anybars && needbuf ? KeyDict{K,RowRing{R}}() : nothing
        if isempty(tg.running)
            running = nothing
        else
            RT = RunningTable{K,typeof(tg.running)}
            rts = Vector{Any}(undef, nwindows)
            for w in 1:nwindows
                @inbounds rts[w] = RT()
            end
            running = Tuple(rts)
        end
        monoids =
            isempty(tg.monoid) ? nothing :
            KeyDict{K,queuestype(tg.monoid, R, T)}()
        return RollTiers{R}(buffer, winheads, rings, barcap, running, monoids,
            tg.running, tg.monoid, tg.refold)
    end
    return widenrolltiers(tg, K, R, T, keynames, lookbacks, old, nwindows,
        anybars, barcap)
end

function widenrolltiers(@nospecialize(tg::Tiering), @nospecialize(K::Type),
    @nospecialize(R::Type), @nospecialize(T::Type),
    @nospecialize(keynames::Val), @nospecialize(lookbacks::Tuple),
    @nospecialize(old), nwindows::Int, anybars::Bool, barcap::Int)
    oldbuffered = old.buffer !== nothing
    oldhead = oldbuffered ? minimum(old.winheads) : 1
    # A time window's rows are in the buffer; a Bars window's in the rings.
    buffer = all(isbars, lookbacks) ? nothing : rebuildbuffer(tg, R, old)
    winheads =
        buffer === nothing ? Int[] :
        oldbuffered ? copy(old.winheads) : ones(Int, nwindows)
    # Each key's live rows, when a Bars window needs them from the old tiers.
    suffixes = anybars ? barsuffixes(K, R, old, oldhead, keynames) : nothing
    rings =
        anybars && !(isempty(tg.running) && isempty(tg.refold)) ?
        rebuildrings(K, R, barcap, suffixes) : nothing
    if isempty(tg.running)
        running = nothing
    else
        RT = RunningTable{K,typeof(tg.running)}
        rts = Vector{Any}(undef, nwindows)
        for w in 1:nwindows
            @inbounds rts[w] = replaywindow!(RT(), lookbacks[w], buffer,
                buffer === nothing ? 1 : winheads[w], rings, tg.running,
                keynames)
        end
        running = Tuple(rts)
    end
    monoids =
        suffixes === nothing ?
        rebuildmonoids(tg, K, R, T, old, oldhead, keynames, lookbacks) :
        suffixmonoids(tg, K, R, T, suffixes, keynames, lookbacks)
    return RollTiers{R}(buffer, winheads, rings, barcap, running, monoids,
        tg.running, tg.monoid, tg.refold)
end

RollTiers{R}(buffer::B, winheads::Vector{Int}, rings::RG, barcap::Int,
    running::G, monoids::MQ, runningprotos::SR, monoidprotos::ST,
    refoldprotos::SF) where {R,B,RG,G,MQ,SR,ST,SF} =
    RollTiers{R,B,RG,G,MQ,SR,ST,SF}(buffer, winheads, rings, barcap, running,
        monoids, runningprotos, monoidprotos, refoldprotos)

# A window's running table, replayed from the rows the window holds: a time
# window's from the buffer (from its head), a Bars window's from each key's
# ring (its newest n rows).
replaywindow!(rt::RunningTable, lb, buffer, head::Int, rings, stateprotos,
    keynames::Val) = replayrunning!(rt, buffer, head, stateprotos, keynames)
function replaywindow!(rt::RunningTable, lb::Bars, buffer, head::Int,
    rings::AbstractDict, stateprotos, keynames::Val)
    for (_, ring) in rings, j in min(length(ring), lb.n):-1:1
        row = ringback(ring, j)
        admitgroup!(rt, stateprotos, keyvalues(row, keynames), row)
    end
    return rt
end

# Every key's live rows, oldest first, for a rebuild with Bars windows. Each of
# the old tiers holds a suffix of every key's stream (its ring, its queues'
# live rows, its rows in the buffer from `head`), so the longest one holds them
# all.
function barsuffixes(@nospecialize(K::Type), @nospecialize(R::Type),
    @nospecialize(old), head::Int, @nospecialize(keynames::Val))
    suffixes = KeyDict{K,Vector{R}}()
    function offer!(k, rows)
        cur = get(suffixes, k, nothing)
        (cur === nothing || length(rows) > length(cur)) && (suffixes[k] = rows)
        return nothing
    end
    if old.rings !== nothing
        for (k, ring) in old.rings
            offer!(k, R[ringback(ring, j) for j in length(ring):-1:1])
        end
    end
    if old.monoids !== nothing
        for (k, mq) in old.monoids
            offer!(k, convert(Vector{R}, liverows(mq)))
        end
    end
    if old.buffer !== nothing
        bykey = KeyDict{K,Vector{R}}()
        for j in head:length(old.buffer)
            row = convert(R, old.buffer[j])
            push!(get!(() -> R[], bykey, keyvalues(row, keynames)), row)
        end
        for (k, rows) in bykey
            offer!(k, rows)
        end
    end
    return suffixes
end

# Each key's ring, holding the newest `cap` rows of its suffix, if any.
function rebuildrings(@nospecialize(K::Type), @nospecialize(R::Type), cap::Int,
    @nospecialize(suffixes))
    rings = KeyDict{K,RowRing{R}}()
    suffixes === nothing && return rings
    for (k, rows) in suffixes
        ring = RowRing{R}(cap)
        for j in max(1, length(rows)-cap+1):length(rows)
            ringpush!(ring, rows[j])
        end
        rings[k] = ring
    end
    return rings
end

# The monoid tier, replayed from every key's live rows.
function suffixmonoids(@nospecialize(tg::Tiering), @nospecialize(K::Type),
    @nospecialize(R::Type), @nospecialize(T::Type), @nospecialize(suffixes),
    @nospecialize(keynames::Val), @nospecialize(lookbacks::Tuple))
    isempty(tg.monoid) && return nothing
    monoids =
        KeyDict{K,queuestype(tg.monoid, R, T)}()
    for (_, rows) in suffixes
        replaymonoids!(monoids, rows, 1, tg.monoid, keynames, lookbacks)
    end
    return monoids
end

# Pull the next summarized chunk (type-unstable, once per chunk), building the
# tiers on the first and rebuilding them when the promoted schema changes.
# Summarizing its own input, the lead-in's first chunk has the augmented
# input's columns and is pulled before any augmented chunk, so it takes the
# augmented side's checks.
function pullsummarized!(rs::RollingState, cfg::RollingConfig,
    self::Bool = false)
    chunk = pull!(rs.summarized)
    if chunk === nothing
        rs.snt === nothing && (rs.passthrough = true)
        return nothing
    end
    if rs.stypes === nothing
        self ? checkaugmented!(rs, cfg, chunk) :
        checkkeycolumns(cfg.keycols, chunk, "addrollingcolumns",
            "the summarized input")
    end
    nt = projectinput(terminput(chunk, cfg.terms, "addrollingcolumns"),
        cfg.stored)
    types = promotetypes(rs.stypes, chunktypes(nt))
    moved = types != rs.stypes
    rs.stypes = types
    rs.snt = nt
    rs.spos = 1
    if moved
        tg = tiering(cfg.protos, types)
        rs.tiers = rolltiers(tg, types, cfg.keynames, cfg.lookbacks, rs.tiers)
        rs.derived = tg.derived
        rs.perm = tg.perm
        setvaltype!(rs, cfg, tg)
    end
    return nothing
end

# Cache each window's output value type and empty row, re-typing any
# half-filled value vectors. A time window's empty row is the empty values; a
# Bars window's is all missing, which its type admits instead.
function setvaltype!(rs::RollingState, cfg::RollingConfig,
    @nospecialize(tg::Tiering))
    V = tieredvaluetype(tg, cfg.protos, cfg.outs)
    VB = barsvaluetype(tg, cfg.outs)
    empty = convert(V, emptyvalues(cfg.protos, cfg.outs))
    partial = missingrow(VB, cfg.outs)
    n = length(cfg.lookbacks)
    vts = Vector{Any}(undef, n)
    ers = Vector{Any}(undef, n)
    for j in 1:n
        b = isbars(cfg.lookbacks[j])
        @inbounds vts[j] = b ? VB : V
        @inbounds ers[j] = b ? partial : empty
    end
    rs.valtypes = Tuple(vts)
    rs.emptyrows = Tuple(ers)
    if rs.vals !== nothing
        converted = Vector{Any}(undef, n)
        for j in 1:n
            @inbounds converted[j] = convert(Vector{rs.valtypes[j]}, rs.vals[j])
        end
        rs.vals = Tuple(converted)
    end
    return nothing
end

# Per-chunk helpers that avoid specializing `Base.map` on every window count
# and value-type tuple; the single-window fast path allocates nothing extra.
function allocvals(@nospecialize(valtypes::Tuple),
    @nospecialize(emptyrows::Tuple), n::Int)
    w = length(valtypes)
    w == 1 && return (newvals(valtypes[1], emptyrows[1], n),)
    out = Vector{Any}(undef, w)
    for j in 1:w
        @inbounds out[j] = newvals(valtypes[j], emptyrows[j], n)
    end
    return Tuple(out)
end
function packwins(@nospecialize(lookbacks::Tuple),
    @nospecialize(emptyrows::Tuple), @nospecialize(vals::Tuple))
    w = length(lookbacks)
    w == 1 && return ((lookbacks[1], emptyrows[1], vals[1]),)
    out = Vector{Any}(undef, w)
    for j in 1:w
        @inbounds out[j] = (lookbacks[j], emptyrows[j], vals[j])
    end
    return Tuple(out)
end

# The augmented side's key and output-name checks, once per run.
function checkaugmented!(rs::RollingState, cfg::RollingConfig,
    c::DataFrame)
    rs.checked && return nothing
    checkkeycolumns(cfg.keycols, c, "addrollingcolumns", "the augmented input")
    checknewcolumns(c, cfg.prefixednames, "addrollingcolumns")
    rs.checked = true
    return nothing
end

function rollchunk!(rs::RollingState, cfg::RollingConfig,
    c::DataFrame)
    checkaugmented!(rs, cfg, c)
    rs.snt === nothing && !rs.summarized.done && pullsummarized!(rs, cfg)
    rs.passthrough && return assembleempty(cfg, c)
    lnt = NamedTuple{(:time, cfg.keycols...)}(Tables.columntable(c))
    # Pre-filled so a mid-chunk widening never converts an undefined slot.
    rs.vals = allocvals(rs.valtypes, rs.emptyrows, nrow(c))
    i = 1
    # The tiers and windows are re-read each pass, since pullsummarized! may
    # rebuild the tiers and re-type the value vectors.
    while true
        wins = packwins(cfg.lookbacks, rs.emptyrows, rs.vals)
        i, rs.spos, needpull = rollsegment!(wins, rs.tiers, rs.derived, rs.perm,
            lnt, i, rs.snt, rs.spos, rs.summarized.done, cfg.lookbacks,
            cfg.keynames, cfg.outs)
        needpull || break
        pullsummarized!(rs, cfg)
    end
    return assemble(cfg, rs, c)
end

hasleadin(times::AbstractVector, pos::Int, start) =
    pos <= length(times) && @inbounds(times[pos]) < start

# Admit every summarized row before `start` ahead of the first augmented pull,
# evicting as it goes, so the windows hold only the rows a row at or after
# `start` can still see. Type-unstable, once per chunk of the lead-in. Guarding
# `hasleadin` skips compiling `leadinsegment!` when no row precedes `start`.
function admitleadin!(rs::RollingState, cfg::RollingConfig,
    start, self::Bool)
    rs.snt === nothing && pullsummarized!(rs, cfg, self)
    while rs.snt !== nothing && hasleadin(rs.snt.time, rs.spos, start)
        rs.spos, more = leadinsegment!(rs.tiers, rs.snt, rs.spos, start,
            cfg.lookbacks, cfg.keynames)
        more && !rs.summarized.done || break
        pullsummarized!(rs, cfg)
    end
    return nothing
end

# `afterleadin`'s state. The fields are abstract, a dispatch per chunk, so a
# stage's iterator type doesn't nest its input's: nested, a chain of eight
# stages took inference minutes, not seconds, to compile.
mutable struct LeadInGate
    const rs::RollingState
    const cfg::RollingConfig
    const cursor::PullCursor
    const self::Bool  # summarizing its own input, not `from`
    start::Any  # the output's start, until the summarized lead-in is admitted
end

function pullafterleadin!(g::LeadInGate)
    if g.start !== nothing
        start, g.start = g.start, nothing
        admitleadin!(g.rs, g.cfg, start, g.self)
    end
    return pull!(g.cursor)
end

newvals(::Type{V}, emptyrow, n::Int) where {V} =
    fill!(Vector{V}(undef, n), emptyrow)

# A row is dead once every window's head has passed it. Dead rows are dropped
# only once they dominate the buffer: amortized O(1) per row.
@inline compactbuffer!(::Nothing, winheads::Vector{Int}) = nothing
@inline function compactbuffer!(buffer::Vector, winheads::Vector{Int})
    dropped = compactdead!(buffer, minimum(winheads) - 1)
    dropped > 0 && (winheads .-= dropped)
    return nothing
end

# --- the kernel ------------------------------------------------------------
#
# Called with concretely typed arguments; an absent tier compiles away.
# Processes augmented rows from index i, admitting summarized rows from snt,
# starting at spos. Returns (i, spos, needpull): needpull means the summarized
# chunk is used up but the stream may hold more rows at or before row i's time,
# so the driver must pull the next chunk before emitting row i.
#
# Per augmented row at time t: admit the summarized rows at or before t into
# every tier (a Bars window downdates the row its admission pushes out); advance
# each time window's eviction head past rows older than its look-back,
# downdating them out of the running tier; then emit each window from the
# tiers' states for the row's key. `wins` holds each window's look-back, empty
# row and value vector, peeled together since a Bars window's value type
# differs.
@inline function steproll!(tiers::RollTiers{R}, t, snt::NamedTuple,
    spos::Int, slen::Int, sdone::Bool, lookbacks::Tuple,
    keynames::Val) where {R}
    while spos <= slen && @inbounds(snt.time[spos]) <= t
        admitroll!(tiers, rowat(R, snt, spos), keynames, lookbacks)
        spos += 1
    end
    spos > slen && !sdone && return (spos, true)
    # A row outside a window stays outside it. A row admitted already
    # outside a short window is downdated right back out here.
    evictroll!(t, tiers, tiers.buffer, keynames, 1, lookbacks...)
    # Compacting per row keeps the buffer at the window's size, not the
    # chunk's.
    compactbuffer!(tiers.buffer, tiers.winheads)
    return (spos, false)
end

function rollsegment!(wins::Tuple, tiers::RollTiers{R}, derived::Tuple,
    perm::Val, lnt::NamedTuple, i::Int, snt::NamedTuple, spos::Int,
    sdone::Bool, lookbacks::Tuple, keynames::Val, outs::Val) where {R}
    n = length(lnt.time)
    slen = length(snt.time)
    # One refold state tuple for the segment, zeroed between windows after
    # `summaryvalues` copies the result out, so re-folding allocates per
    # segment, not per row.
    scratch = map(fresh, tiers.refoldprotos)
    while i <= n
        t = @inbounds lnt.time[i]
        spos, needpull = steproll!(tiers, t, snt, spos, slen, sdone, lookbacks,
            keynames)
        needpull && return (i, spos, true)
        k = keyat(lnt, i, keynames)
        scratch = emitroll!(i, t, k, tiers, derived, perm,
            keyqueues(tiers.monoids, k), scratch, keynames, outs, 1, wins...)
        i += 1
    end
    return (i, spos, false)
end

# The lead-in's kernel: admits the summarized rows before `start` from spos.
# Every later row is at or after the newest one admitted, at τ, so each window
# evicts against τ (the monoid queues expire against their rows' own times on
# admission). Returns (spos, more): more means the chunk is used up.
function leadinsegment!(tiers::RollTiers{R}, snt::NamedTuple, spos::Int,
    start, lookbacks::Tuple, keynames::Val) where {R}
    slen = length(snt.time)
    while spos <= slen
        τ = @inbounds snt.time[spos]
        τ < start || return (spos, false)
        admitroll!(tiers, rowat(R, snt, spos), keynames, lookbacks)
        evictroll!(τ, tiers, tiers.buffer, keynames, 1, lookbacks...)
        compactbuffer!(tiers.buffer, tiers.winheads)
        spos += 1
    end
    return (spos, true)
end

# Admit the row into every tier.
@inline function admitroll!(tiers::RollTiers, row, keynames::Val,
    lookbacks::Tuple)
    pushrow!(tiers.buffer, row)
    k = keyvalues(row, keynames)
    admitrunning!(tiers.running, tiers.runningprotos, k, row)
    admitmonoid!(tiers.monoids, tiers.monoidprotos, k, row, lookbacks)
    admitrings!(tiers.rings, tiers.running, tiers.barcap, k, row, lookbacks)
    return nothing
end

# Push the row into its key's ring, then downdate, from each Bars window's
# running table, the row the push took it past: n + 1 rows deep, oldest first.
@inline admitrings!(::Nothing, running, cap::Int, k, row, lookbacks) = nothing
@inline function admitrings!(rings::KeyDict{K,RowRing{R}}, running, cap::Int, k,
    row, lookbacks::Tuple) where {K,R}
    ring = get!(() -> RowRing{R}(cap), rings, k)
    ringpush!(ring, row)
    evictbars!(running, ring, k, 1, lookbacks...)
    return nothing
end

@inline evictbars!(running, ring::RowRing, k, w::Int) = nothing
@inline evictbars!(running, ring::RowRing, k, w::Int, lb, rest...) =
    evictbars!(running, ring, k, w + 1, rest...)
@inline function evictbars!(running, ring::RowRing, k, w::Int, lb::Bars,
    rest...)
    if length(ring) > lb.n
        g = evictkey!(windowtable(running, w), k, ringback(ring, lb.n + 1))
        # The ring's newest n rows are the group's live rows.
        refoldgroup!(g, ring, lb.n)
    end
    return evictbars!(running, ring, k, w + 1, rest...)
end

# The per-window tables are a homogeneous tuple, so Int indexing is type-stable.
# Not a Vector: that cost the running and Bars benchmarks 5-11% at runtime
# (notes/compile-time.md).
@inline admitrunning!(::Nothing, stateprotos, k, row) = nothing
@inline function admitrunning!(tables::Tuple, stateprotos::Tuple, k, row)
    for w in 1:length(tables)
        admitgroup!(tables[w], stateprotos, k, row)
    end
    return nothing
end

@inline admitmonoid!(::Nothing, stateprotos, k, row, lookbacks) = nothing
@inline admitmonoid!(monoids::KeyDict{K,Q}, stateprotos::Tuple, k, row,
    lookbacks::Tuple) where {K,Q<:MonoidQueues} =
    queuepush!(
        get!(() -> newqueues(Q, stateprotos, length(lookbacks)), monoids, k),
        row,
        lookbacks,
    )

# One window per recursion step, peeling the (possibly heterogeneous)
# look-backs with the window index in tow.
@inline evictroll!(t, tiers::RollTiers, ::Nothing, keynames::Val, w::Int,
    lookbacks...) = nothing
@inline evictroll!(t, tiers::RollTiers, buffer::Vector, keynames::Val,
    w::Int) = nothing
# A Bars window keeps its head past the buffer's end, holding no rows there.
@inline function evictroll!(t, tiers::RollTiers, buffer::Vector, keynames::Val,
    w::Int, lb::Bars, rest...)
    @inbounds tiers.winheads[w] = length(buffer) + 1
    return evictroll!(t, tiers, buffer, keynames, w + 1, rest...)
end
@inline function evictroll!(t, tiers::RollTiers, buffer::Vector, keynames::Val,
    w::Int, lb, rest...)
    @inbounds tiers.winheads[w] = evicthead!(buffer, tiers.winheads[w], t, lb,
        windowtable(tiers.running, w), keynames)
    return evictroll!(t, tiers, buffer, keynames, w + 1, rest...)
end

# The key's queues: `()` without a monoid tier, `nothing` for a key with no
# rows.
@inline keyqueues(::Nothing, k) = ()
@inline keyqueues(monoids::AbstractDict, k) = get(monoids, k, nothing)

# A tier's states for one window: `()` when the call has no such tier, `nothing`
# when the window holds no rows of the key, the state tuple otherwise. A Bars
# window holding fewer than n rows is partial: `nothing`, as if empty.
@inline runningstates(::Nothing, w::Int, k, lb) = ()
@inline function runningstates(tables::Tuple, w::Int, k, lb)
    g = get(tables[w].groups, k, nothing)
    return g === nothing || partialbars(lb, g.live) ? nothing : g.states
end

@inline partialbars(lb, live::Int) = false
@inline partialbars(lb::Bars, live::Int) = live < lb.n

# Window w's borrowed states from the key's queues (`queuestates`), expired to
# t first; a Bars window over fewer than n rows is partial.
@inline monoidstates(::Tuple{}, w::Int, t, lb) = ()
@inline monoidstates(::Nothing, w::Int, t, lb) = nothing
@inline function monoidstates(mq::MonoidQueues, w::Int, t, lb)
    partialbars(lb, nstored(mq)) && return nothing
    expirequeue!(mq, w, t, lb)
    return queuestates(mq, w)
end

# A Bars window holds the key's newest n rows, so expiry is by count.
@inline expirewindow!(mq::MonoidQueues, q::PartialQueue, t, lb::Bars) =
    keepnewest!(mq, q, lb.n)

# Fold key k's rows from the window's eviction head into the zeroed scratch
# (a Bars window: the newest n rows of the key's ring). Returns the states
# (nothing for no rows, or a partial Bars window) and the scratch to thread on.
@inline refoldstates(scratch::Tuple{}, tiers::RollTiers, w::Int, k,
    keynames::Val, lb) = ((), scratch)
@inline refoldstates(scratch::Tuple{Any,Vararg}, tiers::RollTiers, w::Int, k,
    keynames::Val, lb) =
    refoldbuffer(scratch, tiers.buffer, tiers.winheads, w, k, keynames)
@inline function refoldstates(scratch::Tuple{Any,Vararg}, tiers::RollTiers,
    w::Int, k, keynames::Val, lb::Bars)
    ring = get(tiers.rings, k, nothing)
    (ring === nothing || length(ring) < lb.n) && return (nothing, scratch)
    states = freshall!(scratch)
    for j in (lb.n):-1:1
        updateall!(states, ringback(ring, j))
    end
    return states, states
end

@inline function refoldbuffer(scratch::Tuple, buffer::Vector,
    winheads::Vector{Int}, w::Int, k, keynames::Val)
    states = freshall!(scratch)
    seen = false
    for j in (@inbounds winheads[w]):length(buffer)
        s = @inbounds buffer[j]
        keyisequal(keyvalues(s, keynames), k) || continue
        updateall!(states, s)
        seen = true
    end
    return (seen ? states : nothing), states
end

# One window per recursion step, each a (look-back, empty row, value vector).
# A `nothing` from any tier is the empty (or partial) window; otherwise the
# tiers' states are merged into topological order and summarized.
@inline emitroll!(i::Int, t, k, tiers::RollTiers, derived::Tuple, perm::Val,
    mq, scratch, keynames::Val, outs::Val, w::Int) = scratch
@inline function emitroll!(i::Int, t, k, tiers::RollTiers, derived::Tuple,
    perm::Val, mq, scratch, keynames::Val, outs::Val, w::Int, win::Tuple,
    rest...)
    lb, emptyrow, v = win
    rs = runningstates(tiers.running, w, k, lb)
    ts = monoidstates(mq, w, t, lb)
    fs, scratch = refoldstates(scratch, tiers, w, k, keynames, lb)
    if rs === nothing || ts === nothing || fs === nothing
        @inbounds v[i] = emptyrow
    else
        @inbounds v[i] = summaryvalues(
            mergestates(perm, (rs, ts, fs, derived)), outs)
    end
    return emitroll!(i, t, k, tiers, derived, perm, mq, scratch, keynames, outs,
        w + 1, rest...)
end

# --- output assembly -------------------------------------------------------

function assemble(cfg::RollingConfig, rs::RollingState,
    c::DataFrame)
    wnames = cfg.windownames
    vals = rs.vals
    for j in 1:length(wnames)
        wname = wnames[j]
        wdf = rowsdataframe(vals[j])
        rename!(n -> prefixedname(wname, n), wdf)
        # The chunk is owned, so its columns are adopted, not copied.
        c = hcat(c, wdf; copycols = false)
    end
    return c
end

# A summarized stream with no chunks: every window is empty, so every row gets
# the empty values, or missing under a Bars window.
function assembleempty(cfg::RollingConfig, c::DataFrame)
    e = emptyvalues(cfg.protos, cfg.outs)
    wnames = cfg.windownames
    lbs = cfg.lookbacks
    for j in 1:length(wnames)
        wname = wnames[j]
        lb = lbs[j]
        for (name, val) in pairs(e)
            c[!, prefixedname(wname, name)] =
                isbars(lb) ? Vector{Union{Missing,typeof(val)}}(missing, nrow(c)) :
                fill(val, nrow(c))
        end
    end
    return c
end

# Plan: resolving issues #161–#173, #180, #181 and #184

All 13 issues were checked against `master` at 7634e90. Every reported defect is
real, and the code paths match the issues' line references. Two of the
suggested fixes need changing (#161 and #170, marked **⚠** below). The issues
fall into five PRs. Each issue gets its own commit inside its PR, and each PR
targets `master`.

#180 and #181 were found while working on PR 2 and were checked against
`master` at b13b1c4. They form a sixth PR. Both are real, and both reach
further than their issues say (see PR 6).

#184 was found while reviewing PR 3 and forms a seventh PR.

**Status (2026-12-25):** PR 1 is merged as #177 and PR 2 as #179, which also
fixed #178. PR 3 is merged as #183. PR 4 is on `fix/argument-validation`.
PRs 5–7 remain.

| PR | Branch | Issues | Size | Touches |
|----|--------|--------|------|---------|
| 1 | `fix/time-column-validity` | #162, #163, #165 | M–L | `sourceclip.jl`, `table.jl`, `frame.jl`, `context.jl`, `retime.jl`, `pipeline.jl`, DESIGN.md |
| 2 | `fix/summarizer-nonfinite` | #161, #164 | S–M | `summarizers/compensated.jl`, `agesum.jl`, `orderstats.jl`, `windowvalues.jl` |
| 3 | `fix/source-resource-cleanup` | #167, #168, #169 | M | `share.jl`, `jls.jl`, `ext/CausalFramesDuckDBExt.jl`, `parquet.jl` |
| 4 | `fix/argument-validation` | #166, #170, #171, #172 | M | `rowwise.jl`, `models.jl`, `fill.jl`, `summarize.jl`, `columns.jl`, `join.jl`, `sourceclip.jl`, `csv.jl`, `parquet.jl` |
| 5 | `chore/design-exports-precompile` | #173 | S | DESIGN.md, `precompile.jl` |
| 6 | `fix/abstract-column-summarizers` | #180, #181 | L | `summarizers/compensated.jl`, `sums.jl`, `agesum.jl`, `comoment.jl`, `centralmoments.jl`, `regression.jl`, DESIGN.md |
| 7 | `fix/sink-abandon` | #184 | S | `sinks.jl`, DESIGN.md |

**Order.** PR 1 goes first: it is the most invasive change and fixes a design
invariant. PR 4 lands after PR 1 because both edit `sourceclip.jl` (#172's
`rename` check sits near the time checks). PRs 2, 3 and 5 are independent and
can go in parallel. PR 6 builds on PR 2 (merged) and is independent of PRs 3
and 4. PR 7 builds on PR 3, whose `abandon!` forwarding it uses, and is otherwise
independent. PR 5 goes last, after PRs 6 and 7, so its precompile workload covers what the
earlier PRs changed.

**Every PR** must:
- pass the full `Pkg.test()` and the docs build;
- regenerate `skills/causalframes/` in the same commit as any docstring,
  README or docs-page change;
- format before each commit (the Stop hook misses files committed mid-turn);
- run one Julia process at a time.

Changes on hot paths (PRs 1, 2 and 6) are benchmarked before and after: A/B two
worktrees and swap the run order each round. Changes to compile behaviour
(PRs 5 and 6, and any new `@generated` code or type parameter) are checked with
`timed_runtests.jl`, because compile time may not regress.

---

## PR 1 — Time-column validity: NaN, signed zero, `stream` bounds

### #162 NaN timestamps (bug, high: silent data loss)

**Confirmed.**
- `issorted` accepts a trailing NaN because `isless(x, NaN)` is true.
- `framepipeline`'s `firstchunk(c -> last(c.time) >= start, …)` then skips the
  whole chunk.
- `clipchunk!`'s `hi < length(times) && (clip.done = true)` treats the NaN as
  "past the window" and ends the source, so later chunks are lost.

**Fix.** Float `:time` values are never NaN. Enforce this at every boundary
where times enter:
- `SourceClip`/`clipchunk!`, which covers `readcsv`, `readparquet` (both
  backends) and `readjls`;
- `readtable` over a DataFrame or a frame (`sourcetimes`/`framepipeline` setup);
- the public `CausalFrame` constructor;
- `settime`'s new time column (`src/retime.jl`);
- `Context` (a NaN `start`/`stop`).

Implementation: one shared helper, for example
`checkfloattimes(times, what, path)`, that does the NaN scan. It is gated at
compile time on `nonmissingtype(eltype(times)) <: AbstractFloat`, so integer
and `DateTime` times cost nothing. Fold it into the existing `checktimes` call
so each chunk is scanned once.

Error text: `readcsv: time column in CSV file "…" has NaN values` (match
`presentrows`' wording for missing values; there is no `skipmissing`
equivalent, so no hint).

**DuckDB.** The pushed-down `WHERE` already filters out NaN rows (NaN fails
`>=` in SQL), so `:duckdb` succeeds where `:parquet2` will now throw. DESIGN.md
allows this ("error coverage … differs, successful results do not"), and the
`:duckdb` result is the non-NaN rows, the same rows `:parquet2` would return if
it didn't error. Document this next to the existing NULL pushdown note
(`notes/duckdb-null-pushdown.md`) and in `readparquet`'s docstring. The
unpushed path (a `time` function) reaches `clipchunk!` and throws.

**Tests** (`core`, since some need the parquet backends): the issue's three
repros. Also a NaN in the middle of a chunk, at the start of a chunk, as the
only row, in a `settime` result, and in the `CausalFrame` constructor, plus
both parquet backends on the row-group file from the issue.

### #163 Signed-zero timestamps (bug, medium)

**Confirmed.**
- `sortcycles` (`last(times) == opentime`, then
  `searchsortedlast(times, opentime)`) and `foldcycles!` (`t != cycletime`)
  compare times with `==`.
- Windowing and clipping compare them with `isless`.
- Under `==`, -0.0 and +0.0 are the same time; under `isless` they are not.

**Options.**
- (a) Switch the cycle comparisons to `isequal`. This is local, but -0.0 and
  +0.0 then become different cycles, which surprises users. Other `==` time
  comparisons (`lastrow`, `intervalize`, joins, `retime`) would also need
  auditing, with nothing to stop the next one from coming back.
- (b) **Recommended:** normalize -0.0 to +0.0 at the same boundaries as #162,
  in the same pass. After that, `==`, `isequal` and `isless` agree on every
  stored time, and the internal comparisons stay as they are.

**Implementation.**
- Extend #162's helper into `normalizefloattimes`, which checks for NaN and
  records whether a `-0.0` exists. Copy and rewrite only when one is found
  (rare), so the input is never mutated and the common path does not allocate.
- `Context(start, stop)` normalizes its bounds too, so `ctx.start = -0.0` can't
  reintroduce the mismatch at `SideClip`.
- Sources already convert `:time` into a fresh `Vector{T}`
  (`clipchunk!`, `copytimes`), so they can normalize in place there.

**Out of scope:** hand-rolled `CausalPipeline(_ -> [...])` chunks. The chunk
protocol trusts them, and `checkchunk` stays O(1). It already rejects a NaN
`first`/`last` time, because the comparisons fail. Note in DESIGN.md that a
hand-rolled source must not emit -0.0.

**Tests:** both of the issue's repros, the chunks-versus-single-read equality,
`Context(-0.0, 1.0)`, and `-0.0` on a `readcsv` round trip.

### #165 `stream` skips the `ctx.stop` check on non-final chunks (bug, low)

**Confirmed** (`emitframe`, `src/pipeline.jl:153-167`).

**Fix:** after `b = first(nextchunk.time)`, add
`b <= fs.ctx.stop || throw(outsidewindow(fs.ctx))`. Together with the existing
`last(chunk.time) <= b`, this bounds the yielded chunk. It is O(1) per chunk.

**Test:** the issue's repro must throw before yielding the first frame.

**DESIGN.md:** add to the invariants that float `:time` values are never NaN
and never -0.0, and say where this is enforced. Update `src/CLAUDE.md`'s
`sourceclip`/`table` entries. If the new errors are user-visible, update the
docstrings of `readtable`, `readcsv`, `readparquet`, `CausalFrame` and
`settime` (a NaN time is an `ArgumentError`), then regenerate the skill. Keep
the `readcsv`/`readparquet` wording identical.

**Benchmark:** `readcsv`/`readtable`/`settime` with Float64 times. The extra
scan must be within noise, or fused into the `issorted` pass if it isn't.

---

## PR 2 — Non-finite handling in windowed summarizers

### #161 `Tracked` / `CompensatedAgeSumState` stay poisoned after overflow (bug, medium)

**Confirmed.** `accrefold(::Tracked)` and `needsrefold(::CompensatedAgeSumState)`
both reduce to `peak > REFOLDRATIO * mag`, which is `false` once `mag == Inf`.

**⚠ The suggested fix is wrong for these states.** Unlike `CoMomentState`
(which folds only finite rows), `Tracked` and `CompensatedAgeSumState` fold real
`±Inf`/`NaN` inputs into the `Compensated` counters (`compadd`'s `compcount`).
So `compsound(s.sum)` is `false` whenever a real non-finite input is live, and
the issue's check would refold, in O(window), on every eviction for as long as
an `Inf` sits in the window. That is a performance cliff on ordinary data with
infinities.

**Fix:** test for *overflow*, not for non-finite inputs. The running totals
only ever accumulate finite terms, so a non-finite total or magnitude means
overflow:
- `accrefold(s::Tracked)`:
  `!isfinite(s.mag) || !isfinite(s.sum.total) || s.peak > r * s.mag`
- `needsrefold(::CompensatedAgeSumState)`:
  `W && (!isfinite(st.mag) || !isfinite(st.s1.total) || !isfinite(st.s2.total) || st.peak > r * st.mag)`.
  `isfinite` also catches the `Inf - Inf = NaN` in `s2.total` that
  `pairsubprod` can produce.

Update the comments at both sites. Cite #147's reasoning and record the
accepted cost: while an overflowing stretch is live, each eviction refolds.
This is reachable at realistic magnitudes only in `Float16`/`Float32`, where
`Base.sum` gives `Inf` anyway. Add the note to `src/CLAUDE.md`'s
compensated-sum entry.

**Tests** (`summarizers` or `rolling`):
- The issue's Float64 repro, for `Sum`, `Mean`, `AgeWeightedSum`, `SumPower`,
  `Moment` and `DotProduct`, with a window recovering after `1e308` rows leave.
- The Float16 repro, plus a Float32 case.
- **A regression guard:** a real `Inf` input in the window must *not* trigger
  per-row refolds. Use an allocation or timing bound, or count refolds if a
  test hook exists. It must also still produce `Inf` and then recover when the
  input leaves.

**Benchmark:** the rolling `Sum`/`Mean`/`AgeWeightedSum` suites. The extra
`isfinite` checks run on every eviction (memory: window-only bookkeeping cost
`summarize` 8–24%; these states are window-only, so only `addrollingcolumns`
paths should move).

### #164 `Quantile`/`Median`/`MeanAbsDev` throw on Union/abstract columns with NaN (bug, low–medium)

**Confirmed.** `nanof(V)` handles only `V <: AbstractFloat`, but `st.nans`
counts per value.

**Fix.** Replace `nanof` with a recursive search over `V`:
- If `V <: AbstractFloat`, return `V(NaN)`.
- If `V isa Union`, recurse on `V.a`/`V.b` (not `Base.uniontypes`, which does
  not constant-fold — see memory). This returns the first float member's NaN,
  e.g. `Union{Int, Float32}` gives `Float32(NaN)`.
- Otherwise, if `Float64 <: V` (`Real`, `Any`, `Number`), return `NaN`.
- Otherwise the case is unreachable: throw, naming the summarizer.

Pass the summarizer's name in, so `MeanAbsDev` doesn't report `Quantile`.
Check with JET that `value()` is still inferred for concrete float columns
(`@test_opt`), since summarizer value inference is load-bearing (memory).

**Tests:** the issue's repros, for both interpolations, `Median`, `MeanAbsDev`,
and `Union{Int,Float32}`.

---

## PR 3 — Resource cleanup and DuckDB hygiene

### #167 `readjls` leaks its fd on `head` (bug, low)

**Confirmed, and the fix is a little wider than the issue suggests.**
`abandon!(r::InstanceRun)` abandons the run's *input slots* but not `r.iter`
itself. A source node's `ChunkSource` is never told, and `abandon!(::Any)` is a
no-op.

**Fix:**
- In `src/share.jl`, `abandon!(r::InstanceRun)` also calls `abandon!(r.iter)`.
- Add `abandon!(it::ChunkSource) = abandon!(it.produce)`. Keep the more
  specific `ChunkSource{<:TeeSide}` method.
- Add `abandon!(p::JLSProducer) = finishjls!(p)`. It is idempotent once
  `clip.done` is set: guard the `close`, or set `p.io = nothing` after closing.

Check that operator iterators reaching `abandon!(r.iter)` are all no-ops or
correct. Grep every `abandon!` method, and confirm that `head`'s abandon path
plus shared runs (`sharing(true)`) cannot close a source another reader still
pulls: tee sides go through `abandonside!`, which is fine.

**Limitation:** a `for cf in stream(…)` loop that `break`s has no hook in
Julia's iteration protocol. The fd closes when the `IOStream` finalizer runs.
Document this in `readjls`'s docstring or DESIGN.md rather than add a finalizer
of our own.

**Test (`core`):** the issue's `/proc/self/fd` repro, skipped on non-Linux.
Also `head` over `readjls` under `sharing(true)` with a second full reader,
which must still read everything.

### #168 DuckDB connections never closed (bug, low)

**Confirmed.**

**Fix:**
- `writeloop`: `DBInterface.close!(con)` in the existing `finally`, after the
  `DROP TABLE`. Use a nested `try`, so a failed drop still closes.
- `QueryProducer`: add `finishquery!(p)`, which drops `p.parts` (closing the
  streaming results if DuckDB exposes that) and calls `close!(p.con)`. Call it:
  - when `pullclipped!` returns `nothing` or leaves `clip.done`;
  - on an exception in `startquery!` or the pull (the `try`/`catch`/`rethrow`
    pattern from `JLSProducer`);
  - from `abandon!(p::QueryProducer)`, which relies on #167's forwarding.

Do the same check for `RowGroupProducer` in the Parquet2 extension, in case it
holds an open file or mmap.

**DuckDB 2.x deprecation warnings:** investigate in this PR (Context7 for
DuckDB.jl 2.x's streaming API). If a non-deprecated cursor exists on both 1.5.2
and 2.x, switch to it. Otherwise open a follow-up issue rather than widen the
PR.

**Test:** repeated runs leave no growth in DuckDB connection count. If that
isn't observable, use a `head` over `readparquet(backend = :duckdb)` and check
that `p.con === nothing` afterwards through an internal accessor. Keep the test
light.

### #169 `compression_codec` not validated and interpolated into SQL (bug, low; injection-flavoured)

**Confirmed.**

**Fix:**
- `copyoptions` validates
  `opts.compression_codec isa Union{Symbol,AbstractString}` and that
  `Symbol(lowercase(String(c))) in (:zstd, :snappy, :gzip, :uncompressed)`.
  Otherwise throw `ArgumentError("writeparquet compression_codec must be one of :zstd, :snappy, :gzip, :uncompressed for the DuckDB backend, got …")`.
  Interpolate only the validated, whitelisted constant.
- Eager check: `writeparquet` already resolves its backend at construction. If
  that resolves to `:duckdb`, call the validator there so the error comes
  before any run.

**Test:** `:bogus`, `"zstd; DROP …"`, and `1` are `ArgumentError`s at
`writeparquet(...)` time. Valid codecs still round-trip.

---

## PR 4 — Argument validation

### #166 `addcolumns` non-concrete fallback validates only row 1 (bug, medium: silent column loss)

**Confirmed.**

**Fix:** in `addedcolumns`' fallback, loop over `vals` after row 1:
- each value must be a `NamedTuple` (the existing message, with that row's
  type);
- each row has the first row's names (in any order: `DataFrame(vals)` matches
  them by name, so a reordered row already works and must keep working), else
  `ArgumentError("addcolumns function must return the same columns on every row, got (:a,) then (:a, :b, :time)")`.

This is O(n) over boxed values on a path that is already slow, so the cost is
small next to `DataFrame(vals)`. Keep it in a separate non-inlined function so
the concrete path's code is unchanged (memory: noinline the rare branch).

**Tests:** the issue's three repros, with one more where an extra field
appears only on row 3 of a multi-chunk read.

### #170 `addpredictions` with `key = :model`, and leaked operator names (bug, low)

**Confirmed.**

**⚠ Don't use `gensym`.** Summarizer output names are type parameters (memory:
`value()` inferrability). A fresh `gensym` per call makes a new `FitModel` type
on every `addpredictions` call, which forces recompilation each time. Use a
**deterministic** name instead: `:model` unless it collides with `key` (or
`name`), else `:model_`, `:model__`, … until it is free.

**Error naming.** Validate up front in `addpredictions`:
- `keycolumns(key, "addpredictions")`;
- `operation`;
- non-empty `predictors`;
- the MLJ model check.

Where these live inside `FitModel`/`applymodels`, thread an `op` argument
through the shared validators (as `prototypes(…, "summarize")` does) rather
than duplicating them. The MLJ checks sit in the extension
(`ext/CausalFramesMLJModelInterfaceExt.jl`), so `ext/CLAUDE.md`'s contract
must be respected.

**Tests (`core`, which loads MLJModelInterface):** the issue's repro, plus each
invalid argument naming `addpredictions`.

### #171 `fillmissing` with several NamedTuples, or NamedTuples mixed with Pairs (bug, low; one silent misfill)

**Confirmed,** including the silent case where a NamedTuple whose *values* are
Pairs is read as column specs.

**Fix:** in `tofillvalues(specs::Tuple)`, test `s isa NamedTuple` *before*
`applicable(iterate, s)` and `append!(ps, pairs(s))`. Inside a collection,
handle each element the same way (`Pair` or `NamedTuple`). Check for duplicate
column names across specs (`fillmissing names must be unique`), if that isn't
checked already. Optionally add an inferring method for
`Tuple{Vararg{Union{NamedTuple,Pair}}}`, but only if the benchmark shows the
fallback's `Pair[]` costs anything; it runs once per pipeline build.

**Docs:** `fillmissing`'s docstring states the accepted mixed forms. Regenerate
the skill.

**Tests:** the issue's three repros, with the third asserting `:a` is filled
with the Pair value itself.

### #172 Raw `MethodError`/`ErrorException` on invalid arguments (bug, low)

**Confirmed for all four items.**

1. **`tokeycolumns`:** take an `op`.
   - `Symbol` elements pass; `AbstractString` elements are coerced.
   - Anything else is
     `ArgumentError("$op key must be a column name or a collection of column names, got …")`.
   - A non-iterable, non-name key (`123`) gets the same message.
   - `keycolumns(key, op)` already has `op`, so pass it through. Check that no
     caller relies on `convert`-based coercion of other types.
2. **`selectcolumns(CartesianIndex(1))`:** add `CartesianIndex` to
   `ScalarSelector`. Also audit `checkselector` for other types whose
   `iterate` throws on purpose (`Base.IteratorSize` doesn't help here, so
   enumerate the cases).
3. **`normprefix`:** add a fallback `normprefix(p, op, kw)` that throws
   `ArgumentError("$op $kw must be a Symbol, a String or nothing, got $(typeof(p))")`.
   Thread `op` and `kw` (`"leftprefix"`/`"rightprefix"`) from the join
   constructors.
4. **`rename`:** validate `rename isa Union{Nothing,AbstractDict,Function}`
   eagerly in `readcsv` and `readparquet` (at construction, before
   `pipesource`), with identical messages (memory: readcsv/readparquet
   consistency). Update both docstrings' `rename` bullets to name the
   `ArgumentError`, then regenerate the skill.

**Tests:** one per item, using the operators the issue lists for keys. Batch
`key = ["a","b"]` and `key = 123` across the keyed operators in one loop
(memory: batching equivalent assertions is fine).

---

## PR 5 — DESIGN.md exports and precompile coverage

### #173 (documentation)

**Confirmed.** `sharing` is missing from DESIGN.md's `Exports:` list
(`DESIGN.md:3291`). `src/precompile.jl` already runs `sharing(false)` but not
`CountDistinct`, `Skewness`, `MinIndex`, `MinWithIndex` or `sharing(true)`.

**Fix:**
- Add `sharing` to the `Exports:` list. While there, diff the list against
  `names(CausalFrames)` and fix any other drift.
- Add `CountDistinct(:sym)` to the workload's `summarize` and
  `addrollingcolumns` calls; it has its own kernels.
- Add `Skewness`, `MinIndex`, `MinWithIndex` and `sharing(true)` **only if**
  measurement shows a first-call saving that outweighs the added precompile
  time. They share kernel *code* with existing entries, but different type
  parameters mean new specializations.

Measure with `timed_runtests.jl` and a first-call script, in fresh processes.
The rule is that compile time may not regress (memory), so put the numbers in
the PR description.

---

## PR 6 — Summarizers over Union, abstract and BigFloat columns

#180 goes first: until it is fixed, `Real` and `Any` co-moments throw, so #181's
fix can't be tested on them. Commit order: #180, then #181 part 3 (the Union of
floats), then #181 parts 1 and 2 (the windowed storage).

### #180 `Variance` and kin throw on a `Real` or `Any` column (bug)

**Confirmed,** and `LinearRegression` throws too. The suspected cause is right,
but it is only the first of four failures. Each one hides the next (found by
prototyping the fix in a scratch copy):

1. **`Widened` is invariant in `V`.** `value` declares `Widened{P,Any}` and
   builds `Widened{P}(c)`, a `Widened{P,Float64}`.
2. **`zero(Any)` has no method.** `value` calls `zero(V)` when `n <= 1`, and
   `fresh!` and `downdate!` call `zero(T)`.
3. **`shapeof` takes its type from the runtime tuple.** One row gives the
   integer triple `(0, 0, 0)`, and `convert(Int, NaN)` is an `InexactError`.
4. **`regstats` computes at `Vc = Any`**, where `Vc(NaN)` and `zero(Vc)` fail.

**Fix:**
- Build the declared type: `Widened{P,V}(c)` in `comoment.jl`,
  `Widened{P,NTuple{3,V}}(m)` in `centralmoments.jl`, and `Widened{P,A}(…)` for
  `WidePairTerm` in `sums.jl`, which has the same pattern. Prefer this to a
  `convert` method between `Widened` instances: it is local, and concrete
  columns compile to the same code.
- Replace `zero(T)`/`zero(V)` in the two moment states with `convert(T, 0)`, as
  their constructors already do.
- Have `shapeof` return its NaN at a float type (`float(V)`).
- In the regression, when `nonmissingtype(W)` is not concrete, take `Vc` from
  the promoted float type of the values actually read, behind a `@noinline`
  barrier. Not a fixed `Float64`, which would round a `BigFloat` held in an
  `Any` column. The concrete path must not change.

With the first two in place, the prototype matched the `Float64` results for
`Variance`, `Std`, `Correlation`, `Skewness` and `Kurtosis`, under `summarize`
and `addrollingcolumns`, except for the one-row `Skewness`/`Kurtosis` of
failure 3. The fixes for failures 3 and 4 are not prototyped.

**Output type:** these columns come out with eltype `Any`, as `Mean` over a
`Real` column already does. Keep that.

**Tests** (`summarizers`): `Real` and `Any` columns against the same data as
`Float64`, for all six summarizers plus `LinearRegression` (one and two
predictors, with and without an intercept), under `summarize` and
`addrollingcolumns`. Include one row, a window that empties, a NaN row and a
`missing` row.

### #181 Windowed sums and co-moments keep a dominant row's residue (bug: silently wrong values)

**Confirmed** for `Sum`, `Mean`, `AgeWeightedSum` and `Variance`. With a
`Bars(4)` window just past a `1e30` row, a `Union{Int,Float64}` `Sum` gives
`0.0` where `Float64` gives `20.0`, and `Variance` gives `0.0` where `Float64`
gives `8.67`. `BigFloat` does the same after `1e90`.

**Part 3: a Union of float types throws.** This is wider than the issue says.
`Union{Float32,Float64}` fails for every summarizer built on these states:
`Sum`, `Mean`, `SumPower`, `AgeWeightedSum`, `MeanAbsDev`, `Variance`, `Std`,
`Correlation`, `Skewness`, `Kurtosis` and `LinearRegression`.

**⚠ Promote instead of finding a plain zero.** The issue proposes plain storage
with a valid zero. Folding at the promoted float type is simpler and better:
`Union{Float32,Float64}` folds at `Float64`, in the existing compensated
storage.
- It needs no new zero, and parts 1 and 2 never arise for these columns.
- It breaks no existing output type, because these calls throw today. The output
  is `Float64`, the type `Base.sum` gives for mixed values.
- The reason not to compensate `Union{Int,Float64}` (`Base.sum` keeps
  `Union{Int,Float64}[1, 2]` at the integer `3`) doesn't apply: every member is
  a float.

Implementation: a helper that recurses on `T.a`/`T.b` (not `Base.uniontypes`,
see memory), applied where `accumfresh`, `agesumfresh`, `comomentfresh` and
`centralfresh` strip `Missing`. `compensable` also requires `isconcretetype(T)`.
The prototype matched `Float64` for all eleven summarizers, sliding and not.

**Parts 1 and 2: residue, and the refold cost while a NaN is live.**
- **Sums over a Union or abstract column that admits a float:** the issue's
  "tracked" storage, i.e. the plain total (so the output type is unchanged) plus
  nonfinite counters, `peak` and `mag`. It asks through the existing
  `trackedrefold` rule, so overflow (#161) is covered too. It is returned by
  `trackedstorage` only; `accstorage`, and so `summarize`, is unchanged.
- **`BigFloat` sums:** the issue's "counters" storage, which fixes part 2 only.
  Tracking cost 285 ns per row against 166. The residue past a gap of about
  `1e77` then remains: document it in DESIGN.md as a known limit, and say so
  when closing #181.
- **`AgeSumState`:** an equivalent windowed form. Its S2 needs the newest row's
  class (`newest`), as `CompensatedAgeSumState` has.
- **Co-moments and central moments:** track `peak` for plain storage too, with
  `W = windowed` for any fold type that admits a float. `needsrefold` reads
  `.total`/`.comp` and `compsound`, so it needs plain-storage methods. These
  states already count nonfinite rows apart, so they need no counters. Plain
  storage never recentres (`compensable(T) && …`); check that the ask alone
  keeps the residue within bounds.
- Remove `plainnonfinite` and its `AgeSumState` use if nothing needs them
  afterwards.

**Watch for:**
- An `Any` column can hold values with no `isfinite` or ordering (`Complex`,
  user types). Whatever sums today must still sum, so untracked values need a
  fallback.
- `peak` and `mag` in a field of type `Any` box on every row. The issue measured
  336 B per row against 64, about 70% slower on clean `Any` data. Try `Float64`
  fields first, and report the final numbers in the PR.
- Integer columns must stay on plain, untracked storage.

**Tests** (`summarizers` or `rolling`):
- The issue's repros, with each column type compared against `Float64`, for
  `Sum`, `Mean`, `SumPower`, `DotProduct`, `AgeWeightedSum`, `Variance`, `Std`,
  `Covariance`, `Correlation` and `LinearRegression`.
- `1e30` and `1e200` rows leaving the window, and a chunk that widens
  `Int` to `Union{Int,Float64}` mid-stream.
- NaN and ±Inf rows recover, and a live one does not refold per row (extend
  PR 2's regression guard).
- Output types are unchanged: the sum of `Union{Int,Float64}[1, 2]` is still
  the integer `3`.

**Benchmark and compile time:** concrete float and integer columns must show no
change in runtime, allocations or compile time (`timed_runtests.jl`). Re-run the
issue's table for the final storage, and add the two cases it didn't measure:
`AgeWeightedSum` and compile time.

**Docs:** update the #178 bullet in DESIGN.md's "Summarizers" section and the
compensated-sum entry in `src/CLAUDE.md`; both describe the refold-while-nonfinite
behaviour this replaces.

---

## PR 7 — Release an abandoned sink's writer

### #184 A sink upstream of `head` keeps its writer open until GC (bug, low)

**Confirmed** for `writecsv`, `writejls` and the DuckDB `writeparquet`; the
Parquet2 sink was not measured. After `p |> writecsv(path) |> head(n)` the
writer task stays blocked on its queue, holding its file (for DuckDB, its
connection and staging table) until the garbage collector finds it.

**Fix:** `abandon!(g::SinkGuard)` abandons `g.inner`, as now, then calls
`abortwrite!(g.sink, …)`, as a failed run does. It does not finalize the file,
which stays incomplete, so "truncate first" remains the advice.

**Watch for:**
- A run that ends normally abandons its own iterator too, so this must do
  nothing once the writer has finished.
- `abortwrite!` joins the writer, which first drains its queued chunks, so
  `head` waits for those.

**Tests** (`core`): for `writecsv`, `writejls` and both `writeparquet`
backends, the file is released after `|> head(n)`, on the direct path and under
`sharing(true)`; a fully drained run still writes a complete file. Use
`checkclosed` from `test/fixtures.jl`. It can't see the Parquet2 or DuckDB
writer's state, so check there that the writer task is done.

**Docs:** rewrite the "One known limitation" paragraph in DESIGN.md's `head`
section, which says the writer blocks forever.

---

## Follow-ups not covered by these PRs

- **#167:** a `stream` loop that `break`s still relies on the GC finalizer to
  close the fd. Document it, or open an issue if a deterministic close is
  wanted (it would need a `close(::FrameStream)` API).
- **#168:** if DuckDB.jl 2.x has no non-deprecated streaming API, file an issue
  to track the deprecation warnings.
- **#163:** hand-rolled `CausalPipeline` sources can still emit `-0.0`. This
  is documented in DESIGN.md, not enforced.
- **#181:** `BigFloat` windowed sums keep a residue once a row exceeds the rest
  by more than the precision (about 77 digits), if PR 6 ships "counters" there.

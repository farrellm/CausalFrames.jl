@testset "summarizer output types" begin
    # A summarizer's output column takes its element type from the input
    # column: Min/Max/First/Last verbatim, Sum/SumPower via Base.sum's own
    # widening rule.
    summarizeall(col) = DataFrame(
        load(Context(0, 9),
            chunks(DataFrame(time = [1, 2, 3], x = col)) |>
            summarize([Count(), Sum(:x), SumPower(:x, 2), Moment(:x, 2),
                Min(:x), Max(:x), First(:x), Last(:x)])),
    )

    # small ints widen the way Base.sum widens, extrema do not; a moment is
    # its power sum divided by the count
    df = summarizeall(Int32[3, 1, 2])
    @test eltype(df.count) == Int
    @test eltype(df.x_sum) == Int64
    @test eltype(df.x_sumpower_2) == Int64
    @test eltype(df.x_moment_2) == Float64
    @test all(eltype(df[!, c]) == Int32
              for c in [:x_min, :x_max, :x_first, :x_last])

    # the accumulator is widened up front, so it cannot overflow the way
    # summing in the input's own type would
    df = summarizeall(Int8[100, 100, 100])
    @test eltype(df.x_sum) == Int64
    @test only(df.x_sum) == 300
    @test eltype(df.x_min) == Int8

    # nothing to widen: Float32 sums as Float32, and divides to Float32
    df = summarizeall(Float32[3, 1, 2])
    @test all(
        eltype(df[!, c]) == Float32
        for c in [:x_sum, :x_sumpower_2, :x_moment_2,
            :x_min, :x_max, :x_first, :x_last]
    )

    df = summarizeall(Bool[true, true, false])
    @test eltype(df.x_sum) == Int64 && only(df.x_sum) == 2
    @test eltype(df.x_min) == Bool

    # a missing-permitting column stays missing-permitting throughout,
    # whether or not the summarized value is itself missing
    df = summarizeall(Union{Missing,Int}[1, missing, 3])
    @test all(
        eltype(df[!, c]) == Union{Missing,Int64}
        for c in [:x_sum, :x_min, :x_max, :x_first, :x_last]
    )
    @test eltype(df.x_moment_2) == Union{Missing,Float64}
    @test ismissing(only(df.x_min))     # min poisons
    @test ismissing(only(df.x_moment_2))    # via its poisoned power sum
    @test only(df.x_first) == 1         # first does not

    # a column's type may differ per chunk, so the state widens across the
    # boundary rather than keeping the first chunk's type
    df = DataFrame(
        load(Context(0, 9),
            chunks(DataFrame(time = [1, 2], qty = Int[1, 2]),
                DataFrame(time = [3, 4], qty = Float64[2.5, 3.5])) |>
            summarize([Sum(:qty), Min(:qty), Moment(:qty, 1)])),
    )
    @test eltype(df.qty_sum) == Float64 && only(df.qty_sum) == 9.0
    @test eltype(df.qty_min) == Float64 && only(df.qty_min) == 1.0
    @test eltype(df.qty_moment_1) == Float64 && only(df.qty_moment_1) == 2.25

    # the same, with a key group table and an open cycle in flight over the
    # widening boundary
    mixed = chunks(DataFrame(time = [1, 1], sym = ["a", "b"], qty = Int[1, 2]),
        DataFrame(time = [1, 2], sym = ["a", "b"],
            qty = Float64[2.5, 3.5]))
    df = DataFrame(
        load(Context(0, 9),
            mixed |> summarize([Sum(:qty), Min(:qty)]; key = :sym)),
    )
    @test df.sym == ["a", "b"]
    @test eltype(df.qty_sum) == Float64 && df.qty_sum == [3.5, 5.5]
    @test eltype(df.qty_min) == Float64 && df.qty_min == [1.0, 2.0]

    df = DataFrame(load(Context(0, 9),
        mixed |> summarizecycles(Sum(:qty); key = :sym)))
    @test eltype(df.qty_sum) == Float64
    @test df.time == [1, 1, 2] && df.qty_sum == [3.5, 2.0, 3.5]

    df = DataFrame(load(Context(0, 9), mixed |> addsummarycolumns(Sum(:qty))))
    @test eltype(df.qty_sum) == Float64 && df.qty_sum == [1.0, 3.0, 5.5, 9.0]

    # the other two transforms type their columns the same way
    typed = chunks(DataFrame(time = [1, 1, 2], sym = ["a", "b", "a"],
        x = Int32[5, 7, 9]))
    for q in [summarize([Sum(:x), Min(:x)]; key = :sym),
        summarizecycles([Sum(:x), Min(:x)]),
        addsummarycolumns([Sum(:x), Min(:x)])]
        df = DataFrame(load(Context(0, 9), typed |> q))
        @test eltype(df.x_sum) == Int64
        @test eltype(df.x_min) == Int32
    end

    # per-frame types, which load's vcat would otherwise mask by promoting
    frames = collect(
        stream(Context(0, 9),
            chunks(DataFrame(time = [1], x = Int32[1]),
                DataFrame(time = [2], x = Int32[2])) |>
            addsummarycolumns(Sum(:x))),
    )
    @test all(eltype(DataFrame(f).x_sum) == Int64 for f in frames)

    # the property the typing rests on: a state's value is concretely
    # typed, so the column built from it is too
    st = CausalFrames.fresh(Sum(:x), (time = Int64, x = Int32))
    CausalFrames.update!(st, (time = 1, x = Int32(5)))
    @test @inferred(CausalFrames.value(st)) === (x_sum = Int64(5),)
    st = CausalFrames.fresh(Min(:x), (time = Int64, x = Int32))
    CausalFrames.update!(st, (time = 1, x = Int32(5)))
    @test @inferred(CausalFrames.value(st)) === (x_min = Int32(5),)

    # the same property for a dependent summarizer: its dependencies' names
    # are baked into the state type, so the two-argument value infers, as
    # does the accumulate-then-project fold over an expanded prototype set
    st = CausalFrames.fresh(Moment(:x, 2), (time = Int64, x = Int32))
    @test @inferred(CausalFrames.value(st, (count = 2, x_sumpower_2 = Int64(8)))) ===
          (x_moment_2 = 4.0,)
    protos, requested = CausalFrames.prototypes(Summarizer[Moment(:x, 2)], Symbol[])
    states = map(s -> CausalFrames.fresh(s, (time = Int64, x = Int64)), protos)
    foreach(s -> CausalFrames.update!(s, (time = 1, x = 2)), states)
    @test @inferred(CausalFrames.summaryvalues(states, Val(requested))) ===
          (x_moment_2 = 4.0,)
end

@testset "distinct counting" begin
    summarized(p, ss; kwargs...) =
        DataFrame(load(Context(0, 9), p |> summarize(ss; kwargs...)))

    # the count is of values, not rows, and it is an Int whatever the input
    df = summarized(chunks(DataFrame(time = [1, 2, 3, 4], x = [1, 2, 2, 3])),
        [Count(), CountDistinct(:x)])
    @test only(df.count) == 4
    @test only(df.x_countdistinct) == 3
    @test eltype(df.x_countdistinct) == Int

    # missing is a value like any other, and does NOT poison the way the
    # accumulating summarizers do: a distinct count stays knowable, so the
    # output column is Int rather than Union{Missing, Int}
    df = summarized(
        chunks(
            DataFrame(time = [1, 2, 3, 4],
                x = Union{Missing,Int}[1, missing, 1, missing]),
        ),
        [CountDistinct(:x), Sum(:x)])
    @test only(df.x_countdistinct) == 2
    @test eltype(df.x_countdistinct) == Int
    @test ismissing(only(df.x_sum))            # the contrast: sum poisons
    @test eltype(df.x_sum) == Union{Missing,Int64}

    # a column's type may differ per chunk, so the state widens, and values
    # equal across the promotion count once (1 and 1.0 are one value)
    df = summarized(
        chunks(DataFrame(time = [1, 2], x = Int[1, 2]),
            DataFrame(time = [3, 4], x = Float64[1.0, 2.5])),
        CountDistinct(:x))
    @test only(df.x_countdistinct) == 3

    # strings, to pin that the state is typed from the schema and not numeric
    df = summarized(
        chunks(DataFrame(time = [1, 2, 3], s = ["a", "b", "a"])),
        CountDistinct(:s))
    @test only(df.s_countdistinct) == 2

    # no rows at all: the emptyvalue, reachable only through a keyless
    # summarize of an empty input
    df = summarized(emptyframe(), CountDistinct(:x))
    @test only(df.x_countdistinct) == 0

    # per key, and per cycle — the paths that zero and reuse a state tuple,
    # where a set that did not fully reset would leak into the next emission
    p = chunks(
        DataFrame(time = [1, 1, 1, 2, 2], k = ["a", "a", "b", "a", "a"],
            x = [1, 1, 7, 5, 6]),
    )
    df = summarized(p, CountDistinct(:x); key = :k)
    @test df.k == ["a", "b"]
    @test df.x_countdistinct == [3, 1]
    df = DataFrame(load(Context(0, 9), p |> summarizecycles(CountDistinct(:x))))
    @test df.x_countdistinct == [2, 2]

    # an empty interval emits the identity, not a stale count; the trailing
    # partial [4, 6) is the closelast row, timestamped at the context's stop
    df = DataFrame(
        load(Context(0, 6),
            chunks(DataFrame(time = [0, 0, 4], x = [1, 2, 9])) |>
            intervalize(clock(2), CountDistinct(:x); closelast = true)),
    )
    @test df.time == [2, 4, 6]
    @test df.x_countdistinct == [2, 0, 1]
end

@testset "statistical summarizers" begin
    # x and y over three rows; the reference values are computed by hand:
    # sum(x)=6, prod(x)=6, sum(x^2)=14, mean(x)=2, and (corrected) var(x)=1;
    # dot(x,y)=19 and (corrected) cov(x,y)=-1.5.
    input(xcol, ycol) = chunks(DataFrame(time = [1, 2, 3], x = xcol, y = ycol))
    stats(xcol, ycol, ss) =
        DataFrame(load(Context(0, 9), input(xcol, ycol) |> summarize(ss)))

    # values, checked against the hand-computed references
    df = stats(Int32[3, 1, 2], Int32[2, 5, 4],
        [Product(:x), DotProduct(:x, :y), Mean(:x), Variance(:x),
            Std(:x), Covariance(:x, :y)])
    @test only(df.x_product) == 6
    @test only(df.x_y_dotproduct) == 19
    @test only(df.x_mean) == 2.0
    @test only(df.x_variance) == 1.0
    @test only(df.x_std) == 1.0
    @test only(df.x_y_covariance) == -1.5

    # element types: Product/DotProduct widen like Sum; the statistical
    # dependents divide integers to Float64
    @test eltype(df.x_product) == Int64
    @test eltype(df.x_y_dotproduct) == Int64
    @test all(
        eltype(df[!, c]) == Float64
        for c in [:x_mean, :x_variance, :x_std, :x_y_covariance]
    )

    # Covariance(:x, :x) is Variance(:x)
    df = stats(Int32[3, 1, 2], Int32[2, 5, 4], [Covariance(:x, :x)])
    @test only(df.x_x_covariance) == 1.0
    @test eltype(df.x_x_covariance) == Float64

    # Float32 stays Float32 throughout
    df = stats(Float32[3, 1, 2], Float32[2, 5, 4],
        [Product(:x), DotProduct(:x, :y), Mean(:x), Variance(:x),
            Std(:x), Covariance(:x, :y)])
    @test all(
        eltype(df[!, c]) == Float32
        for c in [:x_product, :x_y_dotproduct, :x_mean, :x_variance,
            :x_std, :x_y_covariance]
    )

    # corrected = false follows Statistics: divide by n rather than n - 1
    df = stats(Int32[3, 1, 2], Int32[2, 5, 4],
        [Variance(:x; corrected = false), Std(:x; corrected = false),
            Covariance(:x, :y; corrected = false)])
    @test only(df.x_variance) ≈ 2 / 3
    @test only(df.x_std) ≈ sqrt(2 / 3)
    @test only(df.x_y_covariance) == -1.0

    # a single corrected sample is NaN (0/0), never a DivideError; uncorrected
    # is 0
    single(ss) = DataFrame(
        load(Context(0, 9),
            chunks(DataFrame(time = [1], x = Int[5])) |> summarize(ss)),
    )
    df = single([Variance(:x), Std(:x)])
    @test isnan(only(df.x_variance)) && isnan(only(df.x_std))
    df = single([Variance(:x; corrected = false)])
    @test only(df.x_variance) == 0.0

    # the accumulators widen up front, so per-row products cannot overflow the
    # way multiplying in the input's own type would
    df = stats(Int8[100, 100, 100], Int8[100, 100, 100],
        [Product(:x), DotProduct(:x, :y)])
    @test eltype(df.x_product) == Int64 && only(df.x_product) == 1_000_000
    @test eltype(df.x_y_dotproduct) == Int64 && only(df.x_y_dotproduct) == 30_000

    # missing-permitting input stays missing-permitting and poisons the value
    df = stats(Union{Missing,Int}[1, missing, 3], Int[2, 5, 4],
        [Product(:x), DotProduct(:x, :y), Mean(:x), Variance(:x),
            Std(:x), Covariance(:x, :y)])
    @test all(
        eltype(df[!, c]) == Union{Missing,Float64}
        for c in [:x_mean, :x_variance, :x_std, :x_y_covariance]
    )
    @test eltype(df.x_product) == Union{Missing,Int64}
    @test eltype(df.x_y_dotproduct) == Union{Missing,Int64}
    @test all(
        ismissing(only(df[!, c]))
        for c in [:x_product, :x_y_dotproduct, :x_mean, :x_variance,
            :x_std, :x_y_covariance]
    )

    # a column's type may widen across chunks, so the two-column accumulator
    # states widen too, carrying their accumulated total over
    df = DataFrame(
        load(Context(0, 9),
            chunks(DataFrame(time = [1, 2], x = Int[2, 3], y = Int[1, 2]),
                DataFrame(time = [3], x = Float64[4.0], y = Float64[0.5])) |>
            summarize([Product(:x), DotProduct(:x, :y)])),
    )
    @test eltype(df.x_product) == Float64 && only(df.x_product) == 24.0
    @test eltype(df.x_y_dotproduct) == Float64 && only(df.x_y_dotproduct) == 10.0

    # the value property the typing rests on: each dependent summarizer's
    # two-argument value is inferrable, with the divisor and dependency names
    # baked into the state type
    st = CausalFrames.fresh(Mean(:x), (time = Int64, x = Int32))
    @test @inferred(CausalFrames.value(st, (count = 3, x_sum = Int64(6)))) ===
          (x_mean = 2.0,)
    st = CausalFrames.fresh(Variance(:x), (time = Int64, x = Int32))
    @test @inferred(CausalFrames.value(st, (count = 3, x_x_comoment = 2.0))) ===
          (x_variance = 1.0,)
    st = CausalFrames.fresh(Std(:x), (time = Int64, x = Int32))
    @test @inferred(CausalFrames.value(st, (count = 3, x_x_comoment = 8.0))) ===
          (x_std = 2.0,)
    st = CausalFrames.fresh(Covariance(:x, :y), (time = Int64, x = Int32, y = Int32))
    @test @inferred(CausalFrames.value(st, (count = 3, x_y_comoment = -3.0))) ===
          (x_y_covariance = -1.5,)

    # dependency expansion (Std -> co-moment -> shifted sums) stays inferrable
    # through the accumulate-then-project fold, and hidden dependencies are
    # folded but not emitted
    protos, requested =
        CausalFrames.prototypes(Summarizer[Std(:x), Covariance(:x, :y)], Symbol[])
    @test requested === (:x_std, :x_y_covariance)
    states = map(s -> CausalFrames.fresh(s, (time = Int64, x = Int64, y = Int64)),
        protos)
    for (t, xv, yv) in [(1, 3, 2), (2, 1, 5)]
        foreach(s -> CausalFrames.update!(s, (time = t, x = xv, y = yv)), states)
    end
    @test @inferred(CausalFrames.summaryvalues(states, Val(requested))) ===
          (x_std = sqrt(2.0), x_y_covariance = -3.0)

    # Correlation: cov / (std * std), clamped to [-1, 1], following
    # Statistics.cor — no corrected keyword (the factor cancels)
    df = stats(Int32[3, 1, 2], Int32[2, 5, 4], [Correlation(:x, :y)])
    @test only(df.x_y_correlation) ≈ -1.5 / (1.0 * sqrt(7 / 3))
    @test eltype(df.x_y_correlation) == Float64

    # a variable correlates perfectly with itself
    df = stats(Int32[3, 1, 2], Int32[2, 5, 4], [Correlation(:x, :x)])
    @test only(df.x_x_correlation) ≈ 1.0

    # Float32 stays Float32
    df = stats(Float32[3, 1, 2], Float32[2, 5, 4], [Correlation(:x, :y)])
    @test eltype(df.x_y_correlation) == Float32

    # a single sample is NaN, never a DivideError or DomainError
    df = single([Correlation(:x, :x)])
    @test isnan(only(df.x_x_correlation))

    # missing-permitting input stays missing-permitting and poisons the value
    df = stats(Union{Missing,Int}[1, missing, 3], Int[2, 5, 4],
        [Correlation(:x, :y)])
    @test eltype(df.x_y_correlation) == Union{Missing,Float64}
    @test ismissing(only(df.x_y_correlation))

    # the dependent value infers, with the dependency names baked into the
    # state type
    st = CausalFrames.fresh(Correlation(:x, :y), (time = Int64, x = Int32, y = Int32))
    @test @inferred(
        CausalFrames.value(st,
            (count = 3, x_y_comoment = -3.0, x_x_comoment = 2.0, y_y_comoment = 8.0))
    ) ===
          (x_y_correlation = -0.75,)
end

@testset "a setting outside the output name is not deduplicated away" begin
    # issue #149: two requested configurations under one output name are an
    # error, in either order, rather than the first silently winning
    p = readtable(DataFrame(time = 1:4, x = [1.0, 2, 4, 8], y = [3.0, 1, 4, 1]))
    for (a, b, n) in (
            (Variance(:x), Variance(:x; corrected = false), :x_variance),
            (Std(:x), Std(:x; corrected = false), :x_std),
            (Covariance(:x, :y), Covariance(:x, :y; corrected = false), :x_y_covariance),
        ),
        ss in ([a, b], [b, a])

        @test_throws ArgumentError(
            "summarize output column $(repr(n)) is produced by more than one summarizer",
        ) load(Context(0, 10), p |> summarize(ss))
    end
    # every summarizing transform names itself
    @test_throws ArgumentError(
        "addrollingcolumns output column :x_variance is produced by more than one summarizer",
    ) load(
        Context(0, 10),
        p |> addrollingcolumns((w = 2,), [Variance(:x), Variance(:x; corrected = false)]),
    )

    # identical requests, and a hidden dependency shared by two requested
    # summarizers, still fold once
    protos, req = CausalFrames.prototypes(
        Summarizer[Variance(:x), Variance(:x), Std(:x; corrected = false)], Symbol[])
    @test req == (:x_variance, :x_std)
    @test count(s -> s isa Variance, protos) == 1
    @test count(s -> s isa CausalFrames.CoMoment, protos) == 1
    df = DataFrame(
        load(Context(0, 10),
            p |> summarize([Variance(:x), Variance(:x), Std(:x; corrected = false)])),
    )
    @test df.x_variance ≈ [Statistics.var([1.0, 2, 4, 8])]
    @test df.x_std ≈ [Statistics.std([1.0, 2, 4, 8]; corrected = false)]

    # equal configurations built apart still share: Base's `isequal` on a
    # struct is `===`, which tells two equal `Vector` fields apart
    protos, req = CausalFrames.prototypes(
        Summarizer[Weighted([1.0, 2.0]), Weighted([1.0, 2.0])], Symbol[])
    @test length(protos) == 1
    @test_throws ArgumentError(
        "summarize output column :weighted is produced by more than one summarizer",
    ) CausalFrames.prototypes(
        Summarizer[Weighted([1.0, 2.0]), Weighted([1.0, 3.0])], Symbol[])
    # a field left undefined is compared, not read: the same only when unset
    # on both sides
    @test CausalFrames.sameconfig(Partial(), Partial())
    @test !CausalFrames.sameconfig(Partial(), Partial([1.0]))
    @test !CausalFrames.sameconfig(Partial([1.0]), Partial())
    @test CausalFrames.sameconfig(Partial([1.0]), Partial([1.0]))

    # a hidden dependency clashing with a different summarizer is renamed, not
    # an error: a wrapper's dependencies beside the plain summarizers...
    x = [1.0, 2, 4, 8]
    for ss in ([Opaque(Mean(:x)), Count()], [Count(), Opaque(Mean(:x))])
        protos, req = CausalFrames.prototypes(Summarizer[ss...], Symbol[])
        @test req == Tuple(only(keys(CausalFrames.emptyvalue(s))) for s in ss)
        @test any(s -> s isa CausalFrames.Scoped, protos)
        df = DataFrame(load(Context(0, 10), p |> summarize(ss)))
        @test df.x_mean == [3.75]
        @test df.count == [4]
    end
    # ...and a custom dependent over a population variance beside the sample
    # one (issue #145's shape), whose dependency keeps its own setting
    for ss in ([PopSpread(), Variance(:x)], [Variance(:x), PopSpread()])
        df = DataFrame(load(Context(0, 10), p |> summarize(ss)))
        @test df.x_variance ≈ [Statistics.var(x)]
        @test df.x_popspread ≈ [Statistics.std(x; corrected = false)]
    end
    # the renamed dependency keeps its structure, so its fieldless state still
    # takes no window tier
    protos, _ = CausalFrames.prototypes(Summarizer[PopSpread(), Variance(:x)], Symbol[])
    tg = CausalFrames.tiering(protos, (time = Int, x = Float64))
    # (both wrapped: the dependency renamed, PopSpread reading it there)
    inner(s) = s isa CausalFrames.Scoped ? s.inner : s
    tiers = Dict(zip(map(inner, protos), CausalFrames.tiernames(tg)))
    @test count(s -> s isa CausalFrames.Scoped, protos) == 2
    @test tiers[Variance(:x; corrected = false)] == tiers[PopSpread()] ==
          tiers[Variance(:x)] == :derived
    # a renamed value keeps its declared `Union{Missing,_}` field types, so the
    # emission over a `missing`-admitting column still infers concretely
    clash = [Opaque(Std(:x)), Variance(:x; corrected = false), Count()]
    protos, req = CausalFrames.prototypes(Summarizer[clash...], Symbol[])
    S = typeof(CausalFrames.newstates(protos, (time = Int, x = Union{Missing,Float64})))
    @test CausalFrames.valuetype(S, Val(req)) == @NamedTuple{
        x_std::Union{Missing,Float64},
        x_variance::Union{Missing,Float64},
        count::Int,
    }
    # a dependent reading its dependency's dependency by name reads the one
    # it depends on, though that one is renamed
    for ss in ([Variance(:x), PopCheck()], [PopCheck(), Variance(:x)])
        df = DataFrame(load(Context(0, 10), p |> summarize(ss)))
        @test df.x_variance ≈ [Statistics.var(x)]
        @test only(df.x_popcheck) ≈ 0 atol = 1e-12
    end
    # two configurations under one name at a dependent's nearest depth are an
    # error, rather than one silently read: as direct dependencies...
    pop = Variance(:x; corrected = false)
    for both in (Both(Variance(:x), pop), Both(pop, Variance(:x)))
        @test_throws ArgumentError(
            "summarize: two different dependencies of :both declare :x_variance",
        ) CausalFrames.prototypes(Summarizer[both], Symbol[])
    end
    # ...or met through different branches at the same depth
    @test_throws ArgumentError(
        "addrollingcolumns: two different dependencies of :both declare :x_variance",
    ) load(
        Context(0, 10),
        p |> addrollingcolumns((w = 2,), [Both(PopSpread(), Echo(Variance(:x)))]),
    )
    # one configuration twice is one node, and a nearer declaration hides a
    # deeper one
    for both in (Both(pop, pop), Both(pop, PopSpread()))
        df = DataFrame(load(Context(0, 10), p |> summarize([both, Variance(:x)])))
        @test df.both == [2]
        @test df.x_variance ≈ [Statistics.var(x)]
    end
    # a requested summarizer only reading a renamed dependency keeps its value
    # as it is
    @test CausalFrames.renamevalue(Val(((:a,), (:a,))), (a = 1,)) === (a = 1,)
    # a moved term's row view serves `row.name` and `row[:name]`, as `update!`
    # promises
    r = CausalFrames.AliasedRow{(:b,),(:a,)}((b = 1, c = 2))
    @test (r.a, r[:a], r.c, r[:c]) == (1, 1, 2, 2)
    @test propertynames(r) == (:b, :c, :a)
    # a row name that is aliased is listed once, read as the alias
    r = CausalFrames.AliasedRow{(:b,),(:a,)}((a = 0, b = 1))
    @test propertynames(r) == (:b, :a)
    @test r.a == 1
    # the rename's state delegates the whole state interface: every function
    # with a `SummarizerState` or `DerivedState` fallback (which finds the ones
    # without a plain-state fallback too, through the derived no-ops)
    argtypes(m) = map(T -> T isa TypeVar ? T.ub : T,
        Base.unwrap_unionall(m.sig).parameters[2:end])
    isfallback(T) = T === SummarizerState || T === CausalFrames.DerivedState
    scopedname = Base.unwrap_unionall(CausalFrames.ScopedState).name
    isscoped(T) = (U = Base.unwrap_unionall(T); U isa DataType && U.name === scopedname)
    interface = Set{Function}()
    for n in names(CausalFrames; all = true)
        f = isdefined(CausalFrames, n) ? getfield(CausalFrames, n) : nothing
        f isa Function && any(m -> any(isfallback, argtypes(m)), methods(f)) &&
            push!(interface, f)
    end
    known = (CausalFrames.fresh, CausalFrames.fresh!, CausalFrames.update!,
        CausalFrames.downdate!,
        CausalFrames.combine!, CausalFrames.widenstate, CausalFrames.isinvertible,
        CausalFrames.needsrefold, CausalFrames.value)
    @test issubset(known, interface)
    for f in interface
        @test (f, any(m -> any(isscoped, argtypes(m)), methods(f))) == (f, true)
    end
    # every summarizing transform, against each summarizer alone
    q = readtable(DataFrame(time = 1:6, x = [1.0, 2, 4, 8, 3, 5], k = [1, 2, 1, 2, 1, 2]))
    for f in (
        ss -> summarize(ss; key = :k),
        ss -> summarizecycles(ss),
        ss -> addsummarycolumns(ss; key = :k),
        ss -> addrollingcolumns((w = 3, b = Bars(2)), ss),
        ss -> addrollingcolumns((w = 3,), ss; key = :k),
        ss -> intervalize(clock(2), ss),
        ss -> summarizewindows(clock(2), 3, ss; key = :k),
    )
        whole = DataFrame(load(Context(0, 10), q |> f(clash)))
        for s in clash
            alone = DataFrame(load(Context(0, 10), q |> f([s])))
            for n in names(alone)
                @test isequal(whole[!, n], alone[!, n])
            end
        end
    end

    # a row term: one bound function is shared, two functions are the row-term
    # error, which comes first
    f = r -> 2r.x
    df = DataFrame(load(Context(0, 10), p |> summarize([Sum(:t => f), Sum(:t => f)])))
    @test df.t_sum == [30.0]
    @test_throws ArgumentError(
        "summarize row term :t is defined by more than one function; " *
        "bind the function once and reuse it",
    ) load(Context(0, 10), p |> summarize([Sum(:t => f), Sum(:t => r -> 3r.x)]))
end

@testset "symmetric summarizers" begin
    # A summarizer symmetric in two columns folds under the isless-sorted
    # argument order but still emits the column the caller asked for, so
    # Σab and Σba cost one accumulator between them rather than two.
    stats(xcol, ycol, ss) = DataFrame(
        load(Context(0, 9),
            chunks(DataFrame(time = [1, 2, 3], x = xcol, y = ycol)) |>
            summarize(ss)),
    )
    intypes = (time = Int64, x = Int32, y = Int32)
    # a prototype that folds per-row state, as opposed to a fieldless derived
    # one: what "shares the accumulator" means
    accumulators(protos) = [
        only(keys(CausalFrames.emptyvalue(s))) for s in protos
        if length(keys(CausalFrames.emptyvalue(s))) == 1 &&
            !(CausalFrames.fresh(s, intypes) isa CausalFrames.DerivedState)
    ]

    # the reversed request gets its own column, holding the same value
    df = stats(Int32[3, 1, 2], Int32[2, 5, 4],
        [DotProduct(:x, :y), DotProduct(:y, :x),
            Covariance(:x, :y), Covariance(:y, :x)])
    @test only(df.y_x_dotproduct) == only(df.x_y_dotproduct) == 19
    @test only(df.y_x_covariance) == only(df.x_y_covariance) == -1.5
    @test eltype(df.y_x_dotproduct) == Int64
    @test eltype(df.y_x_covariance) == Float64

    # ... including on its own, with nothing canonical requested alongside
    df = stats(Int32[3, 1, 2], Int32[2, 5, 4], [DotProduct(:y, :x)])
    @test only(df.y_x_dotproduct) == 19
    @test names(df) == ["time", "y_x_dotproduct"]
    df = stats(Float32[3, 1, 2], Float32[2, 5, 4],
        [DotProduct(:y, :x), Covariance(:y, :x)])
    @test eltype(df.y_x_dotproduct) == Float32
    @test eltype(df.y_x_covariance) == Float32

    # both orders fold one accumulator, the reversed one a fieldless rename
    # over it
    protos, requested =
        CausalFrames.prototypes(Summarizer[DotProduct(:x, :y),
            DotProduct(:y, :x)], Symbol[])
    @test requested === (:x_y_dotproduct, :y_x_dotproduct)
    @test accumulators(protos) == [:x_y_dotproduct]
    @test CausalFrames.fresh(DotProduct(:y, :x), intypes) isa CausalFrames.AliasState
    # a Covariance written either way reaches the same co-moment accumulator
    for cov in (Covariance(:x, :y), Covariance(:y, :x))
        protos, _ = CausalFrames.prototypes(
            Summarizer[DotProduct(:x, :y), cov], Symbol[])
        @test Set(accumulators(protos)) ==
              Set([:x_y_dotproduct, :count, :x_y_comoment])
        @test length(accumulators(protos)) == 3
    end
    # ... and Covariance(:x, :x) shares Variance(:x)'s
    protos, _ = CausalFrames.prototypes(
        Summarizer[Variance(:x), Covariance(:x, :x)], Symbol[])
    @test accumulators(protos) == [:count, :x_x_comoment]
    # ... as does a Correlation, transitively through its Covariance
    protos, _ = CausalFrames.prototypes(
        Summarizer[DotProduct(:x, :y), Correlation(:y, :x)], Symbol[])
    @test count(==(:x_y_dotproduct), accumulators(protos)) == 1
    @test !(:y_x_dotproduct in accumulators(protos))

    # the alias renames its dependency's value and infers doing it
    st = CausalFrames.fresh(DotProduct(:y, :x), intypes)
    @test @inferred(CausalFrames.value(st, (x_y_dotproduct = Int64(19),))) ===
          (y_x_dotproduct = Int64(19),)
    protos, requested = CausalFrames.prototypes(
        Summarizer[DotProduct(:y, :x), Covariance(:y, :x)], Symbol[])
    states = map(s -> CausalFrames.fresh(s, (time = Int64, x = Int64, y = Int64)),
        protos)
    for (t, xv, yv) in [(1, 3, 2), (2, 1, 5), (3, 2, 4)]
        foreach(s -> CausalFrames.update!(s, (time = t, x = xv, y = yv)), states)
    end
    @test @inferred(CausalFrames.summaryvalues(states, Val(requested))) ===
          (y_x_dotproduct = 19, y_x_covariance = -1.5)

    # the value type comes from the dependency's declared field type, so a
    # missing-poisoned accumulator does not collapse the alias to Missing
    df = stats(Union{Missing,Int}[1, missing, 3], Int[2, 5, 4],
        [DotProduct(:y, :x), Covariance(:y, :x)])
    @test eltype(df.y_x_dotproduct) == Union{Missing,Int64}
    @test eltype(df.y_x_covariance) == Union{Missing,Float64}
    @test ismissing(only(df.y_x_dotproduct))

    # the reversed form keeps its declared structure, so a rolling window over
    # it stays on the running path (the differential lives in test/rolling.jl)
    @test CausalFrames.isinvertible(CausalFrames.fresh(DotProduct(:y, :x), intypes))
    @test CausalFrames.emptyvalue(DotProduct(:y, :x)) === (y_x_dotproduct = 0,)
    # fieldless, so zeroing preserves the type as for any other derived state
    st = CausalFrames.fresh(DotProduct(:y, :x), intypes)
    @test typeof(CausalFrames.fresh!(st)) === typeof(st)
end

@testset "linear regression" begin
    # five points with a deliberate wobble, so the fit is not exact and the
    # standard error and t statistics have something to report
    xs = Float64[1, 2, 3, 4, 5]
    zs = Float64[1, 3, 2, 5, 4]
    ys = Float64[2.1, 3.9, 6.2, 7.8, 10.1]
    fit(ss; x = xs, z = zs, y = ys) = DataFrame(
        load(Context(0, 9),
            chunks(DataFrame(time = 1:length(x), x = x, z = z, y = y)) |>
            summarize(ss)),
    )
    rows(n, ss) = DataFrame(
        load(Context(0, 9),
            chunks(DataFrame(time = 1:n, x = xs[1:n], z = zs[1:n],
                y = ys[1:n])) |> summarize(ss)),
    )

    # simple regression against the textbook closed form, computed by hand here
    n = 5
    sx, sy = sum(xs), sum(ys)
    sxx = sum(xs .^ 2) - sx^2 / n
    sxy = sum(xs .* ys) - sx * sy / n
    syy = sum(ys .^ 2) - sy^2 / n
    beta = sxy / sxx
    alpha = sy / n - beta * sx / n
    sse = syy - beta * sxy
    sigma2 = sse / (n - 2)
    df = fit([LinearRegression(:x, :y)])
    @test only(df.x_beta) ≈ beta
    @test only(df.intercept_beta) ≈ alpha
    @test only(df.r2) ≈ 1 - sse / syy
    @test only(df.stderr) ≈ sqrt(sigma2)
    @test only(df.x_tstat) ≈ beta / sqrt(sigma2 / sxx)
    @test only(df.intercept_tstat) ≈
          alpha / sqrt(sigma2 * (1 / n + (sx / n)^2 / sxx))
    @test only(df.n) == 5

    # the output columns, exactly — this is the published contract, and
    # emptyvalue's keys are what the name-keyed deduplication works on
    outnames(s) = keys(CausalFrames.emptyvalue(s))
    @test outnames(LinearRegression([:x, :z], :y)) ===
          (:n, :r2, :stderr, :intercept_beta, :intercept_tstat,
        :x_beta, :x_tstat, :z_beta, :z_tstat)
    @test outnames(LinearRegression([:x, :z], :y; intercept = false)) ===
          (:n, :r2, :stderr, :x_beta, :x_tstat, :z_beta, :z_tstat)
    @test outnames(LinearRegression([:x, :z], :y; name = :m1)) ===
          (:m1_n, :m1_r2, :m1_stderr, :m1_intercept_beta, :m1_intercept_tstat,
        :m1_x_beta, :m1_x_tstat, :m1_z_beta, :m1_z_tstat)
    @test outnames(LinearRegression(:x, :y)) ===
          (:n, :r2, :stderr, :intercept_beta, :intercept_tstat,
        :x_beta, :x_tstat)
    # a string is one predictor name, not one name per character
    @test LinearRegression("price", :y) isa LinearRegression{(:price,),:y}
    # the predictor block follows the argument order, not sorted order
    @test outnames(LinearRegression([:z, :x], :y)) ===
          (:n, :r2, :stderr, :intercept_beta, :intercept_tstat,
        :z_beta, :z_tstat, :x_beta, :x_tstat)
    # ... and the emitted frame agrees with emptyvalue, in order
    df = fit([LinearRegression([:x, :z], :y; name = :m1)])
    @test Symbol.(Base.names(df)) ==
          [:time, collect(outnames(LinearRegression([:x, :z], :y; name = :m1)))...]

    # multiple regression: an exact fit y = 2x + 3z + 1 must be recovered
    ey = 2 .* xs .+ 3 .* zs .+ 1
    df = fit([LinearRegression([:x, :z], :y)]; y = ey)
    @test only(df.x_beta) ≈ 2
    @test only(df.z_beta) ≈ 3
    @test only(df.intercept_beta) ≈ 1
    @test only(df.r2) ≈ 1
    @test only(df.stderr) ≈ 0 atol = 1e-6

    # with orthogonal predictors each coefficient collapses to its own
    # univariate slope, which is the closed form checked above
    ox = Float64[1, 2, 3, 4]
    oz = Float64[1, -1, -1, 1]      # zero mean, and orthogonal to ox centered
    oy = Float64[1.0, 2.5, 4.0, 4.5]
    @test sum((ox .- sum(ox) / 4) .* (oz .- sum(oz) / 4)) == 0
    df = fit([LinearRegression([:x, :z], :y)]; x = ox, z = oz, y = oy)
    m = length(ox)
    sxxo = sum(ox .^ 2) - sum(ox)^2 / m
    szzo = sum(oz .^ 2) - sum(oz)^2 / m
    @test only(df.x_beta) ≈ (sum(ox .* oy) - sum(ox) * sum(oy) / m) / sxxo
    @test only(df.z_beta) ≈ (sum(oz .* oy) - sum(oz) * sum(oy) / m) / szzo

    # intercept = false: the uncentered fit, and no intercept columns
    df = fit([LinearRegression(:x, :y; intercept = false)])
    @test only(df.x_beta) ≈ sum(xs .* ys) / sum(xs .^ 2)
    @test !hasproperty(df, :intercept_beta)
    b0 = sum(xs .* ys) / sum(xs .^ 2)
    @test only(df.r2) ≈ 1 - (sum(ys .^ 2) - b0 * sum(xs .* ys)) / sum(ys .^ 2)

    # element types: the statistics divide integers to Float64 and keep
    # Float32, while n is Int either way
    df = fit([LinearRegression(:x, :y)]; x = Int32.(1:5), y = Int32[2, 4, 6, 8, 11])
    @test all(
        eltype(df[!, c]) == Float64
        for c in [:r2, :stderr, :intercept_beta, :intercept_tstat, :x_beta,
            :x_tstat]
    )
    @test eltype(df.n) == Int
    df = fit([LinearRegression(:x, :y)]; x = Float32.(xs), y = Float32.(ys))
    @test all(
        eltype(df[!, c]) == Float32
        for c in [:r2, :stderr, :intercept_beta, :intercept_tstat, :x_beta,
            :x_tstat]
    )
    @test eltype(df.n) == Int

    # degenerate windows report NaN, never a DivideError or DomainError — and
    # n is the honest row count throughout, so a poisoned fit still says how
    # much data it saw
    df = rows(1, [LinearRegression(:x, :y)])          # rank deficient
    @test only(df.n) == 1
    @test all(
        isnan(only(df[!, c]))
        for c in [:r2, :stderr, :intercept_beta, :intercept_tstat, :x_beta,
            :x_tstat]
    )
    df = rows(2, [LinearRegression(:x, :y)])          # exact fit, dof = 0
    @test only(df.n) == 2 && only(df.r2) ≈ 1
    @test isnan(only(df.stderr)) && isnan(only(df.x_tstat))
    @test isfinite(only(df.x_beta)) && isfinite(only(df.intercept_beta))
    df = fit([LinearRegression(:x, :y)]; y = fill(4.0, 5))   # constant response
    @test isnan(only(df.r2))
    df = fit([LinearRegression(:x, :y)]; x = fill(1.0, 5))   # constant predictor
    @test isnan(only(df.x_beta)) && isnan(only(df.r2))
    df = fit([LinearRegression([:x, :z], :y)]; z = 2 .* xs)  # collinear
    @test only(df.n) == 5
    @test all(
        isnan(only(df[!, c]))
        for c in [:r2, :stderr, :intercept_beta, :x_beta, :z_beta]
    )

    # missing-permitting input stays missing-permitting and poisons every
    # statistic, but never n
    df = fit([LinearRegression(:x, :y)];
        x = Union{Missing,Float64}[1, 2, missing, 4, 5])
    @test all(
        eltype(df[!, c]) == Union{Missing,Float64}
        for c in [:r2, :stderr, :intercept_beta, :intercept_tstat, :x_beta,
            :x_tstat]
    )
    @test all(
        ismissing(only(df[!, c]))
        for c in [:r2, :stderr, :intercept_beta, :intercept_tstat, :x_beta,
            :x_tstat]
    )
    @test eltype(df.n) == Int && only(df.n) == 5

    # no rows: missing statistics, but a count of zero rather than missing
    df = DataFrame(load(Context(0, 9), chunks() |> summarize(
        [LinearRegression(:x, :y)])))
    @test only(df.n) == 0 && ismissing(only(df.r2))

    # the two-argument value infers, on both solve paths and with the
    # intercept flag baked into the state type
    intypes = (time = Int64, x = Int32, z = Int32, y = Int32)
    st = CausalFrames.fresh(LinearRegression(:x, :y), intypes)
    @test @inferred(
        CausalFrames.value(st,
            (count = 5, x_x_comoment = 10.0, y_y_comoment = 20.0,
                x_y_comoment = 10.0, x_sum = Int64(15), y_sum = Int64(30)))
    ).x_beta ≈ 1.0
    st = CausalFrames.fresh(LinearRegression(:x, :y; intercept = false), intypes)
    @test @inferred(
        CausalFrames.value(st,
            (count = 5, x_x_crossproduct = Int64(55), y_y_crossproduct = Int64(200),
                x_y_crossproduct = Int64(100)))
    ).x_beta ≈ 100 / 55
    st = CausalFrames.fresh(LinearRegression([:x, :z], :y), intypes)
    @test @inferred(
        CausalFrames.value(st,
            (count = 5, x_x_comoment = 10.0, z_z_comoment = 10.0,
                y_y_comoment = 20.0, x_z_comoment = 5.0, x_y_comoment = 10.0,
                y_z_comoment = 0.0, x_sum = Int64(15), z_sum = Int64(15),
                y_sum = Int64(30)))
    ) isa
          NamedTuple

    # two regressions over the same predictors share one accumulator per cross
    # product
    protos, requested = CausalFrames.prototypes(
        Summarizer[LinearRegression([:x, :z], :y; name = :m1),
            LinearRegression([:x, :z], :w; name = :m2)], Symbol[])
    folded = [
        only(keys(CausalFrames.emptyvalue(s))) for s in protos
        if length(keys(CausalFrames.emptyvalue(s))) == 1
    ]
    @test count(==(:count), folded) == 1
    @test count(==(:x_z_comoment), folded) == 1
    @test count(==(:x_x_comoment), folded) == 1
    @test count(==(:x_sum), folded) == 1
    # the response-specific work is not shared, and appears once each
    @test count(==(:x_y_comoment), folded) == 1
    @test count(==(:w_x_comoment), folded) == 1
    @test requested === (outnames(LinearRegression([:x, :z], :y; name = :m1))...,
        outnames(LinearRegression([:x, :z], :w; name = :m2))...)

    # a regression with an intercept shares with the statistical summarizers
    # too, every cross product (squared terms included) going through the
    # canonically (sorted) ordered co-moment
    protos, _ = CausalFrames.prototypes(
        Summarizer[LinearRegression(:x, :y; name = :m1), Variance(:y),
            Covariance(:x, :y)], Symbol[])
    folded = [
        only(keys(CausalFrames.emptyvalue(s))) for s in protos
        if length(keys(CausalFrames.emptyvalue(s))) == 1
    ]
    @test count(==(:y_y_comoment), folded) == 1
    @test count(==(:x_y_comoment), folded) == 1
    @test count(==(:x_sum), folded) == 1
    # ... and the sharing survives a Covariance written the other way round,
    # since every symmetric summarizer folds under the canonical order
    protos, _ = CausalFrames.prototypes(
        Summarizer[LinearRegression(:x, :y; name = :m1), Covariance(:y, :x)],
        Symbol[])
    folded = [
        only(keys(CausalFrames.emptyvalue(s))) for s in protos
        if length(keys(CausalFrames.emptyvalue(s))) == 1
    ]
    @test count(==(:x_y_comoment), folded) == 1
    @test !(:y_x_comoment in folded)
    # without an intercept the fit is on the raw products, the canonical
    # CrossProducts (folded wide, so not shared with SumPower or DotProduct)
    protos, _ = CausalFrames.prototypes(
        Summarizer[LinearRegression(:x, :y; intercept = false)], Symbol[])
    @test Set(
        keys(CausalFrames.emptyvalue(s))
        for s in protos if length(keys(CausalFrames.emptyvalue(s))) == 1
    ) ⊇
          Set([(:x_x_crossproduct,), (:y_y_crossproduct,), (:x_y_crossproduct,)])

    # the whole accumulate-then-project fold stays inferrable
    protos, requested = CausalFrames.prototypes(
        Summarizer[LinearRegression(:x, :y)], Symbol[])
    states = map(s -> CausalFrames.fresh(s, (time = Int64, x = Int64, y = Int64)),
        protos)
    for (t, xv, yv) in [(1, 1, 3), (2, 2, 5), (3, 3, 7)]
        foreach(s -> CausalFrames.update!(s, (time = t, x = xv, y = yv)), states)
    end
    out = @inferred CausalFrames.summaryvalues(states, Val(requested))
    @test out.x_beta ≈ 2.0 && out.intercept_beta ≈ 1.0 && out.n == 3

    # constructor and collision errors
    @test_throws ArgumentError LinearRegression(Symbol[], :y)
    @test_throws ArgumentError LinearRegression([:x, :x], :y)
    # two un-prefixed regressions collide on n/r2/stderr even with disjoint
    # predictors — which is exactly why `name` exists
    @test_throws ArgumentError CausalFrames.prototypes(
        Summarizer[LinearRegression(:x, :y), LinearRegression(:z, :y)],
        Symbol[])
    # ... as does one regression against itself with the intercept flipped
    @test_throws ArgumentError CausalFrames.prototypes(
        Summarizer[LinearRegression(:x, :y; name = :m1),
            LinearRegression(:x, :y; name = :m1, intercept = false)], Symbol[])
    # ... while a predictor named after a model-level column is rejected at
    # construction, rather than surfacing as a NamedTuple field-name error
    @test_throws ArgumentError LinearRegression([:x, :intercept], :y)
    # ... and only that one: the other model-level names take no suffix, so a
    # predictor sharing one of them produces distinct columns
    @test outnames(LinearRegression([:x, :r2], :y)) ===
          (:n, :r2, :stderr, :intercept_beta, :intercept_tstat,
        :x_beta, :x_tstat, :r2_beta, :r2_tstat)
    # an `intercept` predictor is fine once there is no constant term to clash
    # with, or once a prefix separates them
    @test outnames(LinearRegression([:x, :intercept], :y; intercept = false)) ===
          (:n, :r2, :stderr, :x_beta, :x_tstat,
        :intercept_beta, :intercept_tstat)
end

@testset "monoid and group structure" begin
    intypes = (time = Int64, x = Int64, y = Int64)
    rows = [(time = 1, x = 3, y = 2), (time = 2, x = 1, y = 7),
        (time = 3, x = 4, y = 1), (time = 4, x = 1, y = 8)]
    function fold(s, rs)
        st = CausalFrames.fresh(s, intypes)
        foreach(r -> CausalFrames.update!(st, r), rs)
        return st
    end

    # the hierarchy: the accumulators, the dependent summarizers, and — through
    # their windowed states — the trackers and CountDistinct are groups;
    # Product is a monoid only, as is the MinMax fixture; a plain Summarizer
    # is neither
    @test all(s -> s isa GroupSummarizer,
        [Count(), Sum(:x), SumPower(:x, 2), DotProduct(:x, :y),
            CausalFrames.CoMoment{:x,:x}(), CausalFrames.CoMoment{:x,:y}(),
            CausalFrames.CentralMoments{:x}(),
            AgeWeightedSum(:x), Moment(:x, 2), Mean(:x), Variance(:x), Std(:x),
            Skewness(:x), Kurtosis(:x), Covariance(:x, :y), Correlation(:x, :y),
            LinearRegression(:x, :y), LinearRegression([:x, :y], :y),
            Min(:x), Max(:x), First(:x), Last(:x), CountDistinct(:x),
            MinIndex(:x), MaxIndex(:x), MinWithIndex(:x), MaxWithIndex(:x)])
    @test all(s -> s isa MonoidSummarizer && !(s isa GroupSummarizer),
        [Product(:x), MinMax(:x)])
    @test !(Opaque(Sum(:x)) isa MonoidSummarizer)

    monoids = [Count(), Sum(:x), SumPower(:x, 2), DotProduct(:x, :y),
        CausalFrames.CoMoment{:x,:x}(), CausalFrames.CoMoment{:x,:y}(),
        CausalFrames.CentralMoments{:x}(),
        AgeWeightedSum(:x), Product(:x), Min(:x), Max(:x), First(:x), Last(:x),
        MinMax(:x), CountDistinct(:x), MinIndex(:x), MaxIndex(:x),
        MinWithIndex(:x), MaxWithIndex(:x)]

    # fresh! must be indistinguishable from fresh: the transforms reuse state
    # tuples per cycle, interval and window query, so an incomplete reset leaks
    # values into the next emission. MinMax doesn't implement fresh!, which
    # exercises the `fresh(st)` default.
    selfcontained = [Count(), Sum(:x), SumPower(:x, 2), DotProduct(:x, :y),
        CausalFrames.CoMoment{:x,:x}(), CausalFrames.CoMoment{:x,:y}(),
        CausalFrames.CentralMoments{:x}(),
        AgeWeightedSum(:x), Product(:x), Min(:x), Max(:x), First(:x), Last(:x),
        MinMax(:x), CountDistinct(:x), MinIndex(:x), MaxIndex(:x),
        MinWithIndex(:x), MaxWithIndex(:x), Opaque(Sum(:x))]
    for s in selfcontained
        reused = CausalFrames.fresh!(fold(s, rows))   # folded, then zeroed
        rebuilt = CausalFrames.fresh(s, intypes)      # never folded
        @test typeof(reused) === typeof(rebuilt)
        @test CausalFrames.isinvertible(reused) ==
              CausalFrames.isinvertible(rebuilt)
        # folding the same rows into each must now give the same summary
        foreach(r -> CausalFrames.update!(reused, r), rows)
        foreach(r -> CausalFrames.update!(rebuilt, r), rows)
        @test isequal(CausalFrames.value(reused), CausalFrames.value(rebuilt))
        # ... and so must a *different*, shorter run: a value leaked from the
        # first fold only shows up against a summary its rows could dominate
        reused = CausalFrames.fresh!(reused)
        rebuilt = CausalFrames.fresh(s, intypes)
        CausalFrames.update!(reused, rows[2])
        CausalFrames.update!(rebuilt, rows[2])
        @test isequal(CausalFrames.value(reused), CausalFrames.value(rebuilt))
    end

    # the dependent summarizers carry no state of their own, so fresh! only
    # has to preserve the type (their value comes from `vals` at emission)
    for s in [Moment(:x, 2), Mean(:x), Variance(:x), Std(:x),
        Skewness(:x), Kurtosis(:x), Covariance(:x, :y), Correlation(:x, :y),
        LinearRegression(:x, :y),
        TestVar(:x)]
        st = CausalFrames.fresh(s, intypes)
        @test typeof(CausalFrames.fresh!(st)) === typeof(st)
    end

    # Zeroing a built-in state allocates nothing, which every reuse path relies
    # on.
    for s in [Count(), Sum(:x), SumPower(:x, 2), DotProduct(:x, :y),
        CausalFrames.CoMoment{:x,:x}(), CausalFrames.CoMoment{:x,:y}(),
        CausalFrames.CentralMoments{:x}(),
        AgeWeightedSum(:x), Product(:x), Min(:x), Max(:x), First(:x), Last(:x),
        CountDistinct(:x), MinIndex(:x), MaxIndex(:x), MinWithIndex(:x),
        MaxWithIndex(:x)]
        st = fold(s, rows)
        CausalFrames.fresh!(st)
        # CountDistinct is in this list because `empty!` keeps a Set's slots:
        # zeroing it is a write per slot, not a new allocation.
        @test (@allocated CausalFrames.fresh!(st)) == 0
    end

    # And over a whole tuple the cost doesn't grow with the number of resets.
    # Asserted as a slope rather than `@allocated(one call) == 0`: a lone
    # `@allocated` puts a function boundary around the call, where Julia 1.10
    # materializes the returned tuple that it elides once `freshall!` is
    # inlined into a folding loop, as the package always calls it.
    function resettotal(states, row, n)
        acc = 0
        for _ in 1:n
            states = CausalFrames.freshall!(states)
            CausalFrames.updateall!(states, row)
            acc += states[1].n
        end
        return acc
    end
    let states = map(s -> CausalFrames.fresh(s, intypes), (Count(), Sum(:x)))
        resettotal(states, first(rows), 2)
        base = @allocated resettotal(states, first(rows), 100)
        @test (@allocated resettotal(states, first(rows), 1000)) <= base + 100
    end

    # combine!(dest, a, b) equals folding a's rows then b's rows, for every
    # split — including an empty (fresh, identity) side — and tolerates dest
    # aliasing either argument
    for s in monoids
        whole = CausalFrames.value(fold(s, rows))
        for k in 0:length(rows)
            a = fold(s, rows[1:k])
            b = fold(s, rows[(k+1):end])
            dest = CausalFrames.fresh(a)
            @test @inferred(CausalFrames.combine!(dest, a, b)) === nothing
            @test CausalFrames.value(dest) == whole
        end
        a = fold(s, rows[1:2])
        CausalFrames.combine!(a, a, fold(s, rows[3:4]))
        @test CausalFrames.value(a) == whole
        b = fold(s, rows[3:4])
        CausalFrames.combine!(b, fold(s, rows[1:2]), b)
        @test CausalFrames.value(b) == whole
    end

    # associativity, on uneven splits: (r1 ⊕ r23) ⊕ r4 == r1 ⊕ (r23 ⊕ r4)
    for s in monoids
        p1, p2, p3 = fold(s, rows[1:1]), fold(s, rows[2:3]), fold(s, rows[4:4])
        l = CausalFrames.fresh(p1)
        CausalFrames.combine!(l, p1, p2)
        CausalFrames.combine!(l, l, p3)
        r = CausalFrames.fresh(p1)
        CausalFrames.combine!(r, p2, p3)
        CausalFrames.combine!(r, p1, r)
        @test CausalFrames.value(l) == CausalFrames.value(r)
    end

    # combining two identities stays an identity (the unseen tracker case),
    # and the state remains usable afterwards
    st = CausalFrames.fresh(Min(:x), intypes)
    CausalFrames.combine!(st, CausalFrames.fresh(st), CausalFrames.fresh(st))
    @test !st.seen
    CausalFrames.update!(st, rows[1])
    @test CausalFrames.value(st) == (x_min = 3,)

    # the group inverse: downdating the oldest rows equals folding the rest —
    # exact for integer accumulators
    # (AgeWeightedSum's is walked far harder under "age-weighted sum")
    for s in [Count(), Sum(:x), SumPower(:x, 2), DotProduct(:x, :y),
        CausalFrames.CoMoment{:x,:x}(), CausalFrames.CoMoment{:x,:y}()]
        st = fold(s, rows)
        @test @inferred(CausalFrames.downdate!(st, rows[1])) === nothing
        CausalFrames.downdate!(st, rows[2])
        @test CausalFrames.value(st) == CausalFrames.value(fold(s, rows[3:4]))
    end

    # a float accumulator inverts approximately (compensation shrinks but
    # does not eliminate the round-trip error in general) ...
    fst = CausalFrames.fresh(Sum(:x), (time = Int64, x = Float64))
    CausalFrames.update!(fst, (time = 1, x = 0.1))
    CausalFrames.update!(fst, (time = 2, x = 0.2))
    CausalFrames.downdate!(fst, (time = 2, x = 0.2))
    @test CausalFrames.value(fst).x_sum ≈ 0.1

    # ... and exactly when every intermediate value is representable
    dst = CausalFrames.fresh(Sum(:x), (time = Int64, x = Float64))
    for v in (0.5, 0.25, 0.125)
        CausalFrames.update!(dst, (; x = v))
    end
    CausalFrames.downdate!(dst, (; x = 0.5))
    CausalFrames.downdate!(dst, (; x = 0.25))
    @test CausalFrames.value(dst) === (x_sum = 0.125,)

    # the derived states are fieldless, so both operations are no-ops
    for s in [Mean(:x), Variance(:x), Correlation(:x, :y)]
        st = CausalFrames.fresh(s, intypes)
        @test CausalFrames.combine!(st, st, st) === nothing
        @test CausalFrames.downdate!(st, rows[1]) === nothing
    end

    # invertibility is a property of the realized accumulator type: the sum
    # family counts missing terms rather than folding them in (see below), so
    # even a missing-permitting accumulator stays invertible
    @test CausalFrames.isinvertible(CausalFrames.fresh(Sum(:x), intypes))
    @test CausalFrames.isinvertible(CausalFrames.fresh(Count(), intypes))
    mintypes = (time = Int64, x = Union{Missing,Int}, y = Union{Missing,Int})
    for s in [Sum(:x), SumPower(:x, 2), DotProduct(:x, :y)]
        @test CausalFrames.isinvertible(CausalFrames.fresh(s, mintypes))
    end
end

@testset "co-moment accumulator" begin
    # Variance, Covariance and an intercept LinearRegression fold deviations
    # from a shift near the data, so a large level beside a small spread no
    # longer cancels (issue #89). Errors are measured against an exact
    # (BigFloat) answer over the *same* rounded inputs, so they exclude
    # representation error and must not grow with the level.
    winvar(x, n) =
        let st = CausalFrames.barwindow(Variance(:x; corrected = false), n,
                (x = Float64,))
            [
                (CausalFrames.update!(st, (; x = v)); CausalFrames.value(st).x_variance)
                for v in x
            ]
        end
    exactvar(x, n) = [
        i < n ? missing :
        (w = big.(x[(i-n+1):i]); Float64(sum((w .- sum(w) / n) .^ 2) / n))
        for i in eachindex(x)
    ]
    relerr(v, r) = r == 0 ? abs(v) : abs(v - r) / r
    base = [1000 * sin(1.7i) * cos(0.3i^2) for i in 1:400]
    for (n, tol) in ((2, 1e-9), (5, 1e-13), (20, 1e-14)), c in (0.0, 1e6, 1e8, 1e10)
        x = base .+ c
        v, r = winvar(x, n), exactvar(x, n)
        @test maximum(i -> relerr(v[i], r[i]), n:length(x)) < tol
    end

    # the issue's negative variance: a 1e8 level with 0.01 steps
    x = [1e8 + ((i * 13) % 7 - 3) * 0.01 for i in 0:499]
    v, r = winvar(x, 2), exactvar(x, 2)
    @test all(>=(0), skipmissing(v))
    @test maximum(i -> relerr(v[i], r[i]), 2:length(x)) < 1e-14

    # a flat window is exactly zero, at any level
    for level in (1e-6, 1.0, 1e8, 1e15)
        @test all(==(0), skipmissing(winvar(fill(level, 30), 5)))
    end
    # ... including after the level jumps, once the window is flat again
    v = winvar([fill(1.0, 10); fill(3e9 + 0.25, 10)], 4)
    @test all(==(0), v[14:end])

    # a long window over a drifting level stays accurate: the shift follows
    y = [1e5 + 0.5i + sin(i) for i in 1:20_000]
    v, r = winvar(y, 5), exactvar(y, 5)
    @test maximum(i -> relerr(v[i], r[i]), 5:length(y)) < 1e-14

    # two near-equal values far from the shift (issue #91): the products and
    # the final subtraction are carried exactly, so nothing is lost at the
    # scale of the distance (TA-Lib test_stddev.c's LCG series)
    function lcgsym(seed, n)
        state = UInt32(seed)
        return map(1:n) do _
            state = state * 0x41c64e6d + 0x00003039
            Float64((state >> 8) & 0x00ffffff) / 8388608.0 - 1.0
        end
    end
    x = 100 .+ 20 .* lcgsym(0x5EED1234, 300)
    v, r = winvar(x, 2), exactvar(x, 2)
    @test maximum(i -> relerr(v[i], r[i]), 2:length(x)) < 1e-14
    # ... so it scales as c² (the CausalIndicators leg, 1e-9 there)
    for c in (3.0, 1e3, 1e-3)
        w = winvar(c .* x, 2)
        @test maximum(i -> relerr(w[i], c^2 * v[i]), 2:length(x)) < 1e-10
    end
    # ... and a covariance of the pair is exact likewise
    y = 50 .+ 5 .* lcgsym(0x0BADCAFE, 300)
    out = DataFrame(
        load(Context(0, 301),
            readtable((time = collect(1:300), x = x, y = y)) |>
            addrollingcolumns((w = Bars(2),), Covariance(:x, :y; corrected = false))),
    )
    exactcov(i) = Float64((big(x[i]) - big(x[i-1])) * (big(y[i]) - big(y[i-1])) / 4)
    @test maximum(i -> relerr(abs(out.w_x_y_covariance[i]), abs(exactcov(i))),
        2:300) < 1e-14

    # combine! re-expresses one side at the other's shift; states folded at
    # far-apart levels still combine to the exact answer
    intypes = (time = Int64, x = Float64, y = Float64)
    rows = [(time = i, x = 1e9 + 0.125 * (i % 5), y = -2e8 + 0.5 * (i % 3))
            for i in 1:12]
    exactcomoment(rs, a, b) =
        let xs = big.(getproperty.(rs, a)), ys = big.(getproperty.(rs, b))
            Float64(sum((xs .- sum(xs) / length(xs)) .* (ys .- sum(ys) / length(ys))))
        end
    for (s, a, b) in ((CausalFrames.CoMoment{:x,:x}(), :x, :x),
        (CausalFrames.CoMoment{:x,:y}(), :x, :y))
        for k in 1:11
            l = CausalFrames.fresh(s, intypes)
            r = CausalFrames.fresh(s, intypes)
            foreach(row -> CausalFrames.update!(l, row), rows[1:k])
            foreach(row -> CausalFrames.update!(r, row), rows[(k+1):end])
            CausalFrames.combine!(l, l, r)
            @test CausalFrames.unwiden(only(CausalFrames.value(l))) ≈
                  exactcomoment(rows, a, b) rtol = 1e-12
        end
    end

    # NaN and ±Inf rows are counted, not folded: NaN while one is in the
    # window, as Statistics.var gives, and exact again once it leaves
    x = [1.0, 2.0, Inf, 4.0, 5.0, 6.0, NaN, 8.0, 9.0, 10.0] .+ 1e8
    v = winvar(x, 3)
    @test all(isnan, v[3:5]) && all(isnan, v[7:9])
    @test v[6] ≈ exactvar(x, 3)[6] && v[10] ≈ exactvar(x, 3)[10]

    # missing rows likewise: missing while in the window
    df = DataFrame(time = 1:6, x = [1e8, 1e8 + 1, missing, 1e8 + 3, 1e8 + 4, 1e8 + 6])
    out = DataFrame(
        load(Context(0, 10),
            readtable(df) |> addrollingcolumns((w = Bars(2),), Variance(:x))),
    )
    @test isequal(out.w_x_variance, [missing, 0.5, missing, missing, 0.5, 2.0])
    @test eltype(out.w_x_variance) == Union{Missing,Float64}

    # integer input folds exactly, and widens to a float accumulator mid-stream
    p = chunks(DataFrame(time = [1, 2], x = [10^9, 10^9 + 2], y = [3, 1]),
        DataFrame(time = [3, 4], x = [1e9 + 1, 1e9 + 5], y = [2.0, 7.0]))
    out = DataFrame(
        load(Context(0, 9),
            p |> summarize([Variance(:x), Covariance(:y, :x), Correlation(:x, :y)])),
    )
    xs, ys = [1e9, 1e9 + 2, 1e9 + 1, 1e9 + 5], [3.0, 1.0, 2.0, 7.0]
    @test only(out.x_variance) == Statistics.var(xs .- 1e9)
    @test only(out.y_x_covariance) ≈ Statistics.cov(ys, xs .- 1e9)
    @test only(out.x_y_correlation) ≈ Statistics.cor(xs .- 1e9, ys)

    # a fit with an intercept is shift-invariant in everything but the
    # intercept itself
    xs = [sin(0.7i) + 0.01i for i in 1:60]
    ys = [2xs[i] + 0.3cos(1.3i) for i in 1:60]
    fit(dx, dy) = DataFrame(
        load(Context(0, 100),
            readtable(DataFrame(time = 1:60, x = xs .+ dx, y = ys .+ dy)) |>
            addrollingcolumns((w = Bars(10),), LinearRegression(:x, :y))),
    )
    a, b = fit(0.0, 0.0), fit(1e8, -1e8)
    for c in (:w_r2, :w_stderr, :w_x_beta, :w_x_tstat)
        @test all(i -> isapprox(a[i, c], b[i, c]; rtol = 1e-5), 10:60)
    end
    @test all(
        i -> isapprox(b[i, :w_intercept_beta],
            a[i, :w_intercept_beta] - 1e8 - 1e8 * a[i, :w_x_beta]; rtol = 1e-5), 10:60)
end

@testset "co-moment refold after a dominant row leaves" begin
    # A row far larger than the rest of the window left a residue in the
    # sliding sums once it had gone (issue #97): its deviation rounded
    # differently under the later shift it was removed with, and compensation
    # can't hold what lies 1e16 below it. The running tiers now refold the
    # group from its live rows, so every window path recovers exactly.
    exact(a, b) =
        let qa = Rational{BigInt}.(a), qb = Rational{BigInt}.(b)
            sum((qa .- sum(qa) / length(qa)) .* (qb .- sum(qb) / length(qb))) /
            length(qa)
        end
    relerr(v, r) = abs(v - Float64(r)) / Float64(r)
    roll(s, cols, w; key = nothing) =
        DataFrame(
            load(Context(0, length(first(cols)) + 1),
                readtable(
                    merge(
                        (time = collect(1:length(first(cols))),
                            k = [isodd(i) ? "a" : "b" for i in 1:length(first(cols))]),
                        cols),
                ) |> addrollingcolumns((w = w,), s; key)),
        )

    # a 1e8 print in prices near 100 (CausalIndicators' spike transit)
    y = [100.0 + ((i * 37) % 11) * 0.01 for i in 0:199]
    y[101] = 1e8
    vs = Variance(:y; corrected = false)
    bars = roll(vs, (; y), Bars(5)).w_y_variance
    @test maximum(i -> relerr(bars[i], exact(y[(i-4):i], y[(i-4):i])), 106:200) < 1e-15
    # a time window of 5 holds six rows
    timed = roll(vs, (; y), 5).w_y_variance
    @test maximum(i -> relerr(timed[i], exact(y[(i-5):i], y[(i-5):i])), 107:200) < 1e-15
    # keyed: each key's window slides over its own rows
    keyed = roll(vs, (; y), Bars(3); key = :k).w_y_variance
    @test maximum(i -> (w = y[(i-4):2:i]; relerr(keyed[i], exact(w, w))), 107:200) <
          1e-15
    # ... and over a time window, refolding the key's rows from the buffer
    keyed = roll(vs, (; y), 10; key = :k).w_y_variance
    @test maximum(i -> (w = y[(i-10):2:i]; relerr(keyed[i], exact(w, w))), 113:200) <
          1e-15
    # summarizewindows, at ticks t over [t - 5, t)
    out = DataFrame(
        load(Context(0, 201),
            readtable((time = collect(1:200), y = y)) |>
            summarizewindows(clock(1), 5, vs)),
    )
    byt = Dict(zip(out.time, out.y_variance))
    @test maximum(t -> relerr(byt[t], exact(y[(t-5):(t-1)], y[(t-5):(t-1)])), 107:200) <
          1e-15
    # barwindow, the count window inside a recursive state
    st = CausalFrames.barwindow(vs, 5, (y = Float64,))
    bw = map(
        v -> (CausalFrames.update!(st, (; y = v)); CausalFrames.value(st).y_variance),
        y,
    )
    @test maximum(i -> relerr(bw[i], exact(y[(i-4):i], y[(i-4):i])), 106:200) < 1e-15

    # a covariance recovers too, the spike on either column
    x = [50.0 + ((i * 53) % 13) * 0.02 for i in 0:199]
    for (a, b) in ((x, y), (y, x))
        cv = roll(Covariance(:a, :b; corrected = false), (; a, b), Bars(5)).w_a_b_covariance
        @test maximum(106:200) do i
            wa, wb = a[(i-4):i], b[(i-4):i]
            abs(cv[i] - Float64(exact(wa, wb))) /
            sqrt(Float64(exact(wa, wa) * exact(wb, wb)))
        end < 1e-15
    end

    # pandas GH#52407: tiny values after a 3e-16 one has left
    x = [0.0, 0.0, 3.16188252e-18, 2.95781651e-16, 2.23153542e-51, 0.0, 0.0,
        5.39943432e-48, 1.3820626e-73, 0.0]
    v = roll(vs, (; y = x), Bars(3)).w_y_variance
    @test all(i -> relerr(v[i], exact(x[(i-2):i], x[(i-2):i])) < 1e-15, 7:10)

    # pandas' extreme range: Correlation is finite again once ±3e37 have left
    a = [3.0e37, 1.0, 2.0, 3.0, -3.0e37, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    b = [0.2, 0.1, 0.5, 0.3, 0.8, 0.4, 0.9, 0.6, 0.7, 0.2, 0.5]
    c = roll(Correlation(:a, :b), (; a, b), Bars(5)).w_a_b_correlation
    exactcor(i) =
        let wa = a[(i-4):i], wb = b[(i-4):i]
            Float64(exact(wa, wb)) / sqrt(Float64(exact(wa, wa) * exact(wb, wb)))
        end
    @test c[10] ≈ exactcor(10) rtol = 1e-14
    @test c[11] ≈ exactcor(11) rtol = 1e-14

    # the ask itself, by the windowed state only: none on ordinary data, one
    # once the spike has left
    intypes = (time = Int, x = Float64, y = Float64)
    rows = [(time = i, x = 1e3 * sin(i), y = cos(1.3i)) for i in 1:40]
    rows[30] = (time = 30, x = 1e12, y = 1e12)
    for s in (CausalFrames.CoMoment{:x,:x}(), CausalFrames.CoMoment{:x,:y}())
        st = CausalFrames.freshwindowed(s, intypes)
        asks = map(eachindex(rows)) do i
            CausalFrames.update!(st, rows[i])
            i > 5 && CausalFrames.downdate!(st, rows[i-5])
            CausalFrames.needsrefold(st)
        end
        # (nothing refolds it here, so it keeps asking after)
        @test !any(asks[1:34]) && asks[35]
        # the ordinary state, which never downdates in a window, tracks nothing
        st = CausalFrames.fresh(s, intypes)
        foreach(row -> CausalFrames.update!(st, row), rows)
        @test st.peak == 0 && !CausalFrames.needsrefold(st)
    end
    # Float16 (folded at Float64): a flat covariance window left after a
    # spread still asks
    st = CausalFrames.freshwindowed(CausalFrames.CoMoment{:x,:y}(),
        (time = Int, x = Float16, y = Float16))
    f16 = [(time = 1, x = Float16(v), y = Float16(v)) for v in (0, 4, 0.5, 0.5, 0.5)]
    foreach(row -> CausalFrames.update!(st, row), f16)
    foreach(row -> CausalFrames.downdate!(st, row), f16[1:2])
    @test CausalFrames.needsrefold(st)
    # combine! re-expresses the covariance's plain squares at the left shift
    s = CausalFrames.CoMoment{:x,:y}()
    l, r = CausalFrames.freshwindowed(s, intypes), CausalFrames.freshwindowed(s, intypes)
    shifted = [(time = i, x = 1e6 + sin(i), y = 2e6 + cos(i)) for i in 21:40]
    foreach(row -> CausalFrames.update!(l, row), rows[1:20])
    foreach(row -> CausalFrames.update!(r, row), shifted)
    peak = max(l.peak, r.peak)
    CausalFrames.combine!(l, l, r)
    both = [rows[1:20]; shifted]
    @test l.qa ≈ sum(row -> (row.x - l.ka)^2, both) rtol = 1e-12
    @test l.qb ≈ sum(row -> (row.y - l.kb)^2, both) rtol = 1e-12
    @test l.peak == peak
end

@testset "co-moment folds Float16/Float32 at Float64" begin
    # At their own precision a square passed floatmax past a deviation of 256
    # (Float16) or 1.8e19 (Float32), and n·Σd² past a few hundred Float16 rows,
    # though the
    # statistics are in range; the dependents narrow back to the input type
    ss = [Variance(:x), Std(:x), Covariance(:x, :y), Correlation(:x, :y),
        LinearRegression(:x, :y), LinearRegression(:x, :y; intercept = false, name = :o)]
    for (xs, ys) in
        ((Float16[(i * 3) % 8 for i in 1:300], Float16[(i * 5) % 7 for i in 1:300]),
        (Float16[300; [(i * 3) % 8 for i in 1:19]], Float16[(i * 5) % 7 for i in 1:20]),
        (Float32[2e19; 1:19], Float32[(i * 5) % 7 for i in 1:20]))
        T = eltype(xs)
        out = summarized(ss; x = xs, y = ys)
        @test all(c -> eltype(out[!, c]) == T, names(out, Not([:time, :n, :o_n])))
        x, y = Float64.(xs), Float64.(ys)
        @test only(out.x_variance) ≈ T(Statistics.var(x)) rtol = 2eps(T)
        @test only(out.x_std) ≈ T(Statistics.std(x)) rtol = 2eps(T)
        @test only(out.x_y_covariance) ≈ T(Statistics.cov(x, y)) rtol = 2eps(T)
        @test only(out.x_y_correlation) ≈ T(Statistics.cor(x, y)) atol = 2eps(T)
        @test only(out.x_beta) ≈ T(Statistics.cov(x, y) / Statistics.var(x)) rtol = 4eps(T)
        # the fit through the origin reads raw products, folded wide too (#140)
        @test only(out.o_x_beta) ≈ T(sum(x .* y) / sum(x .^ 2)) rtol = 4eps(T)
        @test isfinite(only(out.o_r2)) && isfinite(only(out.o_stderr))
    end
    # Std and Correlation read the co-moments, not the narrowed Variance and
    # Covariance: a variance past floatmax has a standard deviation and a
    # correlation in range
    for (xs, ys) in ((Float16[0, 512, 256], Float16[0, 2, 1]),
        (Float32[0, 4e19, 2e19], Float32[0, 2e19, 1e19]))
        T = eltype(xs)
        out = summarized([Variance(:x), Std(:x), Correlation(:x, :y)]; x = xs, y = ys)
        @test isinf(only(out.x_variance))
        @test only(out.x_std) ≈ T(Statistics.std(Float64.(xs))) rtol = 2eps(T)
        @test only(out.x_y_correlation) == 1
        @test eltype(out.x_std) == T && eltype(out.x_y_correlation) == T
    end
    @test CausalFrames.fresh(CausalFrames.CoMoment{:x,:x}(), (x = Float32,)) isa
          CausalFrames.CoMomentState{<:Any,:x,:x,Float64}
    # a Float32 state widened mid-stream to Float64 widens its output too
    p = chunks(DataFrame(time = 1:3, x = Float32[1, 4, 2]),
        DataFrame(time = 4:6, x = [8.0, 1e-3, 5.0]))
    out = DataFrame(load(Context(0, 9), p |> summarize([Variance(:x), Std(:x)])))
    @test eltype(out.x_variance) == Float64 && eltype(out.x_std) == Float64
    @test only(out.x_variance) ≈ Statistics.var(Float64[1, 4, 2, 8, 1e-3, 5])
end

@testset "Skewness and Kurtosis" begin
    # Both read the unexported CentralMoments accumulator, which folds
    # shifted power sums as CoMoment does, so a large level doesn't cancel.
    # Errors are absolute (the statistics are scale-free) against an exact
    # answer over the *same* rounded inputs.
    q(v) = Rational{BigInt}.(v)
    centred(b) = (m = sum(b) / length(b); Tuple(sum((b .- m) .^ j) for j in 2:4))
    function shape(w, k; corrected = true)
        n = length(w)
        m2, m3, m4 = centred(q(w))
        if k === :skewness
            g1 = sqrt(big(n)) * BigFloat(m3) / BigFloat(m2)^1.5
            return Float64(corrected ? g1 * sqrt(big(n) * (n - 1)) / (n - 2) : g1)
        end
        g2 = n * m4 / m2^2 - 3
        return Float64(corrected ? (n - 1) * ((n + 1) * g2 + 6) / ((n - 2) * (n - 3)) :
                       g2)
    end
    win(s, x, n) =
        let st = CausalFrames.barwindow(s, n, (x = Float64,))
            [(CausalFrames.update!(st, (; x = v)); only(CausalFrames.value(st)))
             for v in x]
        end
    maxerr(v, x, n, k; kw...) =
        maximum(i -> abs(v[i] - shape(x[(i-n+1):i], k; kw...)), n:length(x))

    # the level doesn't matter, and neither does a series swinging through
    # zero (c = 0), where x - K isn't exact: the deviation is folded as an
    # exact pair, so a row folded under one shift and evicted under another
    # leaves nothing behind
    base = [1000 * sin(1.7i) * cos(0.3i^2) for i in 1:400]
    for n in (4, 5, 20), c in (0.0, 1e6, 1e8, 1e10)
        x = base .+ c
        @test maxerr(win(Kurtosis(:x), x, n), x, n, :kurtosis) < 2e-14
        @test maxerr(win(Skewness(:x), x, n), x, n, :skewness) < 2e-15
    end
    # ... and over a long drifting level the shift follows
    y = [1e5 + 0.5i + sin(i) for i in 1:20_000]
    @test maxerr(win(Kurtosis(:x), y, 6), y, 6, :kurtosis) < 1e-13

    # the uncorrected forms, through summarize; integer input gives Float64
    xs = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8]
    lifted = :y => r -> r.x + 1e12
    out = summarized(
        [Skewness(:x), Kurtosis(:x),
            Skewness(lifted; corrected = false), Kurtosis(lifted; corrected = false)];
        x = xs)
    @test eltype(out.x_skewness) == Float64 && eltype(out.x_kurtosis) == Float64
    @test only(out.x_skewness) ≈ shape(xs, :skewness) atol = 1e-15
    @test only(out.x_kurtosis) ≈ shape(xs, :kurtosis) atol = 1e-15
    @test only(out.y_skewness) ≈ shape(xs, :skewness; corrected = false) atol = 1e-15
    @test only(out.y_kurtosis) ≈ shape(xs, :kurtosis; corrected = false) atol = 1e-15
    # Float32 stays Float32, from sums folded at Float64 whose value names the
    # input type; plain sums stand for their own type
    st = CausalFrames.fresh(Kurtosis(:x), (time = Int, x = Float32))
    @test @inferred(
        CausalFrames.value(st,
            (count = 5,
                x_centralmoments = CausalFrames.Widened{Float32}((1.0, 0.0, 2.0))))
    ) ===
          (x_kurtosis = 32.0f0,)
    @test @inferred(
        CausalFrames.value(st, (count = 5, x_centralmoments = (1.0, 0.0, 2.0)))
    ) === (x_kurtosis = 32.0,)  # g2 = 5·2/1² - 3 = 7, G2 = 4·(6·7 + 6)/(3·2)

    # Float16 and Float32 fold at Float64, so their powers don't overflow:
    # Float16 d⁴ passes floatmax past a deviation of 16, n·Σd² past a few
    # hundred rows, and Float32 d⁴ past 4.3e9
    for xs in (Float16[(i * 3) % 8 for i in 1:300], Float16[(i * 7) % 40 for i in 1:20],
        Float32[0, 1e10, 2e10, 1e10, 4.5e10, 3e10, 0.5e10, 2e10])
        T = eltype(xs)
        out = summarized([Skewness(:x), Kurtosis(:x)]; x = xs)
        @test eltype(out.x_skewness) == T && eltype(out.x_kurtosis) == T
        @test only(out.x_skewness) ≈ T(shape(xs, :skewness)) atol = 2eps(T)
        @test only(out.x_kurtosis) ≈ T(shape(xs, :kurtosis)) atol = 4eps(T)
    end
    @test CausalFrames.fresh(CausalFrames.CentralMoments{:x}(), (x = Float16,)) isa
          CausalFrames.CentralMomentState{<:Any,:x,Float64}

    # the two share one accumulator
    protos, _ = CausalFrames.prototypes(
        CausalFrames.tosummarizers([Skewness(:x), Kurtosis(:x)]), Symbol[])
    @test count(p -> p isa CausalFrames.CentralMoments, protos) == 1

    # no spread is NaN, at any level and however it was reached: a window gone
    # flat after a spread refolds, so its sums are exactly 0 again
    for level in (1e-6, 1.0, 1e8, 1e15)
        @test all(isnan, skipmissing(win(Kurtosis(:x), fill(level, 30), 5)))
        @test all(isnan, skipmissing(win(Skewness(:x), fill(level, 30), 5)))
    end
    x = [base[1:20]; fill(3e9 + 0.25, 10); fill(-0.1, 10)]
    k = win(Kurtosis(:x), x, 4)
    @test all(isnan, k[24:30]) && all(isnan, k[34:40])
    @test all(isfinite, k[4:20])
    # ... as are too few rows for the correction; uncorrected, two rows are
    # g1 = 0 and g2 = -2
    df = (time = [1, 2, 3], x = [1.0, 2.0, 4.0])
    corr = DataFrame(
        load(Context(0, 9),
            readtable(df) |> addsummarycolumns([Kurtosis(:x), Skewness(:x)])),
    )
    uncorr = DataFrame(
        load(Context(0, 9),
            readtable(df) |>
            addsummarycolumns([Kurtosis(:x; corrected = false),
                Skewness(:x; corrected = false)])),
    )
    @test all(isnan, corr.x_kurtosis)
    @test isnan.(corr.x_skewness) == [true, true, false]
    @test isequal(uncorr.x_kurtosis[1:2], [NaN, -2.0])
    @test isequal(uncorr.x_skewness[1:2], [NaN, 0.0])

    # NaN and ±Inf rows are counted, not folded: NaN while in the window
    x = [1.0, 2.0, Inf, 4.0, 7.0, 6.0, 0.0, NaN, 8.0, 9.0, 13.0, 10.0, 11.0] .+ 1e8
    k = win(Kurtosis(:x), x, 4)
    @test all(isnan, k[4:6]) && all(isnan, k[8:11])
    @test k[7] ≈ shape(x[4:7], :kurtosis) atol = 1e-12
    @test k[12] ≈ shape(x[9:12], :kurtosis) atol = 1e-12
    @test k[13] ≈ shape(x[10:13], :kurtosis) atol = 1e-12

    # missing rows likewise: missing while in the window
    df = DataFrame(time = 1:9, x = [1.0, 5, 2, 8, missing, 3, 9, 4, 1])
    out = DataFrame(
        load(Context(0, 10),
            readtable(df) |> addrollingcolumns((w = Bars(4),), Skewness(:x))),
    )
    @test eltype(out.w_x_skewness) == Union{Missing,Float64}
    @test all(ismissing, out.w_x_skewness[[1:3; 5:8]])
    @test out.w_x_skewness[4] ≈ shape([1.0, 5, 2, 8], :skewness) atol = 1e-15
    @test out.w_x_skewness[9] ≈ shape([3.0, 9, 4, 1], :skewness) atol = 1e-15

    # combine! re-expresses one side at the other's shift: states folded at
    # far-apart levels combine to the exact answer
    intypes = (time = Int, x = Float64)
    rs = [(time = i, x = (i < 7 ? 1e9 : -3e8) + 0.125 * (i % 5) + sin(i))
          for i in 1:12]
    exactm(rs) = Float64.(centred(q(getproperty.(rs, :x))))
    for k in 0:12
        l = CausalFrames.fresh(CausalFrames.CentralMoments{:x}(), intypes)
        r = CausalFrames.fresh(l)
        foreach(row -> CausalFrames.update!(l, row), rs[1:k])
        foreach(row -> CausalFrames.update!(r, row), rs[(k+1):end])
        CausalFrames.combine!(l, l, r)
        @test all(CausalFrames.unwiden(only(CausalFrames.value(l))) .≈ exactm(rs))
    end

    # integer input folds at Float64, and a Float32 state widens mid-stream
    p = chunks(DataFrame(time = 1:3, x = Float32[1, 4, 2]),
        DataFrame(time = 4:6, x = [8.0, 1e-3, 5.0]))
    out = DataFrame(load(Context(0, 9), p |> summarize(Kurtosis(:x))))
    @test eltype(out.x_kurtosis) == Float64
    @test only(out.x_kurtosis) ≈ shape(Float64[1, 4, 2, 8, 1e-3, 5], :kurtosis)
    xs = [10^12 + j for j in (3, 1, 4, 1, 5, 9, 2, 6)]
    out = summarized(Kurtosis(:x); x = xs)
    @test only(out.x_kurtosis) ≈ shape(xs .- 10^12, :kurtosis) atol = 1e-15

    # BigFloat folds in plain storage (no compensation, no recentring), and
    # combine! moves the shift by plain arithmetic; at 256 bits a far-apart
    # combine is exact to far below Float64's eps
    setprecision(BigFloat, 256) do
        bt = (time = Int, x = BigFloat)
        bs = [big(1e9) + big(i % 7) / 8 + big(sin(i)) for i in 1:10]
        bs[6:end] .-= big(3e8)
        exactb = centred(bs)
        for k in (0, 3, 10)
            l = CausalFrames.fresh(CausalFrames.CentralMoments{:x}(), bt)
            r = CausalFrames.fresh(l)
            foreach(v -> CausalFrames.update!(l, (; x = v)), bs[1:k])
            foreach(v -> CausalFrames.update!(r, (; x = v)), bs[(k+1):end])
            CausalFrames.combine!(l, l, r)
            m = CausalFrames.unwiden(only(CausalFrames.value(l)))
            @test m isa NTuple{3,BigFloat}
            @test all(abs.(m .- exactb) .<= big(1e-60) .* abs.(exactb))
        end
        out = DataFrame(
            load(Context(0, 20),
                readtable((time = collect(1:10), x = bs)) |>
                addrollingcolumns((w = Bars(5),), Kurtosis(:x))),
        )
        @test eltype(out.w_x_kurtosis) == Union{Missing,BigFloat}
        @test all(
            i -> abs(out.w_x_kurtosis[i] - shape(Float64.(bs[(i-4):i]), :kurtosis)) <
                 1e-6, 5:10)
    end

    # evicting every row restarts the sums at exactly zero, and the state
    # then folds afresh at a new level
    st = CausalFrames.freshwindowed(CausalFrames.CentralMoments{:x}(), intypes)
    for v in (1e8 + 0.1, 1e8 + 7.3)
        CausalFrames.update!(st, (; x = v))
    end
    for v in (1e8 + 0.1, 1e8 + 7.3)
        CausalFrames.downdate!(st, (; x = v))
    end
    @test st.n == 0 && st.peak == 0 &&
          CausalFrames.unwiden(only(CausalFrames.value(st))) === (0.0, 0.0, 0.0)
    w = [-2.0, 3.0, 0.5, 9.0]
    foreach(v -> CausalFrames.update!(st, (; x = v)), w)
    @test all(
        CausalFrames.unwiden(only(CausalFrames.value(st))) .≈
        exactm([(; x = v) for v in w]),
    )

    # an all-missing chunk widens to the real state, handing over its count:
    # missing until both missing rows have left a Bars(3) window
    p = concatenate(readtable(DataFrame(time = 1:2, x = fill(missing, 2))),
        readtable(DataFrame(time = 3:7, x = [1.0, 2.0, 4.0, 8.0, 3.0])))
    out = DataFrame(
        load(Context(0, 10),
            p |> addrollingcolumns((w = Bars(3),), Skewness(:x))),
    )
    @test all(ismissing, out.w_x_skewness[1:4])
    @test out.w_x_skewness[5:7] ≈
          [shape(w, :skewness) for w in ([1.0, 2, 4], [2.0, 4, 8], [4.0, 8, 3])]

    # a dominant row's departure: every window path refolds and recovers
    # (the 1e8 print in prices near 100, as for the co-moment)
    y = [100.0 + ((i * 37) % 11) * 0.01 for i in 0:199]
    y[101] = 1e8
    roll(s, w; key = nothing) = DataFrame(
        load(Context(0, 201),
            readtable((time = collect(1:200),
                k = [isodd(i) ? "a" : "b" for i in 1:200], y = y)) |>
            addrollingcolumns((w = w,), s; key)),
    ).w_y_kurtosis
    ks = Kurtosis(:y)
    err(v, wins) = maximum(((i, w),) -> abs(v[i] - shape(w, :kurtosis)), wins)
    @test err(roll(ks, Bars(5)), ((i, y[(i-4):i]) for i in 106:200)) < 1e-12
    @test err(roll(ks, 5), ((i, y[(i-5):i]) for i in 107:200)) < 1e-12
    @test err(roll(ks, Bars(4); key = :k), ((i, y[(i-6):2:i]) for i in 109:200)) <
          1e-12
    @test err(roll(ks, 10; key = :k), ((i, y[(i-10):2:i]) for i in 113:200)) < 1e-12
    # ... while the spike is live, it dominates: one reading apart from n - 1
    # equal ones gives the bound n (here nearly)
    @test roll(ks, Bars(5))[101] ≈ 5 rtol = 1e-6

    # the ask itself, by the windowed state only
    rs = [(time = i, x = 1e3 * sin(i)) for i in 1:40]
    rs[30] = (time = 30, x = 1e12)
    st = CausalFrames.freshwindowed(CausalFrames.CentralMoments{:x}(), intypes)
    asks = map(eachindex(rs)) do i
        CausalFrames.update!(st, rs[i])
        i > 5 && CausalFrames.downdate!(st, rs[i-5])
        CausalFrames.needsrefold(st)
    end
    @test !any(asks[1:34]) && asks[35]
    st = CausalFrames.fresh(CausalFrames.CentralMoments{:x}(), intypes)
    foreach(row -> CausalFrames.update!(st, row), rs)
    @test st.peak == 0 && !CausalFrames.needsrefold(st)
    # Float16 (folded at Float64): a flat window left after a spread still asks
    st = CausalFrames.freshwindowed(CausalFrames.CentralMoments{:x}(),
        (time = Int, x = Float16))
    for v in Float16[0, 4, 0.5, 0.5, 0.5]
        CausalFrames.update!(st, (time = 1, x = v))
    end
    foreach(v -> CausalFrames.downdate!(st, (time = 1, x = v)), Float16[0, 4])
    @test CausalFrames.needsrefold(st)
end

@testset "refold after an overflowing product leaves (issue #147)" begin
    # A row whose deviation's power overflows is counted as a nonfinite term,
    # and evicted under a later shift its power can be finite (or the
    # reverse), so the counts never balanced: the window stayed Inf, NaN or
    # finitely wrong once the row had gone. An overflow now asks for a refold.
    q(v) = Rational{BigInt}.(v)
    comoment(a, b) = (qa = q(a); qb = q(b);
        sum((qa .- sum(qa) / length(qa)) .* (qb .- sum(qb) / length(qb))))
    function shape(w, k)
        n = length(w)
        qw = q(w)
        m = sum(qw) / n
        m2, m3, m4 = (sum((qw .- m) .^ j) for j in 2:4)
        k === :skewness && return Float64(
            sqrt(big(n)) * BigFloat(m3) / BigFloat(m2)^1.5 * sqrt(big(n) * (n - 1)) /
            (n - 2))
        g2 = n * m4 / m2^2 - 3
        return Float64((n - 1) * ((n + 1) * g2 + 6) / ((n - 2) * (n - 3)))
    end
    # every window path: Bars(4), a time window of 3 (four rows), and
    # summarizewindows at ticks t over [t - 4, t), each from row `from` on
    function paths(s, cols, name)
        n = length(first(cols))
        src = readtable(merge((time = collect(1:n),), cols))
        r = DataFrame(
            load(Context(0, n + 1),
                src |> addrollingcolumns((b = Bars(4), t = 3), s)),
        )
        w = DataFrame(load(Context(0, n + 2), src |> summarizewindows(clock(1), 4, s)))
        byt = Dict(zip(w.time, w[!, name]))
        return i -> (r[i, Symbol(:b_, name)], r[i, Symbol(:t_, name)], byt[i+1])
    end
    near(v, want; rtol = 1e-14) = all(u -> isapprox(u, want; rtol), v)

    a = [1.0, 2.0, 4.0, 1e155, 1.0, 3.0, 2.0, 5.0, 1.0, 2.0, 7.0, 3.0]
    b = [0.5, 0.1, 0.9, 0.3, 0.8, 0.2, 0.7, 0.4, 0.6, 0.1, 0.3, 0.9]
    # a covariance alone (Variance in the same group used to refold it)
    at = paths(Covariance(:a, :b), (; a, b), :a_b_covariance)
    @test all(i -> near(at(i), Float64(comoment(a[(i-3):i], b[(i-3):i]) / 3)), 8:12)
    # ... and its correlation, with a spike on either column
    for (u, v) in ((a, b), (b, a))
        at = paths(Correlation(:u, :v), (; u, v), :u_v_correlation)
        @test all(8:12) do i
            wx, wy = u[(i-3):i], v[(i-3):i]
            near(at(i),
                Float64(
                    comoment(wx, wy) / sqrt(BigFloat(comoment(wx, wx) * comoment(wy, wy))),
                ))
        end
    end
    # a square finite under one shift and not the other (the variance stayed Inf)
    x = [1e154, 1e154, 1e154, -1e154, -1e154, 1.0, 2.0, 3.0, 5.0, 1.0, 2.0, 6.0]
    at = paths(Variance(:x), (; x), :x_variance)
    @test all(i -> near(at(i), Float64(comoment(x[(i-3):i], x[(i-3):i]) / 3)), 9:12)
    # a fourth power overflowing past a spread of 1e77
    x = [1.0, 2.0, 4.0, 1e78, 1.0, 3.0, 2.0, 5.0, 1.0, 2.0, 7.0, 3.0]
    for k in (:skewness, :kurtosis)
        s = k === :skewness ? Skewness(:x) : Kurtosis(:x)
        at = paths(s, (; x), Symbol(:x_, k))
        @test all(i -> near(at(i), shape(x[(i-3):i], k); rtol = 1e-12), 8:12)
        # barwindow, the count window inside a recursive state
        st = CausalFrames.barwindow(s, 4, (x = Float64,))
        bw = [(CausalFrames.update!(st, (; x = v)); only(CausalFrames.value(st)))
         for v in x]
        @test all(i -> isapprox(bw[i], shape(x[(i-3):i], k); rtol = 1e-12), 8:12)
    end

    # the ask itself: while the sums count an overflowed product, by the
    # windowed state only
    intypes = (time = Int, x = Float64, y = Float64)
    rows = [(time = i, x = Float64(i % 5), y = Float64(i % 3)) for i in 1:12]
    rows[4] = (time = 4, x = 1e155, y = 1e155)
    for s in (CausalFrames.CoMoment{:x,:x}(), CausalFrames.CoMoment{:x,:y}(),
        CausalFrames.CentralMoments{:x}())
        st = CausalFrames.freshwindowed(s, intypes)
        asks = map(eachindex(rows)) do i
            CausalFrames.update!(st, rows[i])
            i > 4 && CausalFrames.downdate!(st, rows[i-4])
            CausalFrames.needsrefold(st)
        end
        # an overflow asks until a refold (nothing refolds it here)
        @test !any(asks[1:3]) && all(asks[4:end])
        st = CausalFrames.fresh(s, intypes)
        foreach(row -> CausalFrames.update!(st, row), rows)
        @test !CausalFrames.needsrefold(st)
        # a refold from the live rows clears it
        st = CausalFrames.freshwindowed(s, intypes)
        foreach(row -> CausalFrames.update!(st, row), rows[9:12])
        @test !CausalFrames.needsrefold(st)
    end
end

@testset "sum refold after a dominant term leaves" begin
    # The compensated sums lost what lay far below a large term's round-off,
    # and kept the loss after it had gone (issue #97, pandas GH#52407): they
    # now ask to be refolded from the live rows, as the co-moment does.
    x = [0.0, 0.0, 3.16188252e-18, 2.95781651e-16, 2.23153542e-51, 0.0, 0.0,
        5.39943432e-48, 1.3820626e-73, 0.0]
    y = reverse(x)
    q(v) = Rational{BigInt}.(v)
    exact = (
        w_x_sum = w -> sum(q(w.x)),
        w_x_sumpower_2 = w -> sum(q(w.x) .^ 2),
        w_x_sumpower_3 = w -> sum(q(w.x) .^ 3),
        w_x_y_dotproduct = w -> sum(q(w.x) .* q(w.y)),
    )
    ss = [Sum(:x), SumPower(:x, 2), SumPower(:x, 3), DotProduct(:x, :y)]
    src = readtable((time = collect(1:10), k = [isodd(i) ? "a" : "b" for i in 1:10],
        x = x, y = y))
    # the windows holding the 2e-51 and 5e-48 values, after the 3e-16 one
    bars = DataFrame(load(Context(0, 11), src |> addrollingcolumns((w = Bars(3),), ss)))
    for (c, f) in pairs(exact), i in 7:10
        @test bars[i, c] ≈ Float64(f((x = x[(i-2):i], y = y[(i-2):i]))) rtol = 1e-14
    end
    # keyed, over a time window: each key's rows within 4 time units
    keyed = DataFrame(
        load(Context(0, 11), src |> addrollingcolumns((w = 4,), ss; key = :k)))
    for (c, f) in pairs(exact), i in 7:10
        @test keyed[i, c] ≈ Float64(f((x = x[(i-4):2:i], y = y[(i-4):2:i]))) rtol = 1e-14
    end
    # summarizewindows, at ticks t over [t - 3, t)
    out = DataFrame(
        load(Context(0, 12), src |> summarizewindows(clock(1), 3, Sum(:x))))
    byt = Dict(zip(out.time, out.x_sum))
    @test all(t -> isapprox(byt[t], Float64(sum(q(x[(t-3):(t-1)]))); rtol = 1e-14), 8:11)
    # barwindow
    st = CausalFrames.barwindow(SumPower(:x, 2), 3, (x = Float64,))
    bw = map(
        v -> (CausalFrames.update!(st, (; x = v)); CausalFrames.value(st).x_sumpower_2),
        x,
    )
    @test all(i -> isapprox(bw[i], Float64(sum(q(x[(i-2):i]) .^ 2)); rtol = 1e-14), 7:10)

    # the ask itself, by the windowed state only: none on ordinary data, one
    # once the dominant term has left (nothing refolds it here, so it keeps
    # asking after)
    intypes = (time = Int, x = Float64)
    rows = [(time = i, x = sin(i)) for i in 1:40]
    rows[30] = (time = 30, x = 1e8)
    for s in (Sum(:x), SumPower(:x, 2))
        st = CausalFrames.freshwindowed(s, intypes)
        asks = map(eachindex(rows)) do i
            CausalFrames.update!(st, rows[i])
            i > 5 && CausalFrames.downdate!(st, rows[i-5])
            CausalFrames.needsrefold(st)
        end
        @test !any(asks[1:34]) && asks[35]
        # the ordinary state, which never downdates in a window, tracks nothing
        @test CausalFrames.fresh(s, intypes).acc isa CausalFrames.Compensated
    end
    # AgeWeightedSum likewise: S2 adds S1 every row, so S1's loss was folded
    # in again row after row (a 1e16 spike left a 76% error)
    eage(w) = sum((length(w) - j) * q(w)[j] for j in eachindex(w))
    xs = [x; 1e-60; 0.0]
    agesum = AgeWeightedSum(:x)
    a = DataFrame(
        load(Context(0, 13),
            readtable((time = collect(1:12), x = xs)) |>
            addrollingcolumns((w = Bars(3),), agesum)),
    ).w_x_ageweightedsum
    @test all(i -> isapprox(a[i], Float64(eage(xs[(i-2):i])); rtol = 1e-14), 7:12)
    z = [1.0 + ((i * 37) % 11) * 1e-3 for i in 0:99]
    z[60] = 1e16
    for w in (Bars(5), 4)
        a = DataFrame(
            load(Context(0, 101),
                readtable((time = collect(1:100), x = z)) |>
                addrollingcolumns((w = w,), agesum)),
        ).w_x_ageweightedsum
        @test all(i -> isapprox(a[i], Float64(eage(z[(i-4):i])); rtol = 1e-14), 65:100)
    end
    st = CausalFrames.barwindow(agesum, 3, (x = Float64,))
    bw = map(
        v -> (CausalFrames.update!(st, (; x = v)); CausalFrames.value(st).x_ageweightedsum),
        xs,
    )
    @test all(i -> isapprox(bw[i], Float64(eage(xs[(i-2):i])); rtol = 1e-14), 7:12)
    @test !CausalFrames.needsrefold(
        foldl((st, r) -> (CausalFrames.update!(st, r); st),
            rows; init = CausalFrames.fresh(agesum, intypes)),
    )

    # integers never ask
    st = CausalFrames.freshwindowed(Sum(:x), (time = Int, x = Int))
    CausalFrames.update!(st, (time = 1, x = 10^9))
    CausalFrames.update!(st, (time = 2, x = 1))
    CausalFrames.downdate!(st, (time = 1, x = 10^9))
    @test !CausalFrames.needsrefold(st)
end

@testset "sum refold after finite terms overflow (issue #161)" begin
    # Finite terms whose running total overflowed left mag and the total at
    # Inf, and peak > REFOLDRATIO·Inf never asked, so the window stayed Inf
    # (or NaN) after the terms had gone. Each output must match a fresh fold
    # over the rows after the overflow.
    ss = [Sum(:x), Mean(:x), AgeWeightedSum(:x), SumPower(:x, 2), Moment(:x, 2),
        DotProduct(:x, :y)]
    rolled(df, w) = DataFrame(
        load(Context(df.time[1], df.time[end] + 1),
            readtable(df) |> addrollingcolumns((w = w,), ss)),
    )
    for (big, n) in ((1e308, 2), (2.0f38, 3), (Float16(1000), 100))
        T = typeof(big)
        x = [fill(big, n); fill(one(T), 2n)]
        df = DataFrame(time = eachindex(x), x = x, y = ones(T, length(x)))
        for w in (Bars(n), n - 1)
            got = rolled(df, w)
            # the overflow is real while it is live
            @test isinf(got.w_x_sum[n])
            fresh = rolled(df[(n+1):end, :], w)
            @test isequal(got[(2n+1):end, :], fresh[(n+1):end, :])
        end
    end
    @test rolled(
        DataFrame(time = 1:200, x = [fill(Float16(1000), 100); fill(Float16(1), 100)],
            y = ones(Float16, 200)),
        Bars(100),
    ).w_x_sum[end] === Float16(100)

    # a real ±Inf or NaN input is counted, not an overflow: it never asks while
    # live (which would refold on every eviction), and evicts cleanly
    intypes = (time = Int, x = Float64, y = Float64)
    rows = [(time = i, x = sin(i), y = cos(i)) for i in 1:30]
    rows[10] = (time = 10, x = Inf, y = 1.0)
    rows[11] = (time = 11, x = -Inf, y = 1.0)
    rows[12] = (time = 12, x = NaN, y = 1.0)
    for s in (Sum(:x), SumPower(:x, 2), DotProduct(:x, :y), AgeWeightedSum(:x))
        st = CausalFrames.freshwindowed(s, intypes)
        asks = map(eachindex(rows)) do i
            CausalFrames.update!(st, rows[i])
            i > 5 && CausalFrames.downdate!(st, rows[i-5])
            CausalFrames.needsrefold(st)
        end
        @test !any(asks)
    end
    xs = getfield.(rows, :x)
    got = DataFrame(
        load(Context(1, 31),
            readtable((time = collect(1:30), x = xs)) |>
            addrollingcolumns((w = Bars(5),), Sum(:x))),
    ).w_x_sum
    @test isnan(got[12]) && isinf(got[10])
    @test all(i -> isapprox(got[i], sum(xs[(i-4):i]); atol = 1e-14), 17:30)
end

@testset "plain sums refold after a nonfinite row leaves (issue #178)" begin
    # A column with no single float type keeps a plain total, which no counter
    # can take a NaN or ±Inf back out of: it stayed NaN after the row had gone.
    # Each must match the same window over the column converted to Float64.
    ss = [Sum(:x), Mean(:x), SumPower(:x, 2), DotProduct(:x, :y), AgeWeightedSum(:x)]
    rolled(x, w) = DataFrame(
        load(Context(1, length(x) + 1),
            readtable(DataFrame(time = eachindex(x), x = x, y = x)) |>
            addrollingcolumns((w = w,), ss)),
    )
    vals = [1, NaN, 2, 4, Inf, 8, 3, -Inf, 5, 6, 7]
    for T in (Union{Int,Float64}, Union{Int,Float32}, Real, Any, BigFloat)
        x = T[(v isa Float64 && T === Union{Int,Float32} ? Float32(v) : v) for v in vals]
        for w in (Bars(2), 1)
            got, want = rolled(x, w), rolled(Float64.(x), w)
            for c in propertynames(want)[4:end]
                @test all(eachindex(vals)[2:end]) do i
                    a, b = got[i, c], want[i, c]
                    isfinite(b) ? a ≈ b : isequal(Float64(a), b)
                end
            end
        end
    end
    # a concrete non-float total never asks: the group's check folds away
    for s in (Sum(:x), AgeWeightedSum(:x)), T in (Int, Rational{Int})
        st = CausalFrames.freshwindowed(s, (time = Int, x = T))
        ci = first(only(code_typed(CausalFrames.needsrefold, (typeof(st),))))
        @test ci.code[end] == Core.ReturnNode(false)
    end
end

@testset "SumPower term specialization" begin
    # SumPower(c, 1) and SumPower(c, 2) fold terms whose exponent is in the type
    # (a move and a multiply) rather than PowerTerm's runtime `^`. That must not
    # change the output name, the accumulator type or the term's *bits*. See
    # notes/sumpower-terms.md.
    intypes = (time = Int64, x = Float64)

    # the specialized exponents pick the cheap terms, everything else does not
    termof(n) = CausalFrames.fresh(SumPower(:x, n), intypes).term
    @test termof(1) isa CausalFrames.ColumnTerm{:x}
    @test termof(2) isa CausalFrames.PairProductTerm{:x,:x}
    @test termof(0) isa CausalFrames.PowerTerm{:x}
    @test termof(3) isa CausalFrames.PowerTerm{:x}
    # ... and the output column is untouched: SumPower(:x, 1) is still its own
    # column, distinct from Sum(:x), and SumPower(:x, 2) from DotProduct(:x, :x)
    @test keys(CausalFrames.emptyvalue(SumPower(:x, 1))) === (:x_sumpower_1,)
    @test keys(CausalFrames.emptyvalue(SumPower(:x, 2))) === (:x_sumpower_2,)

    # the accumulator type must not move, or the output column's eltype does.
    # This is the identity the specialization rests on, over every type the
    # package admits — including the Missing unions and the widening integers.
    for T in (Int8, Int16, Int32, Int64, Int128, UInt8, UInt64, Bool,
        Float16, Float32, Float64, BigInt, BigFloat, Rational{Int},
        Union{Missing,Int64}, Union{Missing,Float64}, Union{Missing,Int8})
        @test CausalFrames.powertype(T, 1) === CausalFrames.sumtype(T)
        @test CausalFrames.powertype(T, 2) === CausalFrames.dottype(T, T)
    end

    # The exponent MUST stay in a variable here. Julia's parser rewrites a
    # *literal* exponent to Base.literal_pow(^, x, Val(2)), which for Float64
    # is `x * x` — so `@test same(x^2, x * x)` compares x*x with itself and
    # proves nothing. Only `runtimepow` reaches ^(::Float64, ::Int), the
    # algorithm these terms actually replace. Do not "simplify" it back.
    runtimepow(x, n::Int) = x^n
    bits(x) = reinterpret(Unsigned, x)
    same(a, b) = (isnan(a) && isnan(b)) || bits(a) === bits(b)
    edge = Float64[0.0, -0.0, 1.0, -1.0, 0.5, Inf, -Inf, NaN, 5.0e-324,
        floatmin(Float64), -floatmin(Float64), floatmax(Float64), 1e308, 1e-308,
        nextfloat(0.0), prevfloat(0.0), 3.141592653589793, -2.718281828459045]
    # a deterministic spread of bit patterns, without pulling Random into the
    # test dependencies: an LCG's high bits are good, and it is the exponent
    # field that has to vary here
    function bitpatterns(n)
        out = Vector{Float64}(undef, n)
        s = 0x2545f4914f6cdd1d
        for i in 1:n
            s = s * 0x5851f42d4c957f2d + 0x14057b7ef767814f
            out[i] = reinterpret(Float64, s)
        end
        return out
    end
    rnd = bitpatterns(50_000)

    # n = 1 is exactly the runtime power, except that on Julia 1.10
    # `^(::Float64, ::Integer)` drops the sign of zero ((-0.0)^1 is 0.0; fixed
    # in 1.11). ColumnTerm returns the value untouched, so it is the more
    # correct there, and the difference is unobservable in output, since the
    # accumulator starts at +0.0 (asserted end to end below). Float32 is
    # unaffected.
    dropssignedzero(x) = VERSION < v"1.11" && x === -0.0
    @test all(x -> dropssignedzero(x) || same(runtimepow(x, 1), x), edge)
    @test all(x -> same(runtimepow(x, 1), x), rnd)
    # pin the quirk itself, so a change in either direction is noticed
    @test VERSION < v"1.11" ? runtimepow(-0.0, 1) === 0.0 :
          same(runtimepow(-0.0, 1), -0.0)
    @test all(x -> same(runtimepow(x, 1), x),
        Float32[0.0f0, -0.0f0, Inf32, -Inf32, NaN32, floatmin(Float32),
            floatmax(Float32), 1.0f-45])
    ints = Int64[0, 1, -1, 2, -2, 127, -128, 3037000499, -3037000499,
        typemax(Int64), typemin(Int64)]
    @test all(x -> runtimepow(x, 1) === x, ints)
    @test all(x -> runtimepow(x, 2) === x * x, ints)   # incl. the wrap-around
    @test all(x -> runtimepow(x, 2) === x * x, (true, false))

    # n = 2 is *not* bit-identical to the runtime power over floats: x * x is
    # the correctly rounded square. Assert that, and bound the disagreement to
    # one ULP; a real bug (a wrong exponent, a dropped convert) would miss by
    # far more. Where the runtime ^ misses is Base's business and not asserted:
    # near underflow its last bit depends on the CPU's FMA support.
    setprecision(BigFloat, 512) do
        @test all(x -> same(x * x, Float64(BigFloat(x)^2)), rnd)
        # concrete inputs whose square lands just above floatmin, where the two
        # can disagree — pinned rather than searched for
        nearunderflow = Float64[-2.6128464698398773e-154, 4.055521534318182e-154,
            2.3402388344754422e-154, -3.731470536494672e-154, 4.20214231599087e-154]
        @test all(x -> same(x * x, Float64(BigFloat(x)^2)), nearunderflow)
        @test all(x -> abs(runtimepow(x, 2) - x * x) <= eps(x * x), nearunderflow)
        @test all(x -> floatmin(Float64) < abs(x * x) < 1e-300, nearunderflow)
    end
    # wherever the two disagree it is by at most one ULP, near underflow
    differing = [x for x in rnd if !same(runtimepow(x, 2), x * x)]
    @test all(x -> abs(runtimepow(x, 2) - x * x) <= eps(x * x), differing)
    @test all(x -> abs(x * x) < 1e-300, differing)

    # The compensated accumulators classify NaN and ±Inf *terms* and carry the
    # sign of zero, so those bits must not move. None do, apart from Julia
    # 1.10's (-0.0)^1 above, which the +0.0 starting total absorbs.
    @test all(x -> same(runtimepow(x, 2), x * x), edge)
    @test only(
        DataFrame(
            load(Context(0, 9),
                chunks(DataFrame(time = [1, 2], x = [-0.0, -0.0])) |>
                summarize([SumPower(:x, 1)])),
        ).x_sumpower_1,
    ) === 0.0

    # End to end, the specialized fold must agree with the general PowerTerm
    # one over the values the compensated classifier cares about. The reference
    # is that same accumulator folding PowerTerm — not `Base.sum`, which sums
    # naively where these states compensate ([0.1, 0.2, 0.3] is exactly 0.6
    # here and 0.6000000000000001 there). `isequal` is the right comparison:
    # it separates -0.0 from 0.0 and matches NaN to NaN.
    #
    # The equality holds because every column below is well scaled. It is not a
    # universal property: at n = 2 the two folds differ by one ULP per term
    # once a square lands near underflow (see above), so a column of ~1e-160
    # would legitimately fail this.
    summed(col, n) = only(
        DataFrame(
            load(Context(0, 9),
                chunks(DataFrame(time = 1:length(col), x = col)) |>
                summarize([SumPower(:x, n)])),
        )[
            !,
            Symbol(:x_sumpower_, n),
        ],
    )
    function general(col, n)
        raw = CausalFrames.accumfresh(CausalFrames.PowerTerm{:x}(n),
            Symbol(:x_sumpower_, n), CausalFrames.powertype(eltype(col), n))
        foreach(x -> CausalFrames.update!(raw, (; x)), col)
        return only(CausalFrames.value(raw))
    end
    for col in (Float64[1.5, -0.0, 2.5], Float64[-0.0, -0.0], Float64[1.0, Inf, 2.0],
        Float64[1.0, -Inf, Inf], Float64[1.0, NaN, 2.0],
        Float64[1e300, 1e300, -1e300], Float64[0.1, 0.2, 0.3],
        Union{Missing,Float64}[1.5, missing, 2.5], Int64[3, -4, 5],
        Int32[3, -4, 5], Int8[100, 100, 100], Float32[1.5, -2.5, 3.5])
        for n in (1, 2)
            @test isequal(summed(col, n), general(col, n))
        end
    end
end

@testset "compensated float summation" begin
    ftypes = (time = Int64, x = Float64, y = Float64)
    function fold(s, xs)
        st = CausalFrames.fresh(s, ftypes)
        foreach(x -> CausalFrames.update!(st, (; x)), xs)
        return st
    end

    # float accumulators get the compensated state; a missing-permitting float
    # gets the compensated *counting* state over the non-missing type; BigFloat
    # keeps the plain one
    xterm = CausalFrames.ColumnTerm{:x}
    Comp64 = CausalFrames.Compensated{Float64}
    @test CausalFrames.fresh(Sum(:x), ftypes) isa
          CausalFrames.AccumState{:x_sum,Float64,xterm,false,Comp64}
    @test CausalFrames.fresh(Sum(:x), (time = Int64, x = Union{Missing,Float64})) isa
          CausalFrames.AccumState{:x_sum,Float64,xterm,true,Comp64}
    @test CausalFrames.fresh(Sum(:x), (time = Int64, x = Union{Missing,Int})) isa
          CausalFrames.AccumState{:x_sum,Int,xterm,true,Int}
    @test CausalFrames.fresh(Sum(:x), (time = Int64, x = BigFloat)) isa
          CausalFrames.AccumState{:x_sum,BigFloat,xterm,false,BigFloat}

    # value is concretely typed and declared at the same element type as the
    # plain state, so nothing downstream can tell the states apart
    st = fold(Sum(:x), [1.5])
    @test @inferred(CausalFrames.value(st)) === (x_sum = 1.5,)

    # error-correcting summation: naive folding gives 0.0 here
    cancel = [1.0, 1e100, 1.0, -1e100]
    @test CausalFrames.value(fold(Sum(:x), cancel)) === (x_sum = 2.0,)
    df = DataFrame(
        load(Context(0, 9),
            chunks(DataFrame(time = 1:4, x = cancel)) |> summarize(Sum(:x))),
    )
    @test eltype(df.x_sum) == Float64 && only(df.x_sum) == 2.0

    # a NaN reports NaN (Base.sum semantics) but is counted, not folded in,
    # so downdating it recovers the finite sum exactly
    st = fold(Sum(:x), [1.5, NaN, 2.5])
    @test isnan(CausalFrames.value(st).x_sum)
    CausalFrames.downdate!(st, (; x = NaN))
    @test CausalFrames.value(st) === (x_sum = 4.0,)

    # infinities are counted by sign and reconstructed by IEEE rules; the
    # naive inverse would leave Inf - Inf = NaN behind forever
    st = fold(Sum(:x), [Inf, 1.0])
    @test CausalFrames.value(st).x_sum == Inf
    CausalFrames.update!(st, (; x = -Inf))
    @test isnan(CausalFrames.value(st).x_sum)
    CausalFrames.downdate!(st, (; x = Inf))
    @test CausalFrames.value(st).x_sum == -Inf
    CausalFrames.downdate!(st, (; x = -Inf))
    @test CausalFrames.value(st) === (x_sum = 1.0,)

    # the classified term is the folded one: after the power for SumPower
    # (NaN^0 == Inf^0 == 1.0 are finite terms), the per-row product for
    # DotProduct (Inf * 0.0 is a NaN term)
    @test CausalFrames.value(fold(SumPower(:x, 0), [NaN, Inf])) ===
          (x_sumpower_0 = 2.0,)
    st = fold(SumPower(:x, 2), [3.0, NaN])
    @test isnan(CausalFrames.value(st).x_sumpower_2)
    CausalFrames.downdate!(st, (; x = NaN))
    @test CausalFrames.value(st) === (x_sumpower_2 = 9.0,)
    st = CausalFrames.fresh(DotProduct(:x, :y), ftypes)
    CausalFrames.update!(st, (x = 2.0, y = 3.0))
    CausalFrames.update!(st, (x = Inf, y = 0.0))
    @test isnan(CausalFrames.value(st).x_y_dotproduct)
    CausalFrames.downdate!(st, (x = Inf, y = 0.0))
    @test CausalFrames.value(st) === (x_y_dotproduct = 6.0,)

    # combine! carries the compensation and the counts: every split of the
    # cancellation rows still gives the exact total, dest may alias, and a
    # fresh state is an identity
    whole = CausalFrames.value(fold(Sum(:x), cancel))
    for k in 0:length(cancel)
        a = fold(Sum(:x), cancel[1:k])
        b = fold(Sum(:x), cancel[(k+1):end])
        dest = CausalFrames.fresh(a)
        CausalFrames.combine!(dest, a, b)
        @test CausalFrames.value(dest) === whole
    end
    a = fold(Sum(:x), cancel[1:2])
    CausalFrames.combine!(a, a, fold(Sum(:x), cancel[3:4]))
    @test CausalFrames.value(a) === whole
    nanful = fold(Sum(:x), [1.0, NaN])
    dest = CausalFrames.fresh(nanful)
    CausalFrames.combine!(dest, nanful, fold(Sum(:x), [2.0]))
    @test isnan(CausalFrames.value(dest).x_sum)
    CausalFrames.downdate!(dest, (; x = NaN))
    @test CausalFrames.value(dest) === (x_sum = 3.0,)

    # widening carries the state across representation changes: plain Int
    # promotes into the compensated state, a compensated Float32 promotes to
    # a compensated Float64 keeping its compensation and counts, and a
    # missing-permitting promotion moves into the compensated *counting* state
    # (still invertible) keeping its compensation and nonfinite counts
    ist = CausalFrames.fresh(Sum(:x), (time = Int64, x = Int64))
    CausalFrames.update!(ist, (; x = 5))
    wst = CausalFrames.widenstate(ist, (time = Int64, x = Float64))
    @test wst isa CausalFrames.AccumState{:x_sum,Float64,xterm,false,Comp64}
    @test CausalFrames.value(wst) === (x_sum = 5.0,)

    f32 = CausalFrames.fresh(Sum(:x), (time = Int64, x = Float32))
    foreach(x -> CausalFrames.update!(f32, (; x)),
        Float32[1.0f10, 1.0f0, NaN32, Inf32])
    f64 = CausalFrames.widenstate(f32, (time = Int64, x = Float64))
    @test f64 isa CausalFrames.AccumState{:x_sum,Float64,xterm,false,Comp64}
    @test f64.acc.comp == Float64(f32.acc.comp) && f64.acc.comp != 0.0
    @test f64.acc.nans == 1 && f64.acc.posinf == 1
    CausalFrames.downdate!(f64, (; x = NaN))
    CausalFrames.downdate!(f64, (; x = Inf))
    @test CausalFrames.value(f64) === (x_sum = Float64(1.0f10) + 1.0,)

    nst = fold(Sum(:x), [1.0, NaN])
    mst = CausalFrames.widenstate(nst, (time = Int64, x = Union{Missing,Float64}))
    @test mst isa CausalFrames.AccumState{:x_sum,Float64,xterm,true,Comp64}
    @test mst.acc.nans == 1 && mst.missings == 0
    @test isnan(CausalFrames.value(mst).x_sum)
    @test CausalFrames.value(mst) isa NamedTuple{(:x_sum,),Tuple{Union{Missing,Float64}}}
    @test CausalFrames.isinvertible(mst)
    @test CausalFrames.isinvertible(nst)
end

@testset "missing counting summation" begin
    # A missing input term is counted, not folded in — the same trick the
    # compensated state uses for NaN/±Inf — so the accumulator stays invertible
    # and a rolling window recovers once a missing row leaves it. The
    # accumulation lives at the non-missing type; only value's return is
    # Union{Missing,_}.
    mint = (time = Int64, x = Union{Missing,Int}, y = Union{Missing,Int})
    mflt = (time = Int64, x = Union{Missing,Float64})

    function foldm(s, types, xs)
        st = CausalFrames.fresh(s, types)
        foreach(x -> CausalFrames.update!(st, (; x)), xs)
        return st
    end

    # value is missing iff a missing term is live, at the static Union type
    # (so it compares by isequal, not ===, against a concrete-typed literal)
    st = foldm(Sum(:x), mint, [1, missing, 3])
    @test CausalFrames.value(st) isa NamedTuple{(:x_sum,),Tuple{Union{Missing,Int}}}
    @test isequal(CausalFrames.value(st), (x_sum = missing,))
    CausalFrames.downdate!(st, (; x = missing))
    @test CausalFrames.value(st).x_sum === 4    # recovered exactly

    # the count balances across several missing terms
    st = foldm(Sum(:x), mint, [1, missing, missing, 4])
    @test st.missings == 2 && st.acc == 5
    @test isequal(CausalFrames.value(st), (x_sum = missing,))
    CausalFrames.downdate!(st, (; x = missing))
    @test isequal(CausalFrames.value(st), (x_sum = missing,))   # one still live
    CausalFrames.downdate!(st, (; x = missing))
    @test isequal(CausalFrames.value(st), (x_sum = 5,))

    # missing dominates NaN in the counting float state, and both counts
    # subtract away independently
    st = foldm(Sum(:x), mflt, [1.0, NaN, missing, 4.0])
    @test st.acc.nans == 1 && st.missings == 1
    @test isequal(CausalFrames.value(st), (x_sum = missing,))
    CausalFrames.downdate!(st, (; x = missing))
    @test isnan(CausalFrames.value(st).x_sum)                   # NaN still live
    CausalFrames.downdate!(st, (; x = NaN))
    @test isequal(CausalFrames.value(st), (x_sum = 5.0,))

    # combine! adds the counts and reads before writing, so dest may alias and
    # a fresh state is the identity (this is what the monoid tier relies on)
    a = foldm(Sum(:x), mint, [1, missing])
    b = foldm(Sum(:x), mint, [missing, 4])
    dest = CausalFrames.fresh(a)
    CausalFrames.combine!(dest, a, b)
    @test dest.missings == 2 && dest.acc == 5
    @test isequal(CausalFrames.value(dest), (x_sum = missing,))
    CausalFrames.combine!(a, a, foldm(Sum(:x), mint, [10]))     # dest aliases a
    @test a.missings == 1 && a.acc == 11

    # DotProduct counts a term missing when either operand is
    st = CausalFrames.fresh(DotProduct(:x, :y), mint)
    CausalFrames.update!(st, (x = 2, y = 3))
    CausalFrames.update!(st, (x = missing, y = 5))
    @test st.missings == 1
    @test isequal(CausalFrames.value(st), (x_y_dotproduct = missing,))
    CausalFrames.downdate!(st, (x = missing, y = 5))
    @test isequal(CausalFrames.value(st), (x_y_dotproduct = 6,))

    # update!/downdate! on the counting states allocate nothing on the hot path
    # (measured behind a function barrier, as the folding kernels always run)
    function updalloc(st, row)
        CausalFrames.update!(st, row)                # warm up this specialization
        return @allocated CausalFrames.update!(st, row)
    end
    st = foldm(Sum(:x), mint, Int[])
    @test updalloc(st, (x = 3,)) == 0
    @test updalloc(st, (x = missing,)) == 0
end

@testset "all-missing column" begin
    # A column whose eltype is exactly Missing has no non-missing type to
    # accumulate at: the sum family, AgeWeightedSum and Product count its rows
    # in a MissingState instead, valued missing, a fresh one the identity.
    mall = (time = Int64, x = Missing)
    st = CausalFrames.fresh(Sum(:x), mall)
    @test st isa CausalFrames.MissingState
    foreach(_ -> CausalFrames.update!(st, (; x = missing)), 1:3)
    @test st.n == 3
    @test CausalFrames.value(st) isa NamedTuple{(:x_sum,),Tuple{Missing}}
    dest = CausalFrames.fresh(st)
    CausalFrames.combine!(dest, dest, st)
    @test dest.n == 3
    CausalFrames.downdate!(dest, (; x = missing))
    @test dest.n == 2 && CausalFrames.fresh!(dest).n == 0
    @test CausalFrames.fresh(AgeWeightedSum(:x), mall) isa CausalFrames.MissingState
    @test CausalFrames.fresh(Product(:x), mall) isa CausalFrames.MissingState
    @test CausalFrames.fresh(CausalFrames.CoMoment{:x,:x}(), mall) isa
          CausalFrames.MissingState
    @test CausalFrames.fresh(CausalFrames.CentralMoments{:x}(), mall) isa
          CausalFrames.MissingState

    # widening hands the row count to the rebuilt state as missing terms, onto
    # both AgeWeightedSum states (rows age, so n is the count too)
    for (T, S) in ((Int, CausalFrames.AgeSumState),
        (Float64, CausalFrames.CompensatedAgeSumState))
        st = CausalFrames.fresh(AgeWeightedSum(:x), mall)
        foreach(_ -> CausalFrames.update!(st, (; x = missing)), 1:2)
        w = CausalFrames.widenstate(st, (time = Int64, x = Union{Missing,T}))
        @test w isa S && w.n == 2 && w.missings == 2
        CausalFrames.update!(w, (; x = one(T)))
        @test isequal(CausalFrames.value(w), (x_ageweightedsum = missing,))
        foreach(_ -> CausalFrames.downdate!(w, (; x = missing)), 1:2)
        @test isequal(CausalFrames.value(w), (x_ageweightedsum = zero(T),))
    end
    # a widening that stays all-Missing keeps the state
    st = CausalFrames.fresh(Sum(:x), mall)
    @test CausalFrames.widenstate(st, mall) === st

    # every transform, and every dependent of these, gives a Missing column
    df = DataFrame(time = 1:3, x = fill(missing, 3), y = [1.0, 2.0, 3.0])
    ss = (Sum(:x), SumPower(:x, 3), DotProduct(:x, :y), AgeWeightedSum(:x),
        Product(:x), Mean(:x), Moment(:x, 2), Variance(:x), Std(:x),
        Covariance(:x, :y), Correlation(:x, :y), MeanAbsDev(:x), Skewness(:x),
        Kurtosis(:x))
    ops = (addsummarycolumns(ss), summarize(ss),
        addrollingcolumns((w = Bars(2),), ss))
    for op in ops
        out = DataFrame(load(Context(0, 10), readtable(df) |> op))
        for c in names(out)
            c in ("time", "x", "y") && continue
            @test eltype(out[!, c]) === Missing
        end
    end
    # a time window's column promotes with the empty values, but every window
    # holding rows is missing (over [2, 6) both ticks' windows hold rows)
    for (ctx, op) in ((Context(0, 10), addrollingcolumns((w = 2,), ss)),
        (Context(2, 6), summarizewindows(clock(2), 3, ss)))
        out = DataFrame(load(ctx, readtable(df) |> op))
        for c in names(out)
            c in ("time", "x", "y") && continue
            @test all(ismissing, out[!, c])
        end
    end
    out = DataFrame(
        load(Context(0, 10),
            readtable(df) |> addsummarycolumns(LinearRegression(:y, :x))),
    )
    @test all(ismissing, out.r2) && out.n == [1, 2, 3]

    # widening carries the count: a Bars(3) window over the two missing rows
    # stays missing until both have left
    c1 = DataFrame(time = 1:2, x = fill(missing, 2))
    c2 = DataFrame(time = 3:5, x = [1.0, 2.0, 4.0])
    p = concatenate(readtable(c1), readtable(c2))
    out = DataFrame(
        load(
            Context(0, 10),
            p |> addrollingcolumns((w = Bars(3),),
                (Sum(:x), AgeWeightedSum(:x), Product(:x), Mean(:x))),
        ),
    )
    @test isequal(out.w_x_sum, [missing, missing, missing, missing, 7.0])
    @test isequal(out.w_x_ageweightedsum, [missing, missing, missing, missing, 4.0])
    @test isequal(out.w_x_product, [missing, missing, missing, missing, 8.0])
    @test isequal(out.w_x_mean, [missing, missing, missing, missing, 7.0 / 3])
    out = DataFrame(
        load(Context(0, 10),
            p |> addsummarycolumns((Sum(:x), AgeWeightedSum(:x), Product(:x)))),
    )
    @test all(ismissing, out.x_sum) && all(ismissing, out.x_product)
    @test all(ismissing, out.x_ageweightedsum)
    @test eltype(out.x_sum) === Union{Missing,Float64}
end

# A pseudo-random walk over a sliding window: each step admits a row or evicts
# the oldest, and the check runs after every step. Admissions win two times in
# three, so the window grows, drains and refills.
function windowwalk(check, vals, nsteps; seed)
    ops = lcgsequence(seed, nsteps, 3)
    picks = lcgsequence(seed + 1, nsteps, length(vals))
    live = NamedTuple[]
    for i in 1:nsteps
        if ops[i] == 0 && !isempty(live)
            check(:evict, popfirst!(live), live)
        else
            row = (time = i, x = vals[picks[i]+1])
            push!(live, row)
            check(:admit, row, live)
        end
    end
    return nothing
end

@testset "windowed states" begin
    # The deque behind the windowed Min/Max/First/Last, and CountDistinct's
    # counts, against the definition: a fresh ordinary state folded over the
    # live window. The pools carry what a selection can trip over — ties,
    # ±0.0, NaN and missing (min and max both propagate the last two) — and
    # the deque must agree under isequal, not just ==.
    pools = [
        Union{Missing,Float64}[1.0, 2.0, 2.0, -0.0, 0.0, NaN, missing, 3.0, -1.0],
        [3, 1, 4, 1, 5, 9, 2, 6],
        ["b", "a", "c", "a"],
    ]
    for vals in pools,
        s in (Min(:x), Max(:x), First(:x), Last(:x),
            CountDistinct(:x), MinIndex(:x), MaxIndex(:x), MinWithIndex(:x),
            MaxWithIndex(:x))

        intypes = (time = Int, x = eltype(vals))
        ws = CausalFrames.freshwindowed(s, intypes)
        @test !(ws isa typeof(CausalFrames.fresh(s, intypes)))
        # one assertion per walk, naming every step that disagreed
        bad = Tuple{Symbol,Int}[]
        windowwalk(vals, 400; seed = 7) do op, row, live
            op === :admit ? CausalFrames.update!(ws, row) :
            CausalFrames.downdate!(ws, row)
            isempty(live) && return
            ref = CausalFrames.fresh(s, intypes)
            foreach(r -> CausalFrames.update!(ref, r), live)
            isequal(CausalFrames.value(ws), CausalFrames.value(ref)) ||
                push!(bad, (op, row.time))
        end
        @test isempty(bad)
        # zeroing gives a state indistinguishable from a fresh one
        ws = CausalFrames.fresh!(ws)
        ref = CausalFrames.fresh(s, intypes)
        CausalFrames.update!(ws, (time = 0, x = vals[2]))
        CausalFrames.update!(ref, (time = 0, x = vals[2]))
        @test isequal(CausalFrames.value(ws), CausalFrames.value(ref))
    end

    # Min/Max/First slide the deque; Last only needs a count and the newest value
    @test CausalFrames.freshwindowed(Last(:x), (time = Int, x = Float64)) isa
          CausalFrames.WindowLastState
    @test CausalFrames.freshwindowed(First(:x), (time = Int, x = Float64)) isa
          CausalFrames.WindowTrackState

    # Every summarizer without its own windowed state gets its ordinary one.
    intypes = (time = Int, x = Int)
    @test CausalFrames.freshwindowed(Sum(:x), intypes) isa
          typeof(CausalFrames.fresh(Sum(:x), intypes))

    # A steady window slides without allocating: the deque reclaims its dead
    # front slots in place, and a retired count leaves the Dict's slots behind.
    slrow(t) = (time = t, x = Float64(mod(t, 17)))
    function slidealloc(ws, from, n)
        for t in from:(from+n-1)
            CausalFrames.update!(ws, slrow(t))
            CausalFrames.downdate!(ws, slrow(t - 50))
        end
        return nothing
    end
    for s in (Min(:x), Max(:x), First(:x), Last(:x), CountDistinct(:x),
        MaxIndex(:x), MinWithIndex(:x))
        ws = CausalFrames.freshwindowed(s, (time = Int, x = Float64))
        foreach(t -> CausalFrames.update!(ws, slrow(t)), -49:0)
        slidealloc(ws, 1, 1000)
        @test (@allocated slidealloc(ws, 1001, 1000)) == 0
    end
end

@testset "arg-extreme summarizers" begin
    # The definition: rows since the extreme, the most recent of tied extremes
    # winning, under the same selection Min and Max make (isequal, so NaN and
    # missing are extremes and -0.0 < 0.0).
    function naive(F, xs)
        best = 1
        for i in 2:length(xs)
            isequal(F(xs[best], xs[i]), xs[i]) && (best = i)
        end
        return (xs[best], length(xs) - best)
    end
    function fold(s, intypes, xs)
        st = CausalFrames.fresh(s, intypes)
        foreach(i -> CausalFrames.update!(st, (time = i, x = xs[i])), eachindex(xs))
        return st
    end
    pools = [
        [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5],
        Union{Missing,Float64}[1.0, 2.0, 2.0, -0.0, 0.0, NaN, missing, 3.0, -1.0],
    ]
    cases = ((MaxIndex, MaxWithIndex, max, :x_max, :x_maxindex),
        (MinIndex, MinWithIndex, min, :x_min, :x_minindex))
    for vals in pools, (Index, WithIndex, F, vname, iname) in cases
        intypes = (time = Int, x = eltype(vals))
        for seed in 1:20
            xs = vals[lcgsequence(seed, 1+seed%12, length(vals)) .+ 1]
            v, i = naive(F, xs)
            @test isequal(CausalFrames.value(fold(Index(:x), intypes, xs)),
                NamedTuple{(iname,)}((i,)))
            @test isequal(CausalFrames.value(fold(WithIndex(:x), intypes, xs)),
                NamedTuple{(vname, iname)}((v, i)))
            # every split point, and a three-way split both ways round, give
            # the fold of the whole: the combine is associative, with fresh
            # as its identity on either side
            whole = CausalFrames.value(fold(WithIndex(:x), intypes, xs))
            for k in 0:length(xs)
                a = fold(WithIndex(:x), intypes, xs[1:k])
                b = fold(WithIndex(:x), intypes, xs[(k+1):end])
                CausalFrames.combine!(a, a, b)
                @test isequal(CausalFrames.value(a), whole)
                id = CausalFrames.fresh(a)
                CausalFrames.combine!(id, id, a)
                @test isequal(CausalFrames.value(id), whole)
                CausalFrames.combine!(a, a, CausalFrames.fresh(a))
                @test isequal(CausalFrames.value(a), whole)
            end
            j, k = sort([seed % (length(xs) + 1), (3seed) % (length(xs) + 1)])
            p1, p2, p3 = (
                fold(WithIndex(:x), intypes, xs[r])
                for r in (1:j, (j+1):k, (k+1):length(xs))
            )
            l, r = CausalFrames.fresh(p1), CausalFrames.fresh(p1)
            CausalFrames.combine!(l, p1, p2)
            CausalFrames.combine!(l, l, p3)
            CausalFrames.combine!(r, p2, p3)
            CausalFrames.combine!(r, p1, r)
            @test isequal(CausalFrames.value(l), whole)
            @test isequal(CausalFrames.value(r), whole)
        end
    end

    # The combined summarizer is the two single ones side by side, on the
    # running, monoid and re-fold paths of every window transform; and a NaN or
    # missing is the extreme until it leaves the window, then the window
    # recovers.
    df = DataFrame(time = 1:10,
        x = Union{Missing,Float64}[2, 5, NaN, 5, 1, 4, missing, 3, 3, 0])
    roll(ss) = DataFrame(load(Context(0, 20),
        readtable(df) |> addrollingcolumns((w2 = 2,), ss)))
    expected = roll([Max(:x), MaxIndex(:x)])
    @test isequal(expected.w2_x_maxindex, [0, 0, 0, 1, 2, 2, 0, 1, 2, 1])
    @test isequal(expected.w2_x_max, [2, 5, NaN, NaN, NaN, 5, missing, missing,
        missing, 3])
    for ss in ([MaxWithIndex(:x)], [AsMonoid(MaxWithIndex(:x))],
        [Opaque(MaxWithIndex(:x))])
        @test isequal(roll(ss)[!, [:w2_x_max, :w2_x_maxindex]],
            expected[!, [:w2_x_max, :w2_x_maxindex]])
    end
    @test isequal(roll([AsMonoid(MinIndex(:x))]).w2_x_minindex,
        roll([MinIndex(:x)]).w2_x_minindex)

    # empty input: missing, and an Int index otherwise, whatever the column
    p = readtable(DataFrame(time = Int[], x = Float32[]))
    out = DataFrame(load(Context(0, 1), p |> summarize(MinWithIndex(:x))))
    @test isequal(out.x_min, [missing]) && isequal(out.x_minindex, [missing])
    st = CausalFrames.fresh(MaxWithIndex(:x), (time = Int, x = Float32))
    CausalFrames.update!(st, (time = 1, x = 1.0f0))
    @test @inferred(CausalFrames.value(st)) === (x_max = 1.0f0, x_maxindex = 0)
    ws = CausalFrames.freshwindowed(MinIndex(:x), (time = Int, x = Int8))
    CausalFrames.update!(ws, (time = 1, x = Int8(1)))
    @test @inferred(CausalFrames.value(ws)) === (x_minindex = 0,)

    # a summarizer requested twice folds once; beside Max of the same column,
    # the shared output name is an error
    protos, _ = CausalFrames.prototypes(
        Summarizer[MaxWithIndex(:x), MaxWithIndex(:x)], Symbol[])
    @test length(protos) == 1
    @test_throws ArgumentError(
        "summarize output column :x_max is produced by more than one summarizer",
    ) load(Context(0, 20), readtable(df) |> summarize([Max(:x), MaxWithIndex(:x)]))

    # widening converts the extreme and keeps where it was
    st = CausalFrames.fresh(MaxWithIndex(:x), (time = Int, x = Int32))
    for (t, x) in enumerate(Int32[4, 7, 2])
        CausalFrames.update!(st, (time = t, x))
    end
    w = CausalFrames.widenstate(st, (time = Int, x = Float64))
    @test CausalFrames.value(w) === (x_max = 7.0, x_maxindex = 1)
    CausalFrames.update!(w, (time = 4, x = 7.0))
    @test CausalFrames.value(w) === (x_max = 7.0, x_maxindex = 0)
    unseen = CausalFrames.fresh(st)
    @test CausalFrames.widenstate(unseen, (time = Int, x = Float64)).n == 0
    @test CausalFrames.widenstate(st, (time = Int, x = Int32)) === st
end

@testset "age-weighted sum" begin
    s = AgeWeightedSum(:x)
    @test CausalFrames.emptyvalue(s) === (x_ageweightedsum = 0,)

    # The definition, Σ k·y with k the row's age and the newest weighing 0 — so
    # a nonfinite newest value contributes nothing — and missing anywhere
    # poisoning the whole.
    function naive(live)
        any(r -> ismissing(r.x), live) && return missing
        n = length(live)
        acc = 0 * live[1].x
        for (j, r) in enumerate(live)
            k = n - j
            k == 0 || (acc += k * r.x)
        end
        return acc
    end
    agree(a, b) = isequal(a, b) || (a isa AbstractFloat && isapprox(a, b))
    fold(intypes, rows) = foldl((st, r) -> (CausalFrames.update!(st, r); st),
        rows; init = CausalFrames.fresh(s, intypes))

    pools = [
        [3, -1, 4, 1, -5, 9, 2, 6],
        [0.1, -2.5, 3.0, 1e8, 0.3, Inf, -Inf, NaN, 7.25],
        Union{Missing,Int}[2, missing, 5, -3],
        Union{Missing,Float64}[0.5, missing, Inf, 1.5, NaN],
    ]
    for vals in pools
        intypes = (time = Int, x = eltype(vals))
        st = CausalFrames.fresh(s, intypes)
        # one assertion per walk and check, naming every step that disagreed
        badvalue = Tuple{Symbol,Int}[]
        badsplit = Tuple{Symbol,Int,Int}[]
        windowwalk(vals, 500; seed = 3) do op, row, live
            op === :admit ? CausalFrames.update!(st, row) :
            CausalFrames.downdate!(st, row)
            isempty(live) && return
            agree(CausalFrames.value(st).x_ageweightedsum, naive(live)) ||
                push!(badvalue, (op, row.time))
            # combine! over every split point of the live window equals the fold
            length(live) > 6 && return
            for k in 0:length(live)
                dest = CausalFrames.fresh(st)
                CausalFrames.combine!(dest, fold(intypes, live[1:k]),
                    fold(intypes, live[(k+1):end]))
                agree(CausalFrames.value(dest).x_ageweightedsum, naive(live)) ||
                    push!(badsplit, (op, row.time, k))
            end
        end
        @test isempty(badvalue)
        @test isempty(badsplit)
    end

    # The newest row weighs 0: a nonfinite value there waits for a later row.
    ft = (time = Int, x = Float64)
    st = fold(ft, [(time = 1, x = 1.0), (time = 2, x = 2.0), (time = 3, x = Inf)])
    @test CausalFrames.value(st) === (x_ageweightedsum = 4.0,)
    CausalFrames.update!(st, (time = 4, x = 5.0))
    @test CausalFrames.value(st) === (x_ageweightedsum = Inf,)
    CausalFrames.update!(st, (time = 5, x = NaN))
    @test CausalFrames.value(st).x_ageweightedsum === Inf
    CausalFrames.update!(st, (time = 6, x = 0.0))
    @test isnan(CausalFrames.value(st).x_ageweightedsum)
    for x in (1.0, 2.0, Inf, 5.0, NaN)     # every row but the last leaves
        CausalFrames.downdate!(st, (time = 0, x = x))
    end
    @test CausalFrames.value(st) === (x_ageweightedsum = 0.0,)

    # The element type follows Sum, and a missing-admitting column's value
    # admits missing.
    @test CausalFrames.value(fold((time = Int, x = Int32),
        [(time = 1, x = Int32(1))])) === (x_ageweightedsum = 0,)
    @test fieldtype(
        typeof(
            CausalFrames.value(
                fold((time = Int,
                    x = Union{Missing,Float64}), [(time = 1, x = 1.0)]),
            ),
        ), 1) ==
          Union{Missing,Float64}

    # Widening carries (n, S1, S2): Int to Float64, then to Missing-admitting,
    # after which the older rows still downdate exactly.
    rows = [(time = 1, x = 3), (time = 2, x = 1), (time = 3, x = 4)]
    st = fold((time = Int, x = Int), rows)
    st = CausalFrames.widenstate(st, (time = Int, x = Float64))
    @test st isa CausalFrames.CompensatedAgeSumState
    CausalFrames.update!(st, (time = 4, x = 0.5))
    st = CausalFrames.widenstate(st, (time = Int, x = Union{Missing,Float64}))
    CausalFrames.update!(st, (time = 5, x = missing))
    @test ismissing(CausalFrames.value(st).x_ageweightedsum)
    CausalFrames.downdate!(st, rows[1])
    @test ismissing(CausalFrames.value(st).x_ageweightedsum)
    st2 = CausalFrames.widenstate(fold((time = Int, x = Int), rows),
        (time = Int, x = Union{Missing,Int}))
    @test st2 isa CausalFrames.AgeSumState
    @test CausalFrames.value(st2) == (x_ageweightedsum = 2 * 3 + 1 * 1,)

    # The age weight is taken back error-free (issue #94): a flat series loses
    # no rounding per slide, so the windowed sum doesn't drift with the number
    # of bars, and stays within an ulp of the exact sum.
    n = 20_000
    df = DataFrame(time = 1:n, x = fill(1234.5678, n))
    for w in (3, 14)
        a = DataFrame(
            load(Context(0, n + 1),
                readtable(df) |>
                addrollingcolumns((w = Bars(w),), AgeWeightedSum(:x))),
        ).w_x_ageweightedsum
        exact = Float64(big(1234.5678) * (w * (w - 1) ÷ 2))
        @test abs(a[end] - exact) <= eps(exact)
        @test a[end] == a[w]
    end
    # combine! ages a's rows by b's count with the same exact product
    xa, xb = [0.1, 0.7, 0.3], [0.9, 0.2, 0.6, 0.4, 0.8, 0.5, 0.35]
    fa = fold((time = Int, x = Float64), [(time = 1, x = v) for v in xa])
    fb = fold((time = Int, x = Float64), [(time = 1, x = v) for v in xb])
    d = CausalFrames.fresh(s, (time = Int, x = Float64))
    CausalFrames.combine!(d, fa, fb)
    xs = vcat(xa, xb)
    exact = Float64(sum(big.(xs) .* ((length(xs)-1):-1:0)))
    @test abs(CausalFrames.value(d).x_ageweightedsum - exact) <= eps(exact) / 2

    # update!/downdate! allocate nothing on either representation (a lone row
    # in, then out: the oldest row is the only one)
    function agealloc(st, row)
        CausalFrames.update!(st, row)
        CausalFrames.downdate!(st, row)
        return @allocated begin
            CausalFrames.update!(st, row)
            CausalFrames.downdate!(st, row)
        end
    end
    @test agealloc(CausalFrames.fresh(s, (time = Int, x = Int)),
        (time = 9, x = 2)) == 0
    @test agealloc(CausalFrames.fresh(s, (time = Int, x = Union{Missing,Float64})),
        (time = 9, x = 2.0)) == 0
end

@testset "order statistics" begin
    SV = CausalFrames.SortedValues
    fold(s, intypes, xs) = foldl(xs; init = CausalFrames.fresh(s, intypes)) do st, x
        CausalFrames.update!(st, (time = 0, x = x))
        st
    end
    summarized(xs, ss) = DataFrame(
        load(Context(0, 99),
            readtable(DataFrame(time = eachindex(xs), x = xs)) |> summarize(ss)),
    )

    # names carry the percentage, 0.07 included (100 * 0.07 is not 7), in the
    # order the probabilities were given
    @test CausalFrames.emptyvalue(Quantile(:x, 0.5)) === (x_quantile_50 = missing,)
    @test keys(CausalFrames.emptyvalue(Quantile(:x, [0.9, 0.025, 0.07, 0, 1]))) ==
          (:x_quantile_90, :x_quantile_2_5, :x_quantile_7, :x_quantile_0,
        :x_quantile_100)
    @test CausalFrames.emptyvalue(Median(:x)) === (x_median = missing,)
    @test CausalFrames.emptyvalue(PercentRank(:x)) === (x_percentrank = missing,)
    @test CausalFrames.emptyvalue(SV(:x)) === (x_sortedvalues = missing,)
    @test all(s -> s isa GroupSummarizer,
        [SV(:x), Quantile(:x, 0.5), Median(:x), PercentRank(:x)])
    @test :SortedValues ∉ names(CausalFrames)

    @test_throws ArgumentError("Quantile requires at least one probability") Quantile(
        :x, Float64[])
    @test_throws ArgumentError("Quantile probabilities must be unique, got (0.5, 0.5)") Quantile(
        :x, [0.5, 0.5])
    for p in (-0.1, 1.5, NaN)
        @test_throws ArgumentError("Quantile probability must be in [0, 1], got $p") Quantile(
            :x, p)
    end
    @test_throws ArgumentError(
        "Quantile interpolation must be :linear or :nearestrank, got :cubic") Quantile(
        :x, 0.5; interpolation = :cubic)
    @test_throws ArgumentError Quantile(:x, [0.1, 0.1 + 1e-15])
    # one probability requested twice is the ordinary name clash
    @test_throws ArgumentError summarized([1, 2],
        [Quantile(:x, [0.25, 0.5]), Quantile(:x, 0.5)])

    # every order statistic of a column shares the one accumulator
    protos, requested = CausalFrames.prototypes(
        CausalFrames.tosummarizers([Quantile(:x, 0.25), Median(:x),
            Quantile(:x, 0.9; interpolation = :nearestrank), PercentRank(:x)]),
        Symbol[])
    @test count(s -> s isa SV, protos) == 1
    @test requested == (:x_quantile_25, :x_median, :x_quantile_90, :x_percentrank)

    # Against the definitions over every prefix of a sequence with ties: the
    # linear rule is Statistics.quantile's (to rounding: its last bit moved
    # between versions), the nearest rank is TA-Lib's PERCENTILE in exact
    # integer arithmetic, and the percent rank is TA-Lib's PERCENTRANK / 100
    # over the rows before the newest.
    xs = map(v -> v - 5, lcgsequence(11, 60, 11))
    Ps = (0, 7, 25, 50, 90, 100)
    ps = map(P -> P / 100, Ps)
    qnames = keys(CausalFrames.emptyvalue(Quantile(:x, ps)))
    running(ss) = DataFrame(
        load(Context(0, 99),
            readtable(DataFrame(time = eachindex(xs), x = xs)) |> addsummarycolumns(ss),
        ),
    )
    lin = running([Quantile(:x, ps), Median(:x), PercentRank(:x)])
    near = running(Quantile(:x, ps; interpolation = :nearestrank))
    bad = Int[]
    for n in eachindex(xs)
        w = xs[1:n]
        s = sort(w)
        ok =
            all(i -> lin[n, qnames[i]] ≈ Statistics.quantile(w, ps[i]), eachindex(ps)) &&
            lin.x_median[n] ≈ Statistics.median(w) &&
            isequal(lin.x_percentrank[n], count(<(w[end]), w[1:(end-1)]) / (n - 1)) &&
            all(i -> near[n, qnames[i]] == s[clamp(cld(Ps[i] * n, 100), 1, n)],
                eachindex(Ps))
        ok || push!(bad, n)
    end
    @test isempty(bad)
    # 0.07 over 100 rows is the 7th value, where ceil(0.07 * 100) would be 8
    st = fold(SV(:x), (time = Int, x = Int), 1:100)
    q = CausalFrames.fresh(Quantile(:x, 0.07; interpolation = :nearestrank),
        (time = Int, x = Int))
    @test CausalFrames.value(q, CausalFrames.value(st)) === (x_quantile_7 = 7,)
    # and the other way: nextfloat(1/3) * 3 rounds down to 1.0, but 1/3 < p, so
    # the rank is 2
    near(p) = only(summarized([10, 20, 30],
        Quantile(:x, p; interpolation = :nearestrank))[!, 2])
    @test (near(1 / 3), near(nextfloat(1 / 3))) == (10, 20)

    # element types: linear interpolation floats, the nearest rank keeps the
    # column's type, the percent rank is a Float64 fraction; a Missing-admitting
    # column admits missing
    for (T, lin, near) in ((Int, Float64, Int), (Float32, Float64, Float32),
        (Union{Missing,Int}, Union{Missing,Float64}, Union{Missing,Int}))
        df = summarized(
            T[3, 1, 2],
            [Quantile(:x, 0.5), PercentRank(:x),
                Quantile(:x, 0.25; interpolation = :nearestrank)],
        )
        @test eltype(df.x_quantile_50) == lin
        @test eltype(df.x_quantile_25) == near
        @test eltype(df.x_percentrank) ==
              (Missing <: T ? Union{Missing,Float64} : Float64)
        @test isequal(Vector(df[1, 2:end]), [2.0, 0.5, 1])
    end
    # nearest rank needs only an order
    df = summarized(["b", "c", "a"], Quantile(:x, [0, 1]; interpolation = :nearestrank))
    @test (only(df.x_quantile_0), only(df.x_quantile_100)) == ("a", "c")

    # a missing gives missing and a NaN gives NaN, everywhere; one row ranks NaN
    ss = [Quantile(:x, [0.1, 0.9]), Median(:x), PercentRank(:x),
        Quantile(:x, 0.5; interpolation = :nearestrank)]
    @test all(ismissing, summarized([1.0, missing, 3.0], ss)[1, 2:end])
    @test all(isnan, summarized([1.0, NaN, 3.0], ss)[1, 2:end])
    @test all(isnan, summarized([1.0, 2.0, NaN], ss)[1, 2:end])
    @test isnan(only(summarized([4], PercentRank(:x)).x_percentrank))
    # no rows: the empty values
    df = DataFrame(load(Context(0, 9), emptyframe() |> summarize(ss)))
    @test all(ismissing, df[1, 2:end])

    # The accumulator slid over a live window against a fresh fold of it: ties
    # (downdate! removes exactly one copy), ±0.0 kept apart, NaN and missing
    # counted, strings ordered.
    pools = [
        Union{Missing,Float64}[1.0, 2.0, 2.0, -0.0, 0.0, NaN, missing, 3.0, -1.0],
        [3, 1, 4, 1, 5, 9, 2, 6, 1],
        ["b", "a", "c", "a"],
    ]
    snapshot(st) = (copy(st.vals), st.nans, st.missings)
    for vals in pools
        intypes = (time = Int, x = eltype(vals))
        ws = CausalFrames.freshwindowed(SV(:x), intypes)
        bad = Tuple{Symbol,Int}[]
        windowwalk(vals, 400; seed = 5) do op, row, live
            op === :admit ? CausalFrames.update!(ws, row) :
            CausalFrames.downdate!(ws, row)
            ref = fold(SV(:x), intypes, [r.x for r in live])
            isequal(snapshot(ws), snapshot(ref)) || push!(bad, (op, row.time))
        end
        @test isempty(bad)
        @test isequal(snapshot(CausalFrames.fresh!(ws)),
            snapshot(CausalFrames.fresh(SV(:x), intypes)))

        # combine! is the fold of both, whichever state it overwrites
        a1, b1 = vals[1:(end÷2)], vals[(end÷2+1):end]
        whole = snapshot(fold(SV(:x), intypes, vals))
        for alias in (:none, :a, :b)
            a, b = fold(SV(:x), intypes, a1), fold(SV(:x), intypes, b1)
            dest = alias === :a ? a : alias === :b ? b :
                                      fold(SV(:x), intypes, vals[1:2])
            CausalFrames.combine!(dest, a, b)
            @test isequal(snapshot(dest), whole)
        end
    end

    # widening keeps the order and the counts
    st = fold(SV(:x), (time = Int, x = Int), [3, 1, 2])
    st = CausalFrames.widenstate(st, (time = Int, x = Union{Missing,Float64}))
    @test st isa CausalFrames.SortedState{:x,:x_sortedvalues,Float64,true}
    CausalFrames.update!(st, (time = 4, x = missing))
    CausalFrames.update!(st, (time = 5, x = 1.5))
    @test isequal(snapshot(st), ([1.0, 1.5, 2.0, 3.0], 0, 1))

    # a steady window slides, and emits, without allocating
    protos, requested = CausalFrames.prototypes(
        CausalFrames.tosummarizers(
            [Quantile(:x, [0.1, 0.5]), Median(:x), PercentRank(:x), MeanAbsDev(:x),
            Quantile(:x, 0.9; interpolation = :nearestrank)]), Symbol[])
    intypes = (time = Int, x = Union{Missing,Float64})
    states = map(s -> CausalFrames.freshwindowed(s, intypes), protos)
    outs = Val(requested)
    slrow(t) = (time = t, x = Float64(mod(t * 7, 17)))
    function slide(states, from, n)
        for t in from:(from+n-1)
            CausalFrames.updateall!(states, slrow(t))
            CausalFrames.downdateall!(states, slrow(t - 50))
            CausalFrames.summaryvalues(states, outs)
        end
        return nothing
    end
    foreach(t -> CausalFrames.updateall!(states, slrow(t)), -49:0)
    slide(states, 1, 1000)
    @test (@allocated slide(states, 1001, 1000)) == 0
end

@testset "MeanAbsDev" begin
    mad(w) = sum(abs.(w .- Statistics.mean(w))) / length(w)
    summarized(xs, ss) = DataFrame(
        load(Context(0, 99),
            readtable(DataFrame(time = eachindex(xs), x = xs)) |> addsummarycolumns(ss),
        ),
    )

    @test CausalFrames.emptyvalue(MeanAbsDev(:x)) === (x_meanabsdev = missing,)
    @test MeanAbsDev(:x) isa GroupSummarizer
    # it reads the values in arrival order, not the sorted ones, and shares the
    # mean with Mean itself
    protos, requested = CausalFrames.prototypes(
        CausalFrames.tosummarizers([MeanAbsDev(:x), Median(:x), Mean(:x)]), Symbol[])
    @test count(s -> s isa CausalFrames.WindowValues, protos) == 1
    @test count(s -> s isa CausalFrames.SortedValues, protos) == 1
    @test count(s -> s isa Sum, protos) == 1
    @test requested == (:x_meanabsdev, :x_median, :x_mean)

    # against the definition over every prefix of a sequence with ties
    xs = map(v -> v - 5, lcgsequence(17, 60, 11))
    got = summarized(xs, MeanAbsDev(:x)).x_meanabsdev
    @test all(n -> got[n] ≈ mad(xs[1:n]), eachindex(xs))
    @test got[1] === 0.0

    # element types follow Mean: integers float, Float32 stays, Missing admits
    for (T, V) in ((Int, Float64), (Float32, Float32),
        (Union{Missing,Int}, Union{Missing,Float64}))
        df = summarized(T[3, 1, 2], MeanAbsDev(:x))
        @test eltype(df.x_meanabsdev) == V
        @test df.x_meanabsdev[end] ≈ 2 / 3
    end

    # a missing gives missing and a NaN gives NaN; a sliding window recovers
    # once the row leaves, matching a naive scan of each window
    vals = Union{Missing,Float64}[1, 4, missing, 2, 8, NaN, 3, 3, 5, -1, 0, 2]
    df = DataFrame(time = eachindex(vals), x = vals)
    for n in (1, 3, 4)
        got = DataFrame(
            load(Context(0, 99),
                readtable(df) |> addrollingcolumns((b = Bars(n),), MeanAbsDev(:x))),
        ).b_x_meanabsdev
        for i in eachindex(vals)
            i < n && (@test ismissing(got[i]); continue)
            w = vals[(i-n+1):i]
            want = any(ismissing, w) ? missing : mad(w)
            @test isequal(got[i], want) || got[i] ≈ want
        end
    end

    # a time window: the same definition over the rows in [t - 2, t]
    ys = Float64.(lcgsequence(5, 40, 13))
    got = DataFrame(
        load(Context(0, 99),
            readtable(DataFrame(time = eachindex(ys), x = ys)) |>
            addrollingcolumns((w = 2,), MeanAbsDev(:x))),
    ).w_x_meanabsdev
    @test all(i -> got[i] ≈ mad(ys[max(1, i-2):i]), eachindex(ys))
end

@testset "order statistics count a NaN in a non-float column (issue #164)" begin
    # NaNs are counted per value, so a Union or abstract column holding one
    # reported it through a NaN of the column's own type, which only a float
    # type has: it threw instead
    ss = [Quantile(:x, 0.75; interpolation = :nearestrank), Quantile(:x, [0.25, 0.5]),
        Median(:x), MeanAbsDev(:x)]
    for (T, F) in ((Union{Int,Float64}, Float64), (Union{Int,Float32}, Float32),
        (Real, Float64), (Any, Float64))
        df = DataFrame(time = 1:4, x = T[1, F(NaN), 2, 4])
        got = DataFrame(
            load(Context(1, 5),
                readtable(df) |> addrollingcolumns((w = Bars(2),), ss)),
        )
        for c in (:w_x_quantile_75, :w_x_quantile_25, :w_x_quantile_50, :w_x_median,
            :w_x_meanabsdev)
            @test all(v -> v isa AbstractFloat && isnan(v), got[2:3, c])
        end
        # nearest rank keeps the column's own type, so its NaN is the float member's
        @test all(v -> v isa F, got.w_x_quantile_75[2:3])
        # each recovers once the NaN leaves, as for a float column (MeanAbsDev
        # through its Mean's refold, issue #178)
        @test got.w_x_median[4] == 3 && got.w_x_quantile_75[4] == 4
        @test got.w_x_meanabsdev[4] == 1
    end
    # a Union or abstract column need have no `zero` for MeanAbsDev's scan
    for T in (Union{Int,Float32}, Real, Any)
        df = DataFrame(time = 1:5, x = T[1, 2.5f0, 4, 3, 8])
        got = DataFrame(
            load(Context(1, 6),
                readtable(df) |> addrollingcolumns((w = Bars(3),), MeanAbsDev(:x))),
        )
        want = DataFrame(
            load(Context(1, 6),
                readtable(DataFrame(time = 1:5, x = Float64.(df.x))) |>
                addrollingcolumns((w = Bars(3),), MeanAbsDev(:x))),
        )
        @test all(ismissing, got.w_x_meanabsdev[1:2])
        @test got.w_x_meanabsdev[3:5] ≈ want.w_x_meanabsdev[3:5]
    end
    # the throw names the summarizer: unreachable, since a column admitting
    # no float counts no NaN
    @test_throws ArgumentError(
        "MeanAbsDev: a NaN was counted in a column without one",
    ) CausalFrames.nanof(Int, "MeanAbsDev")
    for (V, F) in ((Float32, Float32), (Union{Int,Float32}, Float32),
        (Union{Missing,Int,Float16}, Float16), (Real, Float64), (Any, Float64))
        @test @inferred(CausalFrames.nanof(V, "Quantile")) isa F
    end
end

@testset "WindowValues" begin
    WV = CausalFrames.WindowValues
    fold(s, intypes, xs) = foldl(xs; init = CausalFrames.fresh(s, intypes)) do st, x
        CausalFrames.update!(st, (time = 0, x = x))
        st
    end
    snapshot(st) = (st.vals[st.head:end], st.nans, st.missings)

    @test CausalFrames.emptyvalue(WV(:x)) === (x_windowvalues = missing,)
    @test WV(:x) isa GroupSummarizer
    @test :WindowValues ∉ names(CausalFrames)

    # The accumulator slid over a live window (rows leave oldest first, as
    # windowwalk removes them) against a fresh fold of it: arrival order kept,
    # ties and ±0.0 kept, NaN and missing counted, strings carried.
    pools = [
        Union{Missing,Float64}[1.0, 2.0, 2.0, -0.0, 0.0, NaN, missing, 3.0, -1.0],
        [3, 1, 4, 1, 5, 9, 2, 6, 1],
        ["b", "a", "c", "a"],
    ]
    for vals in pools
        intypes = (time = Int, x = eltype(vals))
        ws = CausalFrames.freshwindowed(WV(:x), intypes)
        bad = Tuple{Symbol,Int}[]
        windowwalk(vals, 400; seed = 6) do op, row, live
            op === :admit ? CausalFrames.update!(ws, row) :
            CausalFrames.downdate!(ws, row)
            ref = fold(WV(:x), intypes, [r.x for r in live])
            isequal(snapshot(ws), snapshot(ref)) || push!(bad, (op, row.time))
        end
        @test isempty(bad)
        @test isequal(snapshot(CausalFrames.fresh!(ws)),
            snapshot(CausalFrames.fresh(WV(:x), intypes)))

        # combine! is the fold of both in order, whichever state it
        # overwrites, including one with a dead prefix
        a1, b1 = vals[1:(end÷2)], vals[(end÷2+1):end]
        whole = snapshot(fold(WV(:x), intypes, vals))
        for alias in (:none, :a, :b)
            a, b = fold(WV(:x), intypes, a1), fold(WV(:x), intypes, b1)
            dest = alias === :a ? a : alias === :b ? b :
                                      fold(WV(:x), intypes, vals[1:2])
            CausalFrames.combine!(dest, a, b)
            @test isequal(snapshot(dest), whole)
        end
    end

    # past the compaction threshold: a long slide keeps exactly the window
    st = fold(WV(:x), (time = Int, x = Int), 1:10)
    for t in 11:500
        CausalFrames.update!(st, (time = t, x = t))
        CausalFrames.downdate!(st, (time = t, x = t - 10))
    end
    @test snapshot(st) == (collect(491:500), 0, 0)
    @test length(st.vals) < 100

    # widening keeps the order, the live values only, and the counts
    st = fold(WV(:x), (time = Int, x = Int), [3, 1, 2])
    CausalFrames.downdate!(st, (time = 0, x = 3))
    st = CausalFrames.widenstate(st, (time = Int, x = Union{Missing,Float64}))
    @test st isa CausalFrames.WindowValuesState{:x,:x_windowvalues,Float64,true}
    CausalFrames.update!(st, (time = 4, x = missing))
    CausalFrames.update!(st, (time = 5, x = 1.5))
    @test isequal(snapshot(st), ([1.0, 2.0, 1.5], 0, 1))

    # a steady window slides, compacting, and MeanAbsDev emits, without
    # allocating
    protos, requested = CausalFrames.prototypes(
        CausalFrames.tosummarizers([MeanAbsDev(:x)]), Symbol[])
    intypes = (time = Int, x = Union{Missing,Float64})
    states = map(s -> CausalFrames.freshwindowed(s, intypes), protos)
    outs = Val(requested)
    slrow(t) = (time = t, x = Float64(mod(t * 7, 17)))
    function slide(states, from, n)
        for t in from:(from+n-1)
            CausalFrames.updateall!(states, slrow(t))
            CausalFrames.downdateall!(states, slrow(t - 50))
            CausalFrames.summaryvalues(states, outs)
        end
        return nothing
    end
    foreach(t -> CausalFrames.updateall!(states, slrow(t)), -49:0)
    slide(states, 1, 1000)
    @test (@allocated slide(states, 1001, 1000)) == 0
end

@testset "every built-in summarizer declares its input columns" begin
    # The window transforms keep every column for a summarizer left on the
    # `nothing` default, so a built-in missing a method would silently lose
    # the projection. `Termed` is unwrapped before any transform asks.
    fallback = which(CausalFrames.inputcolumns, Tuple{Summarizer})
    builtins = [
        getfield(CausalFrames, n) for n in names(CausalFrames; all = true)
        if isdefined(CausalFrames, n) &&
            (T = getfield(CausalFrames, n); T isa Type) &&
            T <: Summarizer && !isabstracttype(T) &&
            T !== CausalFrames.Termed
    ]
    @test length(builtins) >= 30
    @test isempty([
        T for T in builtins
              if which(CausalFrames.inputcolumns, Tuple{T}) === fallback
    ])

    @test CausalFrames.inputcolumns(Sum(:x)) == (:x,)
    @test CausalFrames.inputcolumns(Count()) == ()
    @test CausalFrames.inputcolumns(Mean(:x)) == ()
    @test CausalFrames.inputcolumns(DotProduct(:y, :x)) == (:y, :x)
    @test CausalFrames.storedcolumns(
        CausalFrames.prototypes(
            CausalFrames.tosummarizers([Mean(:x), Covariance(:y, :z)]),
            Symbol[])[1],
        [:k]) == (:time, :k, :x, :y, :z)
    @test CausalFrames.storedcolumns((Sum(:x), Opaque(Sum(:y))), Symbol[]) ===
          nothing
end

@testset "writejls and readjls" begin
    dir = mktempdir()
    ctx = Context(0, 100)
    # Columns neither CSV nor parquet can carry (vectors and NamedTuples), over
    # two chunks, built fresh per run since consumers own their chunks.
    p = CausalPipeline(
        ctx -> [
            DataFrame(time = [1, 3], x = [1.5, 2.5], v = [[1, 2], [3]],
                nt = [(a = 1, b = "x"), (a = 2, b = "y")]),
            DataFrame(time = [5, 7], x = [3.5, 4.5], v = [Int[], [4, 5, 6]],
                nt = [(a = 3, b = "z"), (a = 4, b = "w")]),
        ],
    )
    want = DataFrame(load(ctx, p))

    @testset "round trip" begin
        out = joinpath(dir, "out.jls")
        # pass-through: the frame is unchanged
        @test DataFrame(load(ctx, p |> writejls(out))) == want
        back = DataFrame(load(ctx, readjls(out)))
        @test back == want
        @test eltype(back.v) == Vector{Int}
        @test eltype(back.nt) == eltype(want.nt)
        # one chunk per record
        @test length(collect(stream(ctx, readjls(out)))) == 2

        # uncurried form, scan, and queue = 0 all write the same file
        out2 = joinpath(dir, "out2.jls")
        scan(ctx, writejls(p, out2))
        @test read(out2) == read(out)
        rendez = joinpath(dir, "rendez.jls")
        scan(ctx, p |> writejls(rendez; queue = 0))
        @test read(rendez) == read(out)

        # re-running truncates rather than appending
        scan(ctx, p |> writejls(out))
        @test read(out) == read(out2)
    end

    @testset "window clipping and time conversion" begin
        out = joinpath(dir, "clip.jls")
        scan(ctx, p |> writejls(out))
        df = DataFrame(load(Context(2, 6), readjls(out)))
        @test df.time == [3, 5]
        @test df.x == [2.5, 3.5]
        # the time column takes the context's time type
        df = DataFrame(load(Context(0.0, 100.0), readjls(out)))
        @test eltype(df.time) == Float64
        @test df.time == [1.0, 3.0, 5.0, 7.0]

        # closed keeps the rows at stop, here a record's first row
        @test DataFrame(load(Context(2, 5), readjls(out))).time == [3]
        df = DataFrame(load(Context(2, 5), readjls(out; closed = true)))
        @test df.time == [3, 5]
        @test df.x == [2.5, 3.5]
        @test DataFrame(load(Context(5, 5), readjls(out; closed = true))).time == [5]
        @test DataFrame(load(Context(0, 7), readjls(out; closed = true))).time ==
              [1, 3, 5, 7]

        ticks = joinpath(dir, "ticks.jls")
        dctx = Context(DateTime(2026, 1, 1), DateTime(2026, 1, 1, 1))
        scan(dctx, clock(Minute(10); batchsize = 2) |> writejls(ticks))
        @test DataFrame(load(dctx, readjls(ticks))) ==
              DataFrame(load(dctx, clock(Minute(10))))
    end

    @testset "an empty stream leaves a header-only file" begin
        none = joinpath(dir, "none.jls")
        scan(ctx, emptyframe() |> writejls(none))
        @test isfile(none) && filesize(none) > 0
        df = DataFrame(load(ctx, readjls(none)))
        @test nrow(df) == 0
        @test names(df) == ["time"]
    end

    @testset "ownership against downstream index mutation" begin
        # the writer serializes its chunk on another task while asofjoin's
        # leftprefix renames the downstream chunk's columns in place
        q = CausalPipeline(ctx -> [DataFrame(time = [1, 2], a = [1, 2])])
        mid = joinpath(dir, "mid.jls")
        frame = load(ctx,
            q |> writejls(mid) |> asofjoin(q; leftprefix = "l", rightprefix = "r"))
        @test names(frame) == ["time", "l_a", "r_a"]
        @test names(DataFrame(load(ctx, readjls(mid)))) == ["time", "a"]
    end

    @testset "an early stop closes the file" begin
        # issue #167: `head` abandons its input, which reaches the reader
        # directly, through a transform and through a shared run
        out = joinpath(dir, "early.jls")
        src = CausalPipeline(_ -> [DataFrame(time = (10i-9):(10i), x = 1:10)
                                   for i in 1:10])
        ctx = Context(1, 101)
        scan(ctx, src |> writejls(out))
        r = readjls(out)
        for (q, n) in ((r |> head(5), 5), (r |> filterrows(_ -> true) |> head(15), 15),
            (r |> head(0), 0))
            @test nrow(load(ctx, q)) == n
            checkclosed(out)
        end
        # a second reader of the shared run still reads everything
        both = merge(r |> head(5), r |> filterrows(_ -> true)) |> sharing(true)
        @test nrow(load(ctx, both)) == 105
        checkclosed(out)
        # run directly, through operators that hold their inputs themselves
        r2 = readjls(cp(out, joinpath(dir, "early2.jls")))
        renamed = r2 |> addcolumns(row -> (; y = row.x)) |> selectcolumns(:time, :y)
        for (q, n) in (
            (r |> head(30) |> head(5), 5),
            (concatenate(r, r2) |> head(5), 5),
            (merge(r, r2; batchsize = 1) |> head(5), 5),
            # one input, still held in the operator's state
            (concatenate(r) |> head(5), 5),
            (merge(r; batchsize = 1) |> head(5), 5),
            (warmup(r, 0, identity) |> head(5), 5),
            (asofjoin(r, renamed; tolerance = 5) |> head(5), 5),
            (addrollingcolumns(r, (w = 2,), Sum(:x); from = r2) |> head(5), 5),
            (intervalize(r, r2, Count()) |> head(5), 5),
            (r |> writejls(joinpath(dir, "cut.jls")) |> head(5), 5),
            # the left side ends first, leaving the right undrained
            (asofjoin(readtable(DataFrame(time = 1:2)), renamed; tolerance = 5), 2),
        )
            @test nrow(load(ctx, q)) == n
            checkclosed(out)
            checkclosed(joinpath(dir, "early2.jls"))
        end
        # and a stream drained to the end has closed it too
        @test sum(nrow, stream(ctx, r)) == 100
        checkclosed(out)
    end

    @testset "errors" begin
        @test_throws ArgumentError writejls(joinpath(dir, "x.jls"); queue = -1)

        # chunk columns may not change mid-stream
        shifty = CausalPipeline(
            ctx -> [DataFrame(time = [1], a = [1]), DataFrame(time = [2], b = [2])])
        @test_throws ArgumentError scan(ctx, shifty |> writejls(joinpath(dir, "s.jls")))
        # a failed run releases the writer and its file
        checkclosed(joinpath(dir, "s.jls"))
        failed = joinpath(dir, "failed.jls")
        checkreleased(failingsource() |> writejls(failed), failed)

        # a writer failure propagates to the consumer
        bad = joinpath(dir, "nosuchdir", "out.jls")
        @test_throws Exception scan(ctx, p |> writejls(bad))

        # files writejls did not write: empty, text, another value, a future
        # format version
        empty = joinpath(dir, "empty.jls")
        touch(empty)
        @test_throws ArgumentError load(ctx, readjls(empty))
        text = joinpath(dir, "text.jls")
        write(text, "time,x\n1,2\n")
        @test_throws ArgumentError load(ctx, readjls(text))
        other = joinpath(dir, "other.jls")
        serialize(other, 42)
        @test_throws ArgumentError load(ctx, readjls(other))
        future = joinpath(dir, "future.jls")
        open(io -> serialize(io, (format = :CausalFramesJLS, version = 99)),
            future, "w")
        @test_throws ArgumentError load(ctx, readjls(future))

        # a record that is not a chunk
        notchunk = joinpath(dir, "notchunk.jls")
        open(notchunk, "w") do io
            serialize(io, CausalFrames.JLSHEADER)
            serialize(io, [1, 2, 3])
        end
        @test_throws ArgumentError load(ctx, readjls(notchunk))

        # records out of time order are caught across the record boundary
        unsorted = joinpath(dir, "unsorted.jls")
        open(unsorted, "w") do io
            serialize(io, CausalFrames.JLSHEADER)
            serialize(io, DataFrame(time = [5, 6], x = [1, 2]))
            serialize(io, DataFrame(time = [3, 4], x = [3, 4]))
        end
        @test_throws ArgumentError load(ctx, readjls(unsorted))
        # ... and the file is closed when they are
        checkclosed(unsorted)
        # as it is for a record that is not a chunk
        checkclosed(notchunk)

        # a truncated last record is reported as such, while the complete
        # records before it stay readable
        full = joinpath(dir, "full.jls")
        scan(ctx, p |> writejls(full))
        torn = joinpath(dir, "torn.jls")
        bytes = read(full)
        write(torn, bytes[1:(end-8)])
        @test_throws ArgumentError load(ctx, readjls(torn))
        @test DataFrame(load(ctx, readjls(torn) |> head(2))).time == [1, 3]
    end
end

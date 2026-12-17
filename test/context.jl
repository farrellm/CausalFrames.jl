@testset "Context" begin
    ctx = Context(1, 10)
    @test ctx.start == 1
    @test ctx.stop == 10
    @test timetype(ctx) == Int
    @test timetype(Context(1, 10.0)) == Float64
    @test timetype(Context(DateTime(2026), DateTime(2027))) == DateTime
    @test_throws ArgumentError Context(10, 1)
    # a NaN bound is unordered against the other
    @test_throws ArgumentError Context(NaN, 1.0)
    @test_throws ArgumentError Context(0.0, NaN)
    # -0.0 is +0.0, as in every stored time
    @test !signbit(Context(-0.0, 1.0).start)
    @test !signbit(Context(-1.0, -0.0).stop)
    @test !signbit(Context{Float32}(-0.0, 0).start)
    # an abstract time column, sorted, is scanned: `-zero(Real)` can't bound
    # a search for its zeros
    @test CausalFrames.timefault(Real[-1, -0.0, 1], true) == CausalFrames.NEGZEROTIME
    @test CausalFrames.timefault(Real[-1, 0, 1, NaN], true) == CausalFrames.NANTIME
    @test CausalFrames.timefault(Real[-1, 0, 1], true) == CausalFrames.CLEANTIMES
end

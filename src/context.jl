"""
    Context(start, stop)

The time window a [`CausalPipeline`](@ref) is evaluated over.

# Arguments
- `start`, `stop`: the window bounds, promoted to a common time type `T`. Any
  ordered type works (`DateTime`, `Int`, `Float64`, …); `start <= stop` is
  required, so neither may be `NaN`. A `-0.0` bound is stored as `0.0`.

Sources clip their output to the half-open interval `[start, stop)`. A loaded
[`CausalFrame`](@ref) may also hold rows at `stop`, since some transforms (such
as [`summarize`](@ref)) emit there.
"""
struct Context{T}
    start::T
    stop::T
    function Context{T}(start, stop) where {T}
        start <= stop ||
            throw(ArgumentError("Context start ($start) must be <= stop ($stop)"))
        # -0.0 as +0.0, as every stored time is (see `timefault`)
        return new{T}(normzero(convert(T, start)), normzero(convert(T, stop)))
    end
end

Context(start::T, stop::T) where {T} = Context{T}(start, stop)
Context(start, stop) = Context(promote(start, stop)...)

"""
    timetype(ctx::Context{T}) -> T

The time type of a context.
"""
timetype(::Context{T}) where {T} = T

# The float-time check every entry point runs (DESIGN.md's "Float times"), one
# barrier and at most one scan: `NANTIME` if `times` holds a NaN, else
# `NEGZEROTIME` if a -0.0, else `CLEANTIMES`. Given `sorted` (non-decreasing
# under `isless`, checked or vouched for) it reads the last value, where sorted
# NaNs trail, and scans only the run the zeros of both signs form, not assuming
# its -0.0s lead: a vouched-for column may be sorted only as numbers. A concrete
# non-float column is never read; an abstract one is scanned.
const CLEANTIMES, NEGZEROTIME, NANTIME = 0, 1, 2
function timefault(times::AbstractVector, sorted::Bool)
    S = nonmissingtype(eltype(times))
    S <: AbstractFloat || !isconcretetype(S) || return CLEANTIMES
    isempty(times) && return CLEANTIMES
    if sorted
        isnanvalue(last(times)) && return NANTIME
        if isconcretetype(S)
            lo = searchsortedfirst(times, -zero(S))
            hi = searchsortedlast(times, zero(S))
            return any(isnegzero, view(times, lo:hi)) ? NEGZEROTIME : CLEANTIMES
        end
    end
    fault = CLEANTIMES
    for x in times
        isnanvalue(x) && return NANTIME
        isnegzero(x) && (fault = NEGZEROTIME)
    end
    return fault
end
@inline isnanvalue(x) = false
@inline isnanvalue(x::AbstractFloat) = isnan(x)
isnegzero(x) = x isa AbstractFloat && iszero(x) && signbit(x)
normzero(x) = x isa AbstractFloat && iszero(x) ? zero(x) : x
# a copy with -0.0 as +0.0, so a caller's vector is never written; not `map`,
# which would narrow a `Union{Missing,Float64}` column holding no `missing`
normzeros(times::AbstractVector) = replace!(normzero, collect(times))

# Checked times in the context's time type. A narrowing conversion may round a
# tiny negative time to -0.0 (`Float32(-1e-60)`), after `timefault` has looked,
# so a float column that changed type, which is fresh, is rewritten again.
storetimes(::Type{T}, times::AbstractVector) where {T} =
    roundedzeros!(convert(Vector{T}, times), eltype(times))
roundedzeros!(out::Vector{T}, ::Type{S}) where {T,S} =
    T <: AbstractFloat && !(nonmissingtype(S) <: Union{T,Integer}) ?
    replace!(normzero, out) : out

# Eager checks of an integer argument; `what` names the operator and argument.
checkpositive(n::Integer, what::String) =
    n > 0 || throw(ArgumentError("$what must be positive, got $n"))
checknonnegative(n::Integer, what::String) =
    n >= 0 || throw(ArgumentError("$what must be non-negative, got $n"))

# The context an operator reads its input over when it must see `amount` before
# `start`: the rows a `tolerance` may still match, or a look-back's worth.
# Non-negativity is probed by subtracting rather than by comparing with zero,
# so an amount with no zero of its own (a `Period`, say) works; `what` names
# the operator and argument in the error. `nothing` widens nothing.
widenstart(ctx::Context, ::Nothing, what::String) = ctx
function widenstart(ctx::Context, amount, what::String)
    start = ctx.start - amount
    start <= ctx.start ||
        throw(ArgumentError("$what must be non-negative, got $amount"))
    return Context(start, ctx.stop)
end

# Its mirror, for the acausal operators reading `amount` past `stop`.
widenstop(ctx::Context, ::Nothing, what::String) = ctx
function widenstop(ctx::Context, amount, what::String)
    stop = ctx.stop + amount
    stop >= ctx.stop ||
        throw(ArgumentError("$what must be non-negative, got $amount"))
    return Context(ctx.start, stop)
end

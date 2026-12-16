"""
    Context(start, stop)

The time window a [`CausalPipeline`](@ref) is evaluated over.

# Arguments
- `start`, `stop`: the window bounds, promoted to a common time type `T`. Any
  ordered type works (`DateTime`, `Int`, `Float64`, …); `start <= stop` is
  required.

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
        return new{T}(start, stop)
    end
end

Context(start::T, stop::T) where {T} = Context{T}(start, stop)
Context(start, stop) = Context(promote(start, stop)...)

"""
    timetype(ctx::Context{T}) -> T

The time type of a context.
"""
timetype(::Context{T}) where {T} = T

# A float time is never NaN where the package stores one (DESIGN.md's
# "Float times"): `isless` orders NaN after every number, so a sorted check
# passes a trailing NaN that every `<`/`>=` downstream then mishandles. The
# sources, `settime` and the `CausalFrame` constructor refuse it with
# `hasnan`, given whether `times` is non-decreasing under `isless` (checked,
# or vouched for). Sorted NaNs trail, so a sorted concrete float column needs
# one look at its last value; a concrete non-float column none, which the
# type decides at compile time.
function hasnan(times::AbstractVector, sorted::Bool)
    S = nonmissingtype(eltype(times))
    S <: AbstractFloat || !isconcretetype(S) || return false
    isempty(times) && return false
    sorted && return isnantime(last(times))
    return any(isnantime, times)
end
isnantime(x) = x isa AbstractFloat && isnan(x)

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

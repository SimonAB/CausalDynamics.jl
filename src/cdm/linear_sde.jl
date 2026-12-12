export LinearSDETransition, linear_sde_transition, compose_transitions, piecewise_linear_sde_transition

"""
    LinearSDETransition

An affine Gaussian transition ``x′ = F x + offset + ε``, with
``ε ∼ N(0, Q)`` and elapsed `duration`. Obtain validated transitions with
[`linear_sde_transition`](@ref); covariance describes fresh interval noise,
not uncertainty in the initial state.
"""
struct LinearSDETransition{T<:AbstractFloat}
    F::Matrix{T}
    offset::Vector{T}
    Q::Matrix{T}
    duration::T
end

"""
    linear_sde_transition(A, L, h; B=nothing, u=nothing)

Return the exact finite-interval transition of
``dx = (A x + B u) dt + L dW`` for constant `u` over non-negative duration
`h`. Computation preserves `Float32` and `Float64`; integers promote to
`Float64` and `Float16` to `Float32`. Other floating types are unsupported
by the standard-library matrix exponential and are refused. `A` is square, `L` has one row per state, and `B` has one column per
entry of the vector `u`. Omit both `B` and `u` for zero input.

Block matrix exponentials integrate the affine drift and diffusion without
inverting `A`, including singular drift matrices. A scaled Van Loan block
exponential followed by transition doubling avoids the growing inverse-drift
exponential on long stable intervals. This is exact discretisation up to
floating-point round-off, rather than numerical time stepping.

See Van Loan (1978), *Computing Integrals Involving the Matrix Exponential*,
[doi:10.1109/TAC.1978.1101743](https://doi.org/10.1109/TAC.1978.1101743).

# Example
```julia
tr = linear_sde_transition(reshape([-1.0], 1, 1),
                          reshape([0.2], 1, 1), 1.0)
mean_at_one = tr.F * [1.0] + tr.offset
```
"""
function linear_sde_transition(A::AbstractMatrix{<:Real}, L::AbstractMatrix{<:Real},
                               h::Real; B=nothing, u=nothing)
    n = size(A, 1)
    n > 0 && size(A, 2) == n || throw(DimensionMismatch("A must be non-empty and square"))
    size(L, 1) == n || throw(DimensionMismatch("L must have one row per state"))
    isfinite(h) && h >= 0 || throw(ArgumentError("duration must be finite and non-negative"))
    (B === nothing) == (u === nothing) || throw(ArgumentError("supply both B and u, or neither"))
    if B !== nothing
        B isa AbstractMatrix{<:Real} && u isa AbstractVector{<:Real} ||
            throw(ArgumentError("B must be a real matrix and u a real vector"))
        size(B) == (n, length(u)) || throw(DimensionMismatch("B and u dimensions do not match the state"))
    end
    T = promote_type(Float32, float(promote_type(eltype(A), eltype(L), typeof(h),
                          B === nothing ? eltype(A) : eltype(B),
                          u === nothing ? eltype(A) : eltype(u))))
    T in (Float32, Float64) || throw(ArgumentError("matrix exponentiation supports Float32 and Float64 coefficients; convert explicitly"))
    a, l, duration = Matrix{T}(A), Matrix{T}(L), T(h)
    all(isfinite, a) && all(isfinite, l) || throw(ArgumentError("coefficients must be finite"))
    b = zeros(T, n)
    if B !== nothing
        all(isfinite, B) && all(isfinite, u) || throw(ArgumentError("input coefficients must be finite"))
        b = Matrix{T}(B) * Vector{T}(u)
        all(isfinite, b) || throw(ArgumentError("input drift overflowed"))
    end
    duration == 0 && return LinearSDETransition(Matrix{T}(I, n, n), b .* zero(T), zeros(T, n, n), duration)
    # Keep ||A*δ||₁ <= 1/2 before forming the inverse-drift block.
    # Compute scale in log space to avoid overflow in ||A||*duration.
    anorm = opnorm(a, 1)
    isfinite(anorm) || throw(ArgumentError("drift norm overflowed"))
    scale = iszero(anorm) ? 0 : max(0, ceil(Int, log2(anorm) + log2(duration) + 1))
    δ = ldexp(duration, -scale)
    block = zeros(T, 2n + 1, 2n + 1)
    block[1:n, 1:n] = a
    block[1:n, n+1:2n] = l * transpose(l)
    block[n+1:2n, n+1:2n] = -transpose(a)
    block[1:n, end] = b
    block .*= δ
    all(isfinite, block) || throw(ArgumentError("scaled generator overflowed"))
    E = exp(block)
    F = E[1:n, 1:n]
    offset = E[1:n, end]
    Q = E[1:n, n+1:2n] * transpose(F)
    Q = (Q + transpose(Q)) / T(2)
    for _ in 1:scale
        offset = F * offset + offset
        Q = F * Q * transpose(F) + Q
        Q = (Q + transpose(Q)) / T(2)
        F = F * F
    end
    all(isfinite, F) && all(isfinite, offset) && all(isfinite, Q) ||
        throw(ArgumentError("transition overflowed; use a shorter interval or rescale coefficients"))
    return LinearSDETransition(F, offset, Q, duration)
end

"""
    compose_transitions(first::LinearSDETransition, second::LinearSDETransition)

Return the transition applying `first` followed by `second`, assuming their
interval noises are independent. Affine offsets and covariances propagate
through the second transition's state matrix.
"""
function compose_transitions(first::LinearSDETransition, second::LinearSDETransition)
    size(first.F) == size(second.F) || throw(DimensionMismatch("transition state dimensions must match"))
    T = promote_type(eltype(first.F), eltype(second.F))
    F = Matrix{T}(second.F * first.F)
    offset = Vector{T}(second.F * first.offset + second.offset)
    Q = Matrix{T}(second.F * first.Q * transpose(second.F) + second.Q)
    Q = (Q + transpose(Q)) / T(2)
    duration = T(first.duration) + T(second.duration)
    all(isfinite, F) && all(isfinite, offset) && all(isfinite, Q) && isfinite(duration) ||
        throw(ArgumentError("composed transition overflowed"))
    return LinearSDETransition(F, offset, Q, duration)
end

"""
    piecewise_linear_sde_transition(A, L, durations, inputs; B)

Return the transition over successive constant-input intervals. `durations`
and `inputs` contain equally many entries; each input is a vector compatible
with `B`. An empty sequence returns the identity transition after validating
`A`, `L` and `B`. Inputs change at interval boundaries, with no state reset.
"""
function piecewise_linear_sde_transition(A::AbstractMatrix{<:Real}, L::AbstractMatrix{<:Real},
                                         durations::AbstractVector{<:Real},
                                         inputs::AbstractVector; B::AbstractMatrix{<:Real})
    length(durations) == length(inputs) || throw(DimensionMismatch("durations and inputs must have equal length"))
    result = linear_sde_transition(A, L, zero(eltype(durations)); B, u=zeros(eltype(B), size(B, 2)))
    for (h, u) in zip(durations, inputs)
        result = compose_transitions(result, linear_sde_transition(A, L, h; B, u))
    end
    return result
end

"""
    linear_sde_transition(names, A, L, h, intervention::Union{DoPin,DoInitialCondition})

Reset the named coordinate at the start of the interval. With [`DoPin`](@ref),
also suppress its drift and diffusion for the duration. With
[`DoInitialCondition`](@ref), resume all mechanisms immediately. Both retain
outgoing influences. Compose with an untreated transition to release a pin.
At zero duration either intervention performs the reset alone.
"""
function linear_sde_transition(names::AbstractVector{Symbol}, A::AbstractMatrix{<:Real},
                               L::AbstractMatrix{<:Real}, h::Real,
                               intervention::Union{DoPin,DoInitialCondition})
    Base.require_one_based_indexing(names)
    length(names) == size(A, 1) || throw(DimensionMismatch("supply one name per state"))
    allunique(names) || throw(ArgumentError("coordinate names must be distinct"))
    i = findfirst(==(intervention.variable), names)
    isnothing(i) && throw(ArgumentError("unknown coordinate $(intervention.variable)"))
    isfinite(intervention.value) || throw(ArgumentError("reset value must be finite"))
    # Project onto the intervention at entry, including any incoming uncertainty.
    reset = linear_sde_transition(A, L, 0.0)
    reset.F[i, :] .= 0
    reset.offset[i] = intervention.value
    if intervention isa DoPin
        A, L = Matrix(A), Matrix(L)
        A[i, :] .= 0
        L[i, :] .= 0
    end
    law = compose_transitions(reset, linear_sde_transition(A, L, h))
    if intervention isa DoPin
        # Preserve the deterministic constraint exactly despite exponential round-off.
        law.F[i, :] .= 0
        law.offset[i] = intervention.value
        law.Q[i, :] .= 0
        law.Q[:, i] .= 0
    end
    return law
end

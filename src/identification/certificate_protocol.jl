"""Uniform trait and auditing protocol for causal certificates."""

const _PCH_LEVEL_ORDER = Dict{Symbol, Int}(
    :L1 => 1,
    :L2 => 2,
    :L3 => 3,
)

"""
    AbstractCausalCertificate

Abstract supertype for auditable causal certificates across the structural,
dynamical, and observable strata.

Conforming subtypes implement:

- [`is_certified`](@ref): whether the certificate's claim/criterion passed
- [`pch_level`](@ref): Pearl Causal Hierarchy rung (`:L1`, `:L2`, or `:L3`)
- [`stratum_role`](@ref): CDCS stratum (`:structural`, `:dynamical`, `:structural_observable`)
- [`certificate_status`](@ref): machine-readable status `Symbol`
- [`certificate_assumptions`](@ref): declared assumptions as `Vector{String}`

See [`audit_certificate_chain`](@ref) to aggregate a sequence of certificates.
"""
abstract type AbstractCausalCertificate end

"""
    is_certified(c::AbstractCausalCertificate) -> Bool

Return `true` when the certificate `c` passes its structural, missingness,
selection, representation, or constraint admissibility check.
"""
is_certified(c::AbstractCausalCertificate)::Bool =
    error("is_certified not implemented for $(typeof(c))")

"""
    pch_level(c::AbstractCausalCertificate) -> Symbol

Return the Pearl Causal Hierarchy rung of `c`: `:L1` (observational/associational),
`:L2` (interventional ``do(\\cdot)`` / selection / missingness identification), or
`:L3` (cross-world counterfactual, e.g. natural mediation).
"""
pch_level(c::AbstractCausalCertificate)::Symbol =
    error("pch_level not implemented for $(typeof(c))")

"""
    stratum_role(c::AbstractCausalCertificate) -> Symbol

Return the CDCS stratum role of `c`, such as `:structural`, `:dynamical`, or
`:structural_observable`.
"""
stratum_role(c::AbstractCausalCertificate)::Symbol =
    error("stratum_role not implemented for $(typeof(c))")

"""
    certificate_status(c::AbstractCausalCertificate) -> Symbol

Return the machine-readable status `Symbol` recorded by `c`.
"""
certificate_status(c::AbstractCausalCertificate)::Symbol =
    error("certificate_status not implemented for $(typeof(c))")

"""
    certificate_assumptions(c::AbstractCausalCertificate) -> Vector{String}

Return the assumptions recorded by `c` as a vector of strings.
"""
certificate_assumptions(c::AbstractCausalCertificate)::Vector{String} =
    error("certificate_assumptions not implemented for $(typeof(c))")

"""
    audit_certificate_chain(certs::AbstractVector{<:AbstractCausalCertificate})
    audit_certificate_chain(certs::AbstractCausalCertificate...)

Audit an ordered chain of [`AbstractCausalCertificate`](@ref) objects and return a
`NamedTuple` summarising:

- `all_certified::Bool`: `true` when `certs` is non-empty and every element satisfies `is_certified`
- `highest_pch::Symbol`: highest Pearl Causal Hierarchy rung (`:L1`, `:L2`, `:L3`, or `:none` when empty)
- `strata::Vector{Symbol}`: `stratum_role(c)` for each certificate in `certs`
- `statuses::Vector{Symbol}`: `certificate_status(c)` for each certificate in `certs`
- `failing::Vector{Int}`: 1-based indices in `certs` where `!is_certified(c)`
- `assumptions::Vector{String}`: deduplicated assumptions accumulated across `certs` in encounter order
"""
function audit_certificate_chain(certs::AbstractVector{<:AbstractCausalCertificate})
    if isempty(certs)
        return (
            all_certified = false,
            highest_pch = :none,
            strata = Symbol[],
            statuses = Symbol[],
            failing = Int[],
            assumptions = String[],
        )
    end

    strata = Symbol[]
    statuses = Symbol[]
    failing = Int[]
    assumptions = String[]
    seen_assumptions = Set{String}()

    best_pch = :L1
    best_rank = 0

    for (idx, cert) in enumerate(certs)
        ok = Bool(is_certified(cert))
        lvl = pch_level(cert)::Symbol
        rank = get(_PCH_LEVEL_ORDER, lvl, 0)
        rank > 0 || throw(ArgumentError(
            "pch_level($(typeof(cert))) returned :$lvl; expected :L1, :L2, or :L3",
        ))
        if rank > best_rank
            best_rank = rank
            best_pch = lvl
        end

        push!(strata, stratum_role(cert)::Symbol)
        push!(statuses, certificate_status(cert)::Symbol)
        ok || push!(failing, idx)

        for a in certificate_assumptions(cert)
            s = String(a)
            if !(s in seen_assumptions)
                push!(seen_assumptions, s)
                push!(assumptions, s)
            end
        end
    end

    return (
        all_certified = isempty(failing),
        highest_pch = best_pch,
        strata = strata,
        statuses = statuses,
        failing = failing,
        assumptions = assumptions,
    )
end

audit_certificate_chain(certs::AbstractCausalCertificate...) =
    audit_certificate_chain(AbstractCausalCertificate[certs...])

export AbstractCausalCertificate
export is_certified, pch_level, stratum_role, certificate_status, certificate_assumptions
export audit_certificate_chain

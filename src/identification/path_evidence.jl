"""
    PathObligation(key; state=:unresolved, justification="", source="", scope=(;))

Evidence for a particular hypothesis. Use `:established` for discharged claims,
`:assumed` for explicit premises, `:unresolved` for missing evidence, and
`:contradicted` when evidence rules out the hypothesis. The justification
states why the evidence applies and the source identifies its provenance.
Match the scope of the obligation in the applicable rule or transformation.
"""
struct PathObligation
    key::Symbol
    state::Symbol
    justification::String
    source::String
    scope::NamedTuple

    function PathObligation(key::Symbol; state::Symbol = :unresolved,
                            justification::AbstractString = "", source::AbstractString = "",
                            scope::NamedTuple = (;))
        state in (:established, :assumed, :unresolved, :contradicted) ||
            throw(ArgumentError("Unknown evidence state $state"))
        if state !== :unresolved && (isempty(strip(justification)) || isempty(strip(source)))
            throw(ArgumentError("Evidence for $key requires a justification and source"))
        end
        return new(key, state, justification, source, scope)
    end
end

"""
    PathCertificate(claim; context=(;), obligations=[], checked=true, evidence=nothing)

An auditable path-level claim. `is_certified` requires a passed check and
established evidence for every recorded obligation. A passed check with
outstanding obligations has status `:conditional`.
"""
struct PathCertificate{C<:NamedTuple,E} <: AbstractCausalCertificate
    claim::Symbol
    context::C
    obligations::Tuple{Vararg{PathObligation}}
    checked::Bool
    evidence::E
end

function PathCertificate(claim::Symbol; context::NamedTuple = (;),
                         obligations = (), checked::Bool = true, evidence = nothing)
    return PathCertificate(claim, context, Tuple(obligations), checked, evidence)
end

function certificate_status(c::PathCertificate)
    any(o -> o.state === :contradicted, c.obligations) && return :contradicted
    c.checked || return :unverified
    return all(o -> o.state === :established, c.obligations) ? :certified : :conditional
end

is_certified(c::PathCertificate) = certificate_status(c) === :certified
pch_level(c::PathCertificate) = c.claim === :separation ? :L1 : :L2
stratum_role(c::PathCertificate) = c.claim === :separation ? :structural : :dynamical
certificate_assumptions(c::PathCertificate) = String[
    "$(o.key) ($(o.state)): $(o.justification)" for o in c.obligations
    if o.state !== :established
]

export PathObligation, PathCertificate

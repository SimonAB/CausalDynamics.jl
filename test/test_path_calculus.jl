using Test
using Graphs
using CausalDynamics

function _path_fixture(edges, names; bidirected = (), kwargs...)
    g = DiGraph(length(names))
    for edge in edges
        add_edge!(g, edge...)
    end
    return CausalDynamics.PathGraph(g, bidirected, names; kwargs...)
end

function _fixture_evidence(obligations; state = :established)
    return [PathObligation(o.key; state, scope = o.scope,
                           justification = "By the stipulated fixture law", source = "Test law")
            for o in obligations]
end

@testset "Path do-calculus and proof replay" begin
    independent = _path_fixture([], [:X, :Y, :Z])
    directed = _path_fixture([(1,2)], [:X, :Y, :Z])
    feedback = _path_fixture([(1,2),(2,1)], [:X, :Y, :Z])
    q = PathEffectQuery(outcome = :Y, intervention = :X)
    @test check_do_rule(independent, q, 1).passed
    @test !check_do_rule(directed, q, 1).passed
    @test check_do_rule(directed, q, 2).passed
    @test !check_do_rule(feedback, q, 2).passed
    @test check_do_rule(independent, q, 3).passed
    @test !check_do_rule(directed, q, 3).passed

    direct = derive_do_formula(directed, q)
    @test direct.formula isa PathKernel
    @test only(direct.steps).rule === :exchange_action
    @test direct.formula.bindings == (:X,)
    @test direct.identification_status === :not_identified_by_procedure
    @test !is_certified(direct.certificate)
    direct_evidence = _fixture_evidence(direct.certificate.obligations)
    @test is_certified(replay_derivation(directed, direct; obligations = direct_evidence))
    @test certificate_status(replay_derivation(feedback, direct)) === :unverified
    denied = _fixture_evidence([first(direct.certificate.obligations)]; state = :contradicted)
    @test certificate_status(replay_derivation(directed, direct; obligations = denied)) === :contradicted
    @test derive_do_formula(directed, q; max_depth = 0).reason === :depth_limit
    @test derive_do_formula(directed, q; max_states = 1).reason === :state_limit

    prescribed = PathEffectQuery(outcome = :Y, intervention = :X, value = :singular_constant_path)
    fixed_check = check_do_rule(directed, prescribed, 2)
    scope = only(filter(o -> o.key === :rule2_target_scope, fixed_check.certificate.obligations))
    @test scope.state === :unresolved
    fixed_evidence = _fixture_evidence(filter(o -> o.key !== :rule2_target_scope,
                                             fixed_check.certificate.obligations))
    @test derive_do_formula(directed, prescribed; obligations = fixed_evidence).identification_status ===
        :not_identified_by_procedure

    confounding = _path_fixture([(1,2),(1,3),(2,3)], [:Z,:X,:Y])
    @test !check_do_rule(confounding, q, 2).passed
    adjusted = derive_do_formula(confounding, q)
    @test adjusted.formula isa PathIntegral
    @test adjusted.formula.variables == (:Z,)
    @test adjusted.formula.integrand.given == (:X,:Z)
    @test isempty(adjusted.formula.measure.actions)
    @test length(adjusted.steps) == 3
    @test certificate_status(replay_derivation(confounding, adjusted)) === :conditional

    evidence = _fixture_evidence(adjusted.certificate.obligations)
    @test derive_do_formula(confounding, q; obligations = evidence).identification_status === :identified
    swapped = filter(o -> o.key !== :rule2_reverse_ac, evidence)
    @test certificate_status(replay_derivation(confounding, adjusted; obligations = swapped)) === :conditional
    source = only(filter(o -> o.key === :rule2_forward_ac, evidence))
    singular = _fixture_evidence([source]; state = :contradicted)
    @test certificate_status(replay_derivation(confounding, adjusted; obligations = singular)) === :contradicted
    @test isempty(last(adjusted.steps).check.separation.walk)
    push!(last(adjusted.steps).check.separation.walk, 2)
    @test certificate_status(replay_derivation(confounding, adjusted)) === :unverified

    scoped = PathEffectQuery(outcome = :Y, intervention = :X, interval = (0,1))
    @test derive_do_formula(directed, scoped).identification_status === :unsupported_model_class
    nodes = [TemporalNodeSpec(v; temporal_support = IntervalSupport(0.0,1.0))
             for v in [:X,:Y]]
    split = _path_fixture([(1,2)], [:X,:Y]; kind = :split, nodes)
    @test check_do_rule(split, scoped, 2).theorem == "Boeken and Mooij (2026), Theorem 15"
    @test :assumption_1 in [o.key for o in check_do_rule(split, scoped, 2).certificate.obligations]
    wrong = PathEffectQuery(outcome = :Y, intervention = :X, interval = (0,2))
    @test derive_do_formula(split, wrong).reason === :unaligned_intervention_interval
    sampled = _path_fixture([(1,2)], [:X,:Y]; kind = :sampled)
    @test derive_do_formula(sampled, q).identification_status === :unsupported_model_class
end

@testset "Canonical path arguments preserve scope and kernel order" begin
    domain = (interval=(0.0,1.0),target=(:X,))
    a = PathKernel(:Y,(:Z,:X,:Z),(),:X,domain)
    b = PathKernel(:Y,(:X,:Z),(),:X,domain)
    z = PathKernel(:Z,(),(),(),domain)
    @test a == b
    @test PathProduct((a,PathProduct((b,z)))).factors == (a,b,z)
    @test PathIntegral(:Z,a,z).measure.domain == domain
    @test_throws ArgumentError PathIntegral(:X,a,z)
    @test_throws ArgumentError PathMarginalisation(:X,z)
    @test_throws ArgumentError PathKernel(:Y,:Y,(),(),domain)
end

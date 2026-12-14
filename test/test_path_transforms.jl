module PathTransformTests
using CausalDynamics, Test, Random
import CausalDynamics: path_graph, PathGraph
import Graphs

@testset "Path transformations, identity and shared noise" begin
    m = dscm_example(; horizon=2)
    g = path_graph(m)
    @test g.labels == [:P,:I,:M,:N]
    @test g.bidirected == [(1,4)]
    @test g.fingerprint == path_graph(dscm_example(; horizon=2)).fingerprint
    @test g.fingerprint != path_graph(DynamicSCM(m; semantics_id="v2")).fingerprint
    decay(a) = DynamicSCM([PathMechanism(:X;parents=[:X],drift=(t,h,p)->-a*h(:X))], (0,1))
    @test path_graph(decay(0.1)).fingerprint != path_graph(decay(0.2)).fingerprint
    f = g.fingerprint
    Graphs.add_edge!(g.directed,4,2)
    @test f != g.fingerprint
    @test_throws ArgumentError PathGraph(g.directed, [(1,1)], g.labels)
    @test_throws ArgumentError PathGraph(g.directed, [], fill(:X,4))
    v = time_split(m,[0,0.5,2])
    @test collapse(v) === m
    split = path_graph(v)
    @test split.labels == [:P_1,:I_1,:M_1,:N_1,:P_2,:I_2,:M_2,:N_2]
    @test split.bidirected == [(1,4),(5,8)]
    @test split.nodes[5].temporal_support == IntervalSupport(0.5,2.0)
    @test Graphs.has_edge(split.directed,2,5) && !Graphs.has_edge(split.directed,5,2)
    sampled = subsample(m,[0,0.5,2])
    @test !Graphs.is_cyclic(path_graph(sampled).directed)
    @test_throws ArgumentError collapse(sampled)
    for grid in ([0,0,2],[0,1],[0,NaN,2],[-1,2],[0,2,1])
        @test_throws ArgumentError time_split(m,grid)
    end
    @test_throws ArgumentError subsample(m,Float64[])
    @test_throws ArgumentError subsample(m,[0,3])
    replay = dscm_replay(m; dt=0.05, rng=MersenneTwister(12))
    replay.candidates[:exposure] = [DSCMCandidate(0.5,0.1,0.4),DSCMCandidate(2.0,0.1,0.6)]
    run(x; kwargs...) = solve_dscm(x; dt=0.05, replay, kwargs...)
    s = run(m)
    parts = run(v)
    @test last(parts.pieces[1].t) < 0.5
    @test parts.pieces[2].values[4,1] == 1
    @test parts.pieces[2].left[4,1] == 0
    @test last(parts.pieces[2].values[4,:]) == 2
    @test collapse(parts).values ≈ s.values
    @test collapse(parts).left ≈ s.left
    @test collapse(parts).replay === replay
    invalid = deepcopy(parts)
    invalid.pieces[2].left[1,1] = 1
    @test_throws ArgumentError collapse(invalid)
    inserted = collapse(time_split(s,[0,0.323,1.731,2]))
    @test subsample(inserted,s.t).values ≈ s.values
    @test run(sampled).values == subsample(s,[0,0.5,2]).values
    @test run(sampled).values[4,:] == [0,1,2]
    r = marginalise(m,:M)
    @test certificate_status(path_certificate(r)) == :conditional
    @test run(r).values == s.values[[1,2,4],:]
    @test run(marginalise(r,:N)).values == run(marginalise(marginalise(m,:N),:M)).values
    rate = do_intensity(:exposure,0.0)
    @test run(r; interventions=rate).values == run(m; interventions=rate).values[[1,2,4],:]
    @test_throws DSCMSolverError run(r; interventions=do_drift(:I,(t,h,p)->h(:M)))
    intervention = do_pin(:I,0.8)
    @test run(r; interventions=intervention).values == run(m; interventions=intervention).values[[1,2,4],:]
    @test_throws ArgumentError run(r; interventions=do_ic(:M,1))
    @test_throws ArgumentError run(r; interventions=do_path(:P,0; information_set=[:M]))
    @test_throws ArgumentError marginalise(m,:P; solutions=(P=identity,))
    @test_throws ArgumentError marginalise(m,[:M,:M])
    @test_throws ArgumentError marginalise(m,m.names)
    @test_throws ArgumentError marginalise(m,:Z)
end

@testset "Induced memory and deterministic solution operators" begin
    m = DynamicSCM([
        PathMechanism(:X; initial=1, drift=1),
        PathMechanism(:M; parents=[:X], drift=(t,h,p)->h(:X)),
        PathMechanism(:Y; parents=[:M], drift=(t,h,p)->h(:M)),
        PathMechanism(:Z; parents=[:M], drift=(t,h,p)->h(:M)^2)
    ],(0,1))
    reduced = marginalise(m,:M)
    pg = path_graph(reduced)
    @test Graphs.has_edge(pg.directed,1,2) && Graphs.has_edge(pg.directed,1,3)
    @test pg.bidirected == [(2,3)] # conservative latent fork
    @test isempty(path_graph(subsample(m,[0,1])).bidirected)
    exact = marginalise(m,:M; solutions=(M=(t,h,p)->t+t^2/2,), route=:analytic)
    integral = marginalise(m,:M; solutions=(M=(t,h,p)->history_integral(h,(r,s)->r(:X,s),0,t),))
    @test exact.executable.names == [:X,:Y,:Z]
    @test certificate_status(path_certificate(exact)) == :conditional
    @test !is_certified(path_certificate(integral))
    @test solve_dscm(exact).values ≈ solve_dscm(integral).values
    @test solve_dscm(integral; dt=0.001).values[2,end] ≈ 2/3 atol=0.002
    @test solve_dscm(integral; dt=0.001,interventions=do_pin(:X,1)).values[2,end] ≈ 0.5 atol=0.002
    lookahead = marginalise(m,:M; solutions=(M=(t,h,p)->h(:X,t+1),))
    @test_throws DSCMSolverError solve_dscm(lookahead)
    deny = PathObligation(:subsystem_solvability; state=:contradicted,
                          justification="two solutions",source="fixture")
    @test_throws ArgumentError solve_dscm(marginalise(m,:M; obligations=[deny]))
end

@testset "Model query, time alignment and replay" begin
    m = DynamicSCM([PathMechanism(:X;diffusion=(W=1.0,)),
                    PathMechanism(:Y;parents=[:X],drift=(t,h,p)->h(:X))], (0,2))
    q = PathEffectQuery(;outcome=:Y,intervention=:X,interval=(0,1))
    check = check_do_rule(m,q,2)
    @test check.passed && check.input.actions == (:X_1,)
    pg = path_graph(time_split(m,[0,1,2]))
    aug = path_graph(pg,check)
    @test aug.labels[end] == Symbol("do(X_1)")
    @test Graphs.has_edge(aug.directed,5,1)
    @test_throws ArgumentError path_graph(path_graph(m),check)
    surrogate = path_graph(pg,acyclify(pg))
    @test surrogate.kind == :acyclification
    @test !Graphs.is_cyclic(surrogate.directed)
    @test derive_do_formula(surrogate,PathEffectQuery(outcome=:Y_1,intervention=:X_1)).identification_status == :unsupported_model_class
    proof = derive_do_formula(m,q;max_states=32)
    @test proof.formula !== nothing
    @test certificate_status(replay_derivation(m,proof)) == :conditional
    @test !replay_derivation(DynamicSCM(m;semantics_id=:changed),proof).checked
    @test_throws ArgumentError check_do_rule(m,PathEffectQuery(;outcome=:Y,intervention=:X,interval=(1,3)),2)
end
end

using CausalDynamics
using DataFrames
using Graphs
using Random
using StableRNGs
using Test

@testset "Named GraphSCM API" begin
    scm = @scm begin
        R := u
        H := 0.5R + u
        S := 0.7R + 0.4H + u
    end

    @test d_separated(scm, :R, :S) == false
    @test d_separated(scm, :H, :S, :R) == false
    @test d_separated(scm, :R, :H) == false

    adj = backdoor_adjustment_set(scm, :H, :S)
    @test adj isa Set{Symbol}
    @test adj == Set([:R])
    @test is_backdoor_adjustable(scm, :H, :S)
    @test !isempty(find_backdoor_paths(scm, :H, :S))

    @test Do(:H) isa Do
    @test Do(:H => 2.0).value == 2.0
    @test_throws ArgumentError intervene(scm, Do(:H))

    scm_do = intervene(scm, Do(:H => 2.0))
    @test scm_do isa GraphSCM
    @test !Graphs.has_edge(scm_do.graph, variable_index(scm, :R), variable_index(scm, :H))
    vals = simulate_scm(scm_do, Dict(:R => 0.0, :H => 0.0, :S => 0.0))
    @test vals[:H] == 2.0
    @test intervene(scm, :H => 2.0).names == scm_do.names

    scm_multi = intervene(scm, Do(:R => 1.0), :H => 2.0, SetState(:S, 3.0))
    @test !Graphs.has_edge(scm_multi.graph, 1, 2)
    @test !Graphs.has_edge(scm_multi.graph, 1, 3)
    @test !Graphs.has_edge(scm_multi.graph, 2, 3)
    @test simulate_scm(scm_multi, Dict(:R => 0.0, :H => 0.0, :S => 0.0)) ==
          Dict(:R => 1.0, :H => 2.0, :S => 3.0)

    draws = simulate_scm(scm, 25; rng = StableRNG(7))
    @test length(draws) == 25
    @test draws[1] isa Dict{Symbol, Any}
    @test Set(keys(draws[1])) == Set([:R, :H, :S])

    df = rand(scm, 40; rng = StableRNG(11))
    @test df isa DataFrame
    @test nrow(df) == 40
    @test Set(Symbol.(names(df))) == Set([:R, :H, :S])
    @test all(col -> eltype(col) === Float64, eachcol(df))
    @test size(rand(scm, 0; rng = StableRNG(11))) == (0, 3)

    # Exogenous draws (abduced), not observational outcomes.
    U = (R = 0.5, H = 0.75, S = 0.75)
    cf = compute_counterfactual(scm, Do(:H => 2.0), U)
    @test cf.factual[:R] == 0.5
    @test cf.factual[:H] == 1.0
    @test cf.factual[:S] == 1.5
    @test cf.counterfactual[:H] == 2.0
    @test cf.counterfactual[:S] ≈ 1.9
end

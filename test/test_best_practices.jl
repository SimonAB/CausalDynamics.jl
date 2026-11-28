using CausalDynamics
using Graphs
using Test
using DataFrames

# Keep only checks that are not already covered by identification / integration tests.
@testset "Best Practices Compliance" begin
    g = DiGraph(3)
    add_edge!(g, 1, 2)
    add_edge!(g, 1, 3)
    add_edge!(g, 2, 3)

    @testset "Error Messages" begin
        data = DataFrame(Z = randn(10), X = rand([0, 1], 10), Y = randn(10))
        node_names = Dict(1 => :Z, 2 => :X, 3 => :Y)
        @test_throws ErrorException("TMLE.jl must be loaded. Use: using TMLE") estimate_effect(
            g, data, 2, 3; node_names = node_names,
        )

        g_scm = DiGraph(2)
        add_edge!(g_scm, 1, 2)
        equations = Dict(1 => (u) -> u, 2 => (x, u) -> x + u)
        scm = GraphSCM(g_scm, equations, Set([1]))

        intervention = do_intervention(2, 0.0)
        mutilated = apply_intervention(scm, intervention)
        @test mutilated isa GraphSCM
        @test !has_edge(mutilated.graph, 1, 2)

        cf_scm = counterfactual_graph(scm, intervention)
        @test cf_scm isa GraphSCM
        @test !has_edge(cf_scm.graph, 1, 2)

        sym_intervention = do_intervention(:X, 0.0)
        @test_throws ArgumentError apply_intervention(scm, sym_intervention)
        @test_throws ArgumentError counterfactual_graph(scm, sym_intervention)
    end
end

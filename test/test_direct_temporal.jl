using CausalDynamics
using Graphs
using Random
using Test

function assert_direct_temporal_parity(spec::TemporalDAGSpec, query::TemporalEffectQuery, horizon::Int)
    unrolling = unroll_temporal_dag(spec, horizon)
    reference = identify(unrolling, query)
    direct = identify(spec, query; horizon)

    @test direct.graph_hash == reference.graph_hash
    @test direct.semantic_fingerprint == reference.semantic_fingerprint
    @test Set(direct.temporal_nodes) == Set(reference.temporal_nodes)
    @test direct.adjustment == reference.adjustment
    @test direct.identifiable == reference.identifiable
    @test direct.identification_status == reference.identification_status

    expected_nodes = reference.identifiable ? Set(reference.temporal_nodes) : nothing
    @test temporal_backdoor_adjustment_nodes(spec, query; horizon) == expected_nodes
    return direct, reference, unrolling
end

@testset "Direct temporal identification parity" begin
    @testset "feedback, duplicate edges, and causal projection" begin
        repeated = LaggedEdge(:W, :A, 1)
        spec = TemporalDAGSpec(
            nodes = [TemporalNodeSpec(name) for name in (:A, :W, :Y)],
            edges = [
                LaggedEdge(:A, :W, 1),
                LaggedEdge(:W, :A, 1), # reciprocal feedback across occasions
                repeated,
                repeated,              # graph topology must not depend on duplicate declarations
                LaggedEdge(:W, :Y, 0),
                LaggedEdge(:A, :Y, 0; relation_kind = :measurement),
            ],
        )
        query = TemporalEffectQuery(:A, :Y, 1, 2)
        direct, reference, unrolling = assert_direct_temporal_parity(spec, query, 3)
        @test is_dag(unrolling.graph)
        @test ne(unrolling.graph) < length(spec.edges) * 4
        projection = causal_projection(unrolling)
        @test !has_edge(
            projection.graph,
            temporal_node(unrolling, :A, 1),
            temporal_node(unrolling, :Y, 1),
        )
        @test direct.graph_hash == graph_fingerprint(projection.graph)
        @test Set(direct.temporal_nodes) == Set(reference.temporal_nodes)
    end

    @testset "baseline and transition scoped edges" begin
        spec = TemporalDAGSpec(
            nodes = [TemporalNodeSpec(name) for name in (:A, :W, :Y)],
            edges = [(:A, :Y, 0), (:W, :Y, 0)],
            baseline_edges = [LaggedEdge(:W, :A, 0)],
            transition_edges = [LaggedEdge(:W, :A, 1)],
        )
        query = TemporalEffectQuery(:A, :Y, 1, 3)
        _, _, unrolling = assert_direct_temporal_parity(spec, query, 3)

        @test has_edge(
            unrolling.graph,
            temporal_node(unrolling, :W, 0),
            temporal_node(unrolling, :A, 0),
        )
        @test has_edge(
            unrolling.graph,
            temporal_node(unrolling, :W, 1),
            temporal_node(unrolling, :A, 2),
        )
        @test !has_edge(
            unrolling.graph,
            temporal_node(unrolling, :W, 1),
            temporal_node(unrolling, :A, 1),
        )
    end

    @testset "from-onset nodes" begin
        spec = TemporalDAGSpec(
            nodes = [
                TemporalNodeSpec(:A),
                TemporalNodeSpec(:P; temporal_support = FromOnsetSupport(1)),
                TemporalNodeSpec(:Y),
            ],
            edges = [(:A, :P, 1), (:P, :Y, 0), (:A, :Y, 0)],
        )
        query = TemporalEffectQuery(:A, :Y, 0, 2)
        _, _, unrolling = assert_direct_temporal_parity(spec, query, 3)
        @test haskey(unrolling.node_index, (:P, nothing))
        @test !haskey(unrolling.node_index, (:P, 0))
        @test temporal_node(unrolling, :P, 1) == temporal_node(unrolling, :P, 3)
    end

    @testset "outcome is a parent of treatment, so no backdoor set exists" begin
        spec = TemporalDAGSpec(
            nodes = [TemporalNodeSpec(name) for name in (:A, :Y, :U)],
            edges = [(:U, :A, 0), (:U, :Y, 0), (:Y, :A, 0)],
        )
        query = TemporalEffectQuery(:A, :Y, 1, 1)
        direct, reference, _ = assert_direct_temporal_parity(spec, query, 2)
        @test !reference.identifiable
        @test !direct.identifiable
        @test temporal_backdoor_adjustment_nodes(spec, query; horizon = 2) === nothing
    end

    @testset "invalid zero-lag cycles" begin
        spec = TemporalDAGSpec(
            nodes = [TemporalNodeSpec(:A), TemporalNodeSpec(:Y)],
            edges = [(:A, :Y, 0), (:Y, :A, 0)],
        )
        query = TemporalEffectQuery(:A, :Y, 0, 0)
        @test_throws ArgumentError unroll_temporal_dag(spec, 2)
        @test_throws ArgumentError identify(spec, query; horizon = 2)
        @test_throws ArgumentError temporal_backdoor_adjustment_nodes(spec, query; horizon = 2)
    end

    @testset "seeded small temporal DAGs" begin
        for seed in 1:12
            rng = MersenneTwister(seed)
            nodes = vcat([:A, :Y], [Symbol(:W, i) for i in 1:rand(rng, 2:4)])
            edges = LaggedEdge[]
            for parent_index in eachindex(nodes), child_index in eachindex(nodes)
                if parent_index < child_index && rand(rng) < 0.3
                    push!(edges, LaggedEdge(nodes[parent_index], nodes[child_index], 0))
                end
                if rand(rng) < 0.2
                    push!(edges, LaggedEdge(nodes[parent_index], nodes[child_index], 1))
                end
            end
            horizon = rand(rng, 2:4)
            query = TemporalEffectQuery(:A, :Y, rand(rng, 0:horizon), horizon)
            spec = TemporalDAGSpec(
                nodes = [TemporalNodeSpec(name) for name in nodes],
                edges = edges,
            )
            assert_direct_temporal_parity(spec, query, horizon)
        end
    end
end

@testset "Temporal boundaries and reused causes" begin
    spec = TemporalDAGSpec(;
        nodes = [TemporalNodeSpec(:U; temporal_support=GlobalSupport()),
            TemporalNodeSpec(:A), TemporalNodeSpec(:Y)],
        edges = [(:U, :A, 0), (:U, :Y, 0), (:A, :Y, 1)])
    q = TemporalEffectQuery(:A, :Y, 1, 2)
    direct, _, _ = assert_direct_temporal_parity(spec, q, 2)
    @test only(direct.temporal_nodes) == (:U, nothing)
    @test identify(spec, q).graph_hash == direct.graph_hash
    @test_throws ArgumentError identify(spec, q; horizon=1)
    @test_throws ArgumentError identify(spec, TemporalEffectQuery(:X, :Y, 1, 2))
    for window in ((; start_time=1), (; times=[0, 1, 2, 5]), (; baseline_edges=[(:Y, :A, 0)]))
        expected = identify(unroll_temporal_dag(spec, 2; window...), q)
        @test certificate_dict(identify(spec, q; horizon=2, window...)) == certificate_dict(expected)
    end
    # No occurrence after the query needs to be instantiated to find these parents.
    @test temporal_backdoor_adjustment_nodes(spec, q; horizon=10^8) == Set([(:U, nothing)])
    cyclic = TemporalDAGSpec([:A, :Y, :P, :Q], [(:P, :Q, 0), (:Q, :P, 0)])
    @test_throws ArgumentError identify(cyclic, q)
    onset = TemporalDAGSpec(; nodes=[TemporalNodeSpec(:A), TemporalNodeSpec(:Y),
        TemporalNodeSpec(:P; temporal_support=FromOnsetSupport(1))],
        edges=[(:A, :P, 0), (:P, :A, 0)])
    @test_throws ArgumentError identify(onset, q)
end

@testset "Full-window provenance and missingness" begin
    spec = TemporalDAGSpec([:A, :L, :Y, :Z], [(:L, :A, 0), (:L, :Y, 1),
        (:A, :Y, 1), (:Z, :Z, 1)])
    q = TemporalEffectQuery(:A, :Y, 0, 1)
    direct, _, _ = assert_direct_temporal_parity(spec, q, 1200)
    @test direct.graph_hash != identify(spec, q).graph_hash
    @test direct.temporal_nodes == [(:L, 0)]
    m = MissingnessSpec(:Y; regime=:mcar)
    cert = identify(spec, q; missingness=m)
    @test cert.missingness.identifiable
    @test cert.graph_hash == identify(spec, q).graph_hash
    # An isolated reused node and an empty graph still contribute vertex IDs.
    blank = TemporalDAGSpec([:A, :Y], LaggedEdge[])
    assert_direct_temporal_parity(blank, q, 1)
end

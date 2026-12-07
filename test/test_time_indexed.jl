using CausalDynamics
using Graphs
using Test

@testset "Time-indexed graphs" begin
    @testset "unroll confounded CDM (Ch. 28 pattern)" begin
        # C_{t-1} → C_t, A_{t-1} → C_t, C_t → A_t (confounding),
        # X_{t-1} → X_t, A_{t-1} → X_t, C_{t-1} → X_t, X_t → Y_t
        spec = TemporalDAGSpec(
            nodes = [TemporalNodeSpec(v) for v in [:x, :y, :a, :c]],
            edges = [
                (:c, :c, 1),
                (:a, :c, 1),
                (:c, :a, 0),
                (:x, :x, 1),
                (:a, :x, 1),
                (:c, :x, 1),
                (:x, :y, 0),
            ],
        )
        T = 4
        u = unroll_temporal_dag(spec, T)
        @test u isa TemporalUnrolling
        @test nv(u.graph) == 4 * (T + 1)
        @test is_dag(u.graph)

        # Effect of A_{t-1} on X_t (treatment at t=1, outcome at t=2):
        # backdoor a[1] ← c[1] → x[2], so adjust for C_{t-1}
        adj = temporal_backdoor_adjustment_set(u, :a, 1, :x, 2)
        @test adj !== nothing
        @test temporal_node(u, :c, 1) in adj

        adj_nodes = temporal_backdoor_adjustment_nodes(u, :a, 1, :x, 2)
        @test (:c, 1) in adj_nodes

        # Contemporaneous A_t has no directed path to X_t; the confounder is C_t
        adj_same = temporal_backdoor_adjustment_nodes(u, :a, 2, :x, 2)
        @test (:c, 2) in adj_same
    end

    @testset "d_separated_temporal" begin
        # Fork only: Z_t → X_t, Z_t → Y_t (no direct X → Y edge)
        spec = TemporalDAGSpec(
            nodes = [TemporalNodeSpec(v) for v in [:z, :x, :y]],
            edges = [(:z, :x, 0), (:z, :y, 0)],
        )
        u = unroll_temporal_dag(spec, 3)
        @test d_separated_temporal(u, :x, 2, :y, 2, [(:z, 2)])
        @test !d_separated_temporal(u, :x, 2, :y, 2, Tuple{Symbol, Int}[])
        # Different occasions are unconnected in this spec
        @test d_separated_temporal(u, :x, 1, :y, 2, Tuple{Symbol, Int}[])
    end

    @testset "temporal_node_label" begin
        spec = TemporalDAGSpec(nodes = [TemporalNodeSpec(:x)], edges = [LaggedEdge(:x, :x, 1)])
        u = unroll_temporal_dag(spec, 2)
        @test temporal_node_label(u, temporal_node(u, :x, 0)) == "x[0]"
        @test temporal_node_label(u, temporal_node(u, :x, 1)) == "x[1]"
        @test temporal_node_label(u, temporal_node(u, :x, 2)) == "x[2]"
        @test_throws ArgumentError temporal_node(u, :x, 3)
    end

    @testset "enduring attributes and baseline assignment" begin
        spec = TemporalDAGSpec(
            entity = :sheep,
            nodes = [
                TemporalNodeSpec(:diagnosis; value_representation = :state),
                TemporalNodeSpec(
                    :pasture;
                    temporal_support = FromOnsetSupport(1),
                    value_representation = :attribute,
                    causal_role = :assigned,
                    referent = ReferentSpec(
                        :sheep;
                        identity_criterion = :administrative_identifier,
                        ontological_character = :enduring,
                    ),
                ),
                TemporalNodeSpec(
                    :weight;
                    value_representation = :state,
                    referent_id = :sheep,
                ),
            ],
            edges = [
                (:diagnosis, :pasture, 1),
                (:pasture, :weight, 0),
                (:weight, :weight, 1),
            ],
        )
        u = unroll_temporal_dag(spec, 2)
        @test u.T == 2
        @test nv(u.graph) == 1 + 3 + 3
        @test is_single_node(spec.nodes[2])
        @test !is_single_node(spec.nodes[3])
        @test temporal_node(u, :pasture, 1) == single_node(u, :pasture)
        @test temporal_node_label(u, single_node(u, :pasture)) == "pasture"
        @test temporal_node_label(u, temporal_node(u, :diagnosis, 0)) == "diagnosis[0]"
        @test has_edge(u.graph, temporal_node(u, :diagnosis, 0), single_node(u, :pasture))
        @test has_edge(u.graph, single_node(u, :pasture), temporal_node(u, :weight, 1))
        @test !has_edge(u.graph, single_node(u, :pasture), temporal_node(u, :weight, 0))
        @test_throws ArgumentError temporal_node(u, :pasture, 0)

        records = temporal_edge_records(u)
        onset = only(filter(record -> record.role === :onset_assignment, records))
        recurrent = filter(record -> record.role === :recurrent_influence, records)
        @test onset.parent == (:diagnosis, 0)
        @test onset.child == (:pasture, nothing)
        @test length(recurrent) == 2
        @test all(record.parent == (:pasture, nothing) for record in recurrent)
        @test Set(record.child for record in recurrent) == Set([(:weight, 1), (:weight, 2)])
        @test !any(record.role === :constitutive for record in records)

        # Support pattern never demotes a declared causal edge: the onset
        # assignment diagnosis[0] → pasture stays in the causal projection.
        proj = causal_projection(u)
        @test ne(proj.graph) == ne(u.graph)
        @test isempty(proj.constraints)
        @test has_edge(proj.graph, temporal_node(u, :diagnosis, 0), single_node(u, :pasture))

        # Constitution must be declared to become a constraint.
        spec_const = TemporalDAGSpec(
            nodes = spec.nodes,
            edges = [
                LaggedEdge(:diagnosis, :pasture, 1; relation_kind = :constitutive_persistence),
                (:pasture, :weight, 0),
                (:weight, :weight, 1),
            ],
        )
        u_const = unroll_temporal_dag(spec_const, 2)
        proj_const = causal_projection(u_const)
        @test ne(proj_const.graph) == ne(u_const.graph) - 1
        @test only(proj_const.constraints).relation_kind === :constitutive_persistence
        @test temporal_edge_role(
            u_const, temporal_node(u_const, :diagnosis, 0), single_node(u_const, :pasture),
        ) === :constitutive_persistence
    end

    @testset "validation errors" begin
        @test_throws ArgumentError unroll_temporal_dag(
            TemporalDAGSpec(nodes = [TemporalNodeSpec(:x)], edges = [(:y, :x, 0)]),
            2,
        )
        @test_throws ArgumentError unroll_temporal_dag(
            TemporalDAGSpec(nodes = [TemporalNodeSpec(:x)], edges = [(:x, :x, -1)]),
            2,
        )
        @test_throws ArgumentError unroll_temporal_dag(TemporalDAGSpec(nodes = [TemporalNodeSpec(:x)], edges = []), -1)
        @test_throws ArgumentError TemporalNodeSpec(:x; temporal_support = :interval)
        @test_throws ArgumentError TemporalNodeSpec(:x; temporal_support = :from_onset)
        @test_throws ArgumentError TemporalNodeSpec(:x; ontological_character = :enduring)
        @test_throws ArgumentError TemporalNodeSpec(
            :x; referent = ReferentSpec(:a), referent_id = :b,
        )
        @test TemporalNodeSpec(:x; referent_id = :sheep).referent == ReferentSpec(:sheep)
        @test TemporalNodeSpec(:x).onset_time == 0
        @test TemporalNodeSpec(:x; temporal_support = FromOnsetSupport(3)).onset_time == 3
        @test_throws ArgumentError unroll_temporal_dag(
            TemporalDAGSpec(nodes = [TemporalNodeSpec(:x; temporal_support = FromOnsetSupport(3))], edges = []),
            2,
        )
        @test_throws ArgumentError unroll_temporal_dag(
            TemporalDAGSpec(
                nodes = [
                    TemporalNodeSpec(:x),
                    TemporalNodeSpec(:a; temporal_support = FromOnsetSupport(1)),
                ],
                edges = [(:x, :a, 2)],
            ),
            2,
        )
        @test_throws ArgumentError unroll_temporal_dag(
            TemporalDAGSpec(
                nodes = [TemporalNodeSpec(:x)],
                edges = [],
                graph_kind = ProcessGraph(),
            ),
            1,
        )
    end

    @testset "pointwise influence records" begin
        spec = TemporalDAGSpec(
            nodes = [TemporalNodeSpec(:x), TemporalNodeSpec(:y)],
            edges = [(:x, :y, 0)],
        )
        u = unroll_temporal_dag(spec, 1)
        records = temporal_edge_records(u)
        @test length(records) == 2
        # Construction-pattern label only; a timestamp does not make an occasion.
        @test all(record.role === :pointwise_influence for record in records)
    end

    @testset "observed temporal windows and baseline/transition edges (issue #33)" begin
        spec = TemporalDAGSpec(
            nodes = [
                TemporalNodeSpec(:A; temporal_support = FromOnsetSupport(0)),
                TemporalNodeSpec(:X),
                TemporalNodeSpec(:Y),
            ],
            edges = [LaggedEdge(:X, :Y, 1)],
            baseline_edges = [LaggedEdge(:Y, :X, 0)],
            transition_edges = [LaggedEdge(:A, :Y, 0), LaggedEdge(:X, :Y, 0)],
        )
        u = unroll_temporal_dag(spec, 3; start_time = 1)
        @test u.observed_times == [1, 2, 3]
        # Reused FromOnsetSupport(0) node is preserved alongside pointwise 1:3
        @test single_node(u, :A) == temporal_node(u, :A, 1)
        @test !haskey(u.node_index, (:X, 0))
        @test !haskey(u.node_index, (:Y, 0))
        @test haskey(u.node_index, (:X, 1))
        @test haskey(u.node_index, (:Y, 3))

        # Baseline-specific ordering Y[1] -> X[1]; transition-only A -> Y[2,3] and X[2,3] -> Y[2,3]
        @test Graphs.has_edge(u.graph, temporal_node(u, :Y, 1), temporal_node(u, :X, 1))
        @test !Graphs.has_edge(u.graph, temporal_node(u, :X, 1), temporal_node(u, :Y, 1))
        @test !Graphs.has_edge(u.graph, single_node(u, :A), temporal_node(u, :Y, 1))
        @test Graphs.has_edge(u.graph, single_node(u, :A), temporal_node(u, :Y, 2))
        @test Graphs.has_edge(u.graph, temporal_node(u, :X, 2), temporal_node(u, :Y, 2))
        @test Graphs.has_edge(u.graph, temporal_node(u, :X, 1), temporal_node(u, :Y, 2))

        # Causally relevant pre-baseline state X[0] (from X[t-1] -> Y[t] at t=1) is surfaced explicitly
        @test u.unmeasured_prebaseline == [(:X, 0)]

        # Adjustment set on the exact unrolled graph
        adj = temporal_backdoor_adjustment_nodes(u, :X, 2, :Y, 2)
        @test adj !== nothing

        # Validation of explicit times
        @test_throws ArgumentError unroll_temporal_dag(spec, 3; start_time = -1)
        @test_throws ArgumentError unroll_temporal_dag(spec, 3; start_time = 4)
        @test_throws ArgumentError unroll_temporal_dag(spec, 3; times = Int[])
        @test_throws ArgumentError unroll_temporal_dag(spec, 3; times = [2, 1])
        @test_throws ArgumentError unroll_temporal_dag(spec, 3; times = [1, 1, 2])
    end
end

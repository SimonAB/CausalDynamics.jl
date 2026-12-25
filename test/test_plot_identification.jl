# SPDX-License-Identifier: MIT

using CausalDynamics
using Graphs
using Test
import DAGMakie
import CairoMakie
using CairoMakie: Figure

function _extracted_node_colors(fig::Figure)
    ax = first(fig.content)
    gp = first(p for p in ax.scene.plots if haskey(p, :node_color))
    return string.(gp[:node_color][])
end

@testset "plot_identification_result role-coded colours" begin
    @testset "TotalEffectQuery & InterventionalPolicyQuery" begin
        # 1=Z (confounder), 2=A (treatment), 3=Y (outcome), 4=N (neutral)
        g = SimpleDiGraph(4)
        add_edge!(g, 1, 2)
        add_edge!(g, 1, 3)
        add_edge!(g, 2, 3)
        add_edge!(g, 4, 1)
        names = Dict(1 => :Z, 2 => :A, 3 => :Y, 4 => :N)

        res_te = identify(g, TotalEffectQuery(:A, :Y); node_names = names)
        fig_te = plot_identification_result(g, res_te; node_names = names)
        @test fig_te isa Figure
        cols_te = _extracted_node_colors(fig_te)
        @test cols_te[2] == "#2b6cb0" # treatment
        @test cols_te[3] == "#c53030" # outcome
        @test cols_te[1] == "#2f855a" # adjustment
        @test cols_te[4] == "#cbd5e0" # neutral
        @test length(unique(cols_te)) == 4

        custom = plot_identification_result(g, res_te; node_names = names, node_color = fill("#111111", 4))
        @test _extracted_node_colors(custom) == fill("#111111", 4)

        # Backward-compatible Int query without node_names
        res_int = identify(g, TotalEffectQuery(2, 3))
        fig_int = plot_identification_result(g, res_int)
        @test fig_int isa Figure
        cols_int = _extracted_node_colors(fig_int)
        @test cols_int[2] == "#2b6cb0"
        @test cols_int[3] == "#c53030"
        @test cols_int[1] == "#2f855a"

        # InterventionalPolicyQuery
        res_pol = identify(g, InterventionalPolicyQuery(:A, :Y); node_names = names)
        fig_pol = plot_identification_result(g, res_pol; node_names = names)
        @test fig_pol isa Figure
        @test _extracted_node_colors(fig_pol) == cols_te
    end

    @testset "MediationQuery with moc" begin
        # 1=W (adj), 2=A (treat), 3=Z (moc), 4=M (mediator), 5=Y (outcome)
        g = SimpleDiGraph(5)
        add_edge!(g, 1, 2)
        add_edge!(g, 1, 5)
        add_edge!(g, 2, 3)
        add_edge!(g, 3, 4)
        add_edge!(g, 3, 5)
        add_edge!(g, 2, 4)
        add_edge!(g, 4, 5)
        add_edge!(g, 2, 5)
        names = Dict(1 => :W, 2 => :A, 3 => :Z, 4 => :M, 5 => :Y)

        q = MediationQuery(:A, :Y, [:M]; moc = [:Z], effect_kind = :interventional)
        res = identify(g, q; node_names = names)
        fig = plot_identification_result(g, res; node_names = names)
        @test fig isa Figure
        cols = _extracted_node_colors(fig)
        @test cols[2] == "#2b6cb0" # treatment
        @test cols[5] == "#c53030" # outcome
        @test cols[1] == "#2f855a" # adjustment
        @test cols[4] == "#d69e2e" # mediator
        @test cols[3] == "#805ad5" # moc
        @test length(unique(cols)) == 5
    end

    @testset "TransportQuery (domain/selection vs adjustment)" begin
        # 1=W (adj), 2=S (domain), 3=A (treat), 4=Y (outcome)
        g = SimpleDiGraph(4)
        add_edge!(g, 1, 3)
        add_edge!(g, 1, 4)
        add_edge!(g, 2, 1)
        add_edge!(g, 3, 4)
        names = Dict(1 => :W, 2 => :S, 3 => :A, 4 => :Y)

        res = identify(g, TransportQuery(:A, :Y, [:S]); node_names = names)
        fig = plot_identification_result(g, res; node_names = names)
        @test fig isa Figure
        cols = _extracted_node_colors(fig)
        @test cols[3] == "#2b6cb0" # treatment
        @test cols[4] == "#c53030" # outcome
        @test cols[1] == "#2f855a" # adjustment
        @test cols[2] == "#319795" # domain/selection
        @test length(unique(cols)) == 4
    end

    @testset "FrontdoorQuery" begin
        # 1=U (unmeasured confounder), 2=A (treat), 3=M (mediator), 4=Y (outcome)
        g = SimpleDiGraph(4)
        add_edge!(g, 1, 2)
        add_edge!(g, 1, 4)
        add_edge!(g, 2, 3)
        add_edge!(g, 3, 4)
        names = Dict(1 => :U, 2 => :A, 3 => :M, 4 => :Y)

        res = identify(g, FrontdoorQuery(:A, :Y; mediators = [:M]); node_names = names)
        @test res.identifiable
        fig = plot_identification_result(g, res; node_names = names)
        @test fig isa Figure
        cols = _extracted_node_colors(fig)
        @test cols[2] == "#2b6cb0" # treatment
        @test cols[4] == "#c53030" # outcome
        @test cols[3] == "#d69e2e" # mediator
        @test cols[1] == "#cbd5e0" # neutral
    end

    @testset "InstrumentalVariableQuery" begin
        # 1=Z (instrument), 2=U (unobserved), 3=A (treat), 4=Y (outcome)
        g = SimpleDiGraph(4)
        add_edge!(g, 1, 3)
        add_edge!(g, 2, 3)
        add_edge!(g, 2, 4)
        add_edge!(g, 3, 4)
        names = Dict(1 => :Z, 2 => :U, 3 => :A, 4 => :Y)

        res = identify(g, InstrumentalVariableQuery(:A, :Y; instrument = :Z); node_names = names)
        @test res.identifiable
        fig = plot_identification_result(g, res; node_names = names)
        @test fig isa Figure
        cols = _extracted_node_colors(fig)
        @test cols[3] == "#2b6cb0" # treatment
        @test cols[4] == "#c53030" # outcome
        @test cols[1] == "#dd6b20" # instrument
        @test cols[2] == "#cbd5e0" # neutral
    end

    @testset "ProximalQuery (nce, nco, latent, covariates)" begin
        # 1=X (cov), 2=U (latent), 3=Z (nce), 4=W (nco), 5=A (treat), 6=Y (outcome)
        g = SimpleDiGraph(6)
        add_edge!(g, 1, 5)
        add_edge!(g, 1, 6)
        add_edge!(g, 2, 3)
        add_edge!(g, 2, 4)
        add_edge!(g, 2, 5)
        add_edge!(g, 2, 6)
        add_edge!(g, 3, 5)
        add_edge!(g, 4, 6)
        add_edge!(g, 5, 6)
        names = Dict(1 => :X, 2 => :U, 3 => :Z, 4 => :W, 5 => :A, 6 => :Y)

        q = ProximalQuery(:A, :Y, :Z, :W; covariates = [:X], latent = [:U])
        res = identify(g, q; node_names = names)
        @test res.identifiable
        fig = plot_identification_result(g, res; node_names = names)
        @test fig isa Figure
        cols = _extracted_node_colors(fig)
        @test cols[5] == "#2b6cb0" # treatment
        @test cols[6] == "#c53030" # outcome
        @test cols[1] == "#2f855a" # covariates/adjustment
        @test cols[2] == "#805ad5" # latent
        @test cols[3] == "#dd6b20" # nce
        @test cols[4] == "#319795" # nco
        @test length(unique(cols)) == 6
    end

    @testset "TemporalEffectQuery" begin
        spec = TemporalDAGSpec(
            [:W, :A, :Y],
            [(:W, :A, 0), (:W, :Y, 1), (:A, :Y, 1)],
        )
        u = unroll_temporal_dag(spec, 1)
        q = TemporalEffectQuery(:A, :Y, 0, 1)
        res = identify(u, q)
        @test res.identifiable
        @test (:W, 0) in res.temporal_nodes
        names = Dict(i => Symbol(temporal_node_label(u, i)) for i in 1:nv(u.graph))
        fig = plot_identification_result(u.graph, res; node_names = names)
        @test fig isa Figure
        cols = _extracted_node_colors(fig)
        @test cols[temporal_node(u, :A, 0)] == "#2b6cb0"
        @test cols[temporal_node(u, :Y, 1)] == "#c53030"
        @test cols[temporal_node(u, :W, 0)] == "#2f855a"
    end

    if isdefined(DAGMakie, :dagplot_hierarchical)
        @testset "HierarchicalUnrolling dagplot_hierarchical" begin
            spec = HierarchicalNestingSpec(
                [:W, :A, :Y],
                [(:W, :A), (:W, :Y), (:A, :Y)];
                cluster_variable = :U,
                affects = [:Y],
            )
            un = unroll_hierarchical_dag(spec, 3; n_clusters = 2)
            fig, _ax, p = DAGMakie.dagplot_hierarchical(un)
            @test fig isa Figure
            @test length(p[:node_pos][]) == nv(un.graph)
            fig_cluster, _ax_cluster, p_cluster = DAGMakie.dagplot_hierarchical(un; by = :cluster)
            @test fig_cluster isa Figure
            @test length(p_cluster[:node_pos][]) == nv(un.graph)
            @test p_cluster[:node_pos][] != p[:node_pos][]
        end
    end

    @testset "CausalDynamicsDAGMakieExt plotting & temporal glyphs" begin
        @test has_dagmakie()
        g = DiGraph(3)
        add_edge!(g, 1, 2)  # Z → X
        add_edge!(g, 1, 3)  # Z → Y
        add_edge!(g, 2, 3)  # X → Y
        labels = ["Z", "X", "Y"]

        fig = plot_causal_graph(g; node_labels = labels, highlight_nodes = Set([1]))
        @test fig isa Figure
        fig2 = plot_with_adjustment_set(g, 2, 3, [1]; node_labels = labels)
        @test fig2 isa Figure
        fig3 = plot_backdoor_paths(g, 2, 3; node_labels = labels)
        @test fig3 isa Figure

        spec = TemporalDAGSpec([:x, :y], [(:x, :y, 1)])
        u = unroll_temporal_dag(spec, 3)
        fig_t, _ax_t, _p_t = DAGMakie.dagplot_temporal(u; figure_size = (500, 280))
        @test fig_t isa Figure

        mixed_spec = TemporalDAGSpec(
            nodes = [
                TemporalNodeSpec(:diagnosis),
                TemporalNodeSpec(:pasture; temporal_support = FromOnsetSupport(1)),
                TemporalNodeSpec(:weight),
            ],
            edges = [(:diagnosis, :pasture, 0), (:pasture, :weight, 0)],
        )
        mixed_u = unroll_temporal_dag(mixed_spec, 1)
        _fig_mixed, _ax_mixed, p_mixed = DAGMakie.dagplot_temporal(mixed_u)
        # From-onset support reuses one node; glyph follows value_representation
        # (default :unspecified → circle), never endurance.
        @test p_mixed[:node_marker][][single_node(mixed_u, :pasture)] == :circle

        representation_spec = TemporalDAGSpec(
            nodes = [
                TemporalNodeSpec(
                    :burden_summary;
                    temporal_support = PointwiseSupport(),
                    value_representation = :interval_summary,
                ),
            ],
        )
        representation_u = unroll_temporal_dag(representation_spec, 0)
        _fig_representation, _ax_representation, p_representation =
            DAGMakie.dagplot_temporal(representation_u)
        @test p_representation[:node_marker][][1] ==
              DAGMakie.interval_summary_node_marker()
    end

    @testset "dagplot_reduced extension dispatch" begin
        cg = CausalGraph(
            [(1, 2), (2, 3), (1, 3), (4, 1), (4, 3)];
            node_names = Dict(1 => :A, 2 => :M, 3 => :Y, 4 => :W),
        )
        ext = Base.get_extension(CausalDynamics, :CausalDynamicsDAGMakieExt)
        @test ext !== nothing
        fn = isdefined(DAGMakie, :dagplot_reduced) ? DAGMakie.dagplot_reduced : ext._dagplot_reduced

        fig, ax, p = fn(cg; query = TotalEffectQuery(:A, :Y), transitive_reduction = true)
        @test fig isa Figure
        @test occursin("Visual-only", ax.subtitle[])
        @test length(p[:node_pos][]) == 4

        fig_proj, _ax_proj, p_proj = fn(cg; keep = [:A, :Y])
        @test fig_proj isa Figure
        @test length(p_proj[:node_pos][]) == 2
    end
end

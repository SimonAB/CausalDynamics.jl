using CausalDynamics
using Graphs
using Test

const _HAS_DAGMAKIE_DISPATCH = try
    @eval import DAGMakie
    true
catch
    false
end

@testset "Name-first dispatch" begin
    @testset "CausalGraph auto-extracts complete node_names" begin
        # 1=W, 2=D, 3=A, 4=M1, 5=M2, 6=Y, 7=S
        edges = [
            (1, 3), (1, 6), (1, 7),
            (2, 3), (2, 6),
            (3, 4), (4, 5), (5, 6),
            (3, 7),
        ]
        names = Dict(1 => :W, 2 => :D, 3 => :A, 4 => :M1, 5 => :M2, 6 => :Y, 7 => :S)
        cg = CausalGraph(edges; node_names = names)

        te_sym = identify(cg, TotalEffectQuery(:A, :Y))
        @test te_sym.identifiable
        @test Set(te_sym.adjustment) == Set([:W, :D])

        te_int = identify(cg, TotalEffectQuery(3, 6))
        @test te_int.identifiable
        @test Set(te_int.adjustment) == Set([:W, :D])

        med = identify(cg, MediationQuery(:A, :Y, [:M1]; effect_kind = :natural))
        @test med.strategy === :mediation_natural
        @test med.mediators == [:M1]

        pol = identify(cg, InterventionalPolicyQuery(:A, :Y))
        @test pol.strategy === :interventional_policy
        @test Set(pol.adjustment) == Set([:W, :D])

        tr = identify(cg, TransportQuery(:A, :Y, [:D]))
        @test tr.strategy === :transport_backdoor
        @test :D in tr.adjustment
        @test :W in tr.adjustment

        @test certify_selection(cg, nothing, :A, :Y, [:S]).status === :selection_biased
        @test certify_selection(cg, :A, :Y, SelectionSpec(:S); adjustment = [:W]).status === :recoverable_adjusted
        @test find_selection_adjustment(cg, nothing, :A, :Y, [:S]) == [:W, :D]
        @test find_selection_adjustment(cg, :A, :Y, SelectionSpec(:S)) == [:W, :D]

        @test find_path_mediators(cg, :A, :Y) == Set([:M1, :M2])
        mms = find_minimal_mediator_sets(cg, :A, :Y)
        @test mms isa MinimalMediatorSets{Symbol}
        @test mms.status === :ok
        @test mms.sets == [Set([:M1]), Set([:M2])]

        # Missingness validation on named CausalGraph
        cg_mar = CausalGraph(
            [(1, 2), (1, 3), (2, 3), (1, 4), (2, 4)];
            node_names = Dict(1 => :W, 2 => :A, 3 => :Y, 4 => :R_Y),
        )
        miss_ok = MissingnessSpec(:Y; regime = :mar, conditioning_set = [:W])
        @test certify_missingness(miss_ok; graph = cg_mar, treatment = :A, outcome = :Y).identifiable
        @test certify_missingness(cg_mar, miss_ok; treatment = :A, outcome = :Y).identifiable

        cg_mnar = CausalGraph(
            [(1, 2), (1, 3), (2, 3), (3, 4)];
            node_names = Dict(1 => :W, 2 => :A, 3 => :Y, 4 => :R_Y),
        )
        @test !certify_missingness(cg_mnar, miss_ok; treatment = :A, outcome = :Y).identifiable
    end

    @testset "CausalGraph unnamed or partial names do not auto-extract" begin
        cg_unnamed = CausalGraph([(1, 2), (1, 3), (2, 3)])
        res_u = identify(cg_unnamed, TotalEffectQuery(2, 3))
        @test res_u.adjustment == [1]
        @test certify_selection(cg_unnamed, nothing, :A, :Y, [:S]).status === :missing_nodes
        @test find_selection_adjustment(cg_unnamed, nothing, :A, :Y, [:S]) === nothing

        # Node 3 intentionally unnamed
        cg_partial = CausalGraph([(1, 2), (1, 3), (2, 3)]; node_names = Dict(1 => :A, 2 => :Y))
        res_p = identify(cg_partial, TotalEffectQuery(2, 3))
        @test res_p.adjustment == [1]
        @test certify_selection(cg_partial, nothing, :A, :Y, [:S]).status === :missing_nodes
        @test find_selection_adjustment(cg_partial, nothing, :A, :Y, [:S]) === nothing
        @test_throws ArgumentError find_path_mediators(cg_partial, :A, :Y)
        @test_throws ArgumentError find_minimal_mediator_sets(cg_partial, :A, :Y)
    end

    @testset "GraphSCM (@scm) name-first dispatch" begin
        scm = @scm begin
            W := u
            D := u
            A := 0.5W + 0.3D + u
            M := 0.7A + u
            Y := 0.4W + 0.2D + 0.6M + u
            S := 0.5A + 0.5W + u
        end

        @test !d_separated(scm, :W, :Y)
        @test !d_separated(scm, :A, :Y, [:W, :M])
        @test d_separated(scm, :A, :Y, [:W, :D, :M])
        @test d_separated(scm, :S, :Y, [:A, :W])

        te = identify(scm, TotalEffectQuery(:A, :Y))
        @test te.identifiable
        @test Set(te.adjustment) == Set([:W, :D])

        miss_mar = MissingnessSpec(:Y; regime = :mar, conditioning_set = [:W])
        te_miss = identify(scm, TotalEffectQuery(:A, :Y); missingness = miss_mar)
        @test te_miss.missingness isa MissingnessCertificate
        @test te_miss.missingness.identifiable

        med = identify(scm, MediationQuery(:A, :Y, [:M]; effect_kind = :natural))
        @test med.strategy === :mediation_natural
        @test med.mediators == [:M]

        pol = identify(scm, InterventionalPolicyQuery(:A, :Y))
        @test pol.strategy === :interventional_policy
        @test Set(pol.adjustment) == Set([:W, :D])

        tr = identify(scm, TransportQuery(:A, :Y, [:D]))
        @test tr.strategy === :transport_backdoor
        @test :D in tr.adjustment
        @test :W in tr.adjustment

        @test certify_selection(scm, SelectionSpec(:S); treatment = :A, outcome = :Y).status === :selection_biased
        @test certify_selection(scm, SelectionSpec(:S); treatment = :A, outcome = :Y, adjustment = [:W]).status === :recoverable_adjusted
        @test certify_selection(scm, :A, :Y, [:S]; adjustment = [:W]).status === :recoverable_adjusted
        @test_throws ArgumentError certify_selection(scm, SelectionSpec(:S))

        @test find_selection_adjustment(scm, SelectionSpec(:S); treatment = :A, outcome = :Y) == [:W, :D]
        @test find_selection_adjustment(scm, :A, :Y, [:S]) == [:W, :D]
        @test_throws ArgumentError find_selection_adjustment(scm, SelectionSpec(:S))

        @test find_path_mediators(scm, :A, :Y) == Set([:M])
        mms = find_minimal_mediator_sets(scm, :A, :Y)
        @test mms isa MinimalMediatorSets{Symbol}
        @test mms.sets == [Set([:M])]

        scm_miss_bad = @scm begin
            W := u
            A := W + u
            Y := W + A + u
            R_Y := Y + u
        end
        @test !certify_missingness(scm_miss_bad, miss_mar; treatment = :A, outcome = :Y).identifiable
        scm_miss_ok = @scm begin
            W := u
            A := W + u
            Y := W + A + u
            R_Y := W + A + u
        end
        @test certify_missingness(scm_miss_ok, miss_mar; treatment = :A, outcome = :Y).identifiable
    end

    if _HAS_DAGMAKIE_DISPATCH
        Core.eval(@__MODULE__, quote
            @testset "DAGState unmeasured variables" begin
                bidirected = DAGMakie.@dag begin
                    A → Y
                    A ↔ Y
                    exposure = A
                    outcome = Y
                end
                hidden = DAGMakie.@dag begin
                    U → A
                    U → Y
                    A → Y
                    latent = U
                    exposure = A
                    outcome = Y
                end
                for model in (bidirected, hidden)
                    result = identify(model)
                    @test !result.identifiable
                    @test result.identification_status === :proved_nonidentifiable
                    @test backdoor_adjustment_set(model) === nothing
                    @test !is_backdoor_adjustable(model)
                    @test !identify(model, InterventionalPolicyQuery(:A, :Y)).identifiable
                    @test_throws ArgumentError identify(model, MediationQuery(:A, :Y, [:A]))
                end
                @test !d_separated(bidirected, :A, :Y)
                @test_throws ArgumentError find_backdoor_paths(bidirected)
                @test_throws ArgumentError DAGMakie.dagplot_backdoor(bidirected)
                @test_throws ArgumentError DAGMakie.dagplot_backdoor(hidden)
                @test_throws ArgumentError backdoor_adjustment_set(hidden, :U, :Y)
                typed = DAGMakie.@dag begin
                    U → A → Y
                    U → Y
                    exposure = A
                    outcome = Y
                end
                u = DAGMakie.NodeID("U")
                typed.semantics.nodes[u] = DAGMakie.DAGNodeSemantics(u, "U", DAGMakie.Latent, Dict{Symbol, Any}())
                @test !identify(typed).identifiable

                measured = DAGMakie.@dag begin
                    U → W → A
                    U → Y
                    A → Y
                    latent = U
                    exposure = A
                    outcome = Y
                end
                @test backdoor_adjustment_set(measured) == Set([:W])
                adjusted = identify(measured)
                @test adjusted.strategy === :backdoor
                @test adjusted.adjustment == [:W]
                @test !(:no_unmeasured_confounding in adjusted.assumptions)

                frontdoor = DAGMakie.@dag begin
                    A → M → Y
                    A ↔ Y
                    exposure = A
                    outcome = Y
                end
                by_id = identify(frontdoor)
                @test by_id.identifiable
                @test by_id.strategy === :shpitser_pearl_id
                @test by_id.graph_hash != identify(DAGMakie.derive_graph(frontdoor).graph, TotalEffectQuery(1, 3)).graph_hash
                named = identify(frontdoor, FrontdoorQuery(:A, :Y; mediators = [:M]))
                @test named.identifiable
                @test named.mediators == [:M]
                @test_throws ArgumentError identify(frontdoor, FrontdoorQuery(:A, :Y))

                instrument = DAGMakie.@dag begin
                    Z → A → Y
                    A ↔ Y
                end
                @test identify(instrument, InstrumentalVariableQuery(:A, :Y; instrument = :Z)).identifiable
                @test_throws ArgumentError identify(instrument, InstrumentalVariableQuery(:A, :Y))

                proximal = DAGMakie.@dag begin
                    U → Z
                    U → W
                    U → A → Y
                    U → Y
                    latent = U
                end
                @test identify(proximal, ProximalQuery(:A, :Y, :Z, :W; latent = [:U])).identifiable
                @test_throws ArgumentError identify(proximal, ProximalQuery(:A, :Y, :Z, :W))

                selected = DAGMakie.@dag begin
                    A → Y
                    A → S
                    S ↔ Y
                end
                @test !certify_selection(selected, :A, :Y, [:S]).recoverable
                @test find_selection_adjustment(selected, :A, :Y, [:S]) === nothing
            end

            @testset "DAGState (@dag) name-first dispatch" begin
                study = DAGMakie.@dag begin
                    W → A
                    W → Y
                    D → A
                    D → Y
                    A → M
                    M → Y
                    A → S
                    W → S
                    exposure = A
                    outcome = Y
                end

                @test !d_separated(study, :W, :Y)
                @test !d_separated(study, :A, :Y, [:W, :M])
                @test d_separated(study, :A, :Y, [:W, :D, :M])
                @test d_separated(study, :S, :Y, [:A, :W])

                te_default = identify(study)
                @test te_default.identifiable
                @test Set(te_default.adjustment) == Set([:W, :D])

                miss_mar = MissingnessSpec(:Y; regime = :mar, conditioning_set = [:W])
                te_miss = identify(study; missingness = miss_mar)
                @test te_miss.missingness isa MissingnessCertificate
                @test te_miss.missingness.identifiable

                te_q = identify(study, TotalEffectQuery(:A, :Y))
                @test te_q.identifiable
                @test Set(te_q.adjustment) == Set([:W, :D])

                med = identify(study, MediationQuery(:A, :Y, [:M]; effect_kind = :natural))
                @test med.strategy === :mediation_natural
                @test med.mediators == [:M]

                pol = identify(study, InterventionalPolicyQuery(:A, :Y))
                @test pol.strategy === :interventional_policy
                @test Set(pol.adjustment) == Set([:W, :D])

                tr = identify(study, TransportQuery(:A, :Y, [:D]))
                @test tr.strategy === :transport_backdoor
                @test :D in tr.adjustment
                @test :W in tr.adjustment

                @test certify_selection(study, SelectionSpec(:S)).status === :selection_biased
                @test certify_selection(study, SelectionSpec(:S); adjustment = [:W]).status === :recoverable_adjusted
                @test certify_selection(study, :A, :Y, [:S]; adjustment = [:W]).status === :recoverable_adjusted

                @test find_selection_adjustment(study, SelectionSpec(:S)) == [:W, :D]
                @test find_selection_adjustment(study, :A, :Y, [:S]) == [:W, :D]

                @test find_path_mediators(study, :A, :Y) == Set([:M])
                mms = find_minimal_mediator_sets(study, :A, :Y)
                @test mms isa MinimalMediatorSets{Symbol}
                @test mms.sets == [Set([:M])]

                study_no_roles = DAGMakie.@dag begin
                    W → A
                    W → Y
                    A → Y
                    A → S
                    W → S
                end
                @test_throws ArgumentError identify(study_no_roles)
                @test_throws ArgumentError certify_selection(study_no_roles, SelectionSpec(:S))
                @test certify_selection(study_no_roles, SelectionSpec(:S); treatment = :A, outcome = :Y, adjustment = [:W]).status === :recoverable_adjusted
                @test find_selection_adjustment(study_no_roles, SelectionSpec(:S); treatment = :A, outcome = :Y) == [:W]

                study_mnar = DAGMakie.@dag begin
                    W → A
                    W → Y
                    A → Y
                    Y → R_Y
                    exposure = A
                    outcome = Y
                end
                @test !certify_missingness(study_mnar, miss_mar).identifiable
                study_mar = DAGMakie.@dag begin
                    W → A
                    W → Y
                    A → Y
                    W → R_Y
                    A → R_Y
                    exposure = A
                    outcome = Y
                end
                @test certify_missingness(study_mar, miss_mar).identifiable
            end
        end)
    end
end

using CausalDynamics
using Graphs
using Test

@testset "Selection-node recoverability" begin
    @testset "SelectionSpec constructors" begin
        s1 = SelectionSpec(:S; label = "capture")
        @test s1.selection_nodes == [:S]
        @test s1.label == "capture"

        s2 = SelectionSpec([:S1, :S2])
        @test s2.selection_nodes == [:S1, :S2]
        @test s2.label == ""

        m = MissingnessSpec(:Y; regime = :mar, conditioning_set = [:W])
        s3 = SelectionSpec(m)
        @test s3.selection_nodes == [:R_Y]
        @test s3.label == "mar"
    end

    @testset "Collider selection A -> S <- Y is selection_biased" begin
        g = DiGraph(3)
        add_edge!(g, 1, 2)  # A -> Y
        add_edge!(g, 1, 3)  # A -> S
        add_edge!(g, 2, 3)  # Y -> S
        names = Dict(1 => :A, 2 => :Y, 3 => :S)

        cert = certify_selection(g, names, :A, :Y, [:S])
        @test cert isa SelectionCertificate
        @test cert.recoverable === false
        @test cert.status === :selection_biased
        @test cert.open_selection_paths === true
        @test cert.selection_nodes == [:S]
        @test isempty(cert.adjustment_set)
        @test !isempty(cert.note)

        @test find_selection_adjustment(g, names, :A, :Y, [:S]) === nothing
    end

    @testset "Proxy / trait-ranked selection A -> S <- W -> Y" begin
        g = DiGraph(4)
        add_edge!(g, 1, 2)  # A -> Y
        add_edge!(g, 1, 4)  # A -> S
        add_edge!(g, 3, 2)  # W -> Y
        add_edge!(g, 3, 4)  # W -> S
        names = Dict(1 => :A, 2 => :Y, 3 => :W, 4 => :S)

        unadj = certify_selection(g, names, :A, :Y, [:S])
        @test unadj.recoverable === false
        @test unadj.status === :selection_biased
        @test unadj.open_selection_paths === true

        adj = certify_selection(g, names, :A, :Y, SelectionSpec(:S); adjustment = [:W])
        @test adj.recoverable === true
        @test adj.status === :recoverable_adjusted
        @test adj.open_selection_paths === false
        @test adj.adjustment_set == [:W]

        found = find_selection_adjustment(g, names, :A, :Y, [:S])
        @test found == [:W]
    end

    @testset "Unmeasured cause A -> S <- U -> Y" begin
        g = DiGraph(4)
        add_edge!(g, 1, 2)  # A -> Y
        add_edge!(g, 1, 4)  # A -> S
        add_edge!(g, 3, 2)  # U -> Y
        add_edge!(g, 3, 4)  # U -> S
        names = Dict(1 => :A, 2 => :Y, 3 => :U, 4 => :S)

        @test certify_selection(g, names, :A, :Y, [:S]).status === :selection_biased
        @test find_selection_adjustment(g, names, :A, :Y, [:S]; forbidden = [:U]) === nothing

        # Latent U omitted from node_names
        obs_names = Dict(1 => :A, 2 => :Y, 4 => :S)
        @test certify_selection(g, obs_names, :A, :Y, [:S]).status === :selection_biased
        @test find_selection_adjustment(g, obs_names, :A, :Y, [:S]) === nothing
    end

    @testset "Ignorable selection A -> S independent of Y" begin
        g = DiGraph(3)
        add_edge!(g, 1, 2)  # A -> Y
        add_edge!(g, 1, 3)  # A -> S
        names = [:A, :Y, :S]

        cert = certify_selection(g, names, :A, :Y, [:S])
        @test cert.recoverable === true
        @test cert.status === :recoverable_unadjusted
        @test cert.open_selection_paths === false
        @test isempty(cert.adjustment_set)

        found = find_selection_adjustment(g, names, :A, :Y, [:S])
        @test found == Symbol[]
    end

    @testset "Confounder W -> A, W -> Y with selection" begin
        # Case 1: W -> A, W -> Y, A -> S (selection depends only on intervened A)
        g1 = DiGraph(4)
        add_edge!(g1, 3, 1)  # W -> A
        add_edge!(g1, 3, 2)  # W -> Y
        add_edge!(g1, 1, 2)  # A -> Y
        add_edge!(g1, 1, 4)  # A -> S
        names = Dict(1 => :A, 2 => :Y, 3 => :W, 4 => :S)

        # In G_bar(A), W -> A is mutilated so Y _|_ S | A holds
        @test certify_selection(g1, names, :A, :Y, [:S]).status === :recoverable_unadjusted
        # Backdoor + selection jointly require W
        @test find_selection_adjustment(g1, names, :A, :Y, [:S]) == [:W]

        # Case 2: W -> S as well
        g2 = copy(g1)
        add_edge!(g2, 3, 4)  # W -> S
        @test certify_selection(g2, names, :A, :Y, [:S]).status === :selection_biased
        @test certify_selection(g2, names, :A, :Y, [:S]; adjustment = [:W]).status === :recoverable_adjusted
        @test find_selection_adjustment(g2, names, :A, :Y, [:S]) == [:W]
    end

    @testset "Post-treatment adjustment forbidden" begin
        g = DiGraph(4)
        add_edge!(g, 1, 3)  # A -> M
        add_edge!(g, 3, 2)  # M -> Y
        add_edge!(g, 3, 4)  # M -> S
        names = Dict(1 => :A, 2 => :Y, 3 => :M, 4 => :S)

        cert = certify_selection(g, names, :A, :Y, [:S]; adjustment = [:M])
        @test cert.recoverable === false
        @test cert.status === :selection_biased
        @test cert.open_selection_paths === true
        @test find_selection_adjustment(g, names, :A, :Y, [:S]) === nothing
    end

    @testset "Missing nodes and CausalGraph name resolution" begin
        cg = CausalGraph([(1, 2), (1, 3)]; node_names = Dict(1 => :A, 2 => :Y, 3 => :S))
        @test certify_selection(cg, nothing, :A, :Y, [:S]).status === :recoverable_unadjusted

        missing_cert = certify_selection(cg, nothing, :A, :Y, [:S_missing])
        @test missing_cert.recoverable === false
        @test missing_cert.status === :missing_nodes
        @test occursin("S_missing", missing_cert.note)

        g_plain = DiGraph(2)
        add_edge!(g_plain, 1, 2)
        @test certify_selection(g_plain, nothing, :A, :Y, [:S]).status === :missing_nodes
    end

    @testset "Projected mixed selection graph retains latent dependence" begin
        # U -> S and U -> Y projects to S <-> Y. Surgery on A must not erase
        # this common cause merely because U is no longer represented.
        projected = CausalGraph(
            [(1, 2), (1, 3)];
            node_names = Dict(1 => :A, 2 => :Y, 3 => :S),
            bidirected = [(:Y, :S)],
        )
        @test !((:S ⫫ :Y)(projected))
        @test certify_selection(projected, :A, :Y, [:S]).status === :selection_biased
        @test find_selection_adjustment(projected, :A, :Y, [:S]) === nothing

        # An arc into treatment is likewise retained as a latent parent when
        # incoming directed arrows to treatment are removed.
        into_treatment = CausalGraph(
            [(1, 2), (1, 3)];
            node_names = Dict(1 => :A, 2 => :Y, 3 => :S),
            bidirected = [(:A, :Y)],
        )
        @test certify_selection(into_treatment, :A, :Y, [:S]).status === :recoverable_unadjusted
    end

    @testset "Integration with MissingnessSpec / certify_missingness" begin
        g = DiGraph(4)
        add_edge!(g, 1, 2)  # A -> Y
        add_edge!(g, 1, 4)  # A -> R_Y
        add_edge!(g, 3, 2)  # W -> Y
        add_edge!(g, 3, 4)  # W -> R_Y
        names = Dict(1 => :A, 2 => :Y, 3 => :W, 4 => :R_Y)

        # Unblocked W -> R_Y when conditioning only on A
        miss_bad = MissingnessSpec(:Y; regime = :mar, conditioning_set = [:Z])
        @test certify_missingness(
            miss_bad; graph = g, node_names = names, treatment = :A, outcome = :Y,
        ).identifiable === false

        # Collider Y -> R_Y makes MAR invalid on graph
        g_mnar = DiGraph(3)
        add_edge!(g_mnar, 1, 2)  # A -> Y
        add_edge!(g_mnar, 2, 3)  # Y -> R_Y
        names_mnar = Dict(1 => :A, 2 => :Y, 3 => :R_Y)
        miss_claim = MissingnessSpec(:Y; regime = :mar, conditioning_set = [:A])
        # A is invalid in adjustment, or even with W:
        g_mnar2 = DiGraph(4)
        add_edge!(g_mnar2, 1, 2)
        add_edge!(g_mnar2, 2, 4)  # Y -> R_Y
        add_edge!(g_mnar2, 3, 2)  # W -> Y
        names_mnar2 = Dict(1 => :A, 2 => :Y, 3 => :W, 4 => :R_Y)
        miss_w = MissingnessSpec(:Y; regime = :mar, conditioning_set = [:W])
        cert = certify_missingness(
            miss_w; graph = g_mnar2, node_names = names_mnar2, treatment = :A, outcome = :Y,
        )
        @test cert.identifiable === false
        @test cert.status === :unidentified

        id_res = identify(g, TotalEffectQuery(:A, :Y); node_names = names, missingness = miss_w)
        @test id_res.missingness.identifiable === true
    end

    @testset "TemporalUnrolling selection recoverability" begin
        spec = TemporalDAGSpec(
            nodes = [
                TemporalNodeSpec(:G; temporal_support = GlobalSupport()),
                TemporalNodeSpec(:E; temporal_support = FromOnsetSupport(1)),
                TemporalNodeSpec(:W),
                TemporalNodeSpec(:A),
                TemporalNodeSpec(:Y),
                TemporalNodeSpec(:S),
            ],
            edges = [
                (:G, :W, 0),
                (:G, :S, 0),
                (:E, :S, 0),
                (:W, :A, 0),
                (:W, :Y, 0),
                (:W, :S, 0),
                (:A, :Y, 0),
                (:A, :S, 0),
                (:W, :W, 1),
                (:Y, :Y, 1),
            ],
        )
        u = unroll_temporal_dag(spec, 2)

        # Open paths through W[1] and G -> W[0] -> Y[0] -> Y[1]
        biased = certify_selection(u, (:A, 1), (:Y, 1), (:S, 1))
        @test biased.recoverable === false
        @test biased.status === :selection_biased
        @test biased.selection_nodes == [Symbol("S[1]")]

        # Adjusting for enduring :G and pointwise (:W, 1) recovers the effect
        rec = certify_selection(u, (:A, 1), (:Y, 1), (:S, 1); adjustment = [:G, (:W, 1)])
        @test rec.recoverable === true
        @test rec.status === :recoverable_adjusted
        @test Set(rec.adjustment_set) == Set([:G, Symbol("W[1]")])

        # Symbol labels and SelectionSpec work interchangeably
        rec_sym = certify_selection(
            u, Symbol("A[1]"), Symbol("Y[1]"), SelectionSpec(Symbol("S[1]"));
            adjustment = [:G, Symbol("W[1]")],
        )
        @test rec_sym.recoverable === true
        @test rec_sym.status === :recoverable_adjusted

        # Enduring node addressed as (Symbol, Int) when active vs before onset
        @test certify_selection(u, (:E, 1), (:Y, 1), (:S, 1)).status === :selection_biased
        @test certify_selection(u, (:E, 0), (:Y, 1), (:S, 1)).status === :missing_nodes

        found = find_selection_adjustment(u, (:A, 1), (:Y, 1), (:S, 1))
        @test found !== nothing
        @test Symbol("W[1]") in found
        @test certify_selection(u, (:A, 1), (:Y, 1), (:S, 1); adjustment = found).recoverable === true

        # Forbidding W[1] leaves no valid joint adjustment set
        @test find_selection_adjustment(u, (:A, 1), (:Y, 1), (:S, 1); forbidden = [(:W, 1)]) === nothing
        @test find_selection_adjustment(u, (:E, 0), (:Y, 1), (:S, 1)) === nothing
    end
end

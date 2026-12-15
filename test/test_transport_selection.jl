using CausalDynamics
using Graphs
using Test

function _brute_force_has_selection_adjustment(
    g::AbstractGraph,
    names::Dict{Int, Symbol},
    treatment::Symbol,
    outcome::Symbol,
    selection_nodes::Vector{Symbol};
    forbidden::Vector{Symbol} = Symbol[],
)
    sym_to_idx = Dict{Symbol, Int}(v => k for (k, v) in names)
    A_idx = sym_to_idx[treatment]
    Y_idx = sym_to_idx[outcome]
    S_set = Set{Int}(sym_to_idx[s] for s in selection_nodes)
    forb_set = Set{Int}(sym_to_idx[f] for f in forbidden if haskey(sym_to_idx, f))
    desc_A = get_descendants(g, A_idx)
    pool = Symbol[
        names[v] for v in sort!(collect(keys(names)))
        if v != A_idx && v != Y_idx && !(v in S_set) && !(v in forb_set) && !(v in desc_A)
    ]
    n = length(pool)
    for mask in 0:((1 << n) - 1)
        cand = Symbol[pool[i] for i in 1:n if isodd(mask >> (i - 1))]
        cert = certify_selection(g, names, treatment, outcome, selection_nodes; adjustment = cand)
        cert.recoverable || continue
        cand_idx = Set{Int}(sym_to_idx[c] for c in cand)
        is_valid_adjustment_set(g, A_idx, Y_idx, cand_idx) && return true
    end
    return false
end

@testset "Bareinboim-Pearl S-admissibility transport and polynomial selection search" begin
    @testset "Trivial transportability: S -> A -> Y" begin
        g = DiGraph(3)
        add_edge!(g, 1, 2)  # S -> A
        add_edge!(g, 2, 3)  # A -> Y
        names = Dict(1 => :S, 2 => :A, 3 => :Y)

        q = TransportQuery(:A, :Y, [:S]; source = :site_1, target = :site_2)
        res = identify(g, q; node_names = names, criterion = :s_admissible)
        @test res.identifiable === true
        @test res.identification_status === :identified
        @test res.strategy === :transport_trivial
        @test isempty(res.adjustment)
        @test :transportability in res.assumptions
        @test :trivial_transportability in res.assumptions

        cert = certify_transport(g, q; node_names = names)
        @test cert.identifiable === true
        @test cert.strategy === :transport_trivial
        @test isempty(cert.adjustment)

        # With source confounder W unrelated to S: still trivial transportability, source adjusts for W
        g_src = DiGraph(4)
        add_edge!(g_src, 1, 2)  # S -> A
        add_edge!(g_src, 2, 3)  # A -> Y
        add_edge!(g_src, 4, 2)  # W -> A
        add_edge!(g_src, 4, 3)  # W -> Y
        names_src = Dict(1 => :S, 2 => :A, 3 => :Y, 4 => :W)
        res_src = certify_transport(g_src, TransportQuery(:A, :Y, [:S]); node_names = names_src)
        @test res_src.identifiable === true
        @test res_src.identification_status === :identified
        @test res_src.strategy === :transport_trivial
        @test res_src.adjustment == [:W]

        # With unobserved source confounder U -> A, U -> Y: transport is trivial in G_bar(A) but source is not backdoor-identified
        g_unobs = DiGraph(4)
        add_edge!(g_unobs, 1, 2)  # S -> A
        add_edge!(g_unobs, 2, 3)  # A -> Y
        add_edge!(g_unobs, 4, 2)  # U -> A
        add_edge!(g_unobs, 4, 3)  # U -> Y
        obs_names = Dict(1 => :S, 2 => :A, 3 => :Y)
        res_unobs = certify_transport(g_unobs, TransportQuery(:A, :Y, [:S]); node_names = obs_names)
        @test res_unobs.identifiable === false
        @test res_unobs.identification_status === :not_identified_by_procedure
        @test res_unobs.strategy === :transport_trivial
        @test :source_not_backdoor_identifiable in res_unobs.assumptions
    end

    @testset "S-admissible reweighting: S -> W -> Y, W -> A -> Y" begin
        g = DiGraph(4)
        add_edge!(g, 1, 2)  # S -> W
        add_edge!(g, 2, 3)  # W -> A
        add_edge!(g, 2, 4)  # W -> Y
        add_edge!(g, 3, 4)  # A -> Y
        names = Dict(1 => :S, 2 => :W, 3 => :A, 4 => :Y)

        q = TransportQuery(:A, :Y, [:S]; source = :source, target = :target)
        res = identify(g, q; node_names = names, criterion = :s_admissible)
        @test res.identifiable === true
        @test res.identification_status === :identified
        @test res.strategy === :transport_s_admissible
        @test res.adjustment == [:W]
        @test :transportability in res.assumptions
        @test :s_admissibility in res.assumptions

        cert = certify_transport(g, q; node_names = names)
        @test cert.identifiable === true
        @test cert.strategy === :transport_s_admissible
        @test cert.adjustment == [:W]

        # Integer-indexed unnamed graph
        res_int = certify_transport(g, TransportQuery(3, 4, [1]))
        @test res_int.identifiable === true
        @test res_int.strategy === :transport_s_admissible
        @test res_int.adjustment == [2]

        # Separate source confounder C plus shifted effect modifier W (S -> W -> Y, C -> A, C -> Y)
        g2 = DiGraph(5)
        add_edge!(g2, 1, 2)  # S -> W
        add_edge!(g2, 2, 5)  # W -> Y
        add_edge!(g2, 3, 4)  # C -> A
        add_edge!(g2, 3, 5)  # C -> Y
        add_edge!(g2, 4, 5)  # A -> Y
        names2 = Dict(1 => :S, 2 => :W, 3 => :C, 4 => :A, 5 => :Y)
        res2 = certify_transport(g2, TransportQuery(:A, :Y, [:S]); node_names = names2)
        @test res2.identifiable === true
        @test res2.identification_status === :identified
        @test res2.strategy === :transport_s_admissible
        @test Set(res2.adjustment) == Set([:W, :C])
    end

    @testset "Non-transportable selection diagrams via S-admissibility" begin
        # Direct edge S -> Y
        g_direct = DiGraph(3)
        add_edge!(g_direct, 1, 3)  # S -> Y
        add_edge!(g_direct, 2, 3)  # A -> Y
        names_direct = Dict(1 => :S, 2 => :A, 3 => :Y)

        res_direct = certify_transport(g_direct, TransportQuery(:A, :Y, [:S]); node_names = names_direct)
        @test res_direct.identifiable === false
        @test res_direct.identification_status === :not_identified_by_procedure
        @test res_direct.strategy === :transport_s_admissible
        @test isempty(res_direct.adjustment)
        @test :direct_selection_to_outcome in res_direct.assumptions

        # Post-treatment mediator: S -> M with A -> M -> Y
        g_med = DiGraph(4)
        add_edge!(g_med, 1, 3)  # S -> M
        add_edge!(g_med, 2, 3)  # A -> M
        add_edge!(g_med, 3, 4)  # M -> Y
        names_med = Dict(1 => :S, 2 => :A, 3 => :M, 4 => :Y)

        res_med = certify_transport(g_med, TransportQuery(:A, :Y, [:S]); node_names = names_med)
        @test res_med.identifiable === false
        @test res_med.identification_status === :not_identified_by_procedure
        @test res_med.strategy === :transport_s_admissible
        @test isempty(res_med.adjustment)
        @test :post_treatment_selection_mediator in res_med.assumptions
        @test :unblocked_selection_path in res_med.assumptions

        # Unobserved path S -> U -> Y
        g_lat = DiGraph(4)
        add_edge!(g_lat, 1, 2)  # S -> U
        add_edge!(g_lat, 2, 4)  # U -> Y
        add_edge!(g_lat, 3, 4)  # A -> Y
        names_lat = Dict(1 => :S, 3 => :A, 4 => :Y)

        res_lat = certify_transport(g_lat, TransportQuery(:A, :Y, [:S]); node_names = names_lat)
        @test res_lat.identifiable === false
        @test res_lat.identification_status === :not_identified_by_procedure
        @test :unblocked_selection_path in res_lat.assumptions

        # Backward compatibility and criterion validation
        @test identify(g_direct, TransportQuery(:A, :Y, [:S]); node_names = names_direct).strategy === :transport_backdoor
        @test_throws ArgumentError identify(g_direct, TransportQuery(:A, :Y, [:S]); node_names = names_direct, criterion = :unknown)
    end

    @testset "Small-graph parity between find_selection_adjustment, certify_selection, and brute force" begin
        # 1. Collider A -> S <- Y (unrecoverable)
        g1 = DiGraph(3)
        add_edge!(g1, 1, 2); add_edge!(g1, 1, 3); add_edge!(g1, 2, 3)
        n1 = Dict(1 => :A, 2 => :Y, 3 => :S)

        # 2. Proxy selection A -> S <- W -> Y (recoverable via [:W])
        g2 = DiGraph(4)
        add_edge!(g2, 1, 2); add_edge!(g2, 1, 4); add_edge!(g2, 3, 2); add_edge!(g2, 3, 4)
        n2 = Dict(1 => :A, 2 => :Y, 3 => :W, 4 => :S)

        # 3. Joint backdoor + selection with collider C in ancestral closure of S:
        #    C -> A, C -> Y, U1 -> A, U1 -> Z, U2 -> Z, U2 -> C, Z -> S
        g3 = DiGraph(7)
        add_edge!(g3, 3, 1); add_edge!(g3, 3, 2)  # C -> A, C -> Y
        add_edge!(g3, 4, 1); add_edge!(g3, 4, 5)  # U1 -> A, U1 -> Z
        add_edge!(g3, 6, 5); add_edge!(g3, 6, 3)  # U2 -> Z, U2 -> C
        add_edge!(g3, 5, 7)                       # Z -> S
        n3 = Dict(1 => :A, 2 => :Y, 3 => :C, 5 => :Z, 7 => :S) # U1(4), U2(6) latent

        # 4. Unrecoverable collider trap: U1 -> A, U1 -> Z, U2 -> Z, U2 -> Y, Z -> S (U1, U2 latent)
        g4 = DiGraph(6)
        add_edge!(g4, 3, 1); add_edge!(g4, 3, 5)  # U1 -> A, U1 -> Z
        add_edge!(g4, 4, 5); add_edge!(g4, 4, 2)  # U2 -> Z, U2 -> Y
        add_edge!(g4, 5, 6)                       # Z -> S
        add_edge!(g4, 1, 2)                       # A -> Y
        n4 = Dict(1 => :A, 2 => :Y, 5 => :Z, 6 => :S)

        for (g, names) in ((g1, n1), (g2, n2), (g3, n3), (g4, n4))
            expected = _brute_force_has_selection_adjustment(g, names, :A, :Y, [:S])
            found = find_selection_adjustment(g, names, :A, :Y, [:S])
            @test (found !== nothing) == expected
            if found !== nothing
                cert = certify_selection(g, names, :A, :Y, [:S]; adjustment = found)
                @test cert.recoverable === true
                sym_to_idx = Dict(v => k for (k, v) in names)
                @test is_valid_adjustment_set(g, sym_to_idx[:A], sym_to_idx[:Y], Set(sym_to_idx[s] for s in found))
                # Verify inclusion-minimality: no proper subset of size len-1 is valid
                for i in eachindex(found)
                    sub = Symbol[found[j] for j in eachindex(found) if j != i]
                    sub_cert = certify_selection(g, names, :A, :Y, [:S]; adjustment = sub)
                    sub_bd = is_valid_adjustment_set(
                        g, sym_to_idx[:A], sym_to_idx[:Y], Set(sym_to_idx[s] for s in sub),
                    )
                    @test !(sub_cert.recoverable && sub_bd)
                end
            end
        end
    end

    @testset "25-node graph with size-4 minimal selection separator" begin
        # Nodes:
        #   1 = A, 2 = Y, 3 = S
        #   4..7 = W1..W4 (each W_i -> Y and W_i -> U_i -> S, plus W1 -> A)
        #   8..11 = U1..U4 (latent / unnamed so pa(S) = {U1..U4} cannot be adjusted)
        #   12..25 = D1..D14 (chain of 14 observed ancestors of A -> 18 relevant candidates > 14)
        g = DiGraph(25)
        add_edge!(g, 1, 2)   # A -> Y
        add_edge!(g, 1, 3)   # A -> S
        add_edge!(g, 4, 1)   # W1 -> A
        for i in 1:4
            w = 3 + i        # 4..7
            u = 7 + i        # 8..11
            add_edge!(g, w, 2)  # W_i -> Y
            add_edge!(g, w, u)  # W_i -> U_i
            add_edge!(g, u, 3)  # U_i -> S
        end
        for d in 12:24
            add_edge!(g, d, d + 1)
        end
        add_edge!(g, 25, 1)  # D14 -> A

        names_partial = Dict{Int, Symbol}(1 => :A, 2 => :Y, 3 => :S)
        for i in 1:4
            names_partial[3 + i] = Symbol("W", i)
        end
        for d in 12:25
            names_partial[d] = Symbol("D", d - 11)
        end

        found = find_selection_adjustment(g, names_partial, :A, :Y, [:S])
        @test found !== nothing
        @test Set(found) == Set([:W1, :W2, :W3, :W4])
        @test length(found) == 4

        cert = certify_selection(g, names_partial, :A, :Y, [:S]; adjustment = found)
        @test cert.recoverable === true
        @test cert.status === :recoverable_adjusted

        # Removing any one of the 4 nodes breaks recoverability
        for drop in found
            sub = Symbol[x for x in found if x != drop]
            sub_cert = certify_selection(g, names_partial, :A, :Y, [:S]; adjustment = sub)
            @test sub_cert.recoverable === false
            @test sub_cert.status === :selection_biased
        end

        # Same 25-node graph with all nodes named and U1..U4 passed via `forbidden`
        names_full = copy(names_partial)
        for i in 1:4
            names_full[7 + i] = Symbol("U", i)
        end
        found_forb = find_selection_adjustment(
            g, names_full, :A, :Y, [:S]; forbidden = [:U1, :U2, :U3, :U4],
        )
        @test found_forb !== nothing
        @test Set(found_forb) == Set([:W1, :W2, :W3, :W4])

        # Unrecoverable 26-node variant: add latent U5 -> Y, U5 -> S
        g_bad = DiGraph(26)
        for e in Graphs.edges(g)
            add_edge!(g_bad, Graphs.src(e), Graphs.dst(e))
        end
        add_edge!(g_bad, 26, 2)  # U5 -> Y
        add_edge!(g_bad, 26, 3)  # U5 -> S
        @test find_selection_adjustment(g_bad, names_partial, :A, :Y, [:S]) === nothing
    end
end

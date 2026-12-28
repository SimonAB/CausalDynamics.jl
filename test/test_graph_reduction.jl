using CausalDynamics
using Graphs
using SparseArrays
using Test

@testset "Sparse-matrix DAG reduction (P3.6)" begin
    @testset "_boolean_closure" begin
        A0 = sparse(Int[], Int[], Bool[], 0, 0)
        T0 = CausalDynamics._boolean_closure(A0)
        @test size(T0) == (0, 0)
        @test nnz(T0) == 0

        # Chain 1 -> 2 -> 3 -> 4
        A = sparse([1, 2, 3], [2, 3, 4], trues(3), 4, 4)
        T = CausalDynamics._boolean_closure(A)
        for i in 1:4, j in 1:4
            @test T[i, j] == (i <= j)
        end

        # Diamond 1 -> 2, 1 -> 3, 2 -> 4, 3 -> 4
        Ad = sparse([1, 1, 2, 3], [2, 3, 4, 4], trues(4), 4, 4)
        Td = CausalDynamics._boolean_closure(Ad)
        @test Td[1, 4] === true
        @test Td[2, 3] === false
        @test Td[4, 1] === false

        # Long chain and branching DAG reachability agree with an independent
        # breadth-first reference, including the closure diagonal.
        n = 96
        edges = [(i, i + 1) for i in 1:(n - 1)]
        append!(edges, [(i, i + 3) for i in 1:(n - 3) if isodd(i)])
        Ab = sparse(first.(edges), last.(edges), trues(length(edges)), n, n)
        Tb = CausalDynamics._boolean_closure(Ab)
        gb = SimpleDiGraph(Ab)
        for source in 1:n
            seen = falses(n)
            seen[source] = true
            queue = [source]
            head = 1
            while head <= length(queue)
                v = queue[head]
                head += 1
                for child in outneighbors(gb, v)
                    if !seen[child]
                        seen[child] = true
                        push!(queue, child)
                    end
                end
            end
            @test all(Tb[source, target] == seen[target] for target in 1:n)
        end
    end

    @testset "Verma–Pearl latent_project primitives" begin
        # Chain A -> M -> Y marginalising M yields A -> Y
        cg_chain = CausalGraph(
            [(1, 2), (2, 3)];
            node_names = Dict(1 => :A, 2 => :M, 3 => :Y),
        )
        p_chain = latent_project(cg_chain, [:A, :Y])
        @test nv(p_chain) == 2
        @test ne(p_chain) == 1
        @test has_edge(p_chain, 1, 2)
        @test isempty(CausalDynamics.bidirected_edges(p_chain))
        @test get_node_names(p_chain) == Dict(1 => :A, 2 => :Y)

        # Order preservation and deduplication of keep
        p_rev = latent_project(cg_chain, [:Y, :A, :Y])
        @test nv(p_rev) == 2
        @test get_node_names(p_rev) == Dict(1 => :Y, 2 => :A)
        @test has_edge(p_rev, 2, 1)
        @test !has_edge(p_rev, 1, 2)

        # Fork A <- U -> Y marginalising U yields A <-> Y
        cg_fork = CausalGraph(
            [(1, 2), (1, 3)];
            node_names = Dict(1 => :U, 2 => :A, 3 => :Y),
        )
        p_fork = latent_project(cg_fork, [:A, :Y])
        @test nv(p_fork) == 2
        @test ne(p_fork) == 0
        @test CausalDynamics.bidirected_edges(p_fork) == [(1, 2)]

        # Bow / confounded: A -> Y, A <- U1 <-> U2 -> Y marginalising U1, U2 yields A -> Y and A <-> Y
        cg_bow = CausalGraph(
            [(1, 2), (3, 1), (4, 2)];
            node_names = Dict(1 => :A, 2 => :Y, 3 => :U1, 4 => :U2),
            bidirected = [(:U1, :U2)],
        )
        p_bow = latent_project(cg_bow, [:A, :Y])
        @test nv(p_bow) == 2
        @test ne(p_bow) == 1
        @test has_edge(p_bow, 1, 2)
        @test CausalDynamics.bidirected_edges(p_bow) == [(1, 2)]

        # Mixed A <-> U -> Y marginalising U yields A <-> Y
        cg_mixed = CausalGraph(
            [(2, 3)];
            node_names = Dict(1 => :A, 2 => :U, 3 => :Y),
            bidirected = [(:A, :U)],
        )
        p_mixed = latent_project(cg_mixed, [:A, :Y])
        @test nv(p_mixed) == 2
        @test ne(p_mixed) == 0
        @test CausalDynamics.bidirected_edges(p_mixed) == [(1, 2)]

        # Validation errors
        @test_throws ArgumentError latent_project(cg_chain, Symbol[])
        @test_throws ArgumentError latent_project(cg_chain, [:A, :missing])
        @test_throws ArgumentError latent_project(CausalGraph([(1, 2)]), [:A])
    end

    @testset "m-separation and Shpitser–Pearl identify preservation" begin
        # 1=Z, 2=U1, 3=U2, 4=A, 5=M, 6=Y, 7=W; U1 <-> U2
        cg = CausalGraph(
            [(1, 4), (1, 7), (2, 4), (2, 5), (3, 5), (3, 6), (4, 5), (5, 6), (7, 6)];
            node_names = Dict(1 => :Z, 2 => :U1, 3 => :U2, 4 => :A, 5 => :M, 6 => :Y, 7 => :W),
            bidirected = [(:U1, :U2)],
        )
        keep = [:Z, :A, :M, :Y, :W]
        proj = latent_project(cg, keep)
        orig_idx = Dict(:Z => 1, :A => 4, :M => 5, :Y => 6, :W => 7)
        proj_idx = Dict(s => i for (i, s) in enumerate(keep))

        # Verify exact m-separation equivalence across all pairs and conditioning subsets of kept nodes
        for a_i in 1:length(keep), b_i in (a_i + 1):length(keep)
            x_sym, y_sym = keep[a_i], keep[b_i]
            others = [s for s in keep if s != x_sym && s != y_sym]
            for mask in 0:((1 << length(others)) - 1)
                cond_syms = [others[k] for k in eachindex(others) if (mask & (1 << (k - 1))) != 0]
                sep_orig = m_separated(
                    cg.graph,
                    CausalDynamics.bidirected_edges(cg),
                    orig_idx[x_sym],
                    orig_idx[y_sym],
                    Int[orig_idx[s] for s in cond_syms],
                )
                sep_proj = m_separated(
                    proj.graph,
                    CausalDynamics.bidirected_edges(proj),
                    proj_idx[x_sym],
                    proj_idx[y_sym],
                    Int[proj_idx[s] for s in cond_syms],
                )
                @test sep_orig == sep_proj
            end
        end

        # Frontdoor with explicit U: U -> X, U -> Y, X -> M -> Y
        cg_fd = CausalGraph(
            [(1, 2), (1, 4), (2, 3), (3, 4)];
            node_names = Dict(1 => :U, 2 => :X, 3 => :M, 4 => :Y),
        )
        proj_fd = latent_project(cg_fd, [:X, :M, :Y])
        @test is_identifiable(proj_fd, :X, :Y) === true
        res_fd = identify(proj_fd, :X, :Y)
        @test res_fd.identifiable === true
        @test res_fd.strategy === :shpitser_pearl_id

        # Bow with explicit U: U -> X, U -> Y, X -> Y -> non-identifiable after projection
        cg_bow = CausalGraph(
            [(1, 2), (1, 3), (2, 3)];
            node_names = Dict(1 => :U, 2 => :X, 3 => :Y),
        )
        proj_bow = latent_project(cg_bow, [:X, :Y])
        @test is_identifiable(proj_bow, :X, :Y) === false
        res_bow = identify(proj_bow, :X, :Y)
        @test res_bow.identifiable === false
        @test res_bow.identification_status === :proved_nonidentifiable

        # Napkin graph with extra latent U_extra -> Z marginalised out
        # W -> Z -> X -> Y, W <-> X, W <-> Y, U_extra -> Z
        cg_napkin = CausalGraph(
            [(1, 2), (2, 3), (3, 4), (5, 2)];
            node_names = Dict(1 => :W, 2 => :Z, 3 => :X, 4 => :Y, 5 => :U_extra),
            bidirected = [(:W, :X), (:W, :Y)],
        )
        proj_napkin = latent_project(cg_napkin, [:W, :Z, :X, :Y])
        @test is_identifiable(cg_napkin, :X, :Y) === true
        @test is_identifiable(proj_napkin, :X, :Y) === true
    end

    @testset "contract_groups" begin
        # Acyclic contraction: A1 -> A2 -> B1 -> B2 -> C, A1 <-> B2, A1 <-> A2
        cg = CausalGraph(
            [(1, 2), (2, 3), (3, 4), (4, 5)];
            node_names = Dict(1 => :A1, 2 => :A2, 3 => :B1, 4 => :B2, 5 => :C),
            bidirected = [(:A1, :B2), (:A1, :A2)],
        )
        q1 = contract_groups(cg, [:A => [:A1, :A2], :B => [:B1, :B2]])
        @test q1 isa CausalGraph
        @test nv(q1) == 3
        @test get_node_names(q1) == Dict(1 => :A, 2 => :B, 3 => :C)
        @test has_edge(q1, 1, 2)
        @test has_edge(q1, 2, 3)
        @test ne(q1) == 2
        @test CausalDynamics.bidirected_edges(q1) == [(1, 2)]

        # Dict{Symbol, Symbol} syntax gives identical quotient
        q2 = contract_groups(cg, Dict(:A1 => :A, :A2 => :A, :B1 => :B, :B2 => :B))
        @test q2 isa CausalGraph
        @test get_node_names(q2) == Dict(1 => :A, 2 => :B, 3 => :C)
        @test CausalDynamics.bidirected_edges(q2) == [(1, 2)]

        # Induced 2-cycle: A1 -> B1, B2 -> A2
        cg_2cyc = CausalGraph(
            [(1, 3), (4, 2)];
            node_names = Dict(1 => :A1, 2 => :A2, 3 => :B1, 4 => :B2),
        )
        @test_throws ArgumentError contract_groups(cg_2cyc, [:A => [:A1, :A2], :B => [:B1, :B2]])
        res_2cyc = contract_groups(cg_2cyc, [:A => [:A1, :A2], :B => [:B1, :B2]]; allow_cycles = true)
        @test res_2cyc.is_acyclic === false
        @test !CausalDynamics.is_dag(res_2cyc.graph)
        @test res_2cyc.feedback_pairs == [(:A, :B)]
        @test res_2cyc.names == [:A, :B]

        # Induced 3-cycle: A1 -> B1, B2 -> C1, C2 -> A2
        cg_3cyc = CausalGraph(
            [(1, 3), (4, 5), (6, 2)];
            node_names = Dict(1 => :A1, 2 => :A2, 3 => :B1, 4 => :B2, 5 => :C1, 6 => :C2),
        )
        @test_throws ArgumentError contract_groups(
            cg_3cyc,
            [:A => [:A1, :A2], :B => [:B1, :B2], :C => [:C1, :C2]],
        )
        res_3cyc = contract_groups(
            cg_3cyc,
            [:A => [:A1, :A2], :B => [:B1, :B2], :C => [:C1, :C2]];
            allow_cycles = true,
        )
        @test res_3cyc.is_acyclic === false
        @test !CausalDynamics.is_dag(res_3cyc.graph)
        @test isempty(res_3cyc.feedback_pairs)

        # Validation errors
        @test_throws ArgumentError contract_groups(cg, [:A => [:A1, :missing]])
        @test_throws ArgumentError contract_groups(cg, [:A => Symbol[]])
        @test_throws ArgumentError contract_groups(cg, [:A => [:A1], :B => [:A1]])
        @test_throws ArgumentError contract_groups(cg, [:C => [:A1, :A2]])
    end

    @testset "transitive_reduction" begin
        # A -> B -> C, A -> C with A <-> C
        cg = CausalGraph(
            [(1, 2), (2, 3), (1, 3)];
            node_names = Dict(1 => :A, 2 => :B, 3 => :C),
            bidirected = [(:A, :C)],
        )
        tr = transitive_reduction(cg)
        @test nv(tr) == 3
        @test ne(tr) == 2
        @test has_edge(tr, 1, 2)
        @test has_edge(tr, 2, 3)
        @test !has_edge(tr, 1, 3)
        @test CausalDynamics.bidirected_edges(tr) == [(1, 3)]
        @test get_node_names(tr) == Dict(1 => :A, 2 => :B, 3 => :C)

        # Longer shortcut: A -> B -> C -> D, A -> D
        cg4 = CausalGraph(
            [(1, 2), (2, 3), (3, 4), (1, 4)];
            node_names = Dict(1 => :A, 2 => :B, 3 => :C, 4 => :D),
        )
        tr4 = transitive_reduction(cg4)
        @test ne(tr4) == 3
        @test !has_edge(tr4, 1, 4)
    end

    @testset "TemporalUnrolling + query_keep_set + latent_project" begin
        spec = TemporalDAGSpec(
            [:W, :A, :M, :Y],
            [(:W, :A, 0), (:W, :Y, 1), (:A, :M, 0), (:M, :Y, 1), (:A, :Y, 1)],
        )
        u = unroll_temporal_dag(spec, 1)
        q = TemporalEffectQuery(:A, :Y, 0, 1)

        ks = query_keep_set(u, q)
        @test Symbol("A[0]") in ks
        @test Symbol("Y[1]") in ks
        @test Symbol("W[0]") in ks
        @test Symbol("M[0]") in ks

        proj_q = latent_project(u, q)
        res_q = identify(proj_q, Symbol("A[0]"), Symbol("Y[1]"))
        @test res_q.identifiable === true
        @test Symbol("W[0]") in res_q.adjustment

        # Project onto endpoints using (Symbol, Int) tuples; W[0] fork induces A[0] <-> Y[1]
        proj_end = latent_project(u, [(:A, 0), (:Y, 1)])
        @test nv(proj_end) == 2
        @test has_edge(proj_end, 1, 2)
        @test CausalDynamics.bidirected_edges(proj_end) == [(1, 2)]

        # Contract on TemporalUnrolling and transitive reduction
        cg_c = contract_groups(u, [:W_all => [(:W, 0), (:W, 1)]])
        @test cg_c isa CausalGraph
        @test :W_all in values(get_node_names(cg_c))

        tr_u = transitive_reduction(u)
        a0 = findfirst(==(Symbol("A[0]")), [get_node_names(tr_u)[i] for i in 1:nv(tr_u)])
        y1 = findfirst(==(Symbol("Y[1]")), [get_node_names(tr_u)[i] for i in 1:nv(tr_u)])
        @test !has_edge(tr_u, a0, y1)

        # query_keep_set on CausalGraph with bidirected neighbours
        cg_bidir = CausalGraph(
            [(1, 2), (2, 3), (4, 5)];
            node_names = Dict(1 => :A, 2 => :M, 3 => :Y, 4 => :Z, 5 => :B),
            bidirected = [(:A, :Z)],
        )
        ks_cg = query_keep_set(cg_bidir, TotalEffectQuery(:A, :Y))
        @test Set(ks_cg) == Set([:A, :M, :Y, :Z])
        @test !(:B in ks_cg)
    end
end

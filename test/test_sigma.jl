using Test
using Graphs
using CausalDynamics

@testset "σ-separation on directed mixed graphs" begin
    @testset "Conditioning within and outside an SCC" begin
        g = DiGraph(4)
        for (i, j) in [(1,2), (2,3), (3,2), (3,4)]
            add_edge!(g, i, j)
        end
        report = sigma_separation_report(g, 1, 3, [2])
        @test !report.separated
        @test report.walk == [1,2,3]
        @test only(report.triples).reason === :conditioned_tails_within_component
        @test report.components == [[1],[2,3],[4]]
        @test replay_sigma_witness(g, report)
        blocked = sigma_separation_report(g, 1, 4, [3])
        @test blocked.separated
        @test any(t -> t.reason === :conditioned_tail_leaves_component, blocked.blocked_triples)
        @test replay_sigma_witness(g, blocked)

        acyclic = acyclify(g)
        @test !is_cyclic(acyclic.directed)
        @test acyclic.bidirected == [(2,3)]
        @test acyclic.directed_origins[(1,3)] == [(1,2)]
        @test !has_edge(acyclic.directed, 2, 4)
    end

    @testset "Open walks may revisit vertices" begin
        g = DiGraph(4)
        for e in [(1,2), (2,3), (3,2), (2,4)]
            add_edge!(g, e...)
        end
        actual = sigma_separation_report(g, 1, 4, ())
        walk_edges = [SigmaEdge(i,j,false,true) for (i,j) in [(1,2), (2,3), (3,2), (2,4)]]
        triples = [SigmaTriple(t, false, true, :unconditioned_noncollider)
                   for t in [(1,2,3), (2,3,2), (3,2,4)]]
        repeated = SigmaSeparationReport(false, [1,2,3,2,4], walk_edges, triples,
                                         SigmaTriple[], actual.components, actual.certificate)
        @test replay_sigma_witness(g, repeated)
        repeated.edges[2] = SigmaEdge(2,3,true,true)
        @test !replay_sigma_witness(g, repeated)
    end

    @testset "Exhaustive three-vertex mixed graphs" begin
        directed_pairs = [(i,j) for i in 1:3 for j in 1:3 if i != j]
        pairs = [(1,2), (1,3), (2,3)]
        for mask in 0:63
            g = DiGraph(3)
            for (k,e) in enumerate(directed_pairs)
                isodd(mask >> (k-1)) && add_edge!(g, e...)
            end
            for bmask in 0:7
                bidirected = [e for (k,e) in enumerate(pairs) if isodd(bmask >> (k-1))]
                for (i,j) in pairs
                    remaining = 6-i-j
                    for z in ((), (remaining,))
                        direct = sigma_separated(g, bidirected, i, j, z)
                        @test direct == sigma_separated(g, bidirected, i, j, z; method = :acyclification)
                        if isempty(bidirected) && !is_cyclic(g)
                            @test direct == d_separated(g, i, j, collect(Int,z))
                        end
                    end
                end
            end
        end
    end
end

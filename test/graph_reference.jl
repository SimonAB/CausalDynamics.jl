# Run separately with CausalInference 0.19.4 in the active environment.
using Test, Graphs, CausalDynamics, Random
import CausalInference as CI

function check_graph(g)
    for x in vertices(g), y in vertices(g)
        x == y && continue
        other = setdiff(collect(vertices(g)), [x, y])
        for mask in 0:(2^length(other) - 1)
            z = Set{Int}(v for (i, v) in enumerate(other) if isodd(mask >> (i - 1)))
            @test d_separated(g, x, y, z) == CI.dsep(g, x, y, z)
            @test is_valid_adjustment_set(g, x, y, z) == CI.alt_test_backdoor(g, x, y, z)
            @test frontdoor_adjustment_set(g, x, y, z) ==
                (CI.find_frontdoor_adjustment(g, Set([x]), Set([y]), z, z) !== false)
        end
        for (listed, minimal, reference) in (
            (find_all_adjustment_sets, backdoor_adjustment_set, CI.list_backdoor_adjustment),
            (list_frontdoor_adjustment_sets, find_min_frontdoor_adjustment_set, CI.list_frontdoor_adjustment),
        )
            expected = Set(reference(g, Set([x]), Set([y])))
            actual = listed(g, x, y)
            @test length(actual) == length(expected) && Set(actual) == expected
            m = minimal(g, x, y)
            @test isempty(expected) ? isnothing(m) :
                m in expected && !any(s -> s ⊊ m, expected)
        end
        largest = CI.find_frontdoor_adjustment(g, Set([x]), Set([y]))
        @test find_frontdoor_adjustment_set(g, x, y) == (largest === false ? nothing : largest)
    end
end

@testset "DAGs through four vertices up to relabelling, plus seeded larger DAGs" begin
    rng = Xoshiro(134)
    for n in 2:7
        edges = [(i, j) for i in 1:n for j in (i + 1):n]
        masks = n <= 4 ? (0:(2^length(edges) - 1)) : rand(rng, 0:(2^length(edges) - 1), 8)
        for mask in masks
            g = DiGraph(n)
            for (i, (u, v)) in enumerate(edges)
                isodd(mask >> (i - 1)) && add_edge!(g, u, v)
            end
            check_graph(g)
        end
    end
end

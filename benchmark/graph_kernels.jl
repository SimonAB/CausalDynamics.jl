# Run from the book environment with Julia 1.13 and CausalInference 0.19.4.
using Graphs, Statistics
import CausalDynamics as CD
import CausalInference as CI

function measure(label, f, repetitions)
    first_call = @timed f()
    samples = [@timed(f()) for _ in 1:repetitions]
    println(label, " first_s=", round(first_call.time; digits=4),
        " median_us=", round(1e6 * median(s.time for s in samples); digits=2),
        " bytes=", median(s.bytes for s in samples))
end

function compare_kernels(n)
    g = path_digraph(n)
    x, y = 1, n
    empty = Set{Int}()
    @assert CD.d_separated(g, x, y, empty) == CI.dsep(g, x, y, empty)
    @assert CD.find_frontdoor_adjustment_set(g, x, y) ==
        CI.find_frontdoor_adjustment(g, Set([x]), Set([y]))
    println("Chain with ", n, " vertices")
    measure("native d-separation", () -> CD.d_separated(g, x, y, empty), 100)
    measure("reference d-separation", () -> CI.dsep(g, x, y, empty), 100)
    measure("native backdoor", () -> CD.backdoor_adjustment_set(g, x, y), 100)
    measure("reference backdoor", () -> CI.find_min_backdoor_adjustment(g, x, y), 100)
    measure("native frontdoor", () -> CD.find_frontdoor_adjustment_set(g, x, y), 100)
    measure("reference frontdoor", () -> CI.find_frontdoor_adjustment(g, Set([x]), Set([y])), 100)
    if n <= 12
        measure("native enumeration", () -> CD.list_frontdoor_adjustment_sets(g, x, y), 10)
        measure("reference enumeration", () -> collect(CI.list_frontdoor_adjustment(g, Set([x]), Set([y]))), 10)
    end
end

compare_kernels(12)
compare_kernels(200)

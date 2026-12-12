# Run from the CDCS root with Julia 1.13:
#   julia --project=. --threads=auto packages/CausalDynamics.jl/benchmark/temporal_identification.jl
using Statistics
using Graphs: ne
import CausalDynamics as CD

function measure(label, f, repetitions)
    first_call = @timed f()
    samples = [@timed(f()) for _ in 1:repetitions]
    println(label,
        " first_s=", round(first_call.time; digits = 4),
        " median_us=", round(1e6 * median(sample.time for sample in samples); digits = 2),
        " median_bytes=", median(sample.bytes for sample in samples),
    )
end

function benchmark_spec(; unrelated_components = 8)
    nodes = CD.TemporalNodeSpec[
        CD.TemporalNodeSpec(:Z),
        CD.TemporalNodeSpec(:A),
        CD.TemporalNodeSpec(:Y),
    ]
    edges = CD.LaggedEdge[
        CD.LaggedEdge(:Z, :Z, 1),
        CD.LaggedEdge(:A, :A, 1),
        CD.LaggedEdge(:Y, :Y, 1),
        CD.LaggedEdge(:Z, :A, 0),
        CD.LaggedEdge(:Z, :Y, 0),
        CD.LaggedEdge(:A, :Y, 0),
    ]

    # Disconnected recurrent components make explicit unrolling pay for graph
    # regions that cannot affect the treatment-outcome query.
    for i in 1:unrelated_components
        source = Symbol("N", i)
        target = Symbol("R", i)
        push!(nodes, CD.TemporalNodeSpec(source), CD.TemporalNodeSpec(target))
        push!(edges,
            CD.LaggedEdge(source, source, 1),
            CD.LaggedEdge(target, target, 1),
            CD.LaggedEdge(source, target, 0),
        )
    end
    return CD.TemporalDAGSpec(; nodes, edges)
end

function same_identification_answer(left, right)
    return (
        left.strategy == right.strategy &&
        left.identifiable == right.identifiable &&
        left.identification_status == right.identification_status &&
        left.adjustment == right.adjustment &&
        Set(left.temporal_nodes) == Set(right.temporal_nodes) &&
        left.graph_hash == right.graph_hash &&
        left.semantic_fingerprint == right.semantic_fingerprint
    )
end

function compare_query(spec, query, horizon; repetitions = 10)
    unrolling = CD.unroll_temporal_dag(spec, horizon)
    direct_result = CD.identify(spec, query; horizon)
    unrolled_result = CD.identify(unrolling, query)
    @assert same_identification_answer(direct_result, unrolled_result) (
        query = query, horizon, direct_result, unrolled_result,
    )

    direct_adjustment = CD.temporal_backdoor_adjustment_nodes(spec, query; horizon)
    unrolled_adjustment = CD.temporal_backdoor_adjustment_nodes(
        unrolling, query.treatment, query.t_treat, query.outcome, query.t_outcome,
    )
    @assert direct_adjustment == unrolled_adjustment (
        query = query, horizon, direct_adjustment, unrolled_adjustment,
    )

    graph_size = (nodes = length(unrolling.index_node), edges = ne(unrolling.graph))
    println("horizon=", horizon, " query=", query, " graph=", graph_size)
    measure("identify(spec; horizon)", () -> CD.identify(spec, query; horizon), repetitions)
    measure("identify(unrolling)", () -> CD.identify(unrolling, query), repetitions)
    measure("unroll + identify", () -> CD.identify(CD.unroll_temporal_dag(spec, horizon), query), repetitions)
    measure("adjustment(spec; horizon)",
        () -> CD.temporal_backdoor_adjustment_nodes(spec, query; horizon), repetitions)
    measure("adjustment(unrolling)",
        () -> CD.temporal_backdoor_adjustment_nodes(
            unrolling, query.treatment, query.t_treat, query.outcome, query.t_outcome,
        ), repetitions)
    measure("unroll + adjustment",
        () -> CD.temporal_backdoor_adjustment_nodes(
            CD.unroll_temporal_dag(spec, horizon),
            query.treatment, query.t_treat, query.outcome, query.t_outcome,
        ), repetitions)
end

function benchmark_temporal_identification(; horizons = (40, 120, 300), repetitions = 10)
    spec = benchmark_spec()
    for horizon in horizons
        horizon ≥ 4 || throw(ArgumentError("benchmark horizons must be at least 4"))
        queries = (
            (:early, CD.TemporalEffectQuery(:A, :Y, 1, 2)),
            (:late, CD.TemporalEffectQuery(:A, :Y, horizon - 1, horizon)),
        )
        for (label, query) in queries
            println("\ncase=", label)
            compare_query(spec, query, horizon; repetitions)
        end
    end
    return nothing
end

benchmark_temporal_identification()

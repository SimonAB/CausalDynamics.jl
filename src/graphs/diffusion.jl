export diffusion_graphs

# A row of loading_support lists the independent drivers entering a coordinate.
function _shared_drivers(loading_support)
    n = size(loading_support, 1)
    return [(i, j) for i in 1:n for j in (i+1):n if
        any(k -> loading_support[i, k] && loading_support[j, k], axes(loading_support, 2))]
end

"""
    diffusion_graphs(names, A, L, times)

Construct conservative dependency diagrams for a continuous Markov diffusion
``dX = AX dt + L dW``. Assume independent initial coordinates at the first
visit, independent standard Brownian drivers independent of that state, and
all coordinates retained at every visit. Times must increase strictly.

Return `process`, `split` and `sampled` views. Each has a Graphs.jl `directed`
graph, `bidirected` pairs for possible shared noise, and `nodes` indexed in
time order, then coordinate order. Point nodes alternate with trajectory
nodes in the split view. An interval gives the closure of the intervening
open segment, whose endpoint limits exist by continuity.

A non-zero `A[i,j]` for distinct coordinates gives j → i. At visits, include
persistence and every reachable influence, and propagate each driver to
all coordinates it can reach in the interval. Cancellation can remove an
effect or covariance at a particular lag. Use [`linear_sde_transition`](@ref)
for the numerical law. The diagrams alone supply no identification certificate.

This Markov construction specialises the time partition in
[Boeken & Mooij, Definitions 10–11](https://arxiv.org/html/2406.01161v4#S5).
It does not marginalise arbitrary cyclic SCMs.
"""
function diffusion_graphs(names::AbstractVector{Symbol}, A::AbstractMatrix{<:Real},
                          L::AbstractMatrix{<:Real}, times::AbstractVector{<:Real})
    Base.require_one_based_indexing(names, A, L, times)
    n, m = length(names), length(times)
    n > 0 && allunique(names) || throw(ArgumentError("supply distinct coordinate names"))
    size(A) == (n, n) && size(L, 1) == n || throw(DimensionMismatch("expected n×n drift and n×k noise loading"))
    all(isfinite, A) && all(isfinite, L) || throw(ArgumentError("coefficients must be finite"))
    m ≥ 2 && all(isfinite, times) && all(k -> times[k] < times[k+1], 1:m-1) ||
        throw(ArgumentError("supply at least two finite, strictly increasing visit times"))
    visits = collect(times)
    process = SimpleDiGraph(n)
    for j in 1:n, i in 1:n
        i != j && !iszero(A[i, j]) && add_edge!(process, j, i)
    end
    # Row i records which starting coordinates can affect endpoint i.
    reach = falses(n, n)
    for j in 1:n
        reach[bfs_parents(process, j) .!= 0, j] .= true
        reach[j, j] = true
    end
    drivers = .!iszero.(L)
    direct_pairs = _shared_drivers(drivers)
    endpoint_pairs = _shared_drivers((reach * drivers) .> 0)
    split = SimpleDiGraph((2m-1)*n)
    sampled = SimpleDiGraph(m*n)
    split_pairs, sampled_pairs = Tuple{Int,Int}[], Tuple{Int,Int}[]
    for k in 1:m-1
        segment, endpoint = (2k-1)*n, k*n
        for i in 1:n
            add_edge!(split, segment-n+i, segment+i)
            add_edge!(split, segment+i, segment+n+i)
            for j in outneighbors(process, i)
                add_edge!(split, segment+i, segment+j)
            end
            for j in 1:n
                reach[j, i] && add_edge!(sampled, endpoint-n+i, endpoint+j)
            end
        end
        append!(split_pairs, ((segment+i, segment+j) for (i,j) in direct_pairs))
        append!(sampled_pairs, ((endpoint+i, endpoint+j) for (i,j) in endpoint_pairs))
    end
    points = [PointSupport(t) for t in visits]
    supports = TemporalSupport[]
    for k in 1:m-1
        push!(supports, points[k], IntervalSupport(promote(visits[k], visits[k+1])...))
    end
    push!(supports, last(points))
    nodes(ts) = [TemporalNodeSpec(name; temporal_support=t,
        value_representation=t isa PointSupport ? :state : :trajectory)
        for t in ts for name in names]
    return (
        process=(directed=process, bidirected=direct_pairs,
                 nodes=nodes([IntervalSupport(promote(first(visits), last(visits))...)])),
        split=(directed=split, bidirected=split_pairs, nodes=nodes(supports)),
        sampled=(directed=sampled, bidirected=sampled_pairs, nodes=nodes(points)),
    )
end

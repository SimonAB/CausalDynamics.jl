using Test, Graphs, LinearAlgebra, CausalDynamics

@testset "Diffusion graphs at different resolutions" begin
    A = [-0.4 -0.6; 0.8 -0.3]
    L = [0.2 0; 0 0.1]
    times = [0.0, 0.25, 1.0]
    p, s, v = diffusion_graphs([:P,:I], A, L, times)
    arcs(g) = Set((src(e), dst(e)) for e in edges(g.directed))
    @test arcs(p) == Set([(1,2),(2,1)])
    @test isempty(p.bidirected) && isempty(s.bidirected)
    @test arcs(s) == Set([(1,3),(2,4),(3,4),(4,3),(3,5),(4,6),
                          (5,7),(6,8),(7,8),(8,7),(7,9),(8,10)])
    @test arcs(v) == Set([(1,3),(1,4),(2,3),(2,4),(3,5),(3,6),(4,5),(4,6)])
    @test v.bidirected == [(3,4),(5,6)]
    @test p.nodes[1].temporal_support == IntervalSupport(0.0, 1.0)
    @test s.nodes[3].temporal_support == IntervalSupport(0.0, 0.25)
    @test s.nodes[3].value_representation == :trajectory
    @test s.nodes[5].temporal_support == PointSupport(0.25)
    @test [x.name for x in v.nodes] == repeat([:P,:I], 3)
    @test !is_cyclic(v.directed) && is_cyclic(s.directed)
    # One driver reaches both endpoints via a mediated path, but there is no
    # path in the reverse direction. A deterministic common parent adds no noise.
    chain = [0 0 0; 1 0 0; 0 1 0]
    g = diffusion_graphs([:a,:b,:c], chain, [0;1;0;;], [0,1])
    @test arcs(g.sampled) == Set([(1,4),(1,5),(1,6),(2,5),(2,6),(3,6)])
    @test g.sampled.bidirected == [(5,6)]
    @test isempty(diffusion_graphs([:a,:b,:c], chain, zeros(3,0), [0,1]).sampled.bidirected)
    shared = diffusion_graphs([:a,:b], zeros(2,2), ones(2,1), [0,1])
    @test shared.process.bidirected == [(1,2)]
    @test shared.split.bidirected == [(3,4)]
    @test shared.sampled.bidirected == [(3,4)]
    @test arcs(shared.sampled) == Set([(1,3),(2,4)])
    # Structural reachability need not survive a full turn numerically.
    turn = [-1 2π; -2π -1]
    @test has_edge(diffusion_graphs([:x,:y], turn, L, [0,1]).sampled.directed, 1, 4)
    @test abs(linear_sde_transition(turn, L, 1).F[2,1]) < 1e-14
    for bad in ([0], [0,0], [1,0], [0,Inf], [NaN,1])
        @test_throws ArgumentError diffusion_graphs([:a,:b], A, L, bad)
    end
    @test_throws ArgumentError diffusion_graphs([:a,:a], A, L, times)
    @test_throws ArgumentError diffusion_graphs([:a,:b], A, [NaN 0; 0 1], times)
    @test_throws DimensionMismatch diffusion_graphs([:a], A, L, times)
    @test_throws DimensionMismatch diffusion_graphs([:a,:b], A, ones(1,2), times)
end

using Random

@testset "Independent Lyapunov reference and graph coverage" begin
    rng = MersenneTwister(324)
    for n in 1:6, rep in 1:10
        A = randn(rng, n, n) .* (rand(rng, n, n) .< 0.24)
        A -= (opnorm(A) + 0.5) * I
        L = randn(rng, n, 3) .* (rand(rng, n, 3) .< 0.4)
        t = rand(rng) * 3
        law = linear_sde_transition(A, L, t)
        F = exp(A*t)
        # At stationarity V = F V F' + Q, independently of the block exponential.
        V = lyap(A, L*L')
        @test law.F ≈ F
        @test law.Q ≈ V - F*V*F' atol=1e-11
        @test eigmin(Symmetric(law.Q)) >= -1e-12
        g = diffusion_graphs(Symbol.("x", 1:n), A, L, [0.0, t]).sampled
        @test all(abs(F[i,j]) < 1e-12 || has_edge(g.directed, j, n+i)
                  for i in 1:n, j in 1:n)
        @test all(abs(law.Q[i,j]) < 1e-12 || (i+n, j+n) in g.bidirected
                  for i in 1:n for j in i+1:n)
    end
end

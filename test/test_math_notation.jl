using Test
using CausalDynamics
using Graphs

@testset "Mathematical notation sugar (→, ↔, ⫫)" begin
    @testset "Directed and bidirected CausalGraph construction" begin
        e1 = :W → :A
        e2 = :A ↔ :Y
        @test e1 isa DirectedEdgeSpec && e1.src === :W && e1.dst === :A
        @test e2 isa BidirectedEdgeSpec && e2.u === :A && e2.v === :Y

        cg = CausalGraph([:W, :A, :Y], [:W → :A, :W → :Y, :A → :Y])
        @test nv(cg) == 3 && ne(cg) == 3
        @test isempty(bidirected_edges(cg))
        id_res = identify(cg, :A, :Y)
        @test id_res.identification_status === :identified
        @test id_res.adjustment == [:W]

        cg_conf = CausalGraph([:A, :Y], [:A → :Y, :A ↔ :Y])
        @test length(bidirected_edges(cg_conf)) == 1
        id_non = identify(cg_conf, :A, :Y)
        @test id_non.identification_status === :proved_nonidentifiable
    end

    @testset "Dawid conditional independence (⫫)" begin
        projected = CausalGraph([:S, :Y], [:S ↔ :Y])
        @test !⫫(projected, 1, 2)
        @test ⫫(projected, 1, 2) == (:S ⫫ :Y)(projected)
        # Fork: A ← W → Y
        cg_fork = CausalGraph([:W, :A, :Y], [:W → :A, :W → :Y])
        @test !(⫫(cg_fork, :A, :Y))
        @test ⫫(cg_fork, :A, :Y, :W)
        @test ⫫(cg_fork, :A, :Y, [:W])
        @test !((:A ⫫ :Y)(cg_fork))
        @test ((:A ⫫ :Y) | :W)(cg_fork)
        @test ((:A ⫫ :Y) | [:W])(cg_fork)

        # Collider: A → S ← Y
        cg_col = CausalGraph([:A, :Y, :S], [:A → :S, :Y → :S])
        @test (:A ⫫ :Y)(cg_col)
        @test !(((:A ⫫ :Y) | :S)(cg_col))
    end

    @testset "@scm structural assignment with ≔ (Peters et al. 2017)" begin
        scm_u = @scm begin
            Z ≔ u
            X ≔ 0.5 * Z + u
            Y ≔ 0.8 * X + 0.4 * Z + u
        end
        scm_a = @scm begin
            Z := u
            X := 0.5 * Z + u
            Y := 0.8 * X + 0.4 * Z + u
        end
        vals_u = simulate_scm(scm_u, Dict(:Z => 2.0, :X => 1.0, :Y => 0.5))
        vals_a = simulate_scm(scm_a, Dict(:Z => 2.0, :X => 1.0, :Y => 0.5))
        @test vals_u == vals_a
        @test ⫫(scm_u, :Z, :Y, [:X]) == false
    end
end

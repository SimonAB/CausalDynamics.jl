using CausalDynamics
using Graphs
using Test

@testset "Assignment SCM authoring (@scm)" begin
    scm = @scm begin
        Z := u
        X := Z + u
        Y := Z + u
    end

    @test scm isa GraphSCM
    @test scm.names == [:Z, :X, :Y]
    @test Graphs.nv(scm.graph) == 3
    @test Graphs.has_edge(scm.graph, 1, 2)
    @test Graphs.has_edge(scm.graph, 1, 3)
    @test !Graphs.has_edge(scm.graph, 2, 3)

    values = simulate_scm(scm, Dict(:Z => 1.0, :X => 0.5, :Y => -0.25))
    @test values[:Z] == 1.0
    @test values[:X] == 1.5
    @test values[:Y] == 0.75

    # Same-world-age call site (scripts / demos that sample immediately after `@scm`).
    function sample_once(model)
        return simulate_scm(model, Dict(name => 0.0 for name in model.names))
    end
    @test sample_once(scm)[:Z] == 0.0

    chain = @scm begin
        X := u
        Z := X + u
        Y := Z + u
    end
    @test d_separated(chain.graph, 1, 3, Int[]) == false
    @test d_separated(chain.graph, 1, 3, [2]) == true

    collider = @scm begin
        X := u
        Y := u
        Z := X + Y + u
    end
    @test d_separated(collider.graph, 1, 2, Int[]) == true
    @test d_separated(collider.graph, 1, 2, [3]) == false

    eco = @scm begin
        R := u
        H := 0.5R + u
        S := 0.7R + 0.4H + u
    end
    @test variable_index(eco, :H) == 2
    intervened = intervene(eco, Do(:H => 2.0))
    @test !Graphs.has_edge(intervened.graph, 1, 2)
    @test intervened.names == eco.names
    cf = simulate_scm(intervened, Dict(:R => 0.0, :H => 0.0, :S => 0.0))
    @test cf[:H] == 2.0
    @test cf[:S] ≈ 0.8

    @testset "Caller scope, broadcasting, kwargs, and local bindings" begin
        local_model = let α = 2.0
            scale_shift(x; a = 1.0) = a * x + 0.5
            @scm begin
                X := u
                Y := α * sin.(X) + scale_shift(X; a = 3.0) + u
                Z := (let X = 1.0; X end) + sum(k for k in 1:2) + map(v -> v + 1, [0])[1] + u
            end
        end
        @test Graphs.has_edge(local_model.graph, 1, 2)
        @test !Graphs.has_edge(local_model.graph, 1, 3)
        @test !Graphs.has_edge(local_model.graph, 2, 3)

        vals = simulate_scm(local_model, Dict(:X => 0.5, :Y => 0.25, :Z => -0.5))
        @test vals[:X] == 0.5
        @test vals[:Y] ≈ 2.0 * sin(0.5) + (3.0 * 0.5 + 0.5) + 0.25
        @test vals[:Z] ≈ 1.0 + 3.0 + 1.0 - 0.5
    end

    @testset "Reject malformed assignments" begin
        @test_throws ArgumentError @macroexpand(@scm begin
            X = u
        end)
        @test_throws ArgumentError @macroexpand(@scm begin
            X := u
            X := 2u
        end)
        @test_throws ArgumentError @macroexpand(@scm begin
            X := X + u
        end)
        @test_throws ArgumentError @macroexpand(@scm begin
            X := Y + u
            Y := X + u
        end)
        @test_throws ArgumentError @eval @scm begin
            X := nonexistent_var_xyz + u
        end
        @test_throws ArgumentError CausalDynamics._authored_scm([:X], [:(Y + u)])
        @test_throws ArgumentError CausalDynamics._authored_scm([:X, :Y], [:(Y + u), :(X + u)])
    end
end

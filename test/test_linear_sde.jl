using Test, LinearAlgebra

@testset "Exact linear additive SDE transitions" begin
    for ω in (0.0, -2π)
        A = [-1.0 -ω; ω -1.0]
        tr = linear_sde_transition(A, 0.2Matrix{Float64}(I, 2, 2), 1.0;
                                   B=Matrix{Float64}(I, 2, 2), u=[1.0, 0.0])
        E = exp([A Matrix{Float64}(I, 2, 2); zeros(2, 4)])
        @test tr.F ≈ E[1:2, 1:2]
        @test tr.offset ≈ E[1:2, 3]
        @test tr.Q ≈ 0.02 * (-expm1(-2.0)) * Matrix{Float64}(I, 2, 2)
        @test eigmin(Symmetric(tr.Q)) >= 0
    end
    A = [0.0 1.0; 0.0 0.0]
    L = reshape([0.0, 1.0], 2, 1)
    tr = linear_sde_transition(A, L, 2; B=reshape([0, 1], 2, 1), u=[3])
    @test tr.F ≈ [1 2; 0 1]
    @test tr.offset ≈ [6, 6]
    @test tr.Q ≈ [8/3 2; 2 2]
    id = linear_sde_transition(A, L, 0)
    @test id.F == I
    @test iszero(id.Q) && iszero(id.offset)
    first = linear_sde_transition(A, L, 0.5; B=L, u=[2.0])
    second = linear_sde_transition(A, L, 1.5; B=L, u=[-1.0])
    both = compose_transitions(first, second)
    pw = piecewise_linear_sde_transition(A, L, [0.5, 1.5], [[2.0], [-1.0]]; B=L)
    @test pw.F ≈ both.F
    @test pw.Q ≈ tr.Q
    @test pw.offset ≈ second.F * first.offset + second.offset
    @test pw.offset != compose_transitions(second, first).offset
    @test pw.duration == 2
    whole = linear_sde_transition(A, L, 2.0; B=L, u=[2.0])
    halves = piecewise_linear_sde_transition(A, L, [0.5, 1.5], [[2.0], [2.0]]; B=L)
    @test whole.offset ≈ halves.offset
    @test whole.Q ≈ halves.Q
    @test piecewise_linear_sde_transition(A, L, Float64[], Vector{Float64}[]; B=L).F == I
    for T in (Float32, Float64)
        stable = linear_sde_transition(reshape(T[-1], 1, 1), reshape(T[2], 1, 1), T(10000))
        @test eltype(stable.F) == T
        @test stable.F[1] ≈ zero(T) atol=eps(T)
        @test stable.Q[1] ≈ T(2) rtol=10eps(T)
        driven = linear_sde_transition(reshape(T[-1], 1, 1), zeros(T, 1, 0), T(10000);
                                      B=ones(T, 1, 1), u=T[3])
        @test driven.offset[1] ≈ T(3) rtol=10eps(T)
        @test iszero(driven.Q)
    end
    @test eltype(linear_sde_transition(zeros(Float16, 1, 1), ones(Float16, 1, 1), Float16(2)).F) == Float32
    @test_throws ArgumentError linear_sde_transition(zeros(BigFloat, 1, 1), ones(BigFloat, 1, 1), big"2.0")
    @test eltype(linear_sde_transition(zeros(Int, 1, 1), ones(Int, 1, 1), 2).F) == Float64
    @test_throws DimensionMismatch linear_sde_transition(ones(2, 3), ones(2, 1), 1)
    @test_throws DimensionMismatch linear_sde_transition(A, ones(1, 1), 1)
    @test_throws DimensionMismatch linear_sde_transition(A, L, 1; B=L, u=[1, 2])
    @test_throws ArgumentError linear_sde_transition(A, L, -1)
    @test_throws ArgumentError linear_sde_transition(A, L, Inf)
    @test_throws ArgumentError linear_sde_transition(A, L, NaN)
    @test_throws ArgumentError linear_sde_transition(A, L, 1; B=L)
    @test_throws ArgumentError linear_sde_transition(A, L, 1; B=L, u=[Inf])
    @test_throws ArgumentError linear_sde_transition(fill(NaN, 2, 2), L, 1)
    @test_throws DimensionMismatch piecewise_linear_sde_transition(A, L, [1.0], []; B=L)
    @test_throws DimensionMismatch compose_transitions(tr, linear_sde_transition(zeros(1, 1), ones(1, 1), 1))
end

@testset "Prescribe a coordinate or initialise it once" begin
    names = [:P, :I]
    A, L = [-1 0; 1 0], [1 0; 0 2]
    pin = linear_sde_transition(names, A, L, 2, do_pin(:P, 3))
    initial = linear_sde_transition(names, A, L, 2, do_ic(:P, 3))
    @test pin.F ≈ [0 0; 0 1]
    @test pin.offset ≈ [3,6]
    @test pin.Q ≈ [0 0; 0 8]
    @test initial.offset ≈ [3exp(-2), 3(1-exp(-2))]
    @test initial.Q[1,1] > 0
    @test A == [-1 0; 1 0] && L == [1 0; 0 2]
    free = linear_sde_transition(A, L, 1)
    window = compose_transitions(compose_transitions(free, pin), free)
    @test window.offset[1] ≈ 3exp(-1)
    @test window.Q[1,1] ≈ free.Q[1,1]
    @test iszero(window.F[1,:])
    @test linear_sde_transition(names, A, L, 0, do_pin(:P, 3)).offset == [3,0]
    @test_throws ArgumentError linear_sde_transition(names, A, L, 1, do_pin(:Z, 0))
    @test_throws ArgumentError linear_sde_transition(names, A, L, 1, do_ic(:I, Inf))
    @test_throws ArgumentError linear_sde_transition([:I,:I], A, L, 1, do_pin(:I, 0))
    @test_throws DimensionMismatch linear_sde_transition([:I], A, L, 1, do_pin(:I, 0))
end

@testset "Hard constraints and overflow" begin
    held = linear_sde_transition([:P, :I], [-0.4 -0.6; 0.8 -0.3],
                                 [0.2 0; 0 0.1], 10000.0, do_pin(:I, 1.5))
    @test held.offset[2] == 1.5
    @test held.offset[1] ≈ -2.25
    @test iszero(held.F[2,:]) && iszero(held.Q[2,:]) && iszero(held.Q[:,2])
    @test_throws ArgumentError linear_sde_transition(zeros(1,1), fill(1e200,1,1), 1)
end

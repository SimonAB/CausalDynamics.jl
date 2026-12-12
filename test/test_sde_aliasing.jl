module SDEAliasingTests
using Test
include("../examples/sde_aliasing.jl")

@testset "Sampling aliasing and input ranking" begin
    decay, rotation = sde_transition.((0.0, -2π), 1.0)
    for model in (decay, rotation)
        @test model.F ≈ exp(-1) * I atol=1e-12
        @test model.Q ≈ 0.02 * (1 - exp(-2)) * I atol=1e-12
    end
    half_decay, half_rotation = sde_transition.((0.0, -2π), 0.5)
    @test half_decay.F ≈ exp(-0.5) * I atol=1e-12
    @test half_rotation.F ≈ -half_decay.F atol=1e-12
    @test half_rotation.Q ≈ half_decay.Q atol=1e-12

    # Independent check by integrating the damped sine and cosine.
    gain = 1 - exp(-1)
    @test decay.B ≈ gain * I atol=1e-12
    @test rotation.B ≈ gain / (1 + 4π^2) * [1 2π; -2π 1] atol=1e-12
    @test decay.B[1, 1] > decay.B[1, 2]
    @test rotation.B[1, 1] < rotation.B[1, 2]
end
end

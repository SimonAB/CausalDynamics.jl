# Run with julia --project=. examples/sde_aliasing.jl
using LinearAlgebra

# dX = (A X + u) dt + 0.2 dW. The upper right block integrates exp(A s)
# over the interval, so its columns give the responses to constant unit inputs.
function sde_transition(ω, h)
    A = [-1.0 -ω; ω -1.0]
    E = exp(h * [A I; zeros(2, 4)])
    # Rotation preserves isotropic noise, leaving only exp(-2s) in the integral.
    Q = 0.02 * (-expm1(-2h)) * Matrix(I, 2, 2)
    return (F = E[1:2, 1:2], B = E[1:2, 3:4], Q = Q)
end

if abspath(PROGRAM_FILE) == @__FILE__
    # No numerical integration step. Observe at 1 or 1/2, apply inputs over [0,1].
    for ω in (0.0, -2π)
        unit = sde_transition(ω, 1.0)
        half = sde_transition(ω, 0.5)
        println("ω = ", ω, ", untreated means from (1,0) at 1 and 1/2:")
        println(unit.F[:, 1], " and ", half.F[:, 1])
        # Equal endpoint variances make every upper-tail probability increase
        # strictly with the mean, including P(X₁(1) ≥ 0.10) from zero.
        println("X₁ means from zero under inputs 1 and 2: ", unit.B[1, :])
    end
end

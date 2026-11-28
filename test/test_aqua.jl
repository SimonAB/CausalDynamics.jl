# SPDX-License-Identifier: MIT

using Aqua
using CausalDynamics
using Test

@testset "Aqua.jl" begin
    Aqua.test_all(
        CausalDynamics;
        ambiguities = false,
        deps_compat = (
            check_extras = false,
        ),
    )
end

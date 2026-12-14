# Run separately in an environment with the optional SciML solver packages.
using Test, CausalDynamics, OrdinaryDiffEq, StochasticDiffEq, DelayDiffEq
using JumpProcesses, DiffEqNoiseProcess, SciMLBase, Random

@testset "Native SciML path problems" begin
    m = DynamicSCM([PathMechanism(:X; initial=1, parents=[:X],
        history=:current, drift=(t,h,p) -> -h(:X)^2)], (0, 1))
    sol = solve_dscm(m, Tsit5(); abstol=1e-9, reltol=1e-9)
    @test sol.u[end][1] ≈ 0.5 atol=1e-7
    @test solve_dscm(m, Tsit5(); interventions=do_pin(:X, 2)).u[end][1] == 2
    @test_throws ArgumentError sciml_problem(m; interventions=do_path(:X, 0; interval=(0.2,0.7)))
    delayed = DynamicSCM([PathMechanism(:X; initial=1, parents=[:X],
        prehistory=t->1, drift=(t,h,p)->h(:X,t-1))], (0,2))
    d = solve_dscm(delayed, MethodOfSteps(Tsit5()); constant_lags=(1.0,), abstol=1e-9, reltol=1e-9)
    @test d.u[end][1] ≈ 3.5 atol=1e-6
    @test abs(d.u[end][1] - solve_dscm(delayed; dt=0.005).values[1,end]) < 0.005
    brownian = DynamicSCM([PathMechanism(:X; history=:current, diffusion=(W=1.,)),
        PathMechanism(:Y; history=:current, diffusion=(W=2.,))], (0,1))
    ref = solve_dscm(brownian; rng=Xoshiro(41), dt=1/64)
    b = solve_dscm(brownian, EM(); dt=1/64, replay=ref.replay)
    @test b.u[end] ≈ ref.values[:,end]
    j = JumpDriver(:event; intensity=3.0, bound=3.0)
    count = DynamicSCM([PathMechanism(:N; history=:current, jumps=(event=1,))],(0,2); jump_drivers=[j])
    trajectory = solve_dscm(count, SSAStepper(); rng=Xoshiro(75))
    @test issorted(first.(trajectory.u)) && isinteger(trajectory.u[end][1])
    @test trajectory.u[end][1] > 0
    sdde = DynamicSCM([PathMechanism(:X; initial=1, parents=[:X], prehistory=t->1,
        drift=(t,h,p)->h(:X,t-1), diffusion=(W=0.1,))], (0,2))
    @test sciml_problem(sdde; constant_lags=(1.0,)) isa SciMLBase.SDDEProblem
end

@testset "Random nonlinear decay compared with independent adaptive integration" begin
    rng = Xoshiro(413)
    errors = Float64[]
    for _ in 1:24
        a, b = rand(rng, 2)
        m = DynamicSCM([PathMechanism(:X; history=:current, parents=[:X],
            initial=0.5+rand(rng), drift=(t,h,p)->-a*h(:X)-b*h(:X)^3)], (0,1))
        target = solve_dscm(m, Tsit5(); abstol=1e-10, reltol=1e-10).u[end][1]
        runs = dscm_refinement(m; dt=1/64)
        err = abs(runs.fine.values[1,end]-target)
        @test err < abs(runs.coarse.values[1,end]-target)
        push!(errors,err)
    end
    @info "Nonlinear endpoint discrepancy at dt=1/128" maximum(errors)
    @test maximum(errors) < 0.01
end
@testset "Stochastic delay" begin
    sdde = DynamicSCM([PathMechanism(:X; initial=1, parents=[:X], prehistory=t->1,
        drift=(t,h,p)->h(:X,t-1), diffusion=(W=0.1,))], (0,2))
    s = solve_dscm(sdde; dt=1/64,rng=Xoshiro(14))
    native = solve_dscm(sdde,MethodOfSteps(EM());dt=1/64,constant_lags=(1.,),replay=s.replay)
    @test native.u[end][1] ≈ last(s.values) atol=0.002
end
@testset "Mixed noise" begin
    driver = JumpDriver(:hit;intensity=3.0,bound=3.0)
    m = DynamicSCM([PathMechanism(:X;history=:current, diffusion=(W=0.1,),jumps=(hit=1.,))],(0,2);
                   jump_drivers=[driver])
    path = solve_dscm(m,EM();dt=1/64,rng=Xoshiro(72))
    @test isfinite(path.u[end][1])
end

@testset "Rejected adaptive trials do not enter delayed history" begin
    # On [0,1], X = 1 + sin(71t)/71. The second interval reads the
    # accepted first interval and integrates cos(71t)*(1+sin(71(t-1))/71).
    m = DynamicSCM([PathMechanism(:X; initial=1, parents=[:X], prehistory=t->1,
        drift=(t,h,p)->cos(71t)*h(:X,t-1))],(0,2))
    s = solve_dscm(m, MethodOfSteps(Tsit5()); dt=0.9, constant_lags=(1.0,),
                   abstol=1e-10, reltol=1e-10)
    reference = 1 + sin(142)/71 + (cos(71)-cos(213))/(4*71^2) - sin(71)/142
    @test s.stats.nreject > 0
    @test s.u[end][1] ≈ reference atol=1e-7
end

using CausalDynamics
using Random: Xoshiro
using Statistics: mean, var
using Test

@testset "Nonlinear DSCM" begin
    @testset "History and numerical refinement" begin
        nonlinear = DynamicSCM([
            PathMechanism(:x; initial=1, parents=[:x], drift=(t, h, p) -> h(:x)^2),
        ], (0, 0.5))
        ref = dscm_refinement(nonlinear; dt=0.05)
        @test last(ref.coarse.values) < last(ref.fine.values) < 2
        @test abs(last(ref.fine.values) - 2) < 0.07
        @test ref.max_abs_error[:x] > 0
        @test ref.coarse.replay === ref.fine.replay

        delayed = DynamicSCM([
            PathMechanism(:x; initial=1, parents=[:x], prehistory=t -> 1,
                          drift=(t, h, p) -> h(:x, t - 1)),
        ], (0, 1.5))
        approximate = solve_dscm(delayed; dt=0.005, saveat=[0.8, 1.11])
        @test path_value(approximate, :x, 1) ≈ 2.0
        @test path_value(approximate, :x, 1.5) ≈ 2.625 atol=0.002
        @test approximate.saved[1, 1] ≈ 1.8
        @test approximate.t == solve_dscm(delayed; dt=0.005).t

        distributed = DynamicSCM([
            PathMechanism(:x; initial=2),
            PathMechanism(:y; parents=[:x], drift=(t, h, p) ->
                history_integral(h, (h, s) -> h(:x, s), t - 0.2, t; panels=8)),
        ], (0, 1))
        @test path_value(solve_dscm(distributed), :y, 1) ≈ 0.4

        lookahead = DynamicSCM([
            PathMechanism(:x; parents=[:x], drift=(t, h, p) -> h(:x, t + 0.01)),
        ], (0, 1))
        @test_throws DSCMSolverError solve_dscm(lookahead)
        undeclared = DynamicSCM([PathMechanism(:x; drift=(t, h, p) -> h(:x))], (0, 1))
        @test_throws DSCMSolverError solve_dscm(undeclared)
        @test_throws ArgumentError DynamicSCM([PathMechanism(:x; parents=[:missing])], (0, 1))
        @test_throws DSCMSolverError solve_dscm(nonlinear; explosion_limit=1.1)
        @test_throws DSCMSolverError solve_dscm(nonlinear; dt=0.01, max_steps=10)
    end

    @testset "Scheduled interventions and stopping rules" begin
        model = DynamicSCM([
            PathMechanism(:x; initial=1.0, prehistory=t -> 1.0, drift=1.0),
            PathMechanism(:y; drift=(t, h, p) -> h(:x), parents=[:x]),
        ], (0, 1))
        pin = solve_dscm(model; dt=0.125, interventions=do_pin(:x, 2.0))
        reset = solve_dscm(model; dt=0.125, interventions=do_ic(:x, 2.0))
        audit = path_certificate(pin)
        @test certificate_status(audit) == :conditional
        @test audit.context.unchanged == (:y,)
        @test audit.context.changed == (:x,)
        @test audit.evidence.replay === pin.replay
        @test audit.context.regime != path_certificate(reset).context.regime
        @test_throws ArgumentError solve_dscm(model; interventions=do_path(:x,1; breakpoints=[1.5]))
        @test_throws ArgumentError solve_dscm(model; interventions=do_path(:x,(t,h,p)->t; breakpoints=[0.5]))
        @test path_value(pin, :x, 1) == 2.0
        @test path_value(reset, :x, 1) == 3.0
        @test path_value(reset, :x, 0; side=:left) == 1.0
        @test path_value(pin, :y, 1) == 2.0
        regimen = do_path(:x, (t, h, p) -> t < 0.5 ? 4.0 : 8.0;
            interval=(0.25, 0.75), breakpoints=[0.5],
            left=(t, h, p) -> t <= 0.5 ? 4.0 : 8.0)
        solution = solve_dscm(model; dt=0.125, interventions=regimen)
        @test path_value(solution, :x, 0.25; side=:left) == 1.25
        @test path_value(solution, :x, 0.25) == 4.0
        @test path_value(solution, :x, 0.5; side=:left) == 4.0
        @test path_value(solution, :x, 0.5) == 8.0
        @test path_value(solution, :x, 1) == 8.25
        stopped = solve_dscm(model; dt=0.125, interventions=do_drift(:x, -1.0;
            trigger=(t, h, p) -> h(:x) >= 1.375, information_set=[:x]))
        @test stopped.diagnostics.starts == [0.375]
        @test path_value(stopped, :x, 1) == 0.75
        @test_throws ArgumentError solve_dscm(model; interventions=(do_pin(:x, 2), regimen))
        @test_throws DSCMSolverError solve_dscm(model;
            interventions=do_path(:x, (t, h, p) -> h(:y)))
        permissioned = DynamicSCM(model; permitted_interventions=Dict(:x => [:ic]))
        @test_throws ArgumentError solve_dscm(permissioned; interventions=do_pin(:x, 2))
    end

    @testset "Common Poisson candidates, history and Brownian paths" begin
        pulse = JumpDriver(:pulse; intensity=0.8, bound=2.0, mark=z -> 2z)
        program = DynamicSCM([
            PathMechanism(:n; jumps=(pulse=1,)),
            PathMechanism(:x; parents=[:n], jumps=(pulse=(t, h, p, mark) -> mark + h(:n),),
                          diffusion=(W=1.0,), drift=(t, h, p) -> h(:n, t - 0.2)),
            PathMechanism(:w; diffusion=(W=1.0,)),
        ], (0, 1); jump_drivers=[pulse])
        replay = DSCMReplay([0.0, 1.0], Dict(:W => [0.0, 0.3]), Dict(:W => 0x00000000000000ff),
            Dict(:pulse => [DSCMCandidate(0.25, 0.1, 0.2), DSCMCandidate(0.5, 1.2, 0.6),
                            DSCMCandidate(0.75, 0.4, 0.8)]), Dict(:pulse => 2.0))
        factual = solve_dscm(program; dt=0.01, replay)
        high = solve_dscm(program; dt=0.013, replay, interventions=do_intensity(:pulse, 1.5))
        low = solve_dscm(program; dt=0.01, replay, interventions=do_intensity(:pulse, 0.2))
        @test [e.time for e in factual.events] == [0.25, 0.75]
        @test [e.time for e in high.events] == [0.25, 0.5, 0.75]
        @test [e.time for e in low.events] == [0.25]
        @test path_value(high, :n, 0.50; side=:left) == 1
        @test path_value(high, :n, 0.50) == 2
        @test path_value(factual, :x, 0.75) - path_value(factual, :x, 0.75; side=:left) ≈ 2.6
        @test path_value(factual, :w, 0.5) ≈ path_value(high, :w, 0.5)
        @test path_value(factual, :w, 1) ≈ 0.3
        @test path_value(factual, :x, 1) ≈ 3.90 atol=0.021
        @test_throws DSCMSolverError solve_dscm(program; replay, interventions=do_intensity(:pulse, 2.1))
        suppressed = solve_dscm(program; dt=0.01, replay,
            interventions=do_path(:n, 7.0; interval=(0.25, 0.75)))
        @test path_value(suppressed, :n, 0.25; side=:left) == 0
        @test path_value(suppressed, :n, 0.25) == 7
        @test path_value(suppressed, :n, 0.75; side=:left) == 7
        @test path_value(suppressed, :n, 0.75) == 8
        @test path_value(suppressed, :x, 0.25) -
              path_value(suppressed, :x, 0.25; side=:left) ≈ 0.4
        noise_changed = solve_dscm(program; dt=0.01, replay,
            interventions=do_diffusion(:w, (; W=2.0)))
        @test path_value(noise_changed, :w, 1) ≈ 0.6
        @test noise_changed.values[1:2, :] == factual.values[1:2, :]

        example = dscm_example()
        solution = solve_dscm(example; rng=Xoshiro(18))
        y = observe_dscm(example, solution, :Y, 1, (0.1, 0.2))
        @test y.P ≈ path_value(solution, :P, 1) + 0.1
        @test y.I ≈ path_value(solution, :I, 1) + 0.2
    end

    @testset "Endpoint laws against independent references" begin
        rng = Xoshiro(45635)
        T = 1.0
        transition = linear_sde_transition(reshape([-0.7], 1, 1), reshape([0.6], 1, 1), T)
        model = DynamicSCM([
            PathMechanism(:x; initial=1.0, parents=[:x], drift=(t, h, p) -> -0.7h(:x),
                          diffusion=(W=0.6,)),
        ], (0, T))
        samples = [path_value(solve_dscm(model; rng, dt=0.02), :x, T) for _ in 1:750]
        @test abs(mean(samples) - transition.F[1, 1]) < 0.07
        @test abs(var(samples) - transition.Q[1, 1]) < 0.04

        birth = JumpDriver(:birth; intensity=0.8, bound=0.8)
        death = JumpDriver(:death; intensity=(t, h, p) -> min(10.0, 0.5h(:n)),
                           parents=[:n], bound=10.0)
        counts = DynamicSCM([PathMechanism(:n; initial=3, jumps=(birth=1, death=-1))],
                            (0, T); jump_drivers=[birth, death])
        samples = [path_value(solve_dscm(counts; rng, dt=0.1), :n, T) for _ in 1:750]
        # Immigration–death mean, with intensity cap inactive at every sampled endpoint.
        @test all(n -> 0 <= n <= 20 && isinteger(n), samples)
        @test abs(mean(samples) - (3exp(-0.5T) + 1.6(1 - exp(-0.5T)))) < 0.2
    end
end

@testset "Thinning, count uncertainty and history-dependent jump diffusion" begin
    rng = Xoshiro(482)
    events = JumpDriver(:encounter; intensity=1.5,bound=2.0)
    m = DynamicSCM([PathMechanism(:N; jumps=(encounter=1,))], (0,1);
                   jump_drivers=[events])
    counts = [last(solve_dscm(m; dt=0.25,rng).values) for i in 1:1200]
    se = sqrt(var(counts)/length(counts))
    @info "Poisson count at unit time" estimate=mean(counts) se
    @test abs(mean(counts)-1.5) < 4se
    @test abs(var(counts)-1.5) < 0.25
    mixed = DynamicSCM([
        PathMechanism(:X; initial=1, parents=[:X], diffusion=(W=0.1,),
            drift=(t,h,p)->-0.5h(:X,t-0.125), jumps=(encounter=0.25,)),
        PathMechanism(:N; jumps=(encounter=1,))], (0,1); jump_drivers=[events])
    s = solve_dscm(mixed; rng,dt=1/64)
    @test solve_dscm(mixed; replay=s.replay,dt=1/64).values == s.values
    control = solve_dscm(mixed; replay=s.replay,dt=1/64,
                         interventions=do_intensity(:encounter,0))
    @test all(iszero,control.values[2,:])
    @test all(isfinite,s.values)
end

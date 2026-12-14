module CausalDynamicsDSCMSciMLExt

import SciMLBase
using Random: default_rng
import CausalDynamics as CD

function _start_state(model, interventions)
    schedule = CD._dscm_schedule(model, interventions)
    all(a -> a.kind == :ic || (a.kind == :path && a.value isa Real &&
        a.interval == (0.0, Inf) && isnothing(a.trigger) && isempty(a.breakpoints) &&
        isnothing(a.left)), schedule) ||
        throw(ArgumentError("the SciML adapter accepts baseline resets and sustained constant pins"))
    u0 = [m.initial for m in model.mechanisms]
    pinned = Set{Symbol}()
    for a in schedule
        u0[model.spec.index[a.variable]] = CD._dscm_real(a.value, 0.0, "intervention")
        a.kind == :path && push!(pinned, a.variable)
    end
    return u0, pinned, schedule
end

function _native_coefficients(model, pinned, delayed)
    columns = Dict(w => j for (j, w) in pairs(model.drivers))
    function drift!(du, u, hist, p, t)
        past(i, s, side) = hist(p, s; idxs=i)
        for (i, m) in pairs(model.mechanisms)
            if m.name in pinned
                du[i] = 0.0
            else
                h = CD._dscm_history(model, t, u, past, m.parents;
                                     current_only=!delayed || m.history == :current)
                du[i] = CD._dscm_real(CD._dscm_eval(m.drift, t, h, p), t, "drift")
            end
        end
        return nothing
    end
    function diffusion!(du, u, hist, p, t)
        past(i, s, side) = hist(p, s; idxs=i)
        fill!(du, 0.0)
        for (i, m) in pairs(model.mechanisms)
            m.name in pinned && continue
            h = CD._dscm_history(model, t, u, past, m.parents;
                                 current_only=!delayed || m.history == :current)
            for (w, coefficient) in m.diffusion
                du[i, columns[w]] =
                    CD._dscm_real(CD._dscm_eval(coefficient, t, h, p), t, "diffusion")
            end
        end
        return nothing
    end
    return drift!, diffusion!
end

function CD.sciml_problem(model::CD.DynamicSCM; interventions=(), constant_lags=(),
                         replay=nothing, jump_mode::Symbol=:auto, rng=default_rng())
    jump_mode in (:auto, :constant, :variable) ||
        throw(ArgumentError("jump_mode must be :auto, :constant or :variable"))
    u0, pinned, schedule = _start_state(model, interventions)
    delayed = !isempty(constant_lags)
    all(lag -> isfinite(lag) && lag > 0, constant_lags) ||
        throw(ArgumentError("constant lags must be finite and positive"))
    delayed || all(m -> m.history == :current, model.mechanisms) ||
        throw(ArgumentError("declare history=:current, supply constant_lags or use solve_dscm"))
    has_jumps = !isempty(model.jump_drivers)
    stochastic = !isempty(model.drivers)
    if has_jumps && (delayed || !isnothing(replay))
        throw(ArgumentError("use solve_dscm for history-dependent jumps or coupled Poisson replay"))
    end
    if !stochastic && !isnothing(replay)
        throw(ArgumentError("this SciML problem has no Brownian drivers"))
    end
    drift!, diffusion! = _native_coefficients(model, pinned, delayed)
    drift_current!(du, u, p, t) = drift!(du, u, nothing, p, t)
    diffusion_current!(du, u, p, t) = diffusion!(du, u, nothing, p, t)
    p = model.parameters
    tspan = model.tspan
    function prehistory(p, t; idxs=nothing)
        return isnothing(idxs) ? [CD._dscm_prehistory(m, t) for m in model.mechanisms] :
               CD._dscm_prehistory(model.mechanisms[idxs], t)
    end
    if stochastic
        prototype = zeros(length(model.names), length(model.drivers))
        noise = CD._dscm_sciml_noise(model, replay)
        if delayed
            return SciMLBase.SDDEProblem{true}(drift!, diffusion!, u0, prehistory, tspan, p;
                   constant_lags=Tuple(constant_lags), noise, noise_rate_prototype=prototype)
        end
        problem = SciMLBase.SDEProblem{true}(drift_current!, diffusion_current!, u0, tspan, p;
                                            noise, noise_rate_prototype=prototype)
    elseif delayed
        return SciMLBase.DDEProblem{true}(drift!, u0, prehistory, tspan, p;
                                         constant_lags=Tuple(constant_lags))
    else
        problem = SciMLBase.ODEProblem{true}(drift_current!, u0, tspan, p)
    end
    if has_jumps
        continuous = stochastic || any(m -> !(m.name in pinned) && m.drift !== CD._dscm_zero,
                                       model.mechanisms)
        if jump_mode == :constant || (jump_mode == :auto && !continuous &&
                                      all(j -> j.intensity isa Real, model.jump_drivers))
            continuous && throw(ArgumentError("constant jump route requires piecewise constant states"))
            problem = SciMLBase.DiscreteProblem(u0, tspan, p)
            jump_mode = :constant
        else
            jump_mode = :variable
        end
        return CD._dscm_sciml_jumps(model, problem, schedule, zeros(length(schedule)), jump_mode, rng)
    end
    return problem
end

"""
    solve_dscm(model, alg; interventions=(), constant_lags=(), replay=nothing, kwargs...)

Solve a supported SciML problem with an explicitly supplied algorithm and
return its native numerical solution. Solver failures raise `DSCMSolverError`.
"""
function CD.solve_dscm(model::CD.DynamicSCM, alg; interventions=(), constant_lags=(),
                      replay=nothing, jump_mode=:auto, rng=default_rng(), kwargs...)
    if !isempty(model.drivers)
        # MethodOfSteps wraps the stochastic method without changing its
        # interpretation.
        method = hasproperty(alg, :alg) ? alg.alg : alg
        SciMLBase.alg_interpretation(method) == SciMLBase.AlgorithmInterpretation.Ito ||
            throw(ArgumentError("the DSCM requires an Itô algorithm"))
    end
    problem = CD.sciml_problem(model; interventions, constant_lags, replay, jump_mode, rng)
    solution = SciMLBase.solve(problem, alg; kwargs...)
    if !SciMLBase.successful_retcode(solution.retcode)
        time = isempty(solution.t) ? first(model.tspan) : last(solution.t)
        throw(CD.DSCMSolverError(:solver_failure, time, string(solution.retcode)))
    end
    return solution
end

end

module CausalDynamicsDSCMJumpsExt

import CausalDynamics as CD
import JumpProcesses as JP

function CD._dscm_sciml_jumps(model::CD.DynamicSCM, problem, schedule, starts, jump_mode, rng)
    no_past(i, t, side) = throw(CD.DSCMSolverError(:history, t, "history query in a native jump"))
    function applied_jump(driver)
        function rate(u, _, time)
            return CD._dscm_intensity(model, driver, schedule, starts, time, u, no_past;
                                      predictable=true)
        end
        function affect!(integrator)
            incoming = [integrator.u[i] for i in eachindex(model.names)]
            mark = driver.mark(rand(rng))
            for (i, m) in pairs(model.mechanisms)
                haskey(m.jumps, driver.name) || continue
                t = integrator.t
                isnothing(CD._dscm_active(schedule, starts, m.name, :path, t)) || continue
                h = CD._dscm_history(model, t, incoming, no_past, m.parents;
                                     predictable=true, current_only=true)
                increment = CD._dscm_eval(m.jumps[driver.name], t, h, integrator.p, mark)
                integrator.u[i] += CD._dscm_real(increment, t, "jump increment for :$(m.name)")
            end
            return nothing
        end
        return jump_mode == :constant ? JP.ConstantRateJump(rate, affect!) :
               JP.VariableRateJump(rate, affect!)
    end
    jumps = map(applied_jump, model.jump_drivers)
    return JP.JumpProblem(problem, jumps...; rng, save_positions=(true, true))
end

end

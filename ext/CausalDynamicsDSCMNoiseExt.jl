module CausalDynamicsDSCMNoiseExt

import CausalDynamics as CD
using DiffEqNoiseProcess: NoiseFunction

# DiffEqBase checks the noise dimension through W[1]. Keep the callable
# bridge at off-grid times, including adaptive solver evaluations.
struct ReplayPath
    drivers::Vector{Symbol}
    replay::CD.DSCMReplay
end
(path::ReplayPath)(u, p, t) = [CD._dscm_brownian(path.replay, w, t) for w in path.drivers]
Base.getindex(path::ReplayPath, i::Int) = [path.replay.brownian[w][i] for w in path.drivers]

function CD._dscm_sciml_noise(model::CD.DynamicSCM, replay::CD.DSCMReplay)
    CD._dscm_check_replay(model, replay)
    return NoiseFunction(first(model.tspan), ReplayPath(model.drivers, replay))
end

end

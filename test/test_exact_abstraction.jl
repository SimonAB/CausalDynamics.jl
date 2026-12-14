@testset "exact finite-law causal abstraction" begin
    law = FiniteLaw([:a, :b, :a], [0.2, 0.3, 0.5])
    @test support(law) == [:a, :b]
    @test probabilities(law) ≈ [0.7, 0.3]

    pushed = pushforward(x -> x == :a ? :left : :right, law)
    @test support(pushed) == [:left, :right]
    @test probabilities(pushed) ≈ [0.7, 0.3]

    spec = CausalAbstractionSpec(x -> x == 0 ? :low : :high, identity;
        interventions = [:do0], law_mode = :exact)
    result = validate_abstraction(spec,
        Dict(:do0 => FiniteLaw([0, 1], [0.25, 0.75])),
        Dict(:do0 => FiniteLaw([:low, :high], [0.25, 0.75])))
    @test result.exact
    @test result.accepted
    @test result.failed_interventions == Symbol[]

    @test_throws ArgumentError FiniteLaw([:a], [-1.0])
    @test_throws ArgumentError CausalAbstractionSpec(identity, identity;
        interventions = [:x], law_mode = :invalid)

    permuted = FiniteLaw([:b, :a], [0.3, 0.7])
    @test law_equal(law, permuted)
    @test law_distance(law, permuted) ≈ 0.0
    @test law_distance(law, FiniteLaw([:a, :b], [1.0, 0.0])) ≈ 0.3
end

@testset "finite-law response sufficiency counterexample" begin
    schedules = Dict(
        :washout_washout => (:washout, :washout),
        :dose => (:dose,),
        :dose_dose => (:dose, :dose),
        :dose_washout_dose => (:dose, :washout, :dose),
    )

    # Enumerate the stable host property once in the detailed model, but a
    # separate fair coin at every dose in the reduced model.
    function response_laws(schedule; reduced::Bool)
        doses = count(==(:dose), schedule)
        values = Any[]
        masses = Float64[]
        draws = reduced ? (0:(2^doses - 1)) : (0:1)
        for draw in draws
            path = Int[]
            x = 0
            dose_index = 0
            for action in schedule
                if action === :washout
                    x = 0
                else
                    dose_index += 1
                    h = reduced ? ((draw >> (dose_index - 1)) & 1) : draw
                    x = max(x, h)
                end
                push!(path, x)
            end
            push!(values, reduced ? Tuple(path) : (Tuple(path), draw))
            push!(masses, 1 / length(draws))
        end
        return FiniteLaw(values, masses)
    end

    micro = Dict(id => response_laws(schedule; reduced = false) for (id, schedule) in schedules)
    candidate = Dict(id => response_laws(schedule; reduced = true) for (id, schedule) in schedules)
    terminal = Dict(id => pushforward(state -> first(state)[end], law) for (id, law) in micro)
    reduced_terminal = Dict(id => pushforward(last, law) for (id, law) in candidate)
    τ_terminal = state -> first(state)[end]
    ω = identity
    terminal_spec = CausalAbstractionSpec(τ_terminal, ω;
        interventions = collect(keys(schedules)), law_mode = :exact)
    terminal_result = validate_abstraction(terminal_spec, micro, reduced_terminal)

    expected = Dict(
        :washout_washout => (0.0, 0.0),
        :dose => (0.5, 0.5),
        :dose_dose => (0.5, 0.75),
        :dose_washout_dose => (0.5, 0.5),
    )
    for (id, (p_micro, p_macro)) in expected
        @test law_distance(terminal[id], FiniteLaw([0, 1], [1 - p_micro, p_micro])) == 0.0
        @test law_distance(reduced_terminal[id], FiniteLaw([0, 1], [1 - p_macro, p_macro])) == 0.0
    end
    @test !terminal_result.exact
    @test !terminal_result.accepted
    @test terminal_result.discrepancy == 0.25
    @test terminal_result.discrepancies[:dose_dose] == 0.25
    @test terminal_result.failed_interventions == [:dose_dose]

    for tolerance in (1 / 8, 1 / 4)
        approximate = CausalAbstractionSpec(τ_terminal, ω;
            interventions = collect(keys(schedules)), law_mode = :approximate,
            tolerance = tolerance)
        result = validate_abstraction(approximate, micro, reduced_terminal)
        @test !result.exact
        @test result.accepted == (tolerance == 1 / 4)
        @test result.discrepancy == 0.25
        @test result.failed_interventions == (tolerance == 1 / 4 ? Symbol[] : [:dose_dose])
    end

    # The terminal laws for dose/washout/dose agree, but the joint outcomes
    # at dose visits do not: the detailed stable H couples the two responses.
    separated = :dose_washout_dose
    pair(path) = (path[1], path[3])
    paired = pushforward(pair ∘ first, micro[separated])
    fresh = pushforward(pair, candidate[separated])
    @test law_equal(paired, FiniteLaw([(0, 0), (1, 1)], [0.5, 0.5]))
    @test law_equal(fresh, FiniteLaw([(0, 0), (0, 1), (1, 0), (1, 1)], fill(0.25, 4)))
    joint_spec = CausalAbstractionSpec(pair ∘ first, ω; interventions = [separated])
    joint_result = validate_abstraction(joint_spec, micro, Dict(separated => fresh))
    @test !joint_result.exact && !joint_result.accepted
    @test joint_result.discrepancy == 0.5
    @test joint_result.failed_interventions == [separated]

    # Washout erases the current reading, but not the information from the first dose.
    for (path, h) in CausalDynamics.support(micro[separated])
        @test path == (h, 0, h)
    end

    # Repair the candidate by reusing one draw. Independently of the recurrence,
    # the reading then equals h at every dose and zero after each washout.
    repaired = Dict(id => FiniteLaw(
        [Tuple(a === :dose ? h : 0 for a in schedule) for h in 0:1], [0.5, 0.5])
        for (id, schedule) in schedules)
    repaired_terminal = Dict(id => pushforward(last, law) for (id, law) in repaired)
    retained = validate_abstraction(terminal_spec, micro, repaired_terminal)
    @test retained.exact && retained.accepted
    @test retained.discrepancy == 0.0
    @test isempty(retained.failed_interventions)
    retained_joint = validate_abstraction(joint_spec, micro,
        Dict(separated => pushforward(pair, repaired[separated])))
    @test retained_joint.exact && retained_joint.accepted

    @test_throws ArgumentError validate_abstraction(terminal_spec, Dict{Symbol, FiniteLaw}(), reduced_terminal)
    @test_throws ArgumentError validate_abstraction(terminal_spec, micro, Dict{Symbol, FiniteLaw}())
    bad_distance = CausalAbstractionSpec(τ_terminal, ω;
        interventions = [:dose], distance = (a, b) -> -1.0)
    @test_throws ArgumentError validate_abstraction(bad_distance, micro, reduced_terminal)
end

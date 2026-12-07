using CausalDynamics
using Test

@testset "Pooled irregular-transition panel bridge" begin
    @testset "TransitionPanelSpec validation" begin
        spec = TransitionPanelSpec(
            id_col = :unit_id,
            time_col = :visit,
            state_cols = [:a, :y],
            static_cols = [:arm],
            min_gap = 1,
            max_gap = 3,
        )
        @test spec.id_col === :unit_id
        @test spec.time_col === :visit
        @test spec.state_cols == [:a, :y]
        @test spec.static_cols == [:arm]
        @test spec.min_gap == 1
        @test spec.max_gap == 3

        @test_throws ArgumentError TransitionPanelSpec(state_cols = [:a], min_gap = -1)
        @test_throws ArgumentError TransitionPanelSpec(state_cols = [:a], min_gap = 3, max_gap = 2)
        @test_throws ArgumentError TransitionPanelSpec(state_cols = [:a, :a])
        @test_throws ArgumentError TransitionPanelSpec(state_cols = [:a], static_cols = [:a])
        @test_throws ArgumentError TransitionPanelSpec(state_cols = [:delta_t])
    end

    @testset "build_transition_rows irregular histories & max_gap" begin
        # Intentionally unsorted within unit 1, single observation for unit 2,
        # multi-step missed visits for unit 3.
        obs = [
            (unit = 1, t = 5, arm = "B", a = 2.0, y = 10.0),
            (unit = 1, t = 1, arm = "B", a = 0.0, y = 4.0),
            (unit = 1, t = 2, arm = "B", a = 1.0, y = 6.0),
            (unit = 2, t = 1, arm = "A", a = 0.5, y = 3.0),
            (unit = 3, t = 1, arm = "A", a = 1.0, y = 5.0),
            (unit = 3, t = 3, arm = "A", a = 2.0, y = 8.0),
            (unit = 3, t = 7, arm = "A", a = 3.0, y = 12.0),
        ]

        res = build_transition_rows(
            obs;
            id_col = :unit,
            time_col = :t,
            state_cols = [:a, :y],
            static_cols = [:arm],
        )
        @test res.n_units == 2
        @test res.n_transitions == 4
        @test res.skipped_gaps == 0
        @test length(res.rows) == 4

        r1, r2, r3, r4 = res.rows
        @test r1 == (
            id = 1, time_prev = 1, time_curr = 2, delta_t = 1, transition_index = 1,
            arm = "B", a_prev = 0.0, y_prev = 4.0, a = 1.0, y = 6.0,
        )
        @test r2 == (
            id = 1, time_prev = 2, time_curr = 5, delta_t = 3, transition_index = 2,
            arm = "B", a_prev = 1.0, y_prev = 6.0, a = 2.0, y = 10.0,
        )
        @test r3 == (
            id = 3, time_prev = 1, time_curr = 3, delta_t = 2, transition_index = 1,
            arm = "A", a_prev = 1.0, y_prev = 5.0, a = 2.0, y = 8.0,
        )
        @test r4 == (
            id = 3, time_prev = 3, time_curr = 7, delta_t = 4, transition_index = 2,
            arm = "A", a_prev = 2.0, y_prev = 8.0, a = 3.0, y = 12.0,
        )

        # Filter out gaps > 2
        filtered = build_transition_rows(
            obs;
            id_col = :unit,
            time_col = :t,
            state_cols = [:a, :y],
            static_cols = [:arm],
            max_gap = 2,
        )
        @test filtered.n_units == 2
        @test filtered.n_transitions == 2
        @test filtered.skipped_gaps == 2
        @test [r.delta_t for r in filtered.rows] == [1, 2]
        @test [r.transition_index for r in filtered.rows] == [1, 1]

        # Filter with min_gap = 2 drops delta_t == 1
        min_filtered = build_transition_rows(
            obs;
            id_col = :unit,
            time_col = :t,
            state_cols = [:a, :y],
            static_cols = [:arm],
            min_gap = 2,
            max_gap = 3,
        )
        @test min_filtered.n_transitions == 2
        @test min_filtered.skipped_gaps == 2
        @test [r.delta_t for r in min_filtered.rows] == [3, 2]
    end

    @testset "build_transition_rows columnar NamedTuple, missing values, empty" begin
        col_tbl = (
            id = [10, 10, 10],
            t = [1, 2, 4],
            x = Union{Float64, Missing}[1.0, missing, 3.0],
        )
        res = build_transition_rows(col_tbl; state_cols = [:x])
        @test res.n_units == 1
        @test res.n_transitions == 2
        @test res.rows[1].x_prev === 1.0
        @test res.rows[1].x === missing
        @test res.rows[2].x_prev === missing
        @test res.rows[2].x === 3.0
        @test res.rows[2].delta_t == 2

        empty_res = build_transition_rows(NamedTuple[]; state_cols = [:x])
        @test empty_res.n_units == 0
        @test empty_res.n_transitions == 0
        @test empty_res.skipped_gaps == 0
        @test isempty(empty_res.rows)
    end

    @testset "transition_adjustment_columns mapping" begin
        spec = TemporalDAGSpec(
            nodes = [
                TemporalNodeSpec(:z; temporal_support = FromOnsetSupport(0)),
                TemporalNodeSpec(:w),
                TemporalNodeSpec(:a),
                TemporalNodeSpec(:y),
            ],
            edges = [
                (:z, :a, 0),
                (:z, :y, 0),
                (:w, :a, 0),
                (:w, :y, 1),
                (:a, :y, 1),
            ],
        )

        cols_irr = transition_adjustment_columns(spec, :a, :y; lag = 1)
        @test :z in cols_irr
        @test :w_prev in cols_irr
        @test :delta_t in cols_irr

        cols_reg = transition_adjustment_columns(spec, :a, :y; lag = 1, irregular_gaps = false)
        @test :z in cols_reg
        @test :w_prev in cols_reg
        @test !(:delta_t in cols_reg)

        cols_skip = transition_adjustment_columns(spec, :a, :y; lag = 1, skip = [:z])
        @test !(:z in cols_skip)
        @test :w_prev in cols_skip
        @test :delta_t in cols_skip

        # Panel-aware overload detects regular vs irregular gaps
        reg_panel = build_transition_rows(
            [(id = 1, t = 1, a = 0.0, w = 1.0, y = 2.0, z = 1.0),
             (id = 1, t = 2, a = 1.0, w = 1.5, y = 3.0, z = 1.0)];
            state_cols = [:a, :w, :y], static_cols = [:z],
        )
        @test !(:delta_t in transition_adjustment_columns(spec, :a, :y, reg_panel; lag = 1))

        irr_panel = build_transition_rows(
            [(id = 1, t = 1, a = 0.0, w = 1.0, y = 2.0, z = 1.0),
             (id = 1, t = 3, a = 1.0, w = 1.5, y = 3.0, z = 1.0)];
            state_cols = [:a, :w, :y], static_cols = [:z],
        )
        @test :delta_t in transition_adjustment_columns(spec, :a, :y, irr_panel; lag = 1)

        # Contemporaneous query (lag = 0) maps current confounders without _prev
        spec0 = TemporalDAGSpec(
            nodes = [
                TemporalNodeSpec(:w),
                TemporalNodeSpec(:a),
                TemporalNodeSpec(:y),
            ],
            edges = [
                (:w, :a, 0),
                (:w, :y, 0),
                (:a, :y, 0),
                (:y, :y, 1),
            ],
        )
        cols0 = transition_adjustment_columns(spec0, :a, :y; lag = 0)
        @test :w in cols0
        @test :delta_t in cols0
        @test !(:w_prev in cols0)
    end
end

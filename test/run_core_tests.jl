# Core-only test entry point: runs tests that require only hard [deps] + Test,
# verifying that core functionality passes with all optional extensions unloaded.

using CausalDynamics
using Graphs
using Test

@testset "CausalDynamics.jl (core-only, extensions unloaded)" begin
    @testset "Extensions unloaded" begin
        @test !has_rxinfer()
        @test !has_associations()
        @test !has_sciml()
        @test !has_sciml_sensitivity()
        @test !has_data_interpolations()
        @test !lux_mechanisms_available()
        @test isnothing(Base.get_extension(CausalDynamics, :CausalDynamicsDataFramesExt))
        @test isnothing(Base.get_extension(CausalDynamics, :CausalDynamicsDAGMakieExt))
    end

    include("test_graphs.jl")
    include("test_identification.jl")
    include("test_frontdoor_ci.jl")
    include("test_identification_api.jl")
    include("test_causal_graph.jl")
    include("test_time_indexed.jl")
    include("test_direct_temporal.jl")
    include("test_relational.jl")
    include("test_clarity_surface.jl")
    include("test_semantic_contract.jl")
    include("test_scm.jl")
    include("test_hierarchy.jl")
    include("test_observation.jl")
    include("test_missingness_contract.jl")
    include("test_missingness_id.jl")
    include("test_mechanism.jl")
    include("test_transport_query.jl")
    include("test_policies.jl")
    include("test_intervention_contracts.jl")
    include("test_certificate_contracts.jl")
    include("test_exact_abstraction.jl")
    include("test_structural_constraints.jl")
    include("test_intervention_algebra.jl")
    include("test_cdm_typed_surgery.jl")
    include("test_discovery.jl")
    include("test_boosted_control_functions.jl")
end

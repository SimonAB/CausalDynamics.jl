using CausalDynamics
using Graphs
using Test

@testset "CausalGraph" begin
    @testset "construction and delegation" begin
        g = CausalGraph(3)
        add_edge!(g, 1, 2)
        add_edge!(g, 1, 3)
        add_edge!(g, 2, 3)
        @test nv(g) == 3
        @test ne(g) == 3
        @test has_edge(g, 1, 2)
        @test is_dag(g)
    end

    @testset "node and graph properties" begin
        g = CausalGraph(2)
        add_edge!(g, 1, 2)
        set_node_prop!(g, 1, :name, :Z)
        set_node_prop!(g, 2, :name, :X)
        set_prop!(g, :study, "demo")
        @test get_node_prop(g, 1, :name) == :Z
        @test get_prop(g, :study) == "demo"
        @test has_node_prop(g, 1, :name)
        delete_prop!(g, :study)
        @test !has_prop(g, :study)
    end

    @testset "edge properties" begin
        g = CausalGraph(2)
        add_edge!(g, 1, 2)
        set_edge_prop!(g, 1, 2, :weight, 0.5)
        @test get_edge_prop(g, 1, 2, :weight) == 0.5
        delete_edge_prop!(g, 1, 2, :weight)
        @test !has_edge_prop(g, 1, 2, :weight)
    end

    @testset "node names and attach_data" begin
        g = CausalGraph(2)
        add_edge!(g, 1, 2)
        names = Dict(1 => :Z, 2 => :X)
        data = (Z = [1.0, 2.0], X = [0.0, 1.0])
        attach_data!(g, data; node_names = names)
        @test get_node_name(g, 1) == :Z
        @test get_node_names(g) == names
        @test has_data(g)
        @test get_data(g) == data
    end

    @testset "identification on CausalGraph" begin
        g = CausalGraph(3)
        add_edge!(g, 1, 2)
        add_edge!(g, 1, 3)
        add_edge!(g, 2, 3)
        adj = backdoor_adjustment_set(g, 2, 3)
        @test adj == Set([1])
    end

    @testset "convert to DiGraph" begin
        g = CausalGraph(2)
        add_edge!(g, 1, 2)
        dg = convert(DiGraph, g)
        @test has_edge(dg, 1, 2)
    end

    @testset "bidirected edges and identification routing" begin
        # Frontdoor ADMG: X -> M -> Y, X <-> Y
        cg = CausalGraph(
            [(1, 2), (2, 3)];
            node_names = Dict(1 => :X, 2 => :M, 3 => :Y),
        )
        @test isempty(bidirected_edges(cg))
        add_bidirected_edge!(cg, :Y, :X)
        @test bidirected_edges(cg) == [(1, 3)]
        add_bidirected_edge!(cg, :X, :Y) # duplicate ignored
        @test bidirected_edges(cg) == [(1, 3)]
        @test_throws ArgumentError add_bidirected_edge!(cg, :X, :X)
        @test_throws ArgumentError add_bidirected_edge!(cg, :X, :missing_node)

        res_fd = identify(cg, :X, :Y)
        @test res_fd.identifiable === true
        @test res_fd.strategy === :shpitser_pearl_id
        @test res_fd.identification_status === :identified
        @test identify(cg, TotalEffectQuery(:X, :Y)).strategy === :shpitser_pearl_id
        @test is_identifiable(cg, :X, :Y) === true
        @test c_components(cg) == [[1, 3], [2]]

        # Bow graph: X -> Y, X <-> Y (non-identifiable)
        cg_bow = CausalGraph(
            [(1, 2)];
            node_names = Dict(1 => :X, 2 => :Y),
            bidirected = [(:X, :Y)],
        )
        res_bow = identify(cg_bow, :X, :Y)
        @test res_bow.identifiable === false
        @test res_bow.strategy === :shpitser_pearl_id
        @test res_bow.identification_status === :proved_nonidentifiable

        # Without bidirected edges, identify(cg, :X, :Y) uses backdoor
        cg_bd = CausalGraph(
            [(1, 2), (1, 3), (2, 3)];
            node_names = Dict(1 => :W, 2 => :X, 3 => :Y),
        )
        res_bd = identify(cg_bd, :X, :Y)
        @test res_bd.identifiable === true
        @test res_bd.strategy === :backdoor
        @test res_bd.adjustment == [:W]
    end
end

using CausalDynamics
using Graphs
using Test

# Helper: evaluate an IDFormula numerically against a discrete joint distribution
# over binary variables {1, 2}^n, with intervention values fixed in `do_vals`.
function _eval_id_formula(
    f::IDFormula,
    joint::Array{Float64},
    n_vars::Int,
    assign::Dict{Int, Int},
)::Float64
    # Marginalize joint over all variables not in `keep` at fixed `val_map`.
    function marginal_prob(vars::Vector{Int}, val_map::Dict{Int, Int})
        total = 0.0
        for idx in CartesianIndices(joint)
            ok = true
            for v in vars
                if idx[v] != val_map[v]
                    ok = false
                    break
                end
            end
            ok && (total += joint[idx])
        end
        return total
    end

    if f isa IDOne
        return 1.0
    elseif f isa IDProbability
        if isempty(f.given)
            return marginal_prob(f.vars, assign)
        else
            p_joint = marginal_prob(vcat(f.vars, f.given), assign)
            p_cond = marginal_prob(f.given, assign)
            return p_cond == 0.0 ? 0.0 : p_joint / p_cond
        end
    elseif f isa IDProduct
        prod_val = 1.0
        for fac in f.factors
            prod_val *= _eval_id_formula(fac, joint, n_vars, assign)
        end
        return prod_val
    elseif f isa IDRatio
        den = _eval_id_formula(f.denominator, joint, n_vars, assign)
        den == 0.0 && return 0.0
        return _eval_id_formula(f.numerator, joint, n_vars, assign) / den
    elseif f isa IDSum
        if isempty(f.vars)
            return _eval_id_formula(f.body, joint, n_vars, assign)
        end
        v = f.vars[1]
        rest = IDSum(f.vars[2:end], f.body)
        total = 0.0
        for val in 1:2
            sub_assign = copy(assign)
            sub_assign[v] = val
            total += _eval_id_formula(rest, joint, n_vars, sub_assign)
        end
        return total
    end
    error("Unsupported IDFormula node: $(typeof(f))")
end

@testset "Shpitser–Pearl (2006) ID Algorithm" begin
    @testset "C-component decomposition" begin
        g = DiGraph(5)
        add_edge!(g, 1, 2)
        add_edge!(g, 2, 3)
        add_edge!(g, 3, 4)
        add_edge!(g, 4, 5)
        bidir = [(1, 3), (3, 5), (2, 4), (3, 1)]  # duplicate reversed pair included

        @test c_components(g, bidir) == [[1, 3, 5], [2, 4]]
        @test c_components(g, Tuple{Int, Int}[]) == [[1], [2], [3], [4], [5]]
        @test c_components(g, bidir; subset = [1, 2, 4, 5]) == [[1], [2, 4], [5]]
        @test c_components(g, bidir; subset = Int[]) == Vector{Int}[]

        @test_throws ArgumentError c_components(g, [(1, 1)])
        @test_throws ArgumentError c_components(g, [(1, 6)])
    end

    @testset "Identifiable benchmarks" begin
        @testset "Plain backdoor DAG (W -> X, W -> Y, X -> Y)" begin
            g = DiGraph(3)
            add_edge!(g, 1, 2)  # W -> X
            add_edge!(g, 1, 3)  # W -> Y
            add_edge!(g, 2, 3)  # X -> Y
            names = Dict(1 => :W, 2 => :X, 3 => :Y)

            @test is_identifiable(g, 2, 3)
            @test is_identifiable(g, Tuple{Int, Int}[], :X, :Y; node_names = names)

            res = identify_formula(g, Tuple{Int, Int}[], :X, :Y; node_names = names)
            @test res isa IDResult
            @test res.identifiable === true
            @test res.identification_status === :identified
            @test res.hedge === nothing
            @test res.formula !== nothing
            @test !isempty(res.formula_string)
            @test res.c_components == [[1], [2], [3]]
            @test occursin("∑_{W}", res.formula_string)
            @test occursin("P(W)", res.formula_string)
            @test occursin("P(Y | W, X)", res.formula_string)

            cert = identify(g, Tuple{Int, Int}[], TotalEffectQuery(:X, :Y); node_names = names)
            @test cert.strategy === :shpitser_pearl_id
            @test cert.identifiable === true
            @test cert.identification_status === :identified
        end

        @testset "Frontdoor (X -> M -> Y, X <-> Y)" begin
            g = DiGraph(3)
            add_edge!(g, 1, 2)  # X -> M
            add_edge!(g, 2, 3)  # M -> Y
            bidir = [(1, 3)]    # X <-> Y
            names = [:X, :M, :Y]

            @test is_identifiable(g, bidir, 1, 3)
            res = shpitser_pearl_id(g, bidir, :X, :Y; node_names = names)
            @test res.identifiable === true
            @test res.identification_status === :identified
            @test res.hedge === nothing
            @test res.formula !== nothing
            @test !isempty(res.formula_string)
            @test res.c_components == [[1, 3], [2]]
            @test occursin("∑_{M}", res.formula_string)
            @test occursin("P(M | X)", res.formula_string)
            @test occursin("∑_{X'}", res.formula_string)
            @test occursin("P(Y | X', M)", res.formula_string)

            # Numerical verification against a binary SCM with latent confounder U -> {X, Y}
            joint = zeros(2, 2, 2)
            for u in 1:2
                pu = u == 1 ? 0.4 : 0.6
                for x in 1:2
                    px = (u == 1 ? (x == 1 ? 0.8 : 0.2) : (x == 1 ? 0.3 : 0.7))
                    for m in 1:2
                        pm = (x == 1 ? (m == 1 ? 0.75 : 0.25) : (m == 1 ? 0.2 : 0.8))
                        for y in 1:2
                            py = if u == 1 && m == 1
                                (y == 1 ? 0.9 : 0.1)
                            elseif u == 1 && m == 2
                                (y == 1 ? 0.4 : 0.6)
                            elseif u == 2 && m == 1
                                (y == 1 ? 0.6 : 0.4)
                            else
                                (y == 1 ? 0.15 : 0.85)
                            end
                            joint[x, m, y] += pu * px * pm * py
                        end
                    end
                end
            end
            # True P(Y=1 | do(X=1)) = sum_u P(u) sum_m P(m | X=1) P(Y=1 | m, u)
            true_do = 0.0
            for u in 1:2
                pu = u == 1 ? 0.4 : 0.6
                for m in 1:2
                    pm = (m == 1 ? 0.75 : 0.25)
                    py = (u == 1 && m == 1) ? 0.9 :
                         (u == 1 && m == 2) ? 0.4 :
                         (u == 2 && m == 1) ? 0.6 : 0.15
                    true_do += pu * pm * py
                end
            end
            est_do = _eval_id_formula(res.formula, joint, 3, Dict(1 => 1, 3 => 1))
            @test isapprox(est_do, true_do; atol = 1e-12)
        end

        @testset "Napkin graph (W -> Z -> X -> Y, W <-> X, W <-> Y)" begin
            g = DiGraph(4)
            add_edge!(g, 1, 2)  # W -> Z
            add_edge!(g, 2, 3)  # Z -> X
            add_edge!(g, 3, 4)  # X -> Y
            bidir = [(1, 3), (1, 4)]  # W <-> X, W <-> Y
            names = [:W, :Z, :X, :Y]

            @test is_identifiable(g, bidir, :X, :Y; node_names = names)
            res = identify_formula(g, bidir, :X, :Y; node_names = names)
            @test res.identifiable === true
            @test res.identification_status === :identified
            @test res.hedge === nothing
            @test res.formula isa IDRatio
            @test !isempty(res.formula_string)
            @test occursin("∑_{W}", res.formula_string)
            @test occursin("/", res.formula_string)

            # Numerical verification against a binary Napkin SCM
            # U1 -> {W, X}, U2 -> {W, Y}, W -> Z -> X -> Y
            joint = zeros(2, 2, 2, 2)
            for u1 in 1:2, u2 in 1:2
                pu = (u1 == 1 ? 0.35 : 0.65) * (u2 == 1 ? 0.45 : 0.55)
                for w in 1:2
                    pw = (u1 == u2 ? (w == 1 ? 0.8 : 0.2) : (w == 1 ? 0.25 : 0.75))
                    for z in 1:2
                        pz = (w == 1 ? (z == 1 ? 0.7 : 0.3) : (z == 1 ? 0.2 : 0.8))
                        for x in 1:2
                            px = ((u1 == 1 && z == 1) ? (x == 1 ? 0.85 : 0.15) :
                                  (u1 == 1 && z == 2) ? (x == 1 ? 0.55 : 0.45) :
                                  (z == 1 ? (x == 1 ? 0.4 : 0.6) : (x == 1 ? 0.15 : 0.85)))
                            for y in 1:2
                                py = ((u2 == 1 && x == 1) ? (y == 1 ? 0.9 : 0.1) :
                                      (u2 == 1 && x == 2) ? (y == 1 ? 0.5 : 0.5) :
                                      (x == 1 ? (y == 1 ? 0.6 : 0.4) : (y == 1 ? 0.2 : 0.8)))
                                joint[w, z, x, y] += pu * pw * pz * px * py
                            end
                        end
                    end
                end
            end
            # True P(Y=1 | do(X=1)) = sum_{u2} P(u2) P(Y=1 | X=1, u2) = 0.45*0.9 + 0.55*0.6
            true_do = 0.45 * 0.9 + 0.55 * 0.6
            # Evaluates identically for either Z=1 or Z=2
            for z_val in 1:2
                est_do = _eval_id_formula(res.formula, joint, 4, Dict(2 => z_val, 3 => 1, 4 => 1))
                @test isapprox(est_do, true_do; atol = 1e-12)
            end
        end

        @testset "M-bias (X -> Y, X <-> M, M <-> Y)" begin
            g = DiGraph(3)
            add_edge!(g, 1, 3)  # X -> Y
            bidir = [(1, 2), (2, 3)]  # X <-> M, M <-> Y
            names = [:X, :M, :Y]

            @test is_identifiable(g, bidir, :X, :Y; node_names = names)
            res = shpitser_pearl_id(g, bidir, :X, :Y; node_names = names)
            @test res.identifiable === true
            @test res.identification_status === :identified
            @test res.hedge === nothing
            @test res.formula == IDProbability([3], [1])
            @test res.formula_string == "P(Y | X)"
        end

        @testset "Double-frontdoor chain (X -> M1 -> M2 -> Y, X <-> Y)" begin
            g = DiGraph(4)
            add_edge!(g, 1, 2)  # X -> M1
            add_edge!(g, 2, 3)  # M1 -> M2
            add_edge!(g, 3, 4)  # M2 -> Y
            bidir = [(1, 4)]    # X <-> Y
            names = [:X, :M1, :M2, :Y]

            @test is_identifiable(g, bidir, :X, :Y; node_names = names)
            res = shpitser_pearl_id(g, bidir, :X, :Y; node_names = names)
            @test res.identifiable === true
            @test res.identification_status === :identified
            @test res.hedge === nothing
            @test !isempty(res.formula_string)
            @test occursin("M1", res.formula_string)
            @test occursin("M2", res.formula_string)

            # Numerical verification against binary SCM with U -> {X, Y}
            joint = zeros(2, 2, 2, 2)
            for u in 1:2
                pu = u == 1 ? 0.3 : 0.7
                for x in 1:2
                    px = u == 1 ? (x == 1 ? 0.8 : 0.2) : (x == 1 ? 0.25 : 0.75)
                    for m1 in 1:2
                        pm1 = x == 1 ? (m1 == 1 ? 0.7 : 0.3) : (m1 == 1 ? 0.2 : 0.8)
                        for m2 in 1:2
                            pm2 = m1 == 1 ? (m2 == 1 ? 0.85 : 0.15) : (m2 == 1 ? 0.35 : 0.65)
                            for y in 1:2
                                py = (u == 1 && m2 == 1) ? (y == 1 ? 0.9 : 0.1) :
                                     (u == 1 && m2 == 2) ? (y == 1 ? 0.45 : 0.55) :
                                     (u == 2 && m2 == 1) ? (y == 1 ? 0.65 : 0.35) :
                                                           (y == 1 ? 0.15 : 0.85)
                                joint[x, m1, m2, y] += pu * px * pm1 * pm2 * py
                            end
                        end
                    end
                end
            end
            true_do = 0.0
            for u in 1:2
                pu = u == 1 ? 0.3 : 0.7
                for m1 in 1:2
                    pm1 = m1 == 1 ? 0.7 : 0.3
                    for m2 in 1:2
                        pm2 = m1 == 1 ? (m2 == 1 ? 0.85 : 0.15) : (m2 == 1 ? 0.35 : 0.65)
                        py = (u == 1 && m2 == 1) ? 0.9 :
                             (u == 1 && m2 == 2) ? 0.45 :
                             (u == 2 && m2 == 1) ? 0.65 : 0.15
                        true_do += pu * pm1 * pm2 * py
                    end
                end
            end
            est_do = _eval_id_formula(res.formula, joint, 4, Dict(1 => 1, 4 => 1))
            @test isapprox(est_do, true_do; atol = 1e-12)
        end

        @testset "Empty intervention returns observational marginal" begin
            g = DiGraph(3)
            add_edge!(g, 1, 2)
            add_edge!(g, 2, 3)
            res = shpitser_pearl_id(g, [(1, 3)], Int[], [3]; node_names = [:X, :M, :Y])
            @test res.identifiable === true
            @test res.formula == IDProbability([3], Int[])
            @test res.formula_string == "P(Y)"
        end

        @testset "Joint outcome and joint intervention" begin
            g = DiGraph(4)
            add_edge!(g, 1, 2)  # W -> X1
            add_edge!(g, 1, 3)  # W -> X2
            add_edge!(g, 2, 4)  # X1 -> Y
            add_edge!(g, 3, 4)  # X2 -> Y
            res = shpitser_pearl_id(g, Tuple{Int, Int}[], [2, 3], [4]; node_names = [:W, :X1, :X2, :Y])
            @test res.identifiable === true
            @test !isempty(res.formula_string)
        end
    end

    @testset "Non-identifiable (hedge) benchmarks" begin
        @testset "Bow graph (X -> Y, X <-> Y)" begin
            g = DiGraph(2)
            add_edge!(g, 1, 2)
            bidir = [(1, 2)]
            names = [:X, :Y]

            @test !is_identifiable(g, bidir, 1, 2)
            res = shpitser_pearl_id(g, bidir, :X, :Y; node_names = names)
            @test res.identifiable === false
            @test res.identification_status === :proved_nonidentifiable
            @test res.formula === nothing
            @test res.formula_string == ""
            @test res.hedge !== nothing
            @test res.hedge.F == [1, 2]
            @test res.hedge.F_prime == [2]

            cert = identify(g, bidir, TotalEffectQuery(:X, :Y); node_names = names)
            @test cert.strategy === :shpitser_pearl_id
            @test cert.identifiable === false
            @test cert.identification_status === :proved_nonidentifiable
            @test !is_certified(cert)
            @test certificate_status(cert) === :proved_nonidentifiable
        end

        @testset "Extended bow (X -> Z -> Y, X <-> Z, X <-> Y)" begin
            g = DiGraph(3)
            add_edge!(g, 1, 2)  # X -> Z
            add_edge!(g, 2, 3)  # Z -> Y
            bidir = [(1, 2), (1, 3)]

            @test !is_identifiable(g, bidir, 1, 3)
            res = shpitser_pearl_id(g, bidir, 1, 3)
            @test res.identifiable === false
            @test res.identification_status === :proved_nonidentifiable
            @test res.formula === nothing
            @test res.formula_string == ""
            @test res.hedge !== nothing
            @test res.hedge.F == [1, 2]
            @test res.hedge.F_prime == [2]
        end

        @testset "Confounded mediator (X -> M -> Y, X <-> M, M <-> Y)" begin
            g = DiGraph(3)
            add_edge!(g, 1, 2)  # X -> M
            add_edge!(g, 2, 3)  # M -> Y
            bidir = [(1, 2), (2, 3)]

            @test !is_identifiable(g, bidir, 1, 3)
            res = shpitser_pearl_id(g, bidir, 1, 3)
            @test res.identifiable === false
            @test res.identification_status === :proved_nonidentifiable
            @test res.formula === nothing
            @test res.formula_string == ""
            @test res.hedge !== nothing
            @test res.hedge.F == [1, 2, 3]
            @test res.hedge.F_prime == [2, 3]
        end

        @testset "Double chain with confounded middle (X -> Z -> Y, X <-> Z, Z <-> Y)" begin
            g = DiGraph(3)
            add_edge!(g, 1, 2)
            add_edge!(g, 2, 3)
            bidir = [(1, 2), (2, 3)]

            res = identify_formula(g, bidir, 1, 3)
            @test res.identifiable === false
            @test res.identification_status === :proved_nonidentifiable
            @test res.hedge == (F = [1, 2, 3], F_prime = [2, 3])
        end

        @testset "Instrument-only (Z -> X -> Y, X <-> Y)" begin
            g = DiGraph(3)
            add_edge!(g, 1, 2)  # Z -> X
            add_edge!(g, 2, 3)  # X -> Y
            bidir = [(2, 3)]    # X <-> Y

            @test !is_identifiable(g, bidir, 2, 3)
            res = shpitser_pearl_id(g, bidir, 2, 3; node_names = [:Z, :X, :Y])
            @test res.identifiable === false
            @test res.identification_status === :proved_nonidentifiable
            @test res.formula === nothing
            @test res.formula_string == ""
            @test res.hedge !== nothing
            @test res.hedge.F == [2, 3]
            @test res.hedge.F_prime == [3]
        end
    end

    @testset "CausalGraph, PathGraph, Certificate protocol, and validation" begin
        cg = CausalGraph(3)
        add_edge!(cg, 1, 2)
        add_edge!(cg, 2, 3)
        set_node_prop!(cg, 1, :name, :X)
        set_node_prop!(cg, 2, :name, :M)
        set_node_prop!(cg, 3, :name, :Y)

        res_cg = shpitser_pearl_id(cg, [(1, 3)], :X, :Y)
        @test res_cg.identifiable === true
        @test is_certified(res_cg)
        @test pch_level(res_cg) === :L2
        @test stratum_role(res_cg) === :structural
        @test certificate_status(res_cg) === :identified
        @test "semimarkovian_admg" in certificate_assumptions(res_cg)

        pg = CausalDynamics.PathGraph(cg.graph, [(1, 3)], [:X, :M, :Y])
        @test is_identifiable(pg, :X, :Y)
        @test c_components(pg) == [[1, 3], [2]]
        cert_pg = identify(pg, TotalEffectQuery(:X, :Y))
        @test cert_pg.strategy === :shpitser_pearl_id
        @test cert_pg.identifiable === true

        # Overlapping treatment & outcome
        @test_throws ArgumentError shpitser_pearl_id(cg, [(1, 3)], :X, :X)

        # Cyclic graph rejected
        g_cyc = DiGraph(2)
        add_edge!(g_cyc, 1, 2)
        add_edge!(g_cyc, 2, 1)
        @test_throws ArgumentError shpitser_pearl_id(g_cyc, Tuple{Int, Int}[], 1, 2)
    end
end

@testset "Boolean ID agrees with formula construction on all ordered three-node ADMGs" begin
    pairs = [(1, 2), (1, 3), (2, 3)]
    for directed in 0:7, latent in 0:7
        g = SimpleDiGraph(3)
        bidirected = Tuple{Int,Int}[]
        for (i, (u, v)) in enumerate(pairs)
            mask = 1 << (i - 1)
            iszero(directed & mask) || add_edge!(g, u, v)
            iszero(latent & mask) || push!(bidirected, (u, v))
        end
        for (x, y) in ((1, 3), (2, 3), (3, 1), ([1, 2], 3), (1, [2, 3]))
            @test is_identifiable(g, bidirected, x, y) ==
                  identify_formula(g, bidirected, x, y).identifiable
        end
    end
    @test IDProbability([2]) == IDProbability([2], Int[])
    @test_throws ArgumentError is_identifiable(SimpleDiGraph(2), 1, 1)
    @test_throws ArgumentError is_identifiable(SimpleDiGraph(2), [(2, 3)], 1, 2)
    @test_throws ArgumentError is_identifiable(cycle_digraph(3), 1, 3)
end

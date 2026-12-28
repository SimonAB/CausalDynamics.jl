using Test, CausalDynamics, LinearAlgebra, Random, Statistics

@testset "Joint uncertainty across regimes" begin
    labels = [:baseline, :policy]
    weights = (policy=1, baseline=-1)
    context = (population=:cohort, unit=:subject, conditioning=:baseline, pairing=:panel23)
    sampling = (; kind=:sampling, context)
    X = [1. 3; 2 5; 3 4; 4 6]
    n = size(X, 1)
    μ = vec(mean(X; dims=1))
    ids = collect('a':'d')
    A = joint_uncertainty(labels, μ; sampling..., covariance=cov(X)/n)
    @test A.status === :available
    @test isnothing(mean_mcse(A))
    @test joint_covariance(A) ≈ cov(X)/n
    @test contrast_uncertainty(A, weights).estimate == [2.]
    @test only(joint_covariance(contrast_uncertainty(A, weights))) ≈ var(X[:, 2]-X[:, 1])/n
    @test_throws ArgumentError contrast_uncertainty(A, (policy=1,))
    @test_throws ArgumentError joint_uncertainty(labels, μ; sampling..., covariance=[1 2; 2 1])
    @test_throws ArgumentError joint_uncertainty(labels, μ; sampling..., covariance=[1 0; 2 1])
    @test_throws ArgumentError joint_uncertainty(labels, μ; sampling..., covariance=[1e-25 0; 0 -1e-25])
    @test_throws ArgumentError joint_uncertainty(labels, [missing, 1]; sampling...)
    @test_throws ArgumentError joint_uncertainty(labels, μ; sampling..., covariance=[1 NaN; NaN 1])
    @test_throws ArgumentError joint_uncertainty([:x,:x], μ; sampling...)
    @test_throws ArgumentError joint_uncertainty(labels, μ; kind=:sampling, context=(;))
    @test_throws DimensionMismatch joint_uncertainty(labels, μ; sampling..., covariance=ones(1,1))
    for (ρ, v) in ((1.,0.), (-0.5,3.), (-1.,4.))
        u = joint_uncertainty(labels, μ; sampling..., covariance=[1 ρ; ρ 1])
        @test only(joint_covariance(contrast_uncertainty(u, weights))) ≈ v
    end
    for reason in (:unknown_covariance, :truncated_weights, :insufficient_overlap)
        u = reason === :unknown_covariance ? joint_uncertainty(labels, μ; sampling...) :
            joint_uncertainty(labels, μ; sampling..., status=reason, covariance=ones(2,2))
        w = contrast_uncertainty(u, weights)
        @test isnothing(joint_covariance(w))
        @test w.status === reason
        @test w.estimate == [2.]
    end
    for retain in (false, true), source in (:influence, :bootstrap, :draws)
        rows = source === :influence ? X : X ./ sqrt(n)
        u = joint_uncertainty(labels, source === :draws ? nothing : μ;
            sampling..., rows, ids, source, retain, iid=source === :draws)
        @test joint_covariance(u) ≈ joint_covariance(A)
        @test joint_covariance(u)*[1.,-1.] ≈ joint_covariance(A)*[1.,-1.]
        @test joint_covariance(contrast_uncertainty(u, weights)) ≈
            joint_covariance(contrast_uncertainty(A, weights))
        @test isnothing(u.rows) == !retain
        @test uncertainty_components(u).kind === :sampling
        if source === :draws
            @test mean_mcse(u) ≈ vec(std(rows;dims=1))/sqrt(n)
        else
            @test isnothing(mean_mcse(u))
        end
        if !retain || source === :influence
            @test_throws ArgumentError propagate_uncertainty(sum,u; labels=[:sum],method=:monte_carlo)
        else
            g(x) = [x[1]^2, prod(x)]
            y = propagate_uncertainty(g,u; labels=[:square,:product],method=:monte_carlo)
            @test y.rows ≈ hcat(rows[:,1].^2, rows[:,1].*rows[:,2])
            @test y.estimate ≈ (source === :bootstrap ? g(μ) : vec(mean(y.rows;dims=1)))
            @test y.ids == ids
        end
    end
    posterior = (; kind=:posterior, context, source=:draws, retain=true)
    column(k; kwargs...) = joint_uncertainty([labels[k]],nothing; posterior...,
        rows=X[:,k:k],ids,kwargs...)
    u = joint_uncertainty(column(1), column(2))
    @test joint_covariance(u) ≈ cov(X)
    @test isnothing(mean_mcse(u))
    @test_throws ArgumentError joint_uncertainty(column(1),column(2;ids=reverse(ids)))
    for change in ((unit=:cluster,), (population=:other,), (pairing=:other,), (conditioning=:y,))
        @test_throws ArgumentError joint_uncertainty(column(1),column(2;context=merge(context,change)))
    end
    @test_throws ArgumentError joint_uncertainty(column(1;context=merge(context,(pairing=nothing,))),column(2))
    for bad in (nothing, [1,1,2,3], [1,2,3,missing], hcat(ids,reverse(ids)))
        @test_throws ArgumentError joint_uncertainty(labels,nothing;posterior...,rows=X,ids=bad)
    end
    @test_throws ArgumentError joint_uncertainty(labels, μ; posterior..., source=:influence, rows=X,ids)
    @test_throws ArgumentError propagate_uncertainty(sum,u;labels=[:s])
    j(x) = [x[2] x[1]]
    v = propagate_uncertainty(prod,u;labels=[:product],jacobian=j)
    @test v.estimate == [prod(μ)]
    @test v.metadata.kind === :posterior
    @test joint_covariance(v) ≈ j(μ)*cov(X)*j(μ)'
    paths = [X X[:,1]+X[:,2]]
    tr = joint_uncertainty([:t0,:t1,:t2],nothing;posterior...,rows=paths,ids)
    burden = contrast_uncertainty(tr,(t0=0.5,t1=1.,t2=0.5))
    @test only(joint_covariance(burden)) ≈ var(paths*[0.5,1.,0.5])
    @test !isapprox(only(joint_covariance(burden)),dot(diag(cov(paths)),[0.25,1.,0.25]))

    # Correlation-scaled PSD validation: extreme scale without underflow & indefinite bypass
    extreme = joint_uncertainty(labels, μ; sampling..., covariance=[1e-200 0.0; 0.0 1e200])
    @test joint_covariance(extreme) == [1e-200 0.0; 0.0 1e200]
    semi_zero = joint_uncertainty(labels, μ; sampling..., covariance=[1e-200 0.0; 0.0 0.0])
    @test joint_covariance(semi_zero) == [1e-200 0.0; 0.0 0.0]
    @test_throws ArgumentError joint_uncertainty(labels, μ; sampling..., covariance=[0.0 1e-200; 1e-200 1.0])
    @test_throws ArgumentError joint_uncertainty(labels, μ; sampling..., covariance=[1e-2 2e5; 2e5 1e12])
    @test_throws ArgumentError joint_uncertainty(labels, μ; sampling..., covariance=[1e-200 2.0; 2.0 1e200])

    # Nullspace / rank-deficient contrasts on dense covariance (rank-1 and rank-2)
    v1 = [0.3, 0.7]
    C1 = (v1 * v1') ./ 3.0
    u1 = joint_uncertainty([:a, :b], v1; sampling..., covariance=C1)
    c1 = propagate_uncertainty(x -> 0.7 * x[1] - 0.3 * x[2], u1;
        labels=[:null], method=:linear, jacobian=[0.7 -0.3])
    @test only(joint_covariance(c1)) == 0.0
    nde = [0.3, 0.7, 1.1, 1.9]
    nie = [0.1, 0.2, 0.5, 0.8]
    med = hcat(nde, nie, nde .+ nie)
    u2 = joint_uncertainty([:nde, :nie, :te], vec(mean(med; dims=1));
        sampling..., source=:influence, rows=med, ids, retain=false)
    c2 = contrast_uncertainty(u2, (nde=1.0, nie=1.0, te=-1.0))
    @test only(joint_covariance(c2)) == 0.0
    p2 = propagate_uncertainty(x -> [x[1] + x[2] - x[3], x[1]], u2;
        labels=[:null, :nde], method=:linear, jacobian=[1.0 1.0 -1.0; 1.0 0.0 0.0])
    @test joint_covariance(p2)[1, 1] >= 0.0
    @test isapprox(joint_covariance(p2)[1, 1], 0.0; atol=1e-14)
    @test joint_covariance(p2)[2, 2] ≈ joint_covariance(u2)[1, 1]

    # method=:linear on :analytic and retain=false, plus custom estimate consistency
    lin_a = propagate_uncertainty(x -> 2x[1] - x[2], A;
        labels=[:lin], method=:linear, jacobian=[2.0 -1.0])
    del_a = propagate_uncertainty(x -> 2x[1] - x[2], A;
        labels=[:lin], method=:delta, jacobian=[2.0 -1.0])
    @test lin_a.estimate == del_a.estimate
    @test joint_covariance(lin_a) ≈ joint_covariance(del_a)
    @test_throws ArgumentError propagate_uncertainty(x -> 2x[1] - x[2], A; labels=[:lin], method=:linear)
    u_nr = joint_uncertainty(labels, μ; sampling..., source=:draws, rows=X ./ sqrt(n), ids, retain=false)
    lin_nr = propagate_uncertainty(x -> 2x[1] - x[2], u_nr;
        labels=[:lin], method=:linear, jacobian=[2.0 -1.0], point=[42.0])
    @test lin_nr.estimate == [42.0]
    @test joint_covariance(lin_nr) ≈ joint_covariance(del_a)
    custom_est = [10.0, 25.0]
    u_ret = joint_uncertainty(labels, custom_est; sampling..., source=:draws, rows=X, ids, retain=true)
    u_noret = joint_uncertainty(labels, custom_est; sampling..., source=:draws, rows=X, ids, retain=false)
    @test contrast_uncertainty(u_ret, weights).estimate == [15.0]
    @test contrast_uncertainty(u_noret, weights).estimate == [15.0]

    # Hardened input normalisation
    @test_throws ArgumentError propagate_uncertainty(sum, A; labels=[:s], jacobian=[1.0, 1.0])
    @test_throws ArgumentError propagate_uncertainty(sum, A; labels=[:s], jacobian=1.0)
    @test_throws ArgumentError propagate_uncertainty(sum, A; labels=[:s], jacobian=x -> [1.0, 1.0])
    s1 = joint_uncertainty([:only], 2.5; sampling..., covariance=ones(1, 1))
    @test s1.estimate == [2.5]
    @test_throws DimensionMismatch joint_uncertainty(labels, 2.5; sampling...)
    @test_throws ArgumentError joint_uncertainty([:only], true; sampling...)
    @test_throws ArgumentError joint_uncertainty(labels, "bad"; sampling...)
    nt_u = joint_uncertainty(labels, (policy=3.0, baseline=1.0); sampling..., covariance=cov(X)/n)
    @test nt_u.estimate == [1.0, 3.0]
    @test_throws ArgumentError joint_uncertainty(labels, (policy=3.0, other=1.0); sampling...)

    # Overflow-safe centering on constant 1e308 rows
    big_rows = fill(1e308, 4, 2)
    u_big_draws = joint_uncertainty(labels, nothing; posterior..., rows=big_rows, ids)
    @test u_big_draws.estimate == [1e308, 1e308]
    @test Matrix(joint_covariance(u_big_draws)) == zeros(2, 2)
    u_big_inf = joint_uncertainty(labels, [1e308, 1e308]; sampling..., source=:influence, rows=big_rows, ids)
    @test joint_covariance(u_big_inf) == zeros(2, 2)

    # Order-independent context matching when joining columns
    reordered_ctx = (pairing=:panel23, conditioning=:baseline, unit=:subject, population=:cohort)
    u_reordered = joint_uncertainty(column(1), column(2; context=reordered_ctx))
    @test joint_covariance(u_reordered) ≈ cov(X)

    # Second-order, unscented, quadrature, budgeted Monte Carlo, and cache (VP06 / VP07)
    μ_nl = [0.8, 1.1]
    Σ_nl = [0.36 0.27; 0.27 0.49]
    ctx_nl = (population=:synthetic, conditioning=:joint_gaussian, unit=:draw, pairing=:nl)
    u_nl = joint_uncertainty([:θ1, :θ2], μ_nl; kind=:posterior, context=ctx_nl, covariance=Σ_nl)
    f_prod(x) = [x[1] * x[2]]
    J_prod(x) = [x[2] x[1]]
    H_prod = [0.0 1.0; 1.0 0.0]
    exact_m = μ_nl[1] * μ_nl[2] + Σ_nl[1, 2]
    exact_v = μ_nl[1]^2 * Σ_nl[2, 2] + μ_nl[2]^2 * Σ_nl[1, 1] +
              2 * μ_nl[1] * μ_nl[2] * Σ_nl[1, 2] + Σ_nl[1, 1] * Σ_nl[2, 2] + Σ_nl[1, 2]^2

    p2 = propagate_uncertainty(f_prod, u_nl; labels=[:prod], method=:second_order,
        jacobian=J_prod, hessian=H_prod)
    @test p2.estimate[1] ≈ exact_m atol=1e-12
    @test joint_covariance(p2)[1, 1] ≈ exact_v atol=1e-12
    @test uncertainty_components(p2).diagnostics.method === :second_order

    put = propagate_uncertainty(f_prod, u_nl; labels=[:prod], method=:unscented)
    @test put.estimate[1] ≈ exact_m atol=1e-12
    @test joint_covariance(put)[1, 1] > 0
    @test uncertainty_components(put).diagnostics.method === :unscented

    pgh = propagate_uncertainty(f_prod, u_nl; labels=[:prod], method=:quadrature, order=9)
    @test pgh.estimate[1] ≈ exact_m atol=1e-12
    @test joint_covariance(pgh)[1, 1] ≈ exact_v atol=1e-12
    @test uncertainty_components(pgh).diagnostics.method === :quadrature

    # Dimension guard for tensor-product quadrature
    u5 = joint_uncertainty([:a, :b, :c, :d, :e], zeros(5); kind=:posterior, context=ctx_nl,
        covariance=Matrix{Float64}(I, 5, 5))
    @test_throws ArgumentError propagate_uncertainty(sum, u5; labels=[:s], method=:quadrature)

    # Budgeted Monte Carlo interface (met vs exhausted)
    pmc = propagate_uncertainty(f_prod, u_nl; labels=[:prod], method=:monte_carlo,
        relative_mcse=0.02, min_draws=1000, batch_size=500, max_draws=20_000, rng=MersenneTwister(77))
    @test uncertainty_components(pmc).diagnostics.stopping_criterion_met === true
    @test uncertainty_components(pmc).diagnostics.budget_exhausted === false
    @test uncertainty_components(pmc).diagnostics.achieved_relative_mcse <= 0.02
    @test abs(pmc.estimate[1] - exact_m) < 0.1

    pmc_ex = propagate_uncertainty(f_prod, u_nl; labels=[:prod], method=:monte_carlo,
        relative_mcse=1e-5, min_draws=100, batch_size=100, max_draws=300, rng=MersenneTwister(77))
    @test uncertainty_components(pmc_ex).diagnostics.stopping_criterion_met === false
    @test uncertainty_components(pmc_ex).diagnostics.budget_exhausted === true
    @test uncertainty_components(pmc_ex).diagnostics.n_draws == 300

    # :mc alias for :monte_carlo
    u_draws = joint_uncertainty(labels, nothing; posterior..., rows=X, ids, iid=true)
    y_mc = propagate_uncertainty(x -> [x[1]^2, prod(x)], u_draws;
        labels=[:square, :product], method=:mc)
    y_full = propagate_uncertainty(x -> [x[1]^2, prod(x)], u_draws;
        labels=[:square, :product], method=:monte_carlo)
    @test y_mc.rows ≈ y_full.rows
    @test y_mc.estimate ≈ y_full.estimate
    @test uncertainty_components(y_mc).diagnostics.method === :monte_carlo

    pmc_alias = propagate_uncertainty(f_prod, u_nl; labels=[:prod], method=:mc,
        relative_mcse=0.02, min_draws=1000, batch_size=500, max_draws=20_000, rng=MersenneTwister(77))
    @test uncertainty_components(pmc_alias).diagnostics.parent === pmc.metadata.diagnostics.parent
    @test uncertainty_components(pmc_alias).diagnostics.method === :monte_carlo
    @test pmc_alias.estimate ≈ pmc.estimate
    @test joint_covariance(pmc_alias) ≈ joint_covariance(pmc)

    # Cache key identity & descendant invalidation
    k1 = uncertainty_cache_key(; data_hash="d1", mechanism=:m1, estimand=:ate,
        intervention=:do1, conditioning=:obs, config=(; k=2), seed=1, package_version="0.10.3")
    k2 = uncertainty_cache_key(; data_hash="d1", mechanism=:m1, estimand=:ate,
        intervention=:do2, conditioning=:obs, config=(; k=2), seed=1, package_version="0.10.3")
    @test k1 != k2
    cache = UncertaintyCache()
    calls = Ref(0)
    v1 = cache_get!(cache, k1; tags=[:M, :Y], dependencies=[:X => :M, :M => :Y]) do
        calls[] += 1
        return 42.0
    end
    v2 = cache_get!(cache, k1; tags=[:M, :Y]) do
        calls[] += 1
        return 99.0
    end
    @test v1 == 42.0 && v2 == 42.0 && calls[] == 1 && cache.hits == 1 && cache.misses == 1
    ev = invalidate!(cache, :X) # invalidates :X -> :M -> :Y
    @test ev == 1 && isempty(cache.entries)
end

@testset "Uncentred sandwich survives contrasts and joint assembly" begin
    ctx = (population=:cohort, unit=:site, conditioning=:baseline, pairing=:visit_batch)
    opts = (; kind=:sampling, context=ctx, ids=[:a,:b,:c], source=:influence, retain=true)
    X = [1. 3.; 2. 1.; 4. 6.]
    a = joint_uncertainty([:t1], [1.]; opts..., rows=X[:,1:1], center=false)
    b = joint_uncertainty([:t2], [2.]; opts..., rows=X[:,2:2], center=false)
    both = joint_uncertainty(a,b)
    @test Matrix(both.covariance) ≈ X' * X / 6
    @test only(contrast_uncertainty(both, (t1=-1,t2=1)).covariance) ≈ sum(abs2, X[:,2] - X[:,1]) / 6
    centered = joint_uncertainty([:t2], [2.]; opts..., rows=X[:,2:2])
    @test_throws ArgumentError joint_uncertainty(a,centered)
    @test_throws ArgumentError joint_uncertainty([:t1],[1.];kind=:posterior,context=ctx,
        source=:draws, rows=X[:,1:1], ids=1:3, center=false)
end

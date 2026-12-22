using Test, CausalDynamics, LinearAlgebra, Statistics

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
end

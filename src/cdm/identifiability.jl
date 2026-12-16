export fisher_information_sensitivity, profile_likelihood_grid

function _whiten_jacobian(J::Matrix{Float64}, Σ_obs, n_obs::Int)
    if Σ_obs isa Real
        σ2 = Float64(Σ_obs)
        isfinite(σ2) && σ2 > 0 || throw(ArgumentError("scalar Σ_obs must be finite and strictly positive"))
        return J ./ sqrt(σ2)
    elseif Σ_obs isa AbstractVector{<:Real}
        length(Σ_obs) == n_obs || throw(DimensionMismatch("vector Σ_obs has length $(length(Σ_obs)), expected $n_obs"))
        d_vec = Float64.(Σ_obs)
        all(x -> isfinite(x) && x > 0, d_vec) || throw(ArgumentError("diagonal Σ_obs entries must be finite and strictly positive"))
        return J ./ sqrt.(d_vec)
    elseif Σ_obs isa Diagonal{<:Real}
        return _whiten_jacobian(J, diag(Σ_obs), n_obs)
    elseif Σ_obs isa AbstractMatrix{<:Real}
        size(Σ_obs) == (n_obs, n_obs) || throw(DimensionMismatch("matrix Σ_obs must be $n_obs × $n_obs, got $(size(Σ_obs))"))
        Σ_mat = Matrix{Float64}(Σ_obs)
        all(isfinite, Σ_mat) || throw(ArgumentError("Σ_obs must contain finite real values"))
        scale = max(1.0, maximum(abs, Σ_mat))
        maximum(abs, Σ_mat .- Σ_mat') <= 1e-8 * scale || throw(ArgumentError("Σ_obs must be symmetric"))
        Σ_sym = 0.5 .* (Σ_mat .+ Σ_mat')
        F = cholesky(Symmetric(Σ_sym); check = false)
        issuccess(F) || throw(ArgumentError("Σ_obs must be positive definite"))
        return F.L \ J
    else
        throw(ArgumentError("Σ_obs must be a positive scalar, positive vector, or symmetric positive-definite matrix"))
    end
end

"""
    fisher_information_sensitivity(obs_mean_fn, θ0, Σ_obs; param_names=nothing, rel_step=1e-5, rcond_tol=1e-6)

Assess local practical identifiability around ``\\theta_0`` via the Fisher
Information Matrix (FIM) for a Gaussian observation model
``y \\sim \\mathcal{N}(\\mu(\\theta), \\Sigma_{\\text{obs}})``.

Computes the central finite-difference sensitivity Jacobian
``J = \\partial \\mu(\\theta) / \\partial \\theta``, forms the whitened
sensitivity ``J_w = \\Sigma_{\\text{obs}}^{-1/2} J`` and FIM
``I(\\theta_0) = J^{\\top} \\Sigma_{\\text{obs}}^{-1} J``, and diagnoses
weak local parameter directions from the spectral decomposition
of ``I(\\theta_0)``.

# Arguments
- `obs_mean_fn(θ)`: deterministic map returning the stacked expected
  observation vector of length ``N``.
- `θ0`: length-``p`` parameter vector at which to linearise.
- `Σ_obs`: observation covariance, given as a positive scalar variance, a
  length-``N`` diagonal variance vector, or an ``N \\times N`` symmetric
  positive-definite matrix.
- `param_names`: optional parameter labels of length ``p``.
- `rel_step`: relative finite-difference perturbation size (default `1e-5`).
- `rcond_tol`: relative eigenvalue threshold `λ < rcond_tol * λ_max` defining
  sloppy / non-identifiable directions (default `1e-6`).

# Returns
A `NamedTuple` with fields:
- `jacobian::Matrix{Float64}` (``N \\times p``)
- `fim::Matrix{Float64}` (``p \\times p`` symmetric Fisher information matrix)
- `eigenvalues::Vector{Float64}` (descending order)
- `eigenvectors::Matrix{Float64}` (``p \\times p``, columns aligned with `eigenvalues`)
- `condition_number::Float64`
- `identifiable_rank::Int`
- `practically_identifiable::Bool`
- `sloppy_directions::Matrix{Float64}` (``p \\times (p - \\text{identifiable\\_rank})``)
- `parameter_se::Vector{Float64}` (Cramér–Rao asymptotic SEs from the
  pseudoinverse, with `NaN` for parameters participating in sloppy directions)
- `param_names::Vector`

The diagnostic concerns a Gaussian mean model with parameter-independent
covariance. The eigenvalue ratio depends on the parameterisation and measures
relative sensitivity at the chosen point. Full numerical rank alone gives no
guarantee of small standard errors or global identifiability.

# References
- Gutenkunst, R. N., Waterfall, J. J., Casey, F. P., Brown, K. S., Myers,
  C. R., & Sethna, J. P. (2007). Universally sloppy parameter sensitivities in
  systems biology models. *PLoS Computational Biology*, *3*(10), e189.
  [doi:10.1371/journal.pcbi.0030189](https://doi.org/10.1371/journal.pcbi.0030189).
"""
function fisher_information_sensitivity(
    obs_mean_fn,
    θ0::AbstractVector{<:Real},
    Σ_obs;
    param_names = nothing,
    rel_step::Float64 = 1e-5,
    rcond_tol::Float64 = 1e-6,
)
    p = length(θ0)
    p >= 1 || throw(ArgumentError("θ0 must be non-empty"))
    θ = Float64.(collect(θ0))
    all(isfinite, θ) || throw(ArgumentError("θ0 must contain finite real values"))
    isfinite(rel_step) && rel_step > 0 || throw(ArgumentError("rel_step must be finite and positive"))
    isfinite(rcond_tol) && rcond_tol >= 0 || throw(ArgumentError("rcond_tol must be finite and non-negative"))

    names = if param_names === nothing
        Symbol[Symbol("θ", i) for i in 1:p]
    else
        length(param_names) == p || throw(DimensionMismatch("param_names length $(length(param_names)) does not match θ0 length $p"))
        collect(param_names)
    end

    μ0 = Float64.(collect(obs_mean_fn(θ)))
    n_obs = length(μ0)
    n_obs >= 1 || throw(ArgumentError("obs_mean_fn must return a non-empty vector"))
    all(isfinite, μ0) || throw(ArgumentError("obs_mean_fn(θ0) returned non-finite values"))

    jacobian = Matrix{Float64}(undef, n_obs, p)
    θ_plus = copy(θ)
    θ_minus = copy(θ)
    for j in 1:p
        h = rel_step * max(1.0, abs(θ[j]))
        θ_plus[j] = θ[j] + h
        θ_minus[j] = θ[j] - h
        μ_plus = Float64.(collect(obs_mean_fn(θ_plus)))
        μ_minus = Float64.(collect(obs_mean_fn(θ_minus)))
        length(μ_plus) == n_obs && length(μ_minus) == n_obs ||
            throw(DimensionMismatch("obs_mean_fn returned inconsistent observation length"))
        all(isfinite, μ_plus) && all(isfinite, μ_minus) ||
            throw(ArgumentError("obs_mean_fn returned non-finite values during perturbation of parameter $j"))
        jacobian[:, j] = (μ_plus .- μ_minus) ./ (2.0 * h)
        θ_plus[j] = θ[j]
        θ_minus[j] = θ[j]
    end

    J_w = _whiten_jacobian(jacobian, Σ_obs, n_obs)
    fim_raw = J_w' * J_w
    fim = 0.5 .* (fim_raw .+ fim_raw')

    # SVD of the whitened Jacobian preserves small singular values without
    # squaring the condition number prior to decomposition.
    # A tall Jacobian already has a full right basis in the thin SVD.
    F_svd = svd(J_w; full = n_obs < p)
    eigenvalues = zeros(Float64, p)
    k_sv = length(F_svd.S)
    eigenvalues[1:k_sv] .= F_svd.S .^ 2
    eigenvectors = Matrix{Float64}(F_svd.V)

    λ_max = eigenvalues[1]
    if λ_max <= 0.0
        return (;
            jacobian,
            fim,
            eigenvalues,
            eigenvectors,
            condition_number = Inf,
            identifiable_rank = 0,
            practically_identifiable = false,
            sloppy_directions = copy(eigenvectors),
            parameter_se = fill(NaN, p),
            param_names = names,
        )
    end

    tol = rcond_tol * λ_max
    id_idx = findall(λ -> λ > 0 && λ >= tol, eigenvalues)
    sloppy_idx = findall(λ -> λ == 0 || λ < tol, eigenvalues)
    identifiable_rank = length(id_idx)
    practically_identifiable = identifiable_rank == p

    λ_min = eigenvalues[end]
    condition_number = λ_min > 0.0 ? λ_max / λ_min : Inf
    sloppy_directions = eigenvectors[:, sloppy_idx]

    V_id = eigenvectors[:, id_idx]
    inv_λ_id = 1.0 ./ eigenvalues[id_idx]
    cov_diag = abs2.(V_id) * inv_λ_id

    parameter_se = Vector{Float64}(undef, p)
    for j in 1:p
        sloppy_weight = isempty(sloppy_idx) ? 0.0 : sum(abs2, view(sloppy_directions, j, :))
        var_j = cov_diag[j]
        if sloppy_weight > 1e-6 || var_j <= 0.0 || !isfinite(var_j)
            parameter_se[j] = NaN
        else
            parameter_se[j] = sqrt(var_j)
        end
    end

    return (;
        jacobian,
        fim,
        eigenvalues,
        eigenvectors,
        condition_number,
        identifiable_rank,
        practically_identifiable,
        sloppy_directions,
        parameter_se,
        param_names = names,
    )
end

function _central_gradient(fn, u::Vector{Float64}; rel_step::Float64 = 1e-6)
    m = length(u)
    g = Vector{Float64}(undef, m)
    u_work = copy(u)
    for j in 1:m
        h = rel_step * max(1.0, abs(u[j]))
        u_work[j] = u[j] + h
        fp = Float64(fn(u_work))
        u_work[j] = u[j] - h
        fm = Float64(fn(u_work))
        u_work[j] = u[j]
        isfinite(fp) && isfinite(fm) || return fill(NaN, m)
        g[j] = (fp - fm) / (2.0 * h)
    end
    return g
end

function _bfgs_minimise(fn, u0::Vector{Float64}; max_iters::Int = 80, step_tol::Float64 = 1e-6)
    m = length(u0)
    u = copy(u0)
    f_cur = Float64(fn(u))
    isfinite(f_cur) || return u, f_cur, false

    H = Matrix{Float64}(I, m, m)
    g = _central_gradient(fn, u)
    all(isfinite, g) || return u, f_cur, false

    for _ in 1:max_iters
        if maximum(abs, g) <= step_tol
            return u, f_cur, true
        end
        d = -(H * g)
        if dot(d, g) >= 0.0
            H = Matrix{Float64}(I, m, m)
            d = -g
        end
        slope = dot(g, d)

        α = 1.0
        accepted = false
        u_next = u
        f_next = f_cur
        for _ in 1:30
            cand = u .+ α .* d
            fc = try
                Float64(fn(cand))
            catch
                NaN
            end
            if isfinite(fc) && fc <= f_cur + 1e-4 * α * slope
                u_next = cand
                f_next = fc
                accepted = true
                break
            end
            α *= 0.5
        end
        accepted || break

        s = u_next .- u
        step_rel = maximum(abs, s) / max(1.0, maximum(abs, u))
        u = u_next
        f_cur = f_next
        step_rel <= step_tol && return u, f_cur, true

        g_next = _central_gradient(fn, u)
        all(isfinite, g_next) || break
        y = g_next .- g
        sy = dot(s, y)
        sn = norm(s)
        yn = norm(y)
        if sy > 1e-12 * sn * yn
            ρ = 1.0 / sy
            V = Matrix{Float64}(I, m, m) .- ρ .* (s * y')
            H = _symmetrize(V * H * V') .+ ρ .* (s * s')
        end
        g = g_next
    end
    return u, f_cur, false
end

function _nelder_mead_minimise(fn, u0::Vector{Float64}; max_iters::Int = 80, step_tol::Float64 = 1e-6)
    m = length(u0)
    simplex = Vector{Vector{Float64}}(undef, m + 1)
    vals = Vector{Float64}(undef, m + 1)
    simplex[1] = copy(u0)
    vals[1] = Float64(fn(u0))
    for i in 1:m
        v = copy(u0)
        v[i] += 0.05 * max(1.0, abs(v[i]))
        simplex[i + 1] = v
        vals[i + 1] = Float64(fn(v))
    end

    for _ in 1:(max_iters * 2)
        order = sortperm(vals)
        simplex = simplex[order]
        vals = vals[order]

        spread = maximum(i -> maximum(abs, simplex[i] .- simplex[1]), 2:(m + 1))
        spread <= step_tol * max(1.0, maximum(abs, simplex[1])) && break

        centroid = zeros(Float64, m)
        for i in 1:m
            centroid .+= simplex[i]
        end
        centroid ./= m

        xr = centroid .+ (centroid .- simplex[end])
        fr = Float64(fn(xr))
        if vals[1] <= fr < vals[m]
            simplex[end] = xr
            vals[end] = fr
        elseif fr < vals[1]
            xe = centroid .+ 2.0 .* (xr .- centroid)
            fe = Float64(fn(xe))
            if fe < fr
                simplex[end] = xe
                vals[end] = fe
            else
                simplex[end] = xr
                vals[end] = fr
            end
        else
            outside = fr < vals[end]
            endpoint = outside ? xr : simplex[end]
            xc = centroid .+ 0.5 .* (endpoint .- centroid)
            fc = Float64(fn(xc))
            if fc <= (outside ? fr : vals[end])
                simplex[end] = xc
                vals[end] = fc
            else
                for i in 2:(m + 1)
                    simplex[i] = simplex[1] .+ 0.5 .* (simplex[i] .- simplex[1])
                    vals[i] = Float64(fn(simplex[i]))
                end
            end
        end
    end
    best = argmin(vals)
    return simplex[best], vals[best]
end

"""
    profile_likelihood_grid(negloglik, θ0, idx, grid; max_iters=80, step_tol=1e-6)

Compute a one-dimensional profile negative log-likelihood over `grid` for
parameter `idx`:

```math
\\ell_p(v) = \\min_{\\theta_{-\\text{idx}}} \\text{negloglik}\\!\\left(\\theta_{\\text{idx}} = v, \\theta_{-\\text{idx}}\\right).
```

Nuisance parameters ``\\theta_{-\\text{idx}}`` are optimised using damped BFGS
with central finite-difference gradients and Armijo backtracking, falling back
to Nelder–Mead when gradients are unavailable, warm-started outward from
`θ0[idx]`.

# Returns
A `NamedTuple` with fields:
- `grid::Vector{Float64}`
- `profile_nll::Vector{Float64}`
- `delta_nll::Vector{Float64}`: likelihood-ratio statistic ``2(\\ell_p(v) - \\ell_{\\min})``
- `flat_profile::Bool`: `true` when `maximum(delta_nll) < 3.84` (``\\chi^2_{1,0.95}``),
  indicating that the supplied grid does not reach the nominal cutoff.

The likelihood ratio is relative to the best value **on the supplied grid**.
Use a grid containing a well-optimised unconstrained estimate and check both
tails before interpreting an interval. Nuisance optimisation is local. Use
unconstrained coordinates (for example, log rates for positive parameters).
The chi-squared reference assumes a regular interior optimum.

# References
- Raue, A., Kreutz, C., Maiwald, T., Bachmann, J., Schilling, M.,
  Klingmüller, U., & Timmer, J. (2009). Structural and practical
  identifiability analysis of partially observed dynamical models by exploiting
  the profile likelihood. *Bioinformatics*, *25*(15), 1923–1929.
  [doi:10.1093/bioinformatics/btp358](https://doi.org/10.1093/bioinformatics/btp358).
"""
function profile_likelihood_grid(
    negloglik,
    θ0::AbstractVector{<:Real},
    idx::Int,
    grid::AbstractVector{<:Real};
    max_iters::Int = 80,
    step_tol::Float64 = 1e-6,
)
    p = length(θ0)
    p >= 1 || throw(ArgumentError("θ0 must be non-empty"))
    1 <= idx <= p || throw(BoundsError(θ0, idx))
    θ_init = Float64.(collect(θ0))
    all(isfinite, θ_init) || throw(ArgumentError("θ0 must contain finite real values"))

    grid_vec = Float64.(collect(grid))
    !isempty(grid_vec) || throw(ArgumentError("grid must be non-empty"))
    all(isfinite, grid_vec) || throw(ArgumentError("grid must contain finite real values"))
    max_iters >= 1 || throw(ArgumentError("max_iters must be at least 1"))
    isfinite(step_tol) && step_tol > 0 || throw(ArgumentError("step_tol must be finite and positive"))

    n_grid = length(grid_vec)
    profile_nll = Vector{Float64}(undef, n_grid)

    if p == 1
        for k in 1:n_grid
            val = Float64(negloglik([grid_vec[k]]))
            isfinite(val) || throw(ArgumentError("negloglik returned non-finite value at grid[$k] = $(grid_vec[k])"))
            profile_nll[k] = val
        end
    else
        free_idx = [j for j in 1:p if j != idx]
        θ_work = copy(θ_init)

        function solve_at(v::Float64, u_start::Vector{Float64})
            function sub_obj(u::Vector{Float64})
                θ_work[idx] = v
                for (pos, j) in enumerate(free_idx)
                    θ_work[j] = u[pos]
                end
                return Float64(negloglik(θ_work))
            end
            u_opt, f_opt, converged = _bfgs_minimise(sub_obj, u_start; max_iters, step_tol)
            if !converged
                u_alt, f_alt = _nelder_mead_minimise(sub_obj, u_opt; max_iters, step_tol)
                if isfinite(f_alt) && (!isfinite(f_opt) || f_alt < f_opt)
                    u_opt, f_opt = u_alt, f_alt
                end
            end
            return u_opt, f_opt
        end

        u0_free = θ_init[free_idx]
        left_order = sort([k for k in 1:n_grid if grid_vec[k] <= θ_init[idx]]; by = k -> grid_vec[k], rev = true)
        right_order = sort([k for k in 1:n_grid if grid_vec[k] > θ_init[idx]]; by = k -> grid_vec[k])

        for branch in (left_order, right_order)
            u_warm = u0_free
            for k in branch
                u_opt, f_opt = solve_at(grid_vec[k], u_warm)
                # Verify warm-start did not drift to a worse local minimum than θ0[-idx].
                if u_warm !== u0_free
                    u_alt, f_alt = solve_at(grid_vec[k], u0_free)
                    if isfinite(f_alt) && (!isfinite(f_opt) || f_alt < f_opt)
                        u_opt, f_opt = u_alt, f_alt
                    end
                end
                isfinite(f_opt) || throw(ArgumentError("negloglik optimisation failed at grid[$k] = $(grid_vec[k])"))
                profile_nll[k] = f_opt
                u_warm = u_opt
            end
        end
    end

    min_nll = minimum(profile_nll)
    delta_nll = 2.0 .* (profile_nll .- min_nll)
    flat_profile = maximum(delta_nll) < 3.84

    return (;
        grid = grid_vec,
        profile_nll,
        delta_nll,
        flat_profile,
    )
end

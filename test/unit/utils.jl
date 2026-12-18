struct MockSurrogate <: BOSS.SurrogateModel end
BOSS.dimension_independent_given_parameters(::Type{<:MockSurrogate}) = true

struct MockModelPosterior <: BOSS.ModelPosterior{MockSurrogate}
    mean_val::Vector{Float64}
    var_val::Vector{Float64}
end

BOSS.mean(post::MockModelPosterior, ::AbstractVector{<:Real}) = post.mean_val
BOSS.mean(post::MockModelPosterior, X::AbstractMatrix{<:Real}) = repeat(post.mean_val, 1, size(X, 2))
BOSS.var(post::MockModelPosterior, ::AbstractVector{<:Real}) = post.var_val
BOSS.var(post::MockModelPosterior, X::AbstractMatrix{<:Real}) = repeat(post.var_val, 1, size(X, 2))


# A two-output `ModelPosterior` of a `TransformedModel` (a sliceable posterior which is not a `DefaultModelPosterior`).
function scaled_posterior(base_model, base_params)
    parameters = [InferenceParameter(:a, 2., (0., 10.))]
    observables = [ObservableOutput(:o1, 3., 0., 1.), ObservableOutput(:o2, 4., 0., 1.)]
    X = reshape(collect(1.:5.), 1, :)
    Y = [3 .* sin.(X[1,:])' .+ 6.; 4 .* cos.(X[1,:])' .+ 8.]

    model = scaled_model(base_model, parameters, observables)
    return BOSS.model_posterior(model, BOSS.TransformedParams(base_params), ExperimentData(X, Y))
end

function scaled_gp_posterior()
    base = GaussianProcess(;
        amplitude_priors = fill(LogNormal(), 2),
        lengthscale_priors = fill(BOSS.mvlognormal([1.], [1.]), 2),
        noise_std_priors = fill(Dirac(1e-4), 2),
    )
    return scaled_posterior(base, GaussianProcessParams([1. 1.5], [1., 2.], [1e-4, 1e-4]))
end

function scaled_warped_gp_posterior()
    base = WarpedGP(;
        amplitude_priors = fill(LogNormal(), 2),
        lengthscale_priors = fill(BOSS.mvlognormal([1.], [1.]), 2),
        noise_std_priors = fill(Dirac(1e-4), 2),
        output_warpings = fill(AffineWarping(; shift_prior=Dirac(0.), scale_prior=Dirac(1.)), 2),
    )
    return scaled_posterior(base, WarpedGPParams([1. 1.5], [1., 2.], [1e-4, 1e-4], [[0., 1.], [0., 1.]]))
end


"""
    NormalSumLikelihood(; sum_lengths, z_obs, std_obs)

The observation is assumed to have been generated from a normal distribution
as `z_o \\sim Normal(f(x), Diagonal(std_obs))`, where each element of `z_o`
is a sum of multiple variables modeled by the surrogate model.
(I.e. model resolution is higher than the observation resolution.)

We can use the simulator to query `y = f(x)`, and then sum the appropriate subsets of `y`
to obtain the observations `z_o`. The subsets are assumed to be contiguous.

# Kwargs
- `sum_lengths::Vector{Int}`: The lengths of each sum group. Assure that `length(sum_lengths) == length(z_obs)`.
- `z_obs::Vector{Float64}`: The observed values from the real experiment.
- `std_obs::Vector{Float64}`: The standard deviations of the Gaussian
        observation noise on each dimension of the "ground truth" observation.
"""
@kwdef struct NormalSumLikelihood <: Likelihood
    sum_lengths::Vector{Int}
    z_obs::Vector{Float64}
    std_obs::Vector{Float64}

    function NormalSumLikelihood(sum_lengths::Vector{Int}, z_obs::Vector{Float64}, std_obs::Vector{Float64})
        @assert length(sum_lengths) == length(z_obs) "sum_lengths and z_obs must have the same length"
        new(sum_lengths, z_obs, std_obs)
    end
end

likelihood_kind(::NormalSumLikelihood) = Marginalizable()

y_dim(like::NormalSumLikelihood) = sum(like.sum_lengths)

function _indexed_sum(y::AbstractVector{<:Real}, sum_lengths::Vector{Int})
    z = similar(y, length(sum_lengths))
    return _indexed_sum!(z, y, sum_lengths)
end
function _indexed_sum!(z::AbstractVector{<:Real}, y::AbstractVector{<:Real}, sum_lengths::Vector{Int})
    idx = 1
    for (i, len) in enumerate(sum_lengths)
        z[i] = sum(@view y[idx:(idx + len - 1)])
        idx += len
    end
    return z
end

function _mean_and_var_sum(μ_y::AbstractVector{<:Real}, var_y::AbstractVector{<:Real}, sum_lengths::Vector{Int})
    μ_z = _indexed_sum(μ_y, sum_lengths)
    var_z = _indexed_sum(var_y, sum_lengths)
    return μ_z, var_z
end
function _mean_and_var_sum(μs_y::AbstractMatrix{<:Real}, vars_y::AbstractMatrix{<:Real}, sum_lengths::Vector{Int})
    # μs_z = mapslices(μ_y -> _indexed_sum(μ_y, like.sum_lengths), μs_y; dims=2) # by col
    # vars_z = mapslices(var_y -> _indexed_sum(var_y, like.sum_lengths), vars_y; dims=2) # by col
    
    μs_z = similar(μs_y, length(sum_lengths), size(μs_y, 2))
    vars_z = similar(vars_y, length(sum_lengths), size(vars_y, 2))
    
    Threads.@threads for i in 1:size(μs_y, 2)
        _indexed_sum!((@view μs_z[:, i]), (@view μs_y[:, i]), sum_lengths)
        _indexed_sum!((@view vars_z[:, i]), (@view vars_y[:, i]), sum_lengths)
    end

    return μs_z, vars_z
end

function loglike_marginal(like::NormalSumLikelihood, y::AbstractVector{<:Real})
    z = _indexed_sum(y, like.sum_lengths)
    return logpdf.(Normal.(z, like.std_obs), like.z_obs)
end

function _warn_normal_sum_sampled_predictive()
    @warn "`NormalSumLikelihood` does not implement exact `predictive_samples`-based support for " *
        "`SampledPredictive` models (e.g. `WarpedGaussianProcess`) yet; falling back to a " *
        "Gaussian-moment approximation via `mean_and_var`, which may be inaccurate for a " *
        "non-Gaussian predictive distribution." maxlog=1
end

function log_marginal_likelihood_mean(::SampledPredictive, like::NormalSumLikelihood, model_post::ModelPosterior)
    _warn_normal_sum_sampled_predictive()
    return log_marginal_likelihood_mean(GaussianPredictive(), like, model_post)
end
function log_marginal_likelihood_mean(::GaussianPredictive, like::NormalSumLikelihood, model_post::ModelPosterior)
    z_obs = like.z_obs
    std_obs = like.std_obs

    function log_ml_mean(x::AbstractVector{<:Real})
        μ_y, var_y = mean_and_var(model_post, x)
        μ_sum, var_sum = _mean_and_var_sum(μ_y, var_y, like.sum_lengths)
        std = sqrt.(std_obs.^2 .+ var_sum)
        return logpdf.(Normal.(μ_sum, std), z_obs)
    end
    function log_ml_mean(X::AbstractMatrix{<:Real})
        μs_y, vars_y = mean_and_var(model_post, X)
        μs_sum, vars_sum = _mean_and_var_sum(μs_y, vars_y, like.sum_lengths)
        std_obs_mat = repeat(std_obs, 1, size(vars_sum, 2))
        std_mat = sqrt.(std_obs_mat.^2 .+ vars_sum)
        y_mat = repeat(z_obs, 1, size(μs_sum, 2))
        return ((μ, std, y) -> logpdf(Normal(μ, std), y)).(μs_sum, std_mat, y_mat)
    end
    return log_ml_mean
end

function log_sq_likelihood_mean(::SampledPredictive, like::NormalSumLikelihood, model_post::ModelPosterior)
    _warn_normal_sum_sampled_predictive()
    return log_sq_likelihood_mean(GaussianPredictive(), like, model_post)
end
function log_sq_likelihood_mean(::GaussianPredictive, like::NormalSumLikelihood, model_post::ModelPosterior)
    z_obs = like.z_obs
    std_obs = like.std_obs

    function log_sq_like_mean(x::AbstractVector{<:Real})
        μ_y, var_y = mean_and_var(model_post, x)
        μ_sum, var_sum = _mean_and_var_sum(μ_y, var_y, like.sum_lengths)
        
        std = sqrt.((std_obs.^2 .+ (2 .* var_sum)) ./ 2)
        # log_C = log( 1 / prod(2 * sqrt(π) .* std_obs) )
        log_C = (-1) * sum(log.(2 * sqrt(π) .* std_obs))
        return log_C + logpdf(MvNormal(μ_sum, std), z_obs)
    end
    function log_sq_like_mean(X::AbstractMatrix{<:Real})
        μs_y, vars_y = mean_and_var(model_post, X)
        μs_sum, vars_sum = _mean_and_var_sum(μs_y, vars_y, like.sum_lengths)
        
        std_obs_mat = repeat(std_obs, 1, size(vars_sum, 2))
        std_mat = sqrt.((std_obs_mat.^2 .+ (2 .* vars_sum)) ./ 2)
        y_mat = repeat(z_obs, 1, size(μs_sum, 2))
        lls = ((μ, std, y) -> logpdf(Normal(μ, std), y)).(μs_sum, std_mat, y_mat)
        # log_C = log( 1 / prod(2 * sqrt(π) .* std_obs) )
        log_C = (-1) * sum(log.(2 * sqrt(π) .* std_obs))
        return log_C .+ sum.(eachcol(lls))
    end
    return log_sq_like_mean
end

function get_subset(like::NormalSumLikelihood, y_set::AbstractVector{<:Bool})
    return NormalSumLikelihood(
        like.z_obs[y_set],
        like.std_obs[y_set],
    )
end

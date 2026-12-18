
"""
    NormalDiffLikelihood(; z_obs, std_obs)

The observation is assumed to have been generated from a normal distribution
as `z_o \\sim Normal(f(x), Diagonal(std_obs))`. The function `f` returns the discrepancy `y = abs(f_sim(x) - z_o)`, where `f_sim` is the simulator.

This likelihood is just for showcasing how discarding the sign can decrease performance of BOSIP.

(!) We ignore that the non-negative discrepancy `y` is modeled by real-valued GP
    in order to maintain the analytical solution for the likelihood expectation and variance. 
    The difference should be negligible as long as `std_obs` is small.

# Kwargs
- `std_obs::Vector{Float64}`: The standard deviations of the Gaussian
        observation noise on each dimension of the "ground truth" observation.
"""
@kwdef struct NormalDiffLikelihood <: Likelihood
    std_obs::Vector{Float64}
end

likelihood_kind(::NormalDiffLikelihood) = Marginalizable()

y_dim(like::NormalDiffLikelihood) = length(like.std_obs)

function loglike_marginal(like::NormalDiffLikelihood, y::AbstractVector{<:Real})
    return logpdf.(Normal.(zero(like.std_obs), like.std_obs), y)
end

# (!) This is only an approximation. We ignore that the non-negative discrepancy `y` is modeled by real-valued GP
#     in order to maintain the analytical solution. The difference should be negligible as long as `std_obs` is small.
function log_marginal_likelihood_mean(::GaussianPredictive, like::NormalDiffLikelihood, model_post::ModelPosterior)
    zero_diff = zero(like.std_obs)
    std_obs = like.std_obs

    function log_ml_mean(x::AbstractVector{<:Real})
        μ_y, std_y = mean_and_std(model_post, x)
        std = sqrt.(std_obs.^2 .+ std_y.^2)
        return logpdf.(Normal.(μ_y, std), zero_diff)
    end
    function log_ml_mean(X::AbstractMatrix{<:Real})
        μs_y, stds_y = mean_and_std(model_post, X)
        std_obs_mat = repeat(std_obs, 1, size(stds_y, 2))
        std_mat = sqrt.(std_obs_mat.^2 .+ stds_y.^2)
        y_mat = repeat(zero_diff, 1, size(μs_y, 2))
        return ((μ, std, y) -> logpdf(Normal(μ, std), y)).(μs_y, std_mat, y_mat)
    end
    return log_ml_mean
end

# (!) This is only an approximation. We ignore that the non-negative discrepancy `y` is modeled by real-valued GP
#     in order to maintain the analytical solution. The difference should be negligible as long as std_obs is small.
function log_sq_likelihood_mean(::GaussianPredictive, like::NormalDiffLikelihood, model_post::ModelPosterior)
    zero_diff = zero(like.std_obs)
    std_obs = like.std_obs

    function log_sq_like_mean(x::AbstractVector{<:Real})
        μ_y, std_y = mean_and_std(model_post, x)
        
        std = sqrt.((std_obs.^2 .+ (2 .* std_y.^2)) ./ 2)
        # log_C = log( 1 / prod(2 * sqrt(π) .* std_obs) )
        log_C = (-1) * sum(log.(2 * sqrt(π) .* std_obs))
        return log_C + logpdf(MvNormal(μ_y, std), zero_diff)
    end
    function log_sq_like_mean(X::AbstractMatrix{<:Real})
        μs_y, stds_y = mean_and_std(model_post, X)

        std_obs_mat = repeat(std_obs, 1, size(stds_y, 2))
        std_mat = sqrt.((std_obs_mat.^2 .+ (2 .* stds_y.^2)) ./ 2)
        y_mat = repeat(zero_diff, 1, size(μs_y, 2))
        lls = ((μ, std, y) -> logpdf(Normal(μ, std), y)).(μs_y, std_mat, y_mat)
        # log_C = log( 1 / prod(2 * sqrt(π) .* std_obs) )
        log_C = (-1) * sum(log.(2 * sqrt(π) .* std_obs))
        return log_C .+ sum.(eachcol(lls))
    end
    return log_sq_like_mean
end

function get_subset(like::NormalDiffLikelihood, y_set::AbstractVector{<:Bool})
    return NormalDiffLikelihood(
        like.std_obs[y_set],
    )
end

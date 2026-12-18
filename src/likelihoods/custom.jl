
"""
    CustomLikelihood(; log_ψ::Function)

A custom likelihood defined via providing the log-likelihood mapping ``log_ψ(y, x) ↦ log p(z_o|y)``,
where ``z_o`` is the observation, ``y`` is the output of `f` modeled by the surrogate model,
and ``x`` are the input parameters (which will usually not be used for the calculation).

The parameters ``x`` are provided for special cases, where some transformation of the modeled variable
is used, which is based on the input parameters.

## Keywords
- `log_ψ::Function`: A function `log(ℓ) = log_ψ(y, x)` computing the log-likelihood
        for a given model output `y` and input parameters `x`.
        Here, `y` is the output of `f` modeled by the surrogate model
        and `x` are the input parameters (which will usually not be used for the calculation).
- `y_dim::Int`: The dimension of the output `y` used in the likelihood.
- `mc_samples::Int = 1000`: Number of Monte Carlo samples to use when computing the expected log-likelihood
        and its variance.
"""
@kwdef struct CustomLikelihood <: MonteCarloLikelihood
    log_ψ::Function
    y_dim::Int
    mc_samples::Int
end

# defined directly through `loglike` (the user-provided `log_ψ`), not `loglike_marginal`
likelihood_kind(::CustomLikelihood) = JointOnly()

function loglike(like::CustomLikelihood, y::AbstractVector{<:Real}, x::AbstractVector{<:Real})
    return like.log_ψ(y, x)
end

function y_dim(like::CustomLikelihood)
    return like.y_dim
end

function mc_samples(like::CustomLikelihood)
    return like.mc_samples
end

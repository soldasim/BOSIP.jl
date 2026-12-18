
"""
    CombinedLikelihood(Vector{Likelihood}, ::Vector{UnitRange{Int}})
    CombinedLikelihood(; kwargs...)

Combines multiple [`Likelihood`](@ref)s into a single likelihood by assuming independence.

To make the combined likelihood robust against some of the individual likelihoods being
completely wrong, provide the `ε` keyword or wrap them in [`RobustLikelihood`](@ref).
See also [`make_robust`](@ref).

## Keywords
- `likelihoods::Vector{Likelihood}`: A vector of likelihoods to be combined.
- `y_ranges::Vector{UnitRange{Int}}`: A vector of ranges specifying the indices
    of the output `y` corresponding to each likelihood.
- `ε::Union{Nothing, Real, AbstractVector{<:Real}}`: If provided, each individual likelihood is wrapped
    in a [`RobustLikelihood`](@ref) with the additive parameter `ε` (shared, or one value per likelihood).
    Defaults to `nothing`, in which case the likelihoods are not modified.
"""
struct CombinedLikelihood <: Likelihood
    likelihoods::Vector{Likelihood}
    y_ranges::Vector{UnitRange{Int}}

    function CombinedLikelihood(likelihoods::Vector{Likelihood}, y_ranges::Vector{UnitRange{Int}})
        @assert length(likelihoods) > 0
        @assert length(likelihoods) == length(y_ranges)
        new(likelihoods, y_ranges)
    end
end
function CombinedLikelihood(likelihoods, y_ranges)
    likelihoods = convert(Vector{Likelihood}, likelihoods)
    y_ranges = convert(Vector{UnitRange{Int}}, y_ranges)
    return CombinedLikelihood(likelihoods, y_ranges)
end
function CombinedLikelihood(; likelihoods, y_ranges, ε=nothing)
    like = CombinedLikelihood(likelihoods, y_ranges)
    isnothing(ε) || (like = make_robust(like, ε))
    return like
end

likelihood_kind(like::CombinedLikelihood) =
    all(isa.(likelihood_kind.(like.likelihoods), Marginalizable)) ? Marginalizable() : JointOnly()

y_dim(like::CombinedLikelihood) = maximum(last, like.y_ranges)

function loglike_marginal(like::CombinedLikelihood, y::AbstractVector{<:Real})
    return vcat([loglike_marginal(l, y[rng]) for (l, rng) in zip(like.likelihoods, like.y_ranges)]...)
end
function loglike_marginal(like::CombinedLikelihood, y::AbstractVector{<:Real}, x::AbstractVector{<:Real})
    return vcat([loglike_marginal(l, y[rng], x) for (l, rng) in zip(like.likelihoods, like.y_ranges)]...)
end

# Split the posterior of the whole `y` vector into posteriors of the individual `y_ranges`.
function _sub_posteriors(f, like::CombinedLikelihood, model_post::ModelPosterior)
    if !BOSS.sliceable(model_post)
        @error "`CombinedLikelihood` only supports sliceable `SurrogateModel`s for now."
        throw(MethodError(f, (like, model_post)))
    end
    return [BOSS.DefaultModelPosterior([BOSS.slice(model_post, i) for i in rng]) for rng in like.y_ranges]
end

# Behavior doesn't depend on `predictive_kind`: each constituent likelihood handles its own kind
# dispatch internally, so this recurses uniformly for both `GaussianPredictive`/`SampledPredictive`.
function log_marginal_likelihood_mean(::PredictiveKind, like::CombinedLikelihood, model_post::ModelPosterior)
    model_posts = _sub_posteriors(log_marginal_likelihood_mean, like, model_post)
    ml_means = log_marginal_likelihood_mean.(like.likelihoods, model_posts)

    function log_ml_mean(x::AbstractVector{<:Real})
        return vcat([f(x) for f in ml_means]...)
    end
    function log_ml_mean(X::AbstractMatrix{<:Real})
        return vcat([f(X) for f in ml_means]...)
    end
    return log_ml_mean
end

function loglike(like::CombinedLikelihood, y::AbstractVector{<:Real})
    return mapreduce((l, rng) -> loglike(l, y[rng]), +, like.likelihoods, like.y_ranges)
end
function loglike(like::CombinedLikelihood, y::AbstractVector{<:Real}, x::AbstractVector{<:Real})
    return mapreduce((l, rng) -> loglike(l, y[rng], x), +, like.likelihoods, like.y_ranges)
end

# Behavior doesn't depend on `predictive_kind`: each constituent likelihood handles its own kind
# dispatch internally, so this recurses uniformly for both `GaussianPredictive`/`SampledPredictive`.
function log_likelihood_mean(::PredictiveKind, like::CombinedLikelihood, model_post::ModelPosterior)
    model_posts = _sub_posteriors(log_likelihood_mean, like, model_post)
    ll_means = log_likelihood_mean.(like.likelihoods, model_posts)

    function log_like_mean(x::AbstractVector{<:Real})
        return mapreduce(f -> f(x), +, ll_means)
    end
    function log_like_mean(X::AbstractMatrix{<:Real})
        return mapreduce(f -> f(X), .+, ll_means)
    end
    return log_like_mean
end

function log_likelihood_variance(::PredictiveKind, like::CombinedLikelihood, model_post::ModelPosterior)
    model_posts = _sub_posteriors(log_likelihood_variance, like, model_post)
    ll_means = log_likelihood_mean.(like.likelihoods, model_posts)
    ll_vars = log_likelihood_variance.(like.likelihoods, model_posts)

    # numerically stable calculation without any subtraction or division
    # but the complexity is exponential w.r.t. the number of individual likelihoods

    # prepare iterators over all subsets with size in [1, n-1] and the complementary subsets
    n = length(like.likelihoods)
    subsets = powerset(1:n, 1, n-1) |> collect
    complements = reverse(subsets)
    subsets_length = length(subsets)

    # check that subsets returned by `powerset` are ordered
    # this is not guaranteed by the documentation, and may break
    indices = Set(1:n)   
    for (s, s_) in zip(subsets, complements)
        @assert Set(vcat(s, s_)) == indices
    end

    function log_like_var(x::AbstractVector{<:Real})
        log_σ2 = [f(x) for f in ll_vars]
        log_μ2 = [2 * f(x) for f in ll_means]

        log_terms = zeros(subsets_length + 1)
        for (i, (s, s_)) in enumerate(zip(subsets, complements))
            log_terms[i] = sum(log_σ2[s]) + sum(log_μ2[s_])
        end
        log_terms[end] = sum(log_σ2)

        return logsumexp(log_terms)
    end
    function log_like_var(X::AbstractMatrix{<:Real})
        return log_like_var.(eachcol(X))
    end
    return log_like_var
end

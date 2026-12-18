
struct Upscale <: Function
    scale::Float64
end
(f::Upscale)(y_) = y_ * f.scale
(f::Upscale)(y_, std_) = (y_ * f.scale, std_ * f.scale)

struct Downscale <: Function
    scale::Float64
end
(f::Downscale)(y) = y / f.scale

"""
    scaled_model(model, parameters, observables)

Wrap the `model` into a `BOSS.TransformedModel`, which rescales the parameters and observables
by their `scale` for the `model`. The model is then trained and queried in the simulator scale,
while its inputs and outputs are internally rescaled.
"""
function scaled_model(model::SurrogateModel, parameters::AbstractVector{InferenceParameter}, observables::AbstractVector{ObservableOutput})
    x_scales = getproperty.(parameters, :scale)
    y_scales = reduce(vcat, getproperty.(observables, :scale))

    return TransformedModel(;
        base_model = model,
        input_transform = InputTransform(x -> x ./ x_scales),
        output_transform = SlicedOutputTransform(Upscale.(y_scales), Downscale.(y_scales)),
    )
end

"""
    default_surrogate(parameters, observables; kwargs...)

Create the default surrogate model for the given `parameters` and `observables`,
assuming they are rescaled by their `scale` (see [`scaled_model`](@ref)).
The default noise is low, as the simulator is expected to be deterministic.

## Keywords
- `kernel::Kernel`: The kernel of the Gaussian process.
- `lengthscale_prior::MultivariateDistribution`: The prior on the lengthscales.
        By default derived from the rescaled parameter bounds.
- `amplitude_prior::UnivariateDistribution`: The prior on the amplitude.
- `noise_std_prior::UnivariateDistribution`: The prior on the noise standard deviation.
"""
function default_surrogate(parameters::AbstractVector{InferenceParameter}, observables::AbstractVector{ObservableOutput};
    kernel = Matern32Kernel(),
    lengthscale_prior = default_lengthscale_prior(parameters),
    amplitude_prior = calc_inverse_gamma(0.1, 10.),
    noise_std_prior = calc_inverse_gamma(1e-3, 1e-1),
)
    n_y = sum(y_dim, observables)
    return GaussianProcess(;
        kernel,
        lengthscale_priors = fill(lengthscale_prior, n_y),
        amplitude_priors = fill(amplitude_prior, n_y),
        noise_std_priors = fill(noise_std_prior, n_y),
    )
end

function default_lengthscale_prior(parameters::AbstractVector{InferenceParameter})
    bounds = getproperty.(parameters, :bounds)
    scales = getproperty.(parameters, :scale)

    λ_max = (last.(bounds) .- first.(bounds)) ./ scales
    λ_min = 0.01 .* λ_max
    return product_distribution(calc_inverse_gamma.(λ_min, λ_max))
end

function default_domain(parameters::AbstractVector{InferenceParameter})
    bounds = getproperty.(parameters, :bounds)
    return Domain(; bounds = (collect(first.(bounds)), collect(last.(bounds))))
end

function default_x_prior(parameters::AbstractVector{InferenceParameter})
    bounds = getproperty.(parameters, :bounds)
    return product_distribution(Uniform.(first.(bounds), last.(bounds)))
end

function default_likelihood(observables::AbstractVector{ObservableOutput})
    likelihoods = getproperty.(observables, :likelihood)
    return _merge_likelihoods(likelihoods)
end

function _merge_likelihoods(likelihoods::AbstractVector{<:Likelihood})
    all(l -> l isa NormalLikelihood, likelihoods) && return _merge_normal(likelihoods)
    length(likelihoods) == 1 && return only(likelihoods)
    return _combine(likelihoods)
end

function _merge_normal(likelihoods)
    return NormalLikelihood(;
        z_obs = reduce(vcat, getproperty.(likelihoods, :z_obs)),
        std_obs = reduce(vcat, getproperty.(likelihoods, :std_obs)),
    )
end

function _combine(likelihoods)
    dims = y_dim.(likelihoods)
    y_ranges = UnitRange.(cumsum(dims) .- dims .+ 1, cumsum(dims))
    return CombinedLikelihood(collect(Likelihood, likelihoods), y_ranges)
end

"""
    BosipProblem(X, Y, parameters, observables; kwargs...)
    BosipProblem(::ExperimentData, parameters, observables; kwargs...)

Define the problem using the [`InferenceParameter`](@ref)s and [`ObservableOutput`](@ref)s.

Everything is defined in the simulator scale: the data `X`, `Y`, the simulator `f`,
the `x_prior`, and the `likelihood`. The `scale`s of the parameters and observables
are only used to rescale the inputs and outputs of the surrogate `model`.

For full control over the domain, prior, likelihood and surrogate model, without any defaults
or rescaling, use the constructor `BosipProblem(X, Y; f, domain, model, likelihood, x_prior, ...)`.

## Keywords
- `f::Any`: The simulator `f(x) -> y`. Omit it for the recommendation mode (see [`bosip!`](@ref)).
- `acquisition::BosipAcquisition`: Defines the acquisition function.
- `model::SurrogateModel`: The surrogate model working in the rescaled space.
        Defaults to [`default_surrogate`](@ref). It is wrapped by [`scaled_model`](@ref).
- `likelihood::Likelihood`: Defaults to the likelihoods of the observables.
        They are merged into a single [`NormalLikelihood`](@ref) if all are normal,
        otherwise combined by a [`CombinedLikelihood`](@ref).
- `x_prior::MultivariateDistribution`: Defaults to the uniform distribution on the parameter bounds.
- `y_sets::Union{Nothing, Matrix{Bool}}`: See [`BosipProblem`](@ref).
"""
function BosipProblem(data::ExperimentData, parameters::AbstractVector{InferenceParameter}, observables::AbstractVector{ObservableOutput};
    f = missing,
    acquisition = MaxVar(),
    model = default_surrogate(parameters, observables),
    likelihood = default_likelihood(observables),
    x_prior = default_x_prior(parameters),
    y_sets = nothing,
)
    size(data.X, 1) == length(parameters) || throw(DimensionMismatch("The data `X` do not match the number of `parameters`."))
    size(data.Y, 1) == sum(y_dim, observables) || throw(DimensionMismatch("The data `Y` do not match the dimension of the `observables`."))
    y_dim(likelihood) == sum(y_dim, observables) || throw(DimensionMismatch("The `likelihood` does not match the dimension of the `observables`."))

    return BosipProblem(data;
        f,
        domain = default_domain(parameters),
        acquisition,
        model = scaled_model(model, parameters, observables),
        likelihood,
        x_prior,
        y_sets,
    )
end

BosipProblem(X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}, parameters::AbstractVector{InferenceParameter}, observables::AbstractVector{ObservableOutput}; kwargs...) =
    BosipProblem(ExperimentData(X, Y), parameters, observables; kwargs...)

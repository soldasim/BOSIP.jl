# These structures are only used for the alternative problem definition (see `problem_definition.jl`).
# They are not essential for the inner workings of the package.

"""
    InferenceParameter(name, scale, bounds)
    InferenceParameter(; name, scale=1., bounds)

An inferred parameter of the simulator.

Both `bounds` and the values passed to the simulator are in the simulator scale.
The `scale` is only used to rescale the parameter (`x / scale`) for the surrogate model.
It has almost no effect on the behavior of the method with the default surrogate
and serves mostly for numerical safety. Set it to about `ub - lb`.

## Fields
- `name::Symbol`: The name of the parameter.
- `scale::Float64`: The scale of the parameter (about `ub - lb`).
- `bounds::Tuple{Float64, Float64}`: The lower and upper bound of the parameter.
"""
struct InferenceParameter
    name::Symbol
    scale::Float64
    bounds::Tuple{Float64, Float64}

    function InferenceParameter(name, scale, bounds)
        scale > 0 || throw(ArgumentError("The `scale` of parameter `$name` must be positive."))
        bounds[1] < bounds[2] || throw(ArgumentError("The `bounds` of parameter `$name` must satisfy `lb < ub`."))
        return new(name, scale, bounds)
    end
end

InferenceParameter(; name, scale=1., bounds) = InferenceParameter(name, scale, bounds)

"""
    ObservableOutput(name, scale, likelihood)
    ObservableOutput(name, scale, z_obs::Real, std_obs::Real)
    ObservableOutput(; name, scale=1., likelihood)

A group of `y_dim(likelihood)` outputs of the simulator together with the likelihood of their observation.

The simulator outputs and the `likelihood` are in the simulator scale.
The `scale` is only used to rescale the outputs (`y / scale`) for the surrogate model,
so that they are of order one. It is either a single value shared by all outputs,
or one value per output.

The second constructor defines a scalar output with a normal observation noise.

## Fields
- `name::Symbol`: The name of the observable output.
- `scale::Vector{Float64}`: The typical magnitude of each of the outputs.
- `likelihood::Likelihood`: The likelihood of the observation of the outputs.
"""
struct ObservableOutput
    name::Symbol
    scale::Vector{Float64}
    likelihood::Likelihood

    function ObservableOutput(name, scale::Union{Real, AbstractVector{<:Real}}, likelihood::Likelihood)
        dim = y_dim(likelihood)
        scale_ = scale isa Real ? fill(scale, dim) : scale
        length(scale_) == dim || throw(DimensionMismatch("The `scale` of observable output `$name` must have length $dim."))
        all(>(0), scale_) || throw(ArgumentError("The `scale` of observable output `$name` must be positive."))
        return new(name, scale_, likelihood)
    end
end

ObservableOutput(; name, scale=1., likelihood) = ObservableOutput(name, scale, likelihood)

function ObservableOutput(name, scale, z_obs::Real, std_obs::Real)
    std_obs > 0 || throw(ArgumentError("The `std_obs` of observable output `$name` must be positive."))
    return ObservableOutput(name, scale, NormalLikelihood(; z_obs=[z_obs], std_obs=[std_obs]))
end

y_dim(output::ObservableOutput) = y_dim(output.likelihood)

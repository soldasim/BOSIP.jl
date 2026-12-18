# Example

This page showcases the use of BOSIP.jl on a simple toy problem. The source code for the showcased problem is also available at [github](https://github.com/soldasim/BOSIP.jl/tree/master/examples/simple).

The example requires the following packages to be loaded.
```julia
using BOSIP
using BOSS
using Distributions
using OptimizationPRIMA
```

## Problem Definition

In our toy problem, our goal is to infer two parameters ``x \in \mathbb{R}^2``. We defined the true _unknown_ mapping ``f_t(x) = g_t(x) = \prod x``.
```julia
f_(x) = x[1] * x[2]
```

_(Note that we refer to the parameters as `x` here, inteas of ``x``, to be consistent with the source code of BOSIP.jl.)_

We have observed the single observation ``\prod x = 1.``.
```julia
z_obs = [1.]
```

The experiment is assumed to follow a Normal likelihood with observation noise deviation ``\sigma_f = 0.5``.
```julia
likelihood = NormalLikelihood(; z_obs, std_obs=[0.5])
```

We define the noisy simulation function ``g(x)``. The _unknown_ simulation noise deviatoin is set to ``\sigma_g = 0.001``.
```julia
function simulation(x; noise_std=0.001)
    y = f_(x) + rand(Normal(0., noise_std))
    return [y]
end
```

Then we need to define the objective function for the Gaussian processes to query data from. This function should take a vector of parameters ``x`` as the input, and return the simulated outputs ``y(x)``.
```julia
gp_objective(x) = simulation(x)
```

We will limit the domain to a ``x \in [-5,5]^2``.
```julia
bounds = ([-5, -5], [5, 5])
```

Finally, we define the parameter prior. We may for example know, that the parameter values around zero are more realistic. In such case, we might use a normal distribution centered around zero. The parameter prior should be defined as a single multivariate distribution.
```julia
x_prior = Product(fill(
    Normal(0., 5/3),
    2, # x dimension
))
```

The true parameter posterior (which we would like to learn using the simulated observations) is shown in the image below.

| | | | | |
| --- | --- | --- | --- | --- |
| | | ![True Posterior](img/post.png) | | |
| | | | | |

## Sampling Initial Data

We can query our simulation for a few initial datapoints. One can sample a few random points from the parameter prior, or use for example LatinHypercubeSampling.jl to obtain a small initial grid.

We will query a few datapoints from the prior here using the following `get_init_data` function.
```julia
function get_init_data(count)
    X = reduce(hcat, (random_datapoint() for _ in 1:count))[:,:]
    Y = reduce(hcat, (gp_objective(x) for x in eachcol(X)))[:,:]
    return BOSS.ExperimentData(X, Y)
end

function random_datapoint()
    x = rand(x_prior)
    while !BOSS.in_bounds(x, bounds)
        x = rand(x_prior)
    end
    return x
end

init_data = get_init_data(3)
```

## Problem Hyperparameters

Now we need to define the kernel and some priors. We use very weak priors here as if we knew very little about the true objective function. See the hyperparameter section for more information about hyperparameters.

We will use the ``Matérn_{\frac{3}{2}}`` kernel.
```julia
kernel = BOSS.Matern32Kernel()
```

We define the length-scale priors so that they suppress any length scales below ``0.05`` or above ``10``. The length-scale priors should be defined as a vector of multivariate distributions, where each distribution defines the prior for different observation dimension.
```julia
λ_prior = Product(fill(
    calc_inverse_gamma(0.05, 10.),
    2, # x dimension
))

lengthscale_priors = fill(
    λ_prior,
    1, # y dimension
)
```

We define the amplitude priors to suppress amplitudes below ``0.1`` or above ``20``. The amplitude priors should be defined as a vector of univariate distributions.
```julia
amplitude_priors = fill(
    calc_inverse_gamma(0.1, 20.),
    1, # y dimension
)
```

We define the simulation noise deviation prior to suppress any deviations below ``0.0001`` or above ``0.1``. (The true _unknown_ simulation noise deviation has been set to ``0.001``.) The noise deviation prior should be defined as a vector of univariate distributions.
```julia
noise_std_priors = fill(
    calc_inverse_gamma(0.0001, 0.1),
    1, # y dimension
)
```

Finally, we wrap all the model hyperparameters into the `GaussianProcess` structure.
```julia
model = GaussianProcess(;
    kernel,
    lengthscale_priors,
    amplitude_priors,
    noise_std_priors,
)
```

## Acquisition Function

We need to define the acquisition function. The next evaluation point in each iteration is selected by maximizing this function. We will select new data by maximizing the posterior variance ``\mathbb{V}\left[ p(x|z_o) \right]``.
```julia
acquisition = MaxVar()
```

## Instantiate `BosipProblem`

Now, we can instantiate the `BosipProblem`.
```julia
problem = BosipProblem(init_data;
    f = gp_objective,
    domain = Domain(; bounds),
    acquisition
    model,
    likelihood,
    x_prior,
)
```

## Alternative: Defining the Problem via Parameters and Observables

The problem definition above gives full control over all components of the problem. Alternatively, instead of defining the domain, prior, likelihood and surrogate model one by one, the problem can be described by the [`InferenceParameter`](@ref)s and [`ObservableOutput`](@ref)s, and the remaining components are set to sensible defaults. Everything is defined in the simulator scale; the `scale` of each parameter and observable is only used to rescale the inputs and outputs of the surrogate model, so that the default surrogate hyperparameters are suitable for them.

Our toy problem has two parameters and one scalar observable with a normal observation noise. We provide the name, the typical magnitude, and the bounds of each parameter, and the name, the typical magnitude, the observed value ``z_o``, and the noise deviation of the observable.
```julia
parameters = [
    InferenceParameter(:x1, 1., (-5., 5.)),
    InferenceParameter(:x2, 1., (-5., 5.)),
]
observables = [
    ObservableOutput(:product, 1., 1., 0.5),
]

problem = BosipProblem(init_data.X, init_data.Y, parameters, observables;
    f = gp_objective,
    x_prior,
)
```

The omitted keywords are set to the following defaults. Each of them can be overridden by providing the corresponding keyword.
- `domain`: Given by the bounds of the parameters.
- `x_prior`: The uniform distribution on the parameter bounds.
- `likelihood`: Given by the likelihoods of the observables. A [`NormalLikelihood`](@ref) if all of them are normal, otherwise a [`CombinedLikelihood`](@ref).
- `model`: The [`default_surrogate`](@ref), a Gaussian process with the Matérn``_{\frac{3}{2}}`` kernel and a low noise (the simulator is expected to be deterministic). A custom `model` is expected to work in the rescaled space and is wrapped by [`scaled_model`](@ref).
- `acquisition`: `MaxVar()`.

To use a different likelihood, or an observable with multiple outputs, provide the likelihood directly. The `scale` is either a single value shared by all outputs, or one value per output.
```julia
spectrum = ObservableOutput(:spectrum, [10., 100.], MvNormalLikelihood(;
    z_obs = [12., 95.],
    Σ_obs = [4. 0.; 0. 25.],
))
```

## Running BOSIP

Before we run the BOSIP method, we need to define the methods used during the individual steps of the algorithm.

We need to define the algorithms used to estimate the model (hyper)parameters and maximize the acquisition. See the [BOSS.jl](https://soldasim.github.io/BOSS.jl/stable/) package for more information about available model fitters and/or acquisition maximizers.
```julia
model_fitter = OptimizationMAP(;
    algorithm = NEWUOA(),
    parallel = false,
    multistart = 200,
    rhoend = 1e-2,
)
acq_maximizer = OptimizationAM(;
    algorithm = BOBYQA(),
    parallel = false,
    multistart = 200,
    rhoend = 1e-2,
)
```

Finally, we need to defint the termination condition and we can use `BosipOptions` to change some miscellaneous settings. (_One can for example define a custom `BosipCallback` which is periodically called in each iteration of `bosip!`._)
```julia
term_cond = BOSS.IterLimit(25)

options = BosipOptions(;
    info = true,
)
```

Now, we have everything we need and we can call the main function `bosip!`.
```julia
bosip!(problem; model_fitter, acq_maximizer, term_cond, options)
```

# Plots

To visualize the algorithm, use the example script in the [github repo](https://github.com/soldasim/BOSIP.jl/tree/master/examples/simple). It implements the same problem described on this page, but additionally contains a custom callback for plotting.

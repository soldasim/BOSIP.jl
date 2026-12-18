using BOSIP
using BOSS
using Distributions
using OptimizationPRIMA
using Random

Random.seed!(555)


# - - - Problem Definition - - - - -

# The blackbox simulator
f(x) = [x[1] * x[2]]

# Everything is defined in the simulator scale.
# The `scale` is only used internally to rescale the inputs and outputs of the surrogate model.
parameters = [
    InferenceParameter(:x1, 1., (-5., 5.)),  # name, scale, bounds
    InferenceParameter(:x2, 1., (-5., 5.)),
]
observables = [
    ObservableOutput(:product, 1., 1., 0.2),  # name, scale, z_obs, std_obs
]

# A few initial simulations
X = 10 .* rand(2, 3) .- 5
Y = reduce(hcat, f.(eachcol(X)))

# The prior, the likelihood, the surrogate model and the acquisition function are set to defaults.
bosip = BosipProblem(X, Y, parameters, observables; f)


# - - - Run BOSIP - - - - -

model_fitter = OptimizationMAP(;
    algorithm = NEWUOA(),
    parallel = false,
    multistart = 24,
    rhoend = 1e-4,
)
acq_maximizer = OptimizationAM(;
    algorithm = BOBYQA(),
    parallel = false,
    multistart = 24,
    rhoend = 1e-4,
)

bosip!(bosip; model_fitter, acq_maximizer, term_cond=IterLimit(20))


# - - - Results - - - - -

# Evaluate the approximate posterior on samples from the prior
xs = rand(bosip.x_prior, 10_000)
log_post = log_approx_posterior(bosip)
x_best = xs[:, argmax(log_post.(eachcol(xs)))]

println("Simulations run: $(size(bosip.problem.data.X, 2))")
println("Most probable sampled parameters: $(round.(x_best; digits=2))")
println("Their simulated output: $(round(f(x_best)[1]; digits=2)) (observed: 1.0)")

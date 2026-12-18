# How to use BOSIP with an expensive external simulator (e.g. SOLPS run as jobs on a SLURM cluster).
#
# BOSIP does not call the simulator itself. Instead, it runs in the "recommendation mode":
# `bosip!` fits the surrogate model and returns the next parameters `x` to simulate.
# You run the simulation yourself, add the result to the data, and call `bosip!` again.
#
# Parts marked with "REPLACE" are toy placeholders. They must be replaced
# by something specific to your application.
#
# (Alternatively, BOSIP can run in the standard mode: pass the simulator wrapped in a blackbox
# function as `f` to `BosipProblem`, and `bosip!` will query it by itself (see `main.jl`
# in `examples/problem_definition`). This is probably not a practical choice for
# expensive simulators run as cluster jobs.)

using BOSIP
using BOSS
using OptimizationPRIMA
using Random

Random.seed!(555)


# - - - External Simulator - - - - -

# REPLACE: the toy analytical function and the in-memory queue below emulate the real simulator.
# In reality, `submit_job` would write the input files for the parameters `x` and submit a job
# (e.g. via `sbatch`), and `collect_results!` would wait for the jobs to finish, read their outputs,
# and return the pairs `(x, y)`. This may take hours or days, and the procedure may be split
# into separate script runs (see the note about storing the data in the loop below).
simulator(x) = [x[1] * x[2], 100. * (x[1] + x[2])]

submit_job(queue, x) = push!(queue, x)
collect_results!(queue) = [(x, simulator(x)) for x in splice!(queue, 1:length(queue))]


# - - - Problem Definition - - - - -

# Everything here is in the simulator scale. The `scale` of each parameter and observable
# (the second argument) only serves to rescale the inputs/outputs of the surrogate model.

# REPLACE: the parameters to infer. `InferenceParameter(name, scale, bounds)`:
# - `name`: A symbol naming the parameter.
# - `scale`: The scale of the parameter (positive), about `ub - lb`. It has almost no effect
#   on the behavior of the method and serves mostly for numerical safety.
# - `bounds`: The `(lb, ub)` bounds of the parameter. They also define the domain
#   and the default uniform prior.
parameters = [
    InferenceParameter(:x1, 1., (-5., 5.)),
    InferenceParameter(:x2, 1., (-5., 5.)),
]

# REPLACE: the observed quantities. `ObservableOutput(name, scale, z_obs, std_obs)`:
# - `name`: A symbol naming the observable.
# - `scale`: The typical magnitude of the output (positive), ideally about 1 after rescaling.
# - `z_obs`: The observed (measured) value. Must be in the same order as the simulator outputs.
# - `std_obs`: The standard deviation of the observation uncertainty.
# For non-Gaussian likelihoods, use `ObservableOutput(name, scale, likelihood)`.
observables = [
    ObservableOutput(:product, 1., 1., 0.2),
    ObservableOutput(:sum, 100., 200., 20.),
]

# REPLACE: the initial data. Here, they are simulated from random parameters.
# In reality, load `X` (parameters in columns) and `Y` (simulator outputs in columns)
# from the database of already finished simulations, e.g. via a custom script.
# At least one datapoint is needed. If starting from scratch, spend a small part of the
# simulation budget on a few initial simulations at space-filling points (e.g. a Sobol
# or Latin hypercube design) to initialize the surrogate.
X = 10 .* rand(2, 3) .- 5
Y = reduce(hcat, simulator.(eachcol(X)))

# The prior, the likelihood, the surrogate model and the acquisition function are set to defaults.
# No simulator `f` is passed, which is what turns `bosip!` into the "recommendation mode."
bosip = BosipProblem(X, Y, parameters, observables)

# Model fitting and acquisition maximization algorithms.
# These are generally fine for real problems. See the docs for other options.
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


# - - - Recommendation Loop - - - - -

# REPLACE: only needed by the toy job queue above
queue = Vector{Vector{Float64}}()

for iter in 1:10
    # 1) Ask BOSIP for the next parameters. The surrogate is refitted to the current data first.
    x = vec(bosip!(bosip; model_fitter, acq_maximizer))

    # 2) Run the expensive simulation for `x`.
    # REPLACE: submit a real simulation job and wait for its results.
    submit_job(queue, x)
    results = collect_results!(queue)

    # 3) Add the new data. The surrogate is refitted in the next `bosip!` call.
    # Alternatively, create the `BosipProblem` from scratch in each iteration with all
    # data (the initial data and all finished simulations), if that is more convenient.
    for (x, y) in results
        BOSS.augment_dataset!(bosip.problem, x, y)
    end
    println("Iteration $iter: simulated x = $(round.(x; digits=2))")
end

# Re-fit the surrogate to the final data.
estimate_parameters!(bosip, model_fitter)


# - - - Results - - - - -

# Evaluate the expected posterior (the posterior mean) on samples from the prior.
# We recommend using the expected posterior over the plug-in `log_approx_posterior`,
# as it accounts for the uncertainty of the surrogate model.
xs = rand(bosip.x_prior, 10_000)
log_post = log_posterior_mean(bosip)

# `log_post` is a cheap function, so we can now do whatever we need with it.
# Here we simply look for the maximum a posteriori (MAP) estimate among the samples.
# Other options are, e.g., plotting the pairwise marginals or sampling the posterior.
x_best = xs[:, argmax(log_post.(eachcol(xs)))]

println("Simulations run: $(size(bosip.problem.data.X, 2))")
println("Most probable sampled parameters: $(round.(x_best; digits=2))")
println("Their simulated output: $(round.(simulator(x_best); digits=2)) (observed: [1.0, 200.0])")  # REPLACE: toy check only

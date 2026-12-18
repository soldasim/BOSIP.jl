using BOSIP
using BOSS
using Distributions
using Test

params = [InferenceParameter(:a, 100., (10., 600.)), InferenceParameter(:b, 10., (1., 30.))]
obs = [ObservableOutput(:o1, 50., 20., 5.), ObservableOutput(:o2, 2., 3., 0.5)]
f(x) = [x[1] * x[2] / 1000, x[1] / 100 + x[2]]
X = [100. 300. 500.; 5. 10. 20.]
Y = hcat(f.(eachcol(X))...)

@testset "InferenceParameter & ObservableOutput" begin
    @test InferenceParameter(; name=:a, bounds=(0, 1)).scale == 1.
    @test_throws ArgumentError InferenceParameter(:a, -1., (0., 1.))
    @test_throws ArgumentError InferenceParameter(:a, 1., (1., 0.))

    o = ObservableOutput(; name=:o, likelihood=NormalLikelihood(; z_obs=[0., 1.], std_obs=[1., 1.]))
    @test o.scale == [1., 1.]
    @test y_dim(o) == 2
    @test ObservableOutput(:o, [2., 3.], o.likelihood).scale == [2., 3.]
    @test ObservableOutput(:o, 2., o.likelihood).scale == [2., 2.]
    @test_throws DimensionMismatch ObservableOutput(:o, [1., 1., 1.], o.likelihood)
    @test_throws ArgumentError ObservableOutput(:o, [1., 0.], o.likelihood)

    o1 = ObservableOutput(:o, 2., 3., 0.5)
    @test o1.likelihood isa NormalLikelihood
    @test o1.likelihood.z_obs == [3.]
    @test y_dim(o1) == 1
    @test_throws ArgumentError ObservableOutput(:o, 1., 0., 0.)
end

@testset "y_dim" begin
    @test y_dim(NormalLikelihood(; z_obs=[0., 0., 0.], std_obs=[1., 1., 1.])) == 3
    @test y_dim(MvNormalLikelihood(; z_obs=[0., 0.], Σ_obs=[1. 0.; 0. 1.])) == 2
    @test y_dim(NormalSumLikelihood(; sum_lengths=[3, 2], z_obs=[0., 0.], std_obs=[1., 1.])) == 5
    @test y_dim(NormalDiffLikelihood(; std_obs=[1., 1.])) == 2
    @test y_dim(ExpLikelihood()) == 1
    @test y_dim(SqExpLikelihood()) == 1
    @test y_dim(BinomialLikelihood(; z_obs=[1, 2], trials=[10, 10])) == 2
    @test y_dim(LogNormalLikelihood([0., 0., 0.], [0.1, 0.1, 0.1])) == 3
    @test y_dim(LogNormalSumLikelihood([2, 3], [0., 0.], [0.1, 0.1])) == 5
    @test y_dim(HeteroscedasticNormalLikelihood([0., 0.], y -> fill(1., length(y)))) == 2
    @test y_dim(CustomLikelihood(; log_ψ=(y, x) -> 0., y_dim=4, mc_samples=10)) == 4
    like = CombinedLikelihood(; likelihoods=Likelihood[ExpLikelihood(), NormalLikelihood(; z_obs=[0., 0.], std_obs=[1., 1.])], y_ranges=[1:1, 2:3])
    @test y_dim(like) == 3
    @test y_dim(RobustLikelihood(like.likelihoods[2], 0.1, 10.)) == 2
    struct _NoDimLikelihood <: Likelihood end
    @test_throws MethodError y_dim(_NoDimLikelihood())
end

@testset "defaults" begin
    bosip = BosipProblem(X, Y, params, obs; f)

    @test bosip.problem.domain.bounds == ([10., 1.], [600., 30.])
    @test bosip.x_prior isa MultivariateDistribution
    @test insupport(bosip.x_prior, [10., 1.])
    @test !insupport(bosip.x_prior, [700., 1.])
    @test bosip.likelihood isa NormalLikelihood
    @test bosip.likelihood.z_obs == [20., 3.]
    @test bosip.likelihood.std_obs == [5., 0.5]
    @test bosip.problem.model isa TransformedModel
    @test bosip.problem.model.base_model isa GaussianProcess
    @test bosip.problem.data.X == X
    @test bosip.problem.data.Y == Y
end

@testset "default_surrogate" begin
    model = default_surrogate(params, obs)
    @test length(model.lengthscale_priors) == 2
    @test length(model.amplitude_priors) == 2
    @test length(model.noise_std_priors) == 2
    @test length(model.lengthscale_priors[1]) == 2

    λ_max = [590. / 100., 29. / 10.]
    @test model.lengthscale_priors[1].v == calc_inverse_gamma.(0.01 .* λ_max, λ_max)
end

@testset "likelihood construction" begin
    like_mv = MvNormalLikelihood(; z_obs=[1., 2.], Σ_obs=[1. 0.; 0. 1.])
    obs_mv = [ObservableOutput(:o1, 50., 20., 5.), ObservableOutput(:mv, [2., 4.], like_mv)]
    X_ = X
    Y_ = vcat(Y[1:1, :], Y[2:2, :], Y[2:2, :])
    bosip = BosipProblem(X_, Y_, params, obs_mv; f)

    like = bosip.likelihood
    @test like isa CombinedLikelihood
    @test like.y_ranges == [1:1, 2:3]
    @test like.likelihoods[2] === like_mv

    obs_normal = [ObservableOutput(:a, 1., NormalLikelihood(; z_obs=[1., 2.], std_obs=[0.1, 0.2])), ObservableOutput(:b, 1., 3., 0.3)]
    like = BOSIP.default_likelihood(obs_normal)
    @test like isa NormalLikelihood
    @test like.z_obs == [1., 2., 3.]
    @test like.std_obs == [0.1, 0.2, 0.3]

    @test BOSIP.default_likelihood([ObservableOutput(:mv, 1., like_mv)]) === like_mv
end

@testset "multidimensional scaling" begin
    like_mv = MvNormalLikelihood(; z_obs=[1., 2.], Σ_obs=[1. 0.; 0. 1.])
    obs_mv = [ObservableOutput(:o1, 50., 20., 5.), ObservableOutput(:mv, [2., 4.], like_mv)]
    Y_ = vcat(Y[1:1, :], Y[2:2, :], Y[2:2, :])
    bosip = BosipProblem(X, Y_, params, obs_mv; f)
    BOSS.estimate_parameters!(bosip.problem, RandomFitter())

    y_scales = [50., 2., 4.]
    base_params = BOSS.get_params(bosip.problem).base_params
    base_post = BOSS.model_posterior(bosip.problem.model.base_model, base_params, ExperimentData(X ./ [100., 10.], Y_ ./ y_scales))
    post = BOSS.model_posterior(bosip.problem)

    x = [250., 12.]
    μ, std = BOSS.mean_and_std(post, x)
    μ_, std_ = BOSS.mean_and_std(base_post, x ./ [100., 10.])
    @test μ ≈ μ_ .* y_scales
    @test std ≈ std_ .* y_scales
end

@testset "overrides" begin
    like = NormalLikelihood(; z_obs=[0., 0.], std_obs=[1., 1.])
    x_prior = product_distribution([Uniform(10., 20.), Uniform(1., 2.)])
    base = default_surrogate(params, obs; noise_std_prior=Dirac(0.))
    bosip = BosipProblem(X, Y, params, obs; f, likelihood=like, x_prior, model=base)

    @test bosip.likelihood === like
    @test bosip.x_prior === x_prior
    @test bosip.problem.model.base_model === base
end

@testset "dimension checks" begin
    @test_throws DimensionMismatch BosipProblem(X[1:1, :], Y, params, obs; f)
    @test_throws DimensionMismatch BosipProblem(X, Y[1:1, :], params, obs; f)
    bad_like = NormalLikelihood(; z_obs=[0., 0., 0.], std_obs=[1., 1., 1.])
    @test_throws DimensionMismatch BosipProblem(X, Y, params, obs; f, likelihood=bad_like)
end

@testset "scaled_model is in simulator scale" begin
    bosip = BosipProblem(X, Y, params, obs; f)
    BOSS.estimate_parameters!(bosip.problem, RandomFitter())

    x_scales = [100., 10.]
    y_scales = [50., 2.]
    base_params = BOSS.get_params(bosip.problem).base_params
    base_post = BOSS.model_posterior(bosip.problem.model.base_model, base_params, ExperimentData(X ./ x_scales, Y ./ y_scales))
    post = BOSS.model_posterior(bosip.problem)

    x = [250., 12.]
    μ, std = BOSS.mean_and_std(post, x)
    μ_, std_ = BOSS.mean_and_std(base_post, x ./ x_scales)
    @test μ ≈ μ_ .* y_scales
    @test std ≈ std_ .* y_scales

    @test BOSS.sliceable(post)
    s = BOSS.slice(post, 2)
    @test BOSS.mean(s, x) ≈ μ[2]
end

@testset "bosip! works in the simulator scale" begin
    bosip = BosipProblem(X, Y, params, obs; f)
    bosip!(bosip; model_fitter=RandomFitter(), acq_maximizer=RandomAM(), term_cond=IterLimit(2))

    data = bosip.problem.data
    @test size(data.X, 2) == size(X, 2) + 2
    new_X = data.X[:, end-1:end]
    @test all(bosip.problem.domain.bounds[1] .<= new_X .<= bosip.problem.domain.bounds[2])
    @test data.Y[:, end] ≈ f(data.X[:, end])

    @test isfinite(log_approx_posterior(bosip)([250., 12.]))
end


# Combine two NormalLikelihoods: first over y[1:2], second over y[3:3]
_cl_like1 = NormalLikelihood(; z_obs=[1.0, 2.0], std_obs=[0.5, 1.0])
_cl_like2 = NormalLikelihood(; z_obs=[3.0],       std_obs=[2.0])
like_cl   = CombinedLikelihood([_cl_like1, _cl_like2], [1:2, 3:3])

y_cl  = [1.1, 2.2, 3.3]
Y_cl  = [1.1 0.5; 2.2 1.5; 3.3 2.5]  # y_dim × n_points
x_cl  = [0.0]
X_cl  = [0.0 1.0]  # same n_points as Y_cl

_cl_expected_lm(yi) = vcat(
    loglike_marginal(_cl_like1, yi[1:2]),
    loglike_marginal(_cl_like2, yi[3:3]),
)
_cl_expected_l(yi) = loglike(_cl_like1, yi[1:2]) + loglike(_cl_like2, yi[3:3])

@testset "loglike_marginal" begin
    result = loglike_marginal(like_cl, y_cl, x_cl)
    @test result isa AbstractVector{<:Real}
    @test length(result) == 3
    @test result ≈ _cl_expected_lm(y_cl)

    result_mat = loglike_marginal(like_cl, Y_cl, X_cl)
    @test result_mat isa AbstractMatrix{<:Real}
    @test size(result_mat) == (3, size(Y_cl, 2))
    for i in axes(Y_cl, 2)
        @test result_mat[:, i] ≈ loglike_marginal(like_cl, Y_cl[:, i], X_cl[:, i])
    end
end

@testset "loglike" begin
    result = loglike(like_cl, y_cl, x_cl)
    @test result isa Real
    @test result ≈ _cl_expected_l(y_cl)

    result_vec = loglike(like_cl, Y_cl, X_cl)
    @test result_vec isa AbstractVector{<:Real}
    @test length(result_vec) == size(Y_cl, 2)
    for i in axes(Y_cl, 2)
        @test result_vec[i] ≈ loglike(like_cl, Y_cl[:, i], X_cl[:, i])
    end
end

@testset "loglike_marginal/loglike consistency" begin
    @test sum(loglike_marginal(like_cl, y_cl, x_cl)) ≈ loglike(like_cl, y_cl, x_cl)
    lm_mat = loglike_marginal(like_cl, Y_cl, X_cl)
    @test vec(sum(lm_mat, dims=1)) ≈ loglike(like_cl, Y_cl, X_cl)
end

@testset "log_likelihood_mean errors for generic ModelPosterior" begin
    post = MockModelPosterior([1.0, 2.0, 3.0], [0.1, 0.1, 0.1])
    @test_throws MethodError log_likelihood_mean(like_cl, post)
    @test_throws MethodError log_marginal_likelihood_mean(like_cl, post)
end

@testset "sliceable non-default posterior (scaled model)" begin
    post = scaled_gp_posterior()
    z_obs = [0.5, 1.0]
    std_obs = [0.3, 0.4]
    joint = NormalLikelihood(; z_obs, std_obs)
    combined = CombinedLikelihood(
        [NormalLikelihood(; z_obs=z_obs[1:1], std_obs=std_obs[1:1]), NormalLikelihood(; z_obs=z_obs[2:2], std_obs=std_obs[2:2])],
        [1:1, 2:2],
    )

    x = [2.5]
    X = [1.5 2.5 3.5]
    for f in (log_likelihood_mean, log_likelihood_variance, log_marginal_likelihood_mean)
        f_joint = f(joint, post)
        f_combined = f(combined, post)
        @test f_combined(x) ≈ f_joint(x)
        @test f_combined(X) ≈ f_joint(X)
    end
end

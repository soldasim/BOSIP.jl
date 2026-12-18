module BOSIP

### Functions
export bosip!
export estimate_parameters!, maximize_acquisition, eval_objective!
export BosipProblem
export scaled_model, default_surrogate
export x_dim, y_dim

export approx_posterior, posterior_mean, posterior_variance
export approx_likelihood, likelihood_mean, likelihood_variance
export approx_marginal_likelihood, marginal_likelihood_mean
export log_approx_posterior, log_posterior_mean, log_posterior_variance
export log_approx_likelihood, log_likelihood_mean, log_likelihood_variance
export log_approx_marginal_likelihood, log_marginal_likelihood_mean
export evidence, log_evidence
export like, like_marginal, loglike, loglike_marginal
export construct_acquisition
export sample_approx_posterior, sample_expected_posterior
export sample_posterior, sample_posterior_pure, resample
export calculate_metric
export find_cutoff, approx_cutoff_area, set_iou
export get_subset
export approx_by_gauss_mix, GaussMixOptions

### Types
export InferenceParameter, ObservableOutput
export Likelihood, MonteCarloLikelihood
export LikelihoodKind, Marginalizable, JointOnly, likelihood_kind
export CombinedLikelihood, RobustLikelihood, make_robust, CustomLikelihood
export ExpLikelihood, SqExpLikelihood
export NormalLikelihood, GaussianLikelihood
export HeteroscedasticNormalLikelihood
export LogNormalLikelihood
export BinomialLikelihood
export MvNormalLikelihood
export NormalSumLikelihood
export LogNormalSumLikelihood
export NormalDiffLikelihood

export BosipAcquisition, MaxVar, LogMaxVar, MWMV, IMMD, EIV, IMIQR, VarDiff
export BosipTermCond, AEConfidence, UBLBConfidence
export BosipCallback, CombinedCallback, NoCallback, MetricCallback
export BosipOptions

export DistributionSampler, PureSampler, WeightedSampler
export RejectionSampler, TuringSampler, AMISSampler
export LogpdfMaximizer
export ProposalDistribution, NormalProposal
export DistributionFitter, AnalyticalFitter, OptimizationFitter

export DistributionMetric, SampleMetric, PDFMetric
export MMDMetric, OptMMDMetric
export TVMetric

### plotting
export plot_marginals_int, plot_marginals_kde
export compute_marginals_int, compute_marginals_kde
export plot_marginals
export PlotSettings, PlotData

### Dependencies
using BOSS
using DistributionMetrics
using DistributionSamplers: DistributionSampler, PureSampler, WeightedSampler
using DistributionSamplers: RejectionSampler, LogpdfMaximizer, TuringSampler, AMISSampler
using DistributionSamplers: ProposalDistribution, NormalProposal
using DistributionSamplers: DistributionFitter, AnalyticalFitter, OptimizationFitter
using DistributionSamplers: GaussMixOptions, resample
import DistributionSamplers
using Distributions
using LinearAlgebra
using Random
using KernelFunctions
using Statistics
using Optimization
using ProgressMeter
using DifferentiationInterface
using ForwardDiff
using LazyArrays
using Combinatorics
using OptimizationPRIMA # only used in CairoExt
using SciMLBase
using ADTypes

import BOSS.x_dim, BOSS.y_dim
import BOSS.estimate_parameters!, BOSS.maximize_acquisition, BOSS.eval_objective!
import BOSS.construct_acquisition

### Code
include("include.jl")

end

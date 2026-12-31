#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub use minimancer_core as core;

#[cfg(feature = "conic")]
pub use minimancer_conic as conic;

#[cfg(feature = "conic")]
pub use minimancer_conic::{
    AdmmQpOptions, AdmmQpProblem, AdmmQpResult, AdmmQpSolver, AdmmQpStatus, AdmmQpWorkspace,
    ConeSpec, ConicIpOptions, ConicIpProblem, ConicIpResult, ConicIpSolver, ConicIpStatus,
    ConicIpStepSummary, ConicIpWorkspace, CscMatrix, psd_smat, psd_svec, psd_svec_index,
    psd_triangle_dim,
};

#[cfg(feature = "local")]
pub mod adjoint;

#[cfg(feature = "local")]
pub use adjoint::{
    AdjointDriver, minimize_adjoint_lbfgsb, solve_adjoint_gauss_newton,
    solve_adjoint_interior_point, solve_adjoint_sqp,
};
#[cfg(feature = "bayes")]
pub use adjoint::{fit_adjoint_gek, fit_adjoint_gek_mle, fit_adjoint_multi_fidelity_gek};

#[cfg(feature = "local")]
pub use minimancer_local as local;

#[cfg(feature = "local")]
pub use minimancer_local::{
    Bobyqa, BobyqaOptions, ColoringKind, ConstrainedResult, DerivativeCheckOptions,
    DerivativeCheckReport, DerivativeChecker, GaussNewtonOptions, GaussNewtonSolver,
    GaussNewtonWorkspace, HessianApproximation, InteriorPointOptions, InteriorPointSolver,
    InteriorPointWorkspace, IpoptStepSummary, LbfgsB, LbfgsBOptions, LbfgsBWorkspace,
    LimitedMemorySr1Options, LimitedMemorySr1StepSummary, LimitedMemorySr1TrustRegion,
    LimitedMemorySr1Workspace, LmOptions, LmSolver, LmWorkspace, NelderMead, NelderMeadOptions,
    NelderMeadWorkspace, SparseCompressedPattern, SparseHessianColoring,
    SparseHessianRecoveryWorkspace, SparseKktWorkspace, SqpOptions, SqpQpBackend, SqpSolver,
    SvdStepInfo, TruncatedNewtonSqp, TruncatedNewtonSqpOptions, TruncatedNewtonSqpStepSummary,
    TruncatedNewtonSqpWorkspace, TrustRegionNewtonCg, TrustRegionNewtonCgOptions,
    TrustRegionNewtonCgStepSummary, TrustRegionNewtonCgWorkspace, VertexOrdering,
    compute_svd_regularized_step, compute_svd_regularized_step_slice,
    compute_svd_regularized_step_with_workspace,
};

#[cfg(feature = "global")]
pub use minimancer_global as global;

#[cfg(feature = "global")]
pub use minimancer_global::{
    BackfitOptions, BackfitResult, BackfitSampler, BayesianBackfitter, CertifiedExtrema,
    CertifiedGlobalMinimizer, CertifiedGlobalOptions, CertifiedOptimum, ChainDraws, CmaEs,
    CmaEsCheckpoint, CmaEsOptions, DeCheckpoint, DeOptions, DeStrategy, DifferentialEvolution,
    EnclosureError, FnRobustObjective, GaussianBackfitProblem, GlobalLocalPipeline, HmcConfig,
    InitSampling, InnerMaximizerKind, Interval, LmCmaEs, LmCmaEsCheckpoint, LmCmaEsOptions,
    LocalPolish, LogPosterior, MassMatrix, MassMatrixAdaptation, MultiTaylorModel, Nsga2,
    Nsga2Checkpoint, Nsga2Options, NutsConfig, ParetoIndividual, PipelineResult,
    RobustMinimaxOptions, RobustMinimaxResult, RobustMinimaxSolver, RobustObjective, SepCmaEs,
    SepCmaEsCheckpoint, SepCmaEsOptions, WorstCaseCorner, constrained_dominates,
    effective_sample_size, generate_unit_samples, hypervolume_indicator, non_dominated_indices,
    r2_indicator, split_rhat,
};

#[cfg(feature = "cluster")]
pub mod distributed;

#[cfg(feature = "cluster")]
pub use distributed::{
    CasMemoCache, ClusterBackend, DistributedAdaptiveDagReport, DistributedAskTellDriver,
    DistributedCheckpointBundle, DistributedOptions, DistributedRunReport, DistributedStats,
    compute_candidate_cas_key, make_candidate_worker_handler,
};

#[cfg(feature = "bayes")]
pub use minimancer_bayes as bayes;

#[cfg(feature = "bayes")]
pub use minimancer_bayes::{
    AcquisitionKind, AcquisitionOptOptions, AcquisitionWorkspace, ActiveHighSigmaEstimator,
    ActiveSubspaceGek, ActiveSubspaceOptions, BayesianOptimizer, BoCheckpoint, BoOptions,
    CornerStats, FailFastCandidateOutcome, FailureSample, GpFitOptions, GpGradPrediction, GpKernel,
    GpPrediction, HeteroscedasticGp, HeteroscedasticGpOptions, HeteroscedasticPrediction,
    HighSigmaCheckpoint, HighSigmaMethod, HighSigmaOptions, HighSigmaReport,
    HighSigmaScreenWorkspace, Hyperbox, IncrementalCholesky, IncrementalGek, IncrementalGp,
    JointPosteriorWithGrad, MfBoCheckpoint, MfmcAllocation, MfmcEstimate, MfmcEstimator,
    MfmcPilotStats, MfmcQuantileEstimate, MfmcTailEstimate, MlmcEstimate, MlmcEstimator,
    MlmcLevelStats, MlmcOptions, MlmcSummary, MoboCheckpoint, MoboOptions,
    MultiFidelityBayesianOptimizer, MultiFidelityBoOptions, MultiFidelityFitOptions,
    MultiFidelityGek, MultiFidelityGekAdjointOptions, MultiObjectiveBayesianOptimizer,
    MultiStageScreeningPipeline, NdBoxDecomposition, NystromFitReport, NystromGp, NystromGpOptions,
    NystromPcgWorkspace, NystromSketchKind, NystromSlqOptions, NystromSolveMode, OffenderRank,
    PathwiseGpSampler, PathwisePosteriorSample, PathwiseSampleOptions, QLogEiOptions,
    QLogNehviOptions, RankerTelemetry, SaasBoCheckpoint, SaasBoOptimizer, SaasBoOptions,
    ScreeningBatchResult, ScreeningTelemetry, StageEval, StageSpec, StageTelemetry,
    StreamingScreenSummary, StudentTGp, StudentTGpOptions, SubspaceMethod, SuccessiveHalvingGate,
    SurrogateModel, SurrogateWorkspace, TailControlVariateKind, TurboMCheckpoint, TurboMOptimizer,
    TurboMOptions, TurboOptions, VariationalGp, VariationalGpOptions, WarmStartDecision,
    WarmStartFallbackPolicy, WarmStartFallbackReason, WarmStartMode, WarmStartOptions,
    WarmStartPredictor, WarmStartTelemetry, WarmStartWorkspace, WorstCornerRanker,
    WorstCornerRankerOptions, estimate_pilot_statistics, eval_qlog_ehvi_marginal, eval_qlog_ei,
    eval_qlog_ei_with_grad, eval_qlog_nehvi, eval_qlog_noisy_ei, eval_qlog_noisy_ei_with_grad,
    fit_multi_fidelity_gek_adjoint, log_h_and_deriv, log_softplus_and_deriv, log_sum_exp,
    maximize_acquisition_with_workspace, maximize_qlog_ei_candidate, screen_gp_pool_with_workspace,
};

#[cfg(feature = "std")]
pub use minimancer_core::run_ask_tell_async;
pub use minimancer_core::{
    AdjointEvalStats, AdjointEvalTracker, AdjointObjective, AdjointToConstrainedProblem,
    AdjointToLeastSquares, AdjointToScalarProblem, AskTellSolver, AtomicStop, BatchObjective,
    BestSolution, Bounds, Candidate, ConstrainedHvp, ConstrainedProblem, CounterRng, DesignSpace,
    DiagonalPreconditioner, ESeries, Error, EvalBudget, FdHvpMode, FdHvpObjective,
    FnAdjointObjective, FnBatchObjective, FnGradObjective, FnHvpObjective, FnMultiOutputAdjoint,
    FnObjective, HessianVectorProduct, IdentityPreconditioner, LeastSquaresAdjointObjective,
    LeastSquaresResidual, MultiFidelityObjective, MultiObjective, MultiOutputAdjointProblem,
    NoStop, Objective, OptimizationResult, Preconditioner, Result, SoaBatchAdapter,
    SparseConstrainedProblem, SparseEntry, SparseToConstrainedHvp, StopSignal, TerminationReason,
    TrialEvaluation, TrialStatus, VariableKind, VariableSpec, WeightedAdjointObjective,
    eval_fd_hvp_into, run_ask_tell_sync, transpose_aos_to_soa,
};
#[cfg(feature = "parallel")]
pub use minimancer_core::{
    CauldrunBatchObjective, CauldrunControl, CauldrunTaskStop, race_candidates_with_context,
    run_ask_tell_parallel, run_ask_tell_parallel_with_context,
};

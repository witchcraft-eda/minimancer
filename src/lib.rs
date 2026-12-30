#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub use minimancer_core as core;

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
    SparseHessianRecoveryWorkspace, SparseKktWorkspace, SqpOptions, SqpSolver, SvdStepInfo,
    TruncatedNewtonSqp, TruncatedNewtonSqpOptions, TruncatedNewtonSqpStepSummary,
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
    InitSampling, InnerMaximizerKind, Interval, LocalPolish, LogPosterior, MassMatrix,
    MassMatrixAdaptation, MultiTaylorModel, Nsga2, Nsga2Checkpoint, Nsga2Options, NutsConfig,
    ParetoIndividual, PipelineResult, RobustMinimaxOptions, RobustMinimaxResult,
    RobustMinimaxSolver, RobustObjective, WorstCaseCorner, constrained_dominates,
    effective_sample_size, generate_unit_samples, hypervolume_indicator, non_dominated_indices,
    r2_indicator, split_rhat,
};

#[cfg(feature = "cluster")]
pub mod distributed;

#[cfg(feature = "cluster")]
pub use distributed::{
    CasMemoCache, ClusterBackend, DistributedAskTellDriver, DistributedCheckpointBundle,
    DistributedOptions, DistributedRunReport, DistributedStats, compute_candidate_cas_key,
    make_candidate_worker_handler,
};

#[cfg(feature = "bayes")]
pub use minimancer_bayes as bayes;

#[cfg(feature = "bayes")]
pub use minimancer_bayes::{
    AcquisitionKind, AcquisitionOptOptions, AcquisitionWorkspace, ActiveHighSigmaEstimator,
    BayesianOptimizer, BoCheckpoint, BoOptions, FailureSample, GpFitOptions, GpGradPrediction,
    GpKernel, GpPrediction, HighSigmaCheckpoint, HighSigmaMethod, HighSigmaOptions,
    HighSigmaReport, HighSigmaScreenWorkspace, IncrementalCholesky, IncrementalGek, IncrementalGp,
    MfBoCheckpoint, MoboCheckpoint, MoboOptions, MultiFidelityBayesianOptimizer,
    MultiFidelityBoOptions, MultiFidelityFitOptions, MultiFidelityGek,
    MultiFidelityGekAdjointOptions, MultiObjectiveBayesianOptimizer, NystromFitReport, NystromGp,
    NystromGpOptions, NystromPcgWorkspace, NystromSketchKind, NystromSolveMode, OffenderRank,
    StreamingScreenSummary, SurrogateModel, SurrogateWorkspace, TurboOptions,
    fit_multi_fidelity_gek_adjoint, maximize_acquisition_with_workspace,
    screen_gp_pool_with_workspace,
};

pub use minimancer_core::{
    AdjointEvalStats, AdjointEvalTracker, AdjointObjective, AdjointToConstrainedProblem,
    AdjointToLeastSquares, AdjointToScalarProblem, AskTellSolver, AtomicStop, BestSolution, Bounds,
    Candidate, ConstrainedHvp, ConstrainedProblem, CounterRng, DesignSpace, DiagonalPreconditioner,
    ESeries, Error, EvalBudget, FdHvpMode, FdHvpObjective, FnAdjointObjective, FnGradObjective,
    FnHvpObjective, FnMultiOutputAdjoint, FnObjective, HessianVectorProduct,
    IdentityPreconditioner, LeastSquaresAdjointObjective, LeastSquaresResidual,
    MultiFidelityObjective, MultiObjective, MultiOutputAdjointProblem, NoStop, Objective,
    OptimizationResult, Preconditioner, Result, SparseConstrainedProblem, SparseEntry,
    SparseToConstrainedHvp, StopSignal, TerminationReason, TrialEvaluation, TrialStatus,
    VariableKind, VariableSpec, WeightedAdjointObjective, eval_fd_hvp_into, run_ask_tell_sync,
};
#[cfg(feature = "parallel")]
pub use minimancer_core::{CauldrunControl, run_ask_tell_parallel};

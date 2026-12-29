//! Ergonomic zero-FD adjoint solver drivers and builder facade.
//!
//! Provides one-call entry points ([`minimize_adjoint_lbfgsb`],
//! [`solve_adjoint_gauss_newton`], [`solve_adjoint_sqp`],
//! [`solve_adjoint_interior_point`], [`fit_adjoint_gek`],
//! [`fit_adjoint_gek_mle`], and [`fit_adjoint_multi_fidelity_gek`]) plus the
//! configurable [`AdjointDriver`] builder, bridging [`AdjointObjective`] and
//! [`MultiOutputAdjointProblem`] directly into `minimancer`'s local and
//! gradient-enhanced surrogate engines while returning exact
//! [`AdjointEvalStats`].

#[cfg(feature = "bayes")]
use minimancer_bayes::{
    GpFitOptions, GpKernel, IncrementalGek, MultiFidelityGek, MultiFidelityGekAdjointOptions,
    fit_multi_fidelity_gek_adjoint,
};
use minimancer_core::{
    AdjointEvalStats, AdjointObjective, MultiOutputAdjointProblem, OptimizationResult, Result,
    StopSignal,
};
use minimancer_local::{
    ConstrainedResult, GaussNewtonOptions, GaussNewtonSolver, InteriorPointOptions,
    InteriorPointSolver, LbfgsB, LbfgsBOptions, SqpOptions, SqpSolver,
};

/// Minimize a scalar [`AdjointObjective`] with `L-BFGS-B` using its exact
/// combined value-and-gradient evaluation (zero finite-difference fallback),
/// returning both the [`OptimizationResult`] and exact [`AdjointEvalStats`].
///
/// # Errors
///
/// Rejects invalid solver options, dimension mismatches, or callback failures.
pub fn minimize_adjoint_lbfgsb<P, S>(
    problem: &P,
    x0: &[f64],
    options: LbfgsBOptions,
    stop: &S,
) -> Result<(OptimizationResult, AdjointEvalStats)>
where
    P: AdjointObjective + ?Sized,
    S: StopSignal + ?Sized,
{
    LbfgsB::new(options).solve_adjoint(problem, x0, stop)
}

/// Solve a nonlinear least-squares [`MultiOutputAdjointProblem`] with
/// SVD-regularized damped Gauss–Newton (`Stage 2.5` polish), consuming the
/// $M \times P$ adjoint Jacobian directly (zero finite-difference fallback)
/// and returning exact [`AdjointEvalStats`].
///
/// # Errors
///
/// Rejects invalid dimensions or evaluation failures.
pub fn solve_adjoint_gauss_newton<P, S>(
    problem: &P,
    x0: &[f64],
    options: GaussNewtonOptions,
    stop: &S,
) -> Result<(OptimizationResult, AdjointEvalStats)>
where
    P: MultiOutputAdjointProblem + ?Sized,
    S: StopSignal + ?Sized,
{
    GaussNewtonSolver::new(options).solve_adjoint(problem, x0, stop)
}

/// Solve a constrained [`MultiOutputAdjointProblem`] (`outputs[0]` = objective,
/// next `num_equalities` = $h(x) = 0$, remaining `num_inequalities` =
/// $g(x) \le 0$) using trust-region filter SQP with exact adjoint gradients
/// and Jacobians (zero finite-difference fallback), returning exact
/// [`AdjointEvalStats`].
///
/// # Errors
///
/// Rejects mismatched output counts, invalid starting points, or solver
/// failures.
pub fn solve_adjoint_sqp<P, S>(
    problem: &P,
    num_equalities: usize,
    num_inequalities: usize,
    x0: &[f64],
    options: SqpOptions,
    stop: &S,
) -> Result<(ConstrainedResult, AdjointEvalStats)>
where
    P: MultiOutputAdjointProblem + ?Sized,
    S: StopSignal + ?Sized,
{
    SqpSolver::new(options).solve_adjoint(problem, num_equalities, num_inequalities, x0, stop)
}

/// Solve a constrained [`MultiOutputAdjointProblem`] (`outputs[0]` = objective,
/// next `num_equalities` = $h(x) = 0$, remaining `num_inequalities` =
/// $g(x) \le 0$) using the `IPOPT`-class primal-dual interior-point solver with
/// exact adjoint gradients and Jacobians (zero finite-difference fallback under
/// default BFGS/`Auto` Hessian approximation), returning exact
/// [`AdjointEvalStats`].
///
/// # Errors
///
/// Rejects mismatched output counts, invalid starting points, or numerical
/// failures.
pub fn solve_adjoint_interior_point<P, S>(
    problem: &P,
    num_equalities: usize,
    num_inequalities: usize,
    x0: &[f64],
    options: InteriorPointOptions,
    stop: &S,
) -> Result<(ConstrainedResult, AdjointEvalStats)>
where
    P: MultiOutputAdjointProblem + ?Sized,
    S: StopSignal + ?Sized,
{
    InteriorPointSolver::new(options).solve_adjoint(
        problem,
        num_equalities,
        num_inequalities,
        x0,
        stop,
    )
}

/// Evaluate a batch of sites directly on an [`AdjointObjective`] (one forward
/// and one adjoint solve per site, zero finite differences) and fit an
/// [`IncrementalGek`] surrogate with explicit hyperparameters.
///
/// # Errors
///
/// Rejects empty or mismatched points, non-finite adjoint outputs, or Cholesky
/// factorization failures.
#[cfg(feature = "bayes")]
pub fn fit_adjoint_gek<P: AdjointObjective + ?Sized>(
    problem: &P,
    points: &[&[f64]],
    kernel: GpKernel,
    value_noise: f64,
    grad_noise: f64,
    reserve_sites: usize,
) -> Result<(IncrementalGek, AdjointEvalStats)> {
    IncrementalGek::fit_adjoint(
        problem,
        points,
        kernel,
        value_noise,
        grad_noise,
        reserve_sites,
    )
}

/// Evaluate a batch of sites directly on an [`AdjointObjective`] (one forward
/// and one adjoint solve per site, zero finite differences) and fit an
/// [`IncrementalGek`] surrogate with analytical-LML MLE hyperparameter tuning.
///
/// # Errors
///
/// Rejects empty or mismatched points, non-finite adjoint outputs, or MLE /
/// Cholesky failures.
#[cfg(feature = "bayes")]
pub fn fit_adjoint_gek_mle<P: AdjointObjective + ?Sized>(
    problem: &P,
    points: &[&[f64]],
    initial_kernel: GpKernel,
    value_noise: f64,
    grad_noise: f64,
    options: GpFitOptions,
    reserve_sites: usize,
) -> Result<(IncrementalGek, AdjointEvalStats)> {
    IncrementalGek::fit_adjoint_mle(
        problem,
        points,
        initial_kernel,
        value_noise,
        grad_noise,
        options,
        reserve_sites,
    )
}

/// Evaluate low- and high-fidelity batches directly on two [`AdjointObjective`]s
/// (one forward and one adjoint solve per site, zero finite differences) and fit
/// a Kennedy–O'Hagan [`MultiFidelityGek`] surrogate.
///
/// # Errors
///
/// Rejects dimension mismatches, non-finite adjoint outputs, or Cholesky / MLE
/// failures.
#[cfg(feature = "bayes")]
pub fn fit_adjoint_multi_fidelity_gek<PL, PH>(
    low_problem: &PL,
    high_problem: &PH,
    low_points: &[&[f64]],
    high_points: &[&[f64]],
    options: &MultiFidelityGekAdjointOptions,
) -> Result<(MultiFidelityGek, AdjointEvalStats, AdjointEvalStats)>
where
    PL: AdjointObjective + ?Sized,
    PH: AdjointObjective + ?Sized,
{
    fit_multi_fidelity_gek_adjoint(low_problem, high_problem, low_points, high_points, options)
}

/// Configurable builder/driver unifying zero-FD adjoint execution across
/// `L-BFGS-B`, SVD-regularized damped Gauss–Newton, SQP, primal-dual
/// interior-point, and Gradient-Enhanced Kriging (`GEK` / `MF-GEK`).
#[derive(Clone, Copy, Debug, Default)]
pub struct AdjointDriver {
    lbfgsb: LbfgsBOptions,
    gauss_newton: GaussNewtonOptions,
    sqp: SqpOptions,
    interior_point: InteriorPointOptions,
}

impl AdjointDriver {
    /// Construct a driver initialized with default options for all solvers.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configure `L-BFGS-B` solver options.
    #[inline]
    #[must_use]
    pub const fn with_lbfgsb_options(mut self, options: LbfgsBOptions) -> Self {
        self.lbfgsb = options;
        self
    }

    /// Configure SVD-regularized damped Gauss–Newton options.
    #[inline]
    #[must_use]
    pub const fn with_gauss_newton_options(mut self, options: GaussNewtonOptions) -> Self {
        self.gauss_newton = options;
        self
    }

    /// Configure trust-region filter SQP options.
    #[inline]
    #[must_use]
    pub const fn with_sqp_options(mut self, options: SqpOptions) -> Self {
        self.sqp = options;
        self
    }

    /// Configure primal-dual interior-point options.
    #[inline]
    #[must_use]
    pub const fn with_interior_point_options(mut self, options: InteriorPointOptions) -> Self {
        self.interior_point = options;
        self
    }

    /// Minimize `problem` using `L-BFGS-B` with zero finite-difference fallback.
    ///
    /// # Errors
    ///
    /// Propagates [`LbfgsB::solve_adjoint`] errors.
    pub fn minimize_lbfgsb<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        stop: &S,
    ) -> Result<(OptimizationResult, AdjointEvalStats)>
    where
        P: AdjointObjective + ?Sized,
        S: StopSignal + ?Sized,
    {
        minimize_adjoint_lbfgsb(problem, x0, self.lbfgsb, stop)
    }

    /// Solve `problem` via SVD-regularized damped Gauss–Newton using the exact
    /// $M \times P$ adjoint Jacobian.
    ///
    /// # Errors
    ///
    /// Propagates [`GaussNewtonSolver::solve_adjoint`] errors.
    pub fn solve_gauss_newton<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        stop: &S,
    ) -> Result<(OptimizationResult, AdjointEvalStats)>
    where
        P: MultiOutputAdjointProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        solve_adjoint_gauss_newton(problem, x0, self.gauss_newton, stop)
    }

    /// Solve a constrained multi-output adjoint problem via [`SqpSolver`].
    ///
    /// # Errors
    ///
    /// Propagates [`SqpSolver::solve_adjoint`] errors.
    pub fn solve_sqp<P, S>(
        &self,
        problem: &P,
        num_equalities: usize,
        num_inequalities: usize,
        x0: &[f64],
        stop: &S,
    ) -> Result<(ConstrainedResult, AdjointEvalStats)>
    where
        P: MultiOutputAdjointProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        solve_adjoint_sqp(
            problem,
            num_equalities,
            num_inequalities,
            x0,
            self.sqp,
            stop,
        )
    }

    /// Solve a constrained multi-output adjoint problem via
    /// [`InteriorPointSolver`].
    ///
    /// # Errors
    ///
    /// Propagates [`InteriorPointSolver::solve_adjoint`] errors.
    pub fn solve_interior_point<P, S>(
        &self,
        problem: &P,
        num_equalities: usize,
        num_inequalities: usize,
        x0: &[f64],
        stop: &S,
    ) -> Result<(ConstrainedResult, AdjointEvalStats)>
    where
        P: MultiOutputAdjointProblem + ?Sized,
        S: StopSignal + ?Sized,
    {
        solve_adjoint_interior_point(
            problem,
            num_equalities,
            num_inequalities,
            x0,
            self.interior_point,
            stop,
        )
    }

    /// Fit an [`IncrementalGek`] surrogate directly from an [`AdjointObjective`].
    ///
    /// # Errors
    ///
    /// Propagates [`IncrementalGek::fit_adjoint`] errors.
    #[cfg(feature = "bayes")]
    pub fn fit_gek<P: AdjointObjective + ?Sized>(
        &self,
        problem: &P,
        points: &[&[f64]],
        kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
        reserve_sites: usize,
    ) -> Result<(IncrementalGek, AdjointEvalStats)> {
        fit_adjoint_gek(
            problem,
            points,
            kernel,
            value_noise,
            grad_noise,
            reserve_sites,
        )
    }

    /// Fit a Kennedy–O'Hagan [`MultiFidelityGek`] surrogate directly from low-
    /// and high-fidelity [`AdjointObjective`]s.
    ///
    /// # Errors
    ///
    /// Propagates [`fit_multi_fidelity_gek_adjoint`] errors.
    #[cfg(feature = "bayes")]
    pub fn fit_multi_fidelity_gek<PL, PH>(
        &self,
        low_problem: &PL,
        high_problem: &PH,
        low_points: &[&[f64]],
        high_points: &[&[f64]],
        options: &MultiFidelityGekAdjointOptions,
    ) -> Result<(MultiFidelityGek, AdjointEvalStats, AdjointEvalStats)>
    where
        PL: AdjointObjective + ?Sized,
        PH: AdjointObjective + ?Sized,
    {
        fit_adjoint_multi_fidelity_gek(low_problem, high_problem, low_points, high_points, options)
    }
}

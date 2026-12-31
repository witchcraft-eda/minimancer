//! Large-$N$ Randomized Nyström Preconditioned Conjugate Gradient Gaussian Process
//! ([`NystromGp`]) bridged directly onto published `gemmstone-lowrank 0.5.0`'s
//! [`gemmstone_lowrank::NystromPcg`] and [`gemmstone_lowrank::KernelLinOp`].
//!
//! Scales smoothly past $N = 5{,}000\text{–}10{,}000$ without $O(N^3)$ dense Cholesky
//! blowup or $O(N^2)$ matrix materialization:
//! - **Randomized Nyström PCG (`NystromSketchKind::Randomized`):** delegates directly
//!   to `gemmstone-lowrank 0.5.0`'s Frangella–Tropp–Udell Algorithm 3 adaptive
//!   incremental rank-doubling sketch (reusing prior `K Ω` columns), BLAS-3 tile-batched
//!   `KernelLinOp` sketching, CholeskyQR2 + automatic Householder QR fallback,
//!   Kahan–Parlett re-orthogonalized direct projection, and zero-allocation
//!   `solve_op_with_scratch` PCG over `gemmstone_core::Executor` (including direct
//!   `cauldrun-scheduler` parallel executor bridging under `feature = "parallel"`).
//! - **Fast $O(N m d + N m^2)$ inducing-landmark Nyström (`NystromSketchKind::InducingLandmarks`):**
//!   deterministic farthest-point landmark sketching for millisecond Woodbury fits
//!   or preconditioned matrix-free `KernelLinOp` PCG at $N \ge 10{,}000$.
//! - **Fused `apply_trans` single-pass prediction:** row-major orthonormal eigenbasis
//!   $U \in \mathbb{R}^{N \times r}$ fuses $\hat{y}(x_*) = \bar{y} + k_*^\top \alpha$
//!   and $U^\top k_*$ in one streaming pass over training sites with zero $O(N)$ scratch.
//! - Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]` and verified
//!   `alloc_count == 0` across warm PCG solves and predictions.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpFitOptions, GpKernel, GpPrediction, GpPredictionWithGradient};
use gemmstone_core::{
    Accum, Executor, LANE_ALIGN, LinOp, MemBuffer, MemStack, StackReq, VectorView, VectorViewMut,
};
use gemmstone_lowrank::{KernelLinOp, NystromPcg, NystromPcgOptions};
use minimancer_core::{Bounds, CounterRng, Error, NoStop, Objective, Result};
use minimancer_local::{LbfgsB, LbfgsBOptions};

use crate::cholesky_inc::IncrementalCholesky;
use crate::surrogate::{
    GpGradPrediction, KernelFamily, SQRT_3, SQRT_5, SurrogateWorkspace, eval_kernel_fast,
    eval_kernel_from_r2, eval_kernel_with_grad_a_fast, precompute_inv_l2,
};

/// Sketch construction strategy for [`NystromGp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NystromSketchKind {
    /// Randomized Gaussian sketch $Y = K \Omega$ via `gemmstone-lowrank`'s
    /// [`NystromPcg`] with Frangella–Tropp–Udell Algorithm 3 incremental rank doubling.
    Randomized,
    /// Fast $O(N m d + N m^2)$ landmark Nyström selecting $m$ spread training sites
    /// via deterministic farthest-point seeding.
    InducingLandmarks,
}

/// Linear-system solve mode for computing dual weights
/// $\boldsymbol{\alpha} = (K + \sigma_n^2 I)^{-1}(\mathbf{y} - \bar{y})$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NystromSolveMode {
    /// Exact matrix-free Preconditioned Conjugate Gradient on
    /// $(K + \sigma_n^2 I)\boldsymbol{\alpha} = \mathbf{y} - \bar{y}$ accelerated by
    /// the Frangella–Tropp–Udell shifted Nyström preconditioner.
    Pcg,
    /// Direct $O(N r)$ projected Nyström solve requiring zero $O(N^2)$ kernel matvecs.
    Woodbury,
}

/// Configuration for [`NystromGp`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NystromGpOptions {
    /// Initial Nyström sketch rank $m_0$ (default `64`).
    pub initial_rank: usize,
    /// Maximum Nyström sketch rank $m_{\max}$ allowed during incremental rank doubling (default `256`).
    pub max_rank: usize,
    /// Stop rank doubling once the trailing Nyström eigenvalue satisfies
    /// $\hat{\lambda}_m \le \text{rank\_tol} \cdot \sigma_n^2$ (default `2.0`).
    pub rank_tol: f64,
    /// Enable adaptive incremental rank doubling retaining previous sketch columns (default `true`).
    pub adaptive_rank_doubling: bool,
    /// Sketch construction strategy (default [`NystromSketchKind::Randomized`]).
    pub sketch_kind: NystromSketchKind,
    /// Linear-system solve mode (default [`NystromSolveMode::Pcg`]).
    pub solve_mode: NystromSolveMode,
    /// Relative residual tolerance $\|r\|_2 / \|b\|_2 \le \text{pcg\_tol}$ for PCG (default `1e-6`).
    pub pcg_tol: f64,
    /// Maximum PCG iterations (default `120`).
    pub pcg_max_iters: usize,
    /// Deterministic PRNG seed for randomized sketching (default `42`).
    pub seed: u64,
}

impl Default for NystromGpOptions {
    fn default() -> Self {
        Self {
            initial_rank: 64,
            max_rank: 256,
            rank_tol: 2.0,
            adaptive_rank_doubling: true,
            sketch_kind: NystromSketchKind::Randomized,
            solve_mode: NystromSolveMode::Pcg,
            pcg_tol: 1e-6,
            pcg_max_iters: 120,
            seed: 42,
        }
    }
}

impl NystromGpOptions {
    fn validate(&self) -> Result<()> {
        if self.initial_rank == 0
            || self.max_rank == 0
            || self.initial_rank > self.max_rank
            || !self.rank_tol.is_finite()
            || self.rank_tol < 0.0
            || !self.pcg_tol.is_finite()
            || self.pcg_tol <= 0.0
            || self.pcg_max_iters == 0
        {
            return Err(Error::InvalidParameter("invalid NystromGpOptions"));
        }

        Ok(())
    }
}

/// Diagnostic telemetry from fitting a [`NystromGp`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NystromFitReport {
    /// Final Nyström sketch rank $m$ constructed (after any incremental rank doubling).
    pub sketch_rank: usize,
    /// Retained numerical eigenbasis rank $r \le m$ with $\hat{\lambda}_i > 0$.
    pub effective_rank: usize,
    /// Number of incremental rank-doubling expansions performed (`0` if `initial_rank` sufficed).
    pub rank_doublings: usize,
    /// Leading retained Nyström eigenvalue $\hat{\lambda}_1$.
    pub max_eigenvalue: f64,
    /// Trailing retained Nyström eigenvalue $\hat{\lambda}_r$ controlling preconditioner conditioning.
    pub min_eigenvalue: f64,
    /// PCG iterations executed (`0` when [`NystromSolveMode::Woodbury`] is used).
    pub pcg_iterations: usize,
    /// Final relative PCG residual $\| (K + \sigma_n^2 I)\alpha - b \|_2 / \|b\|_2$.
    pub pcg_relative_residual: f64,
}

/// Configuration for Stochastic Lanczos Quadrature (`SLQ`) and Hutch++
/// marginal log-likelihood estimation on [`NystromGp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NystromSlqOptions {
    /// Number of deflated Rademacher probe vectors for Hutch++ / SLQ (default `16`).
    pub num_probes: usize,
    /// Number of symmetric Lanczos steps per probe for $\log\det$ quadrature (default `10`).
    pub lanczos_steps: usize,
    /// Deterministic PRNG seed controlling probe vectors (default `1337`).
    pub seed: u64,
}

impl Default for NystromSlqOptions {
    fn default() -> Self {
        Self {
            num_probes: 16,
            lanczos_steps: 10,
            seed: 1337,
        }
    }
}

/// Reusable zero-allocation scratch workspace for warm [`NystromGp`] PCG solves
/// (backed by `gemmstone-core`'s [`MemBuffer`] / [`MemStack`]), fused
/// `apply_trans` posterior predictions, and exact analytical gradients!
pub struct NystromPcgWorkspace {
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    u_proj: Vec<f64>,
    grad_k_tmp: Vec<f64>,
    mean_grad: Vec<f64>,
    var_grad: Vec<f64>,
    sd_grad: Vec<f64>,
    gemmstone_scratch: MemBuffer,
}

impl core::fmt::Debug for NystromPcgWorkspace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NystromPcgWorkspace")
            .field("vec_cap", &self.r.len())
            .field("rank_cap", &self.u_proj.len())
            .field("dim_cap", &self.mean_grad.len())
            .finish()
    }
}

impl Default for NystromPcgWorkspace {
    fn default() -> Self {
        Self::with_capacity(0, 1)
    }
}

impl NystromPcgWorkspace {
    /// Pre-allocate scratch for up to `max_points` training sites and up to
    /// `max_rank` retained Nyström basis columns, including aligned `gemmstone`
    /// `MemStack` storage so warm `NystromPcg::solve_op_with_scratch` calls
    /// execute with **zero heap allocations**.
    #[must_use]
    pub fn with_capacity(max_points: usize, max_rank: usize) -> Self {
        Self::with_capacity_and_dim(max_points, max_rank, 0)
    }

    /// Pre-allocate scratch for up to `max_points` training sites, `max_rank`
    /// Nyström basis columns, and `dim` input coordinates so warm
    /// [`NystromGp::predict_with_gradient_with_workspace`] executes with **zero
    /// heap allocations**.
    #[must_use]
    pub fn with_capacity_and_dim(max_points: usize, max_rank: usize, dim: usize) -> Self {
        let r_cap = max_rank.max(1);
        let req = gemmstone_pcg_scratch_req(max_points, r_cap);

        Self {
            r: vec![0.0_f64; max_points],
            z: vec![0.0_f64; max_points],
            p: vec![0.0_f64; max_points],
            ap: vec![0.0_f64; max_points],
            u_proj: vec![0.0_f64; r_cap],
            grad_k_tmp: vec![0.0_f64; dim],
            mean_grad: vec![0.0_f64; dim],
            var_grad: vec![0.0_f64; dim],
            sd_grad: vec![0.0_f64; dim],
            gemmstone_scratch: MemBuffer::new(req),
        }
    }

    /// Borrow the posterior mean gradient $\nabla_x \mu(x)$ computed by the most recent
    /// [`NystromGp::predict_with_gradient_with_workspace`] call.
    #[inline]
    #[must_use]
    pub fn mean_grad(&self, dim: usize) -> &[f64] {
        &self.mean_grad[..dim]
    }

    /// Borrow the posterior variance gradient $\nabla_x \sigma^2(x)$ computed by the
    /// most recent [`NystromGp::predict_with_gradient_with_workspace`] call.
    #[inline]
    #[must_use]
    pub fn variance_grad(&self, dim: usize) -> &[f64] {
        &self.var_grad[..dim]
    }

    /// Borrow the posterior standard-deviation gradient $\nabla_x \sigma(x)$ computed by
    /// the most recent [`NystromGp::predict_with_gradient_with_workspace`] call.
    #[inline]
    #[must_use]
    pub fn std_dev_grad(&self, dim: usize) -> &[f64] {
        &self.sd_grad[..dim]
    }

    fn ensure_dim(&mut self, dim: usize) {
        if self.grad_k_tmp.len() < dim {
            self.grad_k_tmp.resize(dim, 0.0);
        }

        if self.mean_grad.len() < dim {
            self.mean_grad.resize(dim, 0.0);
        }

        if self.var_grad.len() < dim {
            self.var_grad.resize(dim, 0.0);
        }

        if self.sd_grad.len() < dim {
            self.sd_grad.resize(dim, 0.0);
        }
    }

    fn ensure_size(&mut self, n: usize, rank: usize) {
        if self.r.len() < n {
            self.r.resize(n, 0.0);
        }

        if self.z.len() < n {
            self.z.resize(n, 0.0);
        }

        if self.p.len() < n {
            self.p.resize(n, 0.0);
        }

        if self.ap.len() < n {
            self.ap.resize(n, 0.0);
        }

        let r_need = rank.max(1);

        if self.u_proj.len() < r_need {
            self.u_proj.resize(r_need, 0.0);
        }

        let req = gemmstone_pcg_scratch_req(n, r_need);

        if self.gemmstone_scratch.len() < req.size_bytes() {
            self.gemmstone_scratch = MemBuffer::new(req);
        }
    }
}

/// Exact aligned `StackReq` upper-bounding `gemmstone_lowrank::NystromPcg::solve_scratch_req`
/// (4 CG vectors of length `n` + 2 preconditioner projection vectors of length `rank`).
#[inline]
fn gemmstone_pcg_scratch_req(n: usize, rank: usize) -> StackReq {
    if n == 0 {
        return StackReq::EMPTY;
    }

    let v_req = StackReq::new_aligned::<f64>(n, LANE_ALIGN);
    let r_req = StackReq::new_aligned::<f64>(rank.max(1), LANE_ALIGN);

    v_req
        .and(v_req)
        .and(v_req)
        .and(v_req)
        .and(v_req)
        .and(r_req)
        .and(r_req)
}

/// Large-$N$ Randomized Nyström Preconditioned CG Gaussian Process surrogate
/// bridged onto `gemmstone-lowrank 0.5.0`'s [`NystromPcg`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NystromGp {
    dim: usize,
    n: usize,
    kernel: GpKernel,
    family: KernelFamily,
    variance: f64,
    inv_l2: Vec<f64>,
    noise_variance: f64,
    prior_mean: f64,
    /// Flattened row-major `n * dim` training points.
    points: Vec<f64>,
    /// Centered training targets `y_i - prior_mean` of length `n`.
    #[cfg_attr(feature = "serde", serde(default))]
    centered_y: Vec<f64>,
    /// Dual weights `alpha` of length `n`.
    alpha: Vec<f64>,
    /// Retained rank `r` of the orthonormal Nyström eigenbasis.
    rank: usize,
    /// Row-major `n * rank` orthonormal eigenbasis $U$ ($U^\top U = I_r$).
    basis_u: Vec<f64>,
    /// Retained Nyström eigenvalues $\hat{\lambda}_0 \ge \dots \ge \hat{\lambda}_{r-1} > 0$.
    eigvals: Vec<f64>,
    /// Precomputed diagonal preconditioner scaling `1.0 / (eigvals[j] + noise) - inv_tail`.
    prec_diag_delta: Vec<f64>,
    /// Precomputed variance denominator `1.0 / (eigvals[j] + noise)`.
    inv_eig_plus_noise: Vec<f64>,
    /// Precomputed tail inverse scaling `1.0 / (min_eig + noise)`.
    inv_tail_scale: f64,
    /// Fit diagnostics.
    report: NystromFitReport,
    /// Retained `gemmstone-lowrank 0.5.0` [`NystromPcg`] engine when constructed via
    /// [`NystromSketchKind::Randomized`] (skipped on `serde` round-trip, seamlessly falling back
    /// to identical row-major FTU projection when deserialized).
    #[cfg_attr(feature = "serde", serde(skip))]
    gemmstone_pcg: Option<NystromPcg<f64>>,
}

impl NystromGp {
    /// Fit a [`NystromGp`] sequentially (`#![no_std]` compatible) using
    /// `gemmstone-lowrank 0.5.0`'s [`NystromPcg`] (for [`NystromSketchKind::Randomized`])
    /// or deterministic farthest-point inducing landmarks.
    ///
    /// # Errors
    ///
    /// Rejects empty/mismatched inputs, non-positive noise variance, or invalid options.
    pub fn fit(
        points: &[&[f64]],
        values: &[f64],
        kernel: GpKernel,
        noise_variance: f64,
        options: NystromGpOptions,
    ) -> Result<Self> {
        fit_core(
            points,
            values,
            kernel,
            noise_variance,
            options,
            Executor::Seq,
        )
    }

    /// Fit a [`NystromGp`] in parallel across `cauldrun_scheduler::WorkScheduler`,
    /// forwarding `cauldrun`'s [`Executor`] straight into `gemmstone-lowrank 0.5.0`'s
    /// BLAS-3 tile-batched [`KernelLinOp`] & [`NystromPcg`] kernels!
    ///
    /// # Errors
    ///
    /// Rejects empty/mismatched inputs, non-positive noise variance, or invalid options.
    #[cfg(feature = "parallel")]
    pub fn fit_parallel(
        points: &[&[f64]],
        values: &[f64],
        kernel: GpKernel,
        noise_variance: f64,
        options: NystromGpOptions,
        scheduler: &cauldrun_scheduler::WorkScheduler,
        priority: cauldrun_core::JobPriority,
    ) -> Result<Self> {
        let exec = match priority {
            cauldrun_core::JobPriority::Interactive => scheduler.fast_executor(),
            cauldrun_core::JobPriority::Batch => scheduler.efficiency_executor(),
        };

        fit_core(points, values, kernel, noise_variance, options, exec)
    }

    /// Fit a [`NystromGp`] in parallel across `cauldrun_scheduler::WorkScheduler`
    /// inside an inherited [`cauldrun_scheduler::ExecutionContext`], propagating
    /// its `JobPriority`, `CancelToken`, `Deadline`, `PauseBarrier`, and `LaneCap`
    /// straight into `gemmstone-lowrank`'s [`Executor`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cancelled`] if `ctx` is already cancelled or expired, or
    /// rejects empty/mismatched inputs, non-positive noise variance, or invalid options.
    #[cfg(feature = "parallel")]
    pub fn fit_parallel_with_context(
        points: &[&[f64]],
        values: &[f64],
        kernel: GpKernel,
        noise_variance: f64,
        options: NystromGpOptions,
        scheduler: &cauldrun_scheduler::WorkScheduler,
        ctx: &alloc::sync::Arc<cauldrun_scheduler::ExecutionContext>,
    ) -> Result<Self> {
        if ctx.check_checkpoint().is_err() {
            return Err(Error::Cancelled);
        }

        cauldrun_scheduler::with_execution_context(ctx, || {
            let exec = match ctx.priority() {
                cauldrun_core::JobPriority::Interactive => scheduler.fast_executor(),
                cauldrun_core::JobPriority::Batch => scheduler.efficiency_executor(),
            };

            fit_core(points, values, kernel, noise_variance, options, exec)
        })
    }

    /// Borrow the underlying published `gemmstone-lowrank 0.5.0` [`NystromPcg`]
    /// solver when constructed via [`NystromSketchKind::Randomized`].
    #[inline]
    #[must_use]
    pub const fn gemmstone_pcg(&self) -> Option<&NystromPcg<f64>> {
        self.gemmstone_pcg.as_ref()
    }

    /// Number of training points $N$.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Return `true` if no training points are stored.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Input dimensionality $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Retained Nyström basis rank $r$.
    #[inline]
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Borrow the covariance kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        &self.kernel
    }

    /// Observation noise variance $\sigma_n^2$.
    #[inline]
    #[must_use]
    pub const fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// Fit diagnostic report (sketch rank, doublings, spectrum bounds, PCG iterations & residual).
    #[inline]
    #[must_use]
    pub const fn fit_report(&self) -> NystromFitReport {
        self.report
    }

    /// Borrow the dual weight vector $\boldsymbol{\alpha}$ of length $N$.
    #[inline]
    #[must_use]
    pub fn alpha(&self) -> &[f64] {
        &self.alpha
    }

    /// Borrow the retained descending Nyström eigenvalues
    /// $\hat{\lambda}_0 \ge \dots \ge \hat{\lambda}_{r-1} > 0$.
    #[inline]
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigvals
    }

    /// Apply the Frangella–Tropp–Udell Nyström preconditioner $\mathbf{z} = P^{-1} \mathbf{v}$
    /// in $O(N r)$ with **zero heap allocations**.
    pub fn apply_preconditioner_into(
        &self,
        v: &[f64],
        z_out: &mut [f64],
        u_proj_scratch: &mut [f64],
    ) {
        apply_nystrom_preconditioner_into(
            NystromPrec {
                n: self.n,
                rank: self.rank,
                basis_u: &self.basis_u,
                diag_delta: &self.prec_diag_delta,
                inv_tail_scale: self.inv_tail_scale,
            },
            v,
            z_out,
            u_proj_scratch,
        );
    }

    /// Solve $(K + \sigma_n^2 I)\mathbf{x} = \mathbf{rhs}$ via preconditioned
    /// Conjugate Gradient reusing `ws` with **zero warm-loop heap allocations**,
    /// delegating directly to `gemmstone-lowrank 0.5.0`'s
    /// [`NystromPcg::solve_op_with_scratch`] when available!
    ///
    /// # Errors
    ///
    /// Rejects slice length mismatches or linear-algebra solve failures.
    pub fn solve_pcg_with_workspace(
        &self,
        rhs: &[f64],
        x_out: &mut [f64],
        tol: f64,
        max_iters: usize,
        ws: &mut NystromPcgWorkspace,
    ) -> Result<(usize, f64)> {
        if rhs.len() != self.n || x_out.len() != self.n {
            return Err(Error::DimensionMismatch {
                expected: self.n,
                actual: rhs.len().min(x_out.len()),
            });
        }

        ws.ensure_size(self.n, self.rank);

        let op = self.kernel_lin_op();

        if let Some(ref pcg) = self.gemmstone_pcg {
            let req = pcg.solve_scratch_req(&op, Executor::Seq);

            if ws.gemmstone_scratch.len() >= req.size_bytes() {
                let stack = MemStack::new(&mut ws.gemmstone_scratch);
                let report = pcg
                    .solve_op_with_scratch(
                        &op,
                        VectorView::from_slice(rhs),
                        VectorViewMut::from_slice(x_out),
                        Executor::Seq,
                        stack,
                    )
                    .map_err(|_| Error::LinearAlgebra("gemmstone NystromPcg solve failed"))?;

                if report.relative_residual <= tol || report.iterations >= max_iters {
                    return Ok((report.iterations, report.relative_residual));
                }
            }
        }

        let mut empty_scratch = MemBuffer::new(StackReq::EMPTY);
        let noise = self.noise_variance;

        let (iters, rel_res) = run_pcg_fallback(
            NystromPrec {
                n: self.n,
                rank: self.rank,
                basis_u: &self.basis_u,
                diag_delta: &self.prec_diag_delta,
                inv_tail_scale: self.inv_tail_scale,
            },
            rhs,
            x_out,
            tol,
            max_iters,
            ws,
            |p, out| apply_reg_kernel_op(&op, noise, p, out, Executor::Seq, &mut empty_scratch),
        );

        Ok((iters, rel_res))
    }

    /// Predict posterior mean & Nyström variance at `x` using a **single fused
    /// streaming pass** over all $N$ sites (`mean += k_i * alpha_i` and fused
    /// `apply_trans` `u_proj += k_i * U[i, :]`) with **zero heap allocations**!
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite query coordinates.
    pub fn predict_with_workspace(
        &self,
        x: &[f64],
        ws: &mut NystromPcgWorkspace,
    ) -> Result<GpPrediction> {
        let d = self.dim;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let r = self.rank;

        if ws.u_proj.len() < r {
            ws.u_proj.resize(r, 0.0);
        }

        let u_proj = &mut ws.u_proj[..r];
        u_proj.fill(0.0);

        let mut mean = self.prior_mean;

        // Single fused streaming pass: zero O(N) k_star buffer needed!
        for i in 0..self.n {
            let pi = &self.points[i * d..(i + 1) * d];
            let k_i = eval_kernel_fast(self.family, self.variance, &self.inv_l2, x, pi);
            mean += k_i * self.alpha[i];

            let u_row = &self.basis_u[i * r..(i + 1) * r];
            axpy_unrolled4(u_proj, u_row, k_i);
        }

        let mut var_reduction = 0.0_f64;

        for j in 0..r {
            let pj = u_proj[j];
            var_reduction += (pj * pj) * self.inv_eig_plus_noise[j];
        }

        let variance = (self.variance - var_reduction).max(0.0);

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    /// Convenience allocating wrapper around [`Self::predict_with_workspace`].
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite query coordinates.
    pub fn predict(&self, x: &[f64]) -> Result<GpPrediction> {
        let mut ws = NystromPcgWorkspace::with_capacity(0, self.rank);
        self.predict_with_workspace(x, &mut ws)
    }

    /// Predict posterior mean, Nyström variance, and **exact analytical spatial
    /// gradients** $\nabla_x \mu(x)$, $\nabla_x \sigma^2(x)$, $\nabla_x \sigma(x)$
    /// using a two-pass $O(r + d)$ streaming algorithm with **zero warm-loop heap
    /// allocations** (writing gradients into `ws.mean_grad(dim)`,
    /// `ws.variance_grad(dim)`, and `ws.std_dev_grad(dim)`).
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite query coordinates.
    pub fn predict_with_gradient_with_workspace(
        &self,
        x: &[f64],
        ws: &mut NystromPcgWorkspace,
    ) -> Result<GpGradPrediction> {
        let d = self.dim;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let r = self.rank;

        if ws.u_proj.len() < r {
            ws.u_proj.resize(r, 0.0);
        }

        ws.ensure_dim(d);

        let pred = self.predict_grad_into_slices(
            x,
            &mut ws.u_proj[..r],
            &mut ws.grad_k_tmp[..d],
            &mut ws.mean_grad[..d],
            &mut ws.var_grad[..d],
            &mut ws.sd_grad[..d],
        );

        Ok(pred)
    }

    /// Convenience allocating wrapper around [`Self::predict_with_gradient_with_workspace`].
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite query coordinates.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<GpPredictionWithGradient> {
        let mut ws = NystromPcgWorkspace::with_capacity_and_dim(0, self.rank, self.dim);
        let pred = self.predict_with_gradient_with_workspace(x, &mut ws)?;

        Ok(GpPredictionWithGradient {
            mean: pred.mean,
            variance: pred.variance,
            std_dev: pred.std_dev,
            mean_grad: ws.mean_grad[..self.dim].to_vec(),
            variance_grad: ws.var_grad[..self.dim].to_vec(),
        })
    }

    /// Estimate the log marginal likelihood
    /// $\log p(\mathbf{y} \mid X, \boldsymbol{\theta}) = -\frac{1}{2}(\mathbf{y} - \bar{y})^\top \boldsymbol{\alpha} - \frac{1}{2}\log\det(K + \sigma_n^2 I) - \frac{N}{2}\log(2\pi)$
    /// using **deflated Stochastic Lanczos Quadrature (`SLQ`) / Hutch++**!
    ///
    /// The retained Nyström eigenspace $\mathrm{col}(U)$ is integrated **exactly**
    /// ($\sum_{j=0}^{r-1} \log(\hat{\lambda}_j + \sigma_n^2)$), while the remaining
    /// orthogonal complement $\mathrm{col}(U)^\perp$ is estimated via variance-reduced
    /// symmetric Lanczos quadrature on Rademacher probes projected by $(I - U U^\top)$.
    ///
    /// # Errors
    ///
    /// Rejects zero probes or zero Lanczos steps.
    pub fn log_marginal_likelihood_slq(&self, slq_opts: NystromSlqOptions) -> Result<f64> {
        if slq_opts.num_probes == 0 || slq_opts.lanczos_steps == 0 {
            return Err(Error::InvalidParameter(
                "NystromSlqOptions num_probes and lanczos_steps must be >= 1",
            ));
        }

        let n = self.n;
        let r = self.rank;
        let noise = self.noise_variance;

        let y_dot_alpha = if self.centered_y.len() == n {
            dot_unrolled4(&self.centered_y, &self.alpha)
        } else {
            0.0
        };

        let mut log_det_u = 0.0_f64;

        for &lam in &self.eigvals {
            log_det_u += (lam + noise).max(1e-30).ln();
        }

        let log_det_perp = if r >= n {
            0.0
        } else {
            let op = self.kernel_lin_op();
            let mut empty_scratch = MemBuffer::new(StackReq::EMPTY);
            estimate_deflated_slq_log_det(n, r, &self.basis_u, noise, slq_opts, |v, out| {
                apply_reg_kernel_op(&op, noise, v, out, Executor::Seq, &mut empty_scratch)
            })
        };

        let log_det = log_det_u + log_det_perp;
        let const_term = (n as f64) * core::f64::consts::TAU.ln();

        Ok(-0.5 * (y_dot_alpha + log_det + const_term))
    }

    /// Fit [`NystromGp`] hyperparameters via **SLQ / Hutch++ marginal log-likelihood**
    /// maximization using projected `L-BFGS-B` over log-length-scales, log-signal-variance,
    /// and (when enabled in `fit_opts`) log-noise-variance!
    ///
    /// Uses common random numbers (deterministic Rademacher probes) and exact deflated
    /// Hutch++ trace gradients $\mathrm{tr}(A^{-1}\dot{A}) = \mathrm{tr}_U(A^{-1}\dot{A}) + \mathrm{tr}_\perp(P^{-1}\dot{A})$
    /// for smooth, low-variance hyperparameter convergence on large datasets.
    ///
    /// # Errors
    ///
    /// Rejects invalid data, options, or factorization failures.
    pub fn fit_mle(
        points: &[&[f64]],
        values: &[f64],
        initial_kernel: GpKernel,
        initial_noise: f64,
        fit_opts: GpFitOptions,
        nystrom_opts: NystromGpOptions,
        slq_opts: NystromSlqOptions,
    ) -> Result<Self> {
        nystrom_opts.validate()?;

        if slq_opts.num_probes == 0 || slq_opts.lanczos_steps == 0 {
            return Err(Error::InvalidParameter(
                "NystromSlqOptions num_probes and lanczos_steps must be >= 1",
            ));
        }

        let n = points.len();

        if n == 0 || values.len() != n {
            return Err(Error::DimensionMismatch {
                expected: n.max(1),
                actual: values.len(),
            });
        }

        let dim = points[0].len();

        if dim == 0 {
            return Err(Error::InvalidParameter("NystromGp dimension must be >= 1"));
        }

        let is_ard = matches!(
            initial_kernel,
            GpKernel::ArdSquaredExponential { .. }
                | GpKernel::ArdMatern32 { .. }
                | GpKernel::ArdMatern52 { .. }
        );
        let family = KernelFamily::from_kernel(&initial_kernel);
        let n_ls = if is_ard { dim } else { 1 };
        let opt_noise = fit_opts.optimize_noise;
        let n_params = n_ls + 1 + usize::from(opt_noise);

        let mut theta0 = Vec::with_capacity(n_params);
        let mut lo = Vec::with_capacity(n_params);
        let mut hi = Vec::with_capacity(n_params);

        let ls_lo = fit_opts.min_length_scale.max(1e-6).ln();
        let ls_hi = fit_opts
            .max_length_scale
            .max(fit_opts.min_length_scale)
            .ln();

        match &initial_kernel {
            GpKernel::SquaredExponential { length_scale, .. }
            | GpKernel::Matern32 { length_scale, .. }
            | GpKernel::Matern52 { length_scale, .. } => {
                theta0.push(length_scale.max(1e-6).ln().clamp(ls_lo, ls_hi));
                lo.push(ls_lo);
                hi.push(ls_hi);
            }
            GpKernel::ArdSquaredExponential { length_scales, .. }
            | GpKernel::ArdMatern32 { length_scales, .. }
            | GpKernel::ArdMatern52 { length_scales, .. } => {
                for &ls in length_scales.iter().take(dim) {
                    theta0.push(ls.max(1e-6).ln().clamp(ls_lo, ls_hi));
                    lo.push(ls_lo);
                    hi.push(ls_hi);
                }
            }
        }

        let var_lo = fit_opts.min_variance.max(1e-10).ln();
        let var_hi = fit_opts.max_variance.max(fit_opts.min_variance).ln();
        theta0.push(
            initial_kernel
                .variance()
                .max(1e-10)
                .ln()
                .clamp(var_lo, var_hi),
        );
        lo.push(var_lo);
        hi.push(var_hi);

        if opt_noise {
            let n_lo = fit_opts.min_noise.max(1e-10).ln();
            let n_hi = fit_opts.max_noise.max(fit_opts.min_noise).ln();
            theta0.push(initial_noise.max(1e-10).ln().clamp(n_lo, n_hi));
            lo.push(n_lo);
            hi.push(n_hi);
        }

        let bounds = Bounds::new(lo, hi)?;

        // Pre-generate deterministic Rademacher probes once (Common Random Numbers!).
        let m_probes = slq_opts.num_probes;
        let mut rng = CounterRng::new(slq_opts.seed);
        let mut probes = vec![0.0_f64; m_probes * n];

        for slot in &mut probes {
            *slot = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        }

        // During inner L-BFGS-B iterations use fast deterministic landmark Nyström
        // so hyperparameter optimization is smooth and fast; final fit uses caller's options!
        let mut inner_opts = nystrom_opts;
        inner_opts.sketch_kind = NystromSketchKind::InducingLandmarks;
        inner_opts.adaptive_rank_doubling = false;

        let obj = NystromMleObjective {
            points,
            values,
            dim,
            family,
            is_ard,
            n_ls,
            opt_noise,
            fixed_noise: initial_noise.max(1e-10),
            inner_opts,
            slq_opts,
            probes: &probes,
            bounds: &bounds,
        };

        let lbfgs = LbfgsB::new(LbfgsBOptions {
            memory: 8,
            max_iterations: fit_opts.max_iters.clamp(5, 40),
            grad_tol: 1e-4,
            ftol: 1e-7,
            ..LbfgsBOptions::default()
        });

        let best_theta = match lbfgs.solve(&obj, &theta0, &NoStop) {
            Ok(res) if res.x.iter().all(|v| v.is_finite()) => res.x,
            _ => theta0,
        };

        let (best_kernel, best_noise) = unpack_nystrom_theta(
            &best_theta,
            family,
            is_ard,
            n_ls,
            opt_noise,
            initial_noise.max(1e-10),
        );

        Self::fit(points, values, best_kernel, best_noise, nystrom_opts)
    }

    pub(crate) fn predict_mean_with_surrogate_workspace(
        &self,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<f64> {
        let d = self.dim;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let r = self.rank;
        ws.ensure_u_proj(r);
        let u_proj = &mut ws.u_proj[..r];
        u_proj.fill(0.0);

        let mut mean = self.prior_mean;

        for i in 0..self.n {
            let pi = &self.points[i * d..(i + 1) * d];
            let k_i = eval_kernel_fast(self.family, self.variance, &self.inv_l2, x, pi);
            mean += k_i * self.alpha[i];

            let u_row = &self.basis_u[i * r..(i + 1) * r];
            axpy_unrolled4(u_proj, u_row, k_i);
        }

        Ok(mean)
    }

    pub(crate) fn finish_variance_with_surrogate_workspace(&self, ws: &SurrogateWorkspace) -> f64 {
        let r = self.rank;
        let mut var_reduction = 0.0_f64;

        for j in 0..r {
            let pj = ws.u_proj[j];
            var_reduction += (pj * pj) * self.inv_eig_plus_noise[j];
        }

        (self.variance - var_reduction).max(0.0)
    }

    pub(crate) fn predict_with_surrogate_workspace(
        &self,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<GpPrediction> {
        let mean = self.predict_mean_with_surrogate_workspace(x, ws)?;
        let variance = self.finish_variance_with_surrogate_workspace(ws);

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    pub(crate) fn predict_with_gradient_with_surrogate_workspace(
        &self,
        x: &[f64],
        ws: &mut SurrogateWorkspace,
    ) -> Result<GpGradPrediction> {
        let d = self.dim;

        if x.len() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let r = self.rank;
        ws.ensure_dim(d);
        ws.ensure_u_proj(r);

        let pred = self.predict_grad_into_slices(
            x,
            &mut ws.u_proj[..r],
            &mut ws.g_buf[..d],
            &mut ws.mean_grad[..d],
            &mut ws.var_grad[..d],
            &mut ws.sd_grad[..d],
        );

        Ok(pred)
    }

    fn predict_grad_into_slices(
        &self,
        x: &[f64],
        u_proj: &mut [f64],
        grad_k_tmp: &mut [f64],
        mean_grad: &mut [f64],
        var_grad: &mut [f64],
        sd_grad: &mut [f64],
    ) -> GpGradPrediction {
        let d = self.dim;
        let r = self.rank;

        u_proj.fill(0.0);
        mean_grad.fill(0.0);
        var_grad.fill(0.0);

        let mut mean = self.prior_mean;

        // Pass 1: fused streaming mean and U^T k_* projection (zero O(N) scratch!).
        for i in 0..self.n {
            let pi = &self.points[i * d..(i + 1) * d];
            let k_i = eval_kernel_fast(self.family, self.variance, &self.inv_l2, x, pi);
            mean += k_i * self.alpha[i];

            let u_row = &self.basis_u[i * r..(i + 1) * r];
            axpy_unrolled4(u_proj, u_row, k_i);
        }

        let mut var_reduction = 0.0_f64;

        for j in 0..r {
            let pj = u_proj[j];
            let inv_l = self.inv_eig_plus_noise[j];
            var_reduction += (pj * pj) * inv_l;
            u_proj[j] = pj * inv_l;
        }

        let variance = (self.variance - var_reduction).max(0.0);
        let std_dev = variance.sqrt();

        // Pass 2: streaming exact gradients using w_i = dot(U[i, :], u_proj_scaled).
        for i in 0..self.n {
            let pi = &self.points[i * d..(i + 1) * d];
            let _ = eval_kernel_with_grad_a_fast(
                self.family,
                self.variance,
                &self.inv_l2,
                x,
                pi,
                grad_k_tmp,
            );

            let ai = self.alpha[i];
            let u_row = &self.basis_u[i * r..(i + 1) * r];
            let wi = -2.0 * dot_unrolled4(u_row, u_proj);

            for axis in 0..d {
                let gk = grad_k_tmp[axis];
                mean_grad[axis] += ai * gk;
                var_grad[axis] += wi * gk;
            }
        }

        if std_dev > 0.0 {
            let inv_2sd = 0.5 / std_dev;

            for axis in 0..d {
                sd_grad[axis] = var_grad[axis] * inv_2sd;
            }
        } else {
            sd_grad.fill(0.0);
        }

        GpGradPrediction {
            mean,
            variance,
            std_dev,
        }
    }

    fn kernel_lin_op(&self) -> KernelLinOp<f64, impl Fn(usize, usize) -> f64 + Sync + '_> {
        let dim = self.dim;
        let family = self.family;
        let variance = self.variance;
        let inv_l2 = &self.inv_l2;
        let flat = &self.points;

        KernelLinOp::new(self.n, move |i, j| {
            if i == j {
                variance
            } else {
                eval_kernel_pair(flat, dim, family, variance, inv_l2, i, j)
            }
        })
    }
}

#[inline]
fn eval_kernel_pair(
    flat: &[f64],
    dim: usize,
    family: KernelFamily,
    variance: f64,
    inv_l2: &[f64],
    i: usize,
    j: usize,
) -> f64 {
    let pi = &flat[i * dim..(i + 1) * dim];
    let pj = &flat[j * dim..(j + 1) * dim];
    let mut r2 = 0.0_f64;

    for axis in 0..dim {
        let diff = pi[axis] - pj[axis];
        r2 += diff * diff * inv_l2[axis];
    }

    eval_kernel_from_r2(family, variance, r2)
}

fn fit_core(
    points: &[&[f64]],
    values: &[f64],
    kernel: GpKernel,
    noise_variance: f64,
    options: NystromGpOptions,
    exec: Executor<'_>,
) -> Result<NystromGp> {
    options.validate()?;

    let n = points.len();

    if n == 0 || values.len() != n {
        return Err(Error::DimensionMismatch {
            expected: n.max(1),
            actual: values.len(),
        });
    }

    let dim = points[0].len();

    if dim == 0 {
        return Err(Error::InvalidParameter("NystromGp dimension must be >= 1"));
    }

    if !noise_variance.is_finite() || noise_variance <= 0.0 {
        return Err(Error::InvalidParameter(
            "NystromGp noise_variance must be finite and > 0",
        ));
    }

    let prior_mean = values.iter().sum::<f64>() / (n as f64);
    let mut flat = Vec::with_capacity(n * dim);
    let mut centered_y = Vec::with_capacity(n);

    for (pt, &val) in points.iter().zip(values.iter()) {
        if pt.len() != dim {
            return Err(Error::DimensionMismatch {
                expected: dim,
                actual: pt.len(),
            });
        }

        if !val.is_finite() || !pt.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        flat.extend_from_slice(pt);
        centered_y.push(val - prior_mean);
    }

    let family = KernelFamily::from_kernel(&kernel);
    let variance = kernel.variance();
    let inv_l2 = precompute_inv_l2(&kernel, dim);

    let max_m = options.max_rank.min(n).max(1);
    let init_m = options.initial_rank.min(max_m).max(1);

    match options.sketch_kind {
        NystromSketchKind::Randomized => {
            // Bridge directly onto published `gemmstone-lowrank 0.5.0::NystromPcg` + `KernelLinOp`!
            let op = KernelLinOp::new(n, |i, j| {
                if i == j {
                    variance
                } else {
                    eval_kernel_pair(&flat, dim, family, variance, &inv_l2, i, j)
                }
            });

            let oversampling = if init_m + 10 <= n { 10 } else { 0 };
            let pcg_opts = NystromPcgOptions::new(init_m)
                .with_oversampling(oversampling)
                .with_adaptive_rank_doubling(options.adaptive_rank_doubling)
                .with_max_sketch_rank(max_m)
                .with_max_tail_ratio(options.rank_tol)
                .with_rtol(options.pcg_tol)
                .with_max_iterations(options.pcg_max_iters)
                .with_seed(options.seed);

            let pcg = NystromPcg::<f64>::fit_op(&op, noise_variance, pcg_opts, exec)
                .map_err(|_| Error::LinearAlgebra("gemmstone NystromPcg::fit_op failed"))?;

            let eigvals = pcg.eigenvalues().to_vec();
            let rank = eigvals.len();
            let u_view = pcg.eigenvectors();

            // Pack row-major U (n x rank) for single-pass L1-contiguous fused `apply_trans` prediction.
            let mut basis_u = vec![0.0_f64; n * rank];

            for i in 0..n {
                for j in 0..rank {
                    basis_u[i * rank + j] = u_view[(i, j)];
                }
            }

            let sketch_rank = pcg.sketch_rank();
            let rank_doublings = count_rank_doublings(init_m, sketch_rank);
            let max_eig = eigvals.first().copied().unwrap_or(0.0);
            let min_eig = eigvals.last().copied().unwrap_or(0.0);
            let tail_shift = pcg.tail_eigenvalue() + noise_variance;
            let inv_tail_scale = 1.0 / tail_shift.max(1e-30);

            let mut prec_diag_delta = Vec::with_capacity(rank);
            let mut inv_eig_plus_noise = Vec::with_capacity(rank);

            for &lam in &eigvals {
                let inv_l = 1.0 / (lam + noise_variance).max(1e-30);
                inv_eig_plus_noise.push(inv_l);
                prec_diag_delta.push(inv_l - inv_tail_scale);
            }

            let mut alpha = vec![0.0_f64; n];

            let (pcg_iterations, pcg_relative_residual) = match options.solve_mode {
                NystromSolveMode::Woodbury => {
                    let mut u_proj = vec![0.0_f64; rank.max(1)];
                    apply_nystrom_preconditioner_into(
                        NystromPrec {
                            n,
                            rank,
                            basis_u: &basis_u,
                            diag_delta: &inv_eig_plus_noise,
                            inv_tail_scale: 0.0,
                        },
                        &centered_y,
                        &mut alpha,
                        &mut u_proj,
                    );
                    (0, 0.0)
                }
                NystromSolveMode::Pcg => {
                    // Warm-start via gemmstone's Kahan-Parlett preconditioner, then solve via
                    // `NystromPcg::solve_op_with_scratch`!
                    let req = pcg.solve_scratch_req(&op, exec);
                    let mut buf = MemBuffer::new(req);
                    let stack = MemStack::new(&mut buf);

                    let rep = pcg
                        .solve_op_with_scratch(
                            &op,
                            VectorView::from_slice(&centered_y),
                            VectorViewMut::from_slice(&mut alpha),
                            exec,
                            stack,
                        )
                        .map_err(|_| Error::LinearAlgebra("gemmstone NystromPcg solve failed"))?;

                    (rep.iterations, rep.relative_residual)
                }
            };

            let report = NystromFitReport {
                sketch_rank,
                effective_rank: rank,
                rank_doublings,
                max_eigenvalue: max_eig,
                min_eigenvalue: min_eig,
                pcg_iterations,
                pcg_relative_residual,
            };

            Ok(NystromGp {
                dim,
                n,
                kernel,
                family,
                variance,
                inv_l2,
                noise_variance,
                prior_mean,
                points: flat,
                centered_y,
                alpha,
                rank,
                basis_u,
                eigvals,
                prec_diag_delta,
                inv_eig_plus_noise,
                inv_tail_scale,
                report,
                gemmstone_pcg: Some(pcg),
            })
        }
        NystromSketchKind::InducingLandmarks => {
            // Fast O(N m d + N m^2) landmark Nyström with incremental rank doubling.
            let landmark_order = select_farthest_landmarks(n, dim, &flat, max_m, options.seed);
            let mut k_nm_cols: Vec<Vec<f64>> = Vec::with_capacity(max_m);
            let mut cur_m = init_m;
            let mut rank_doublings = 0_usize;

            let (basis_u, eigvals, final_m) = loop {
                let start = k_nm_cols.len();

                for &lm_idx in &landmark_order[start..cur_m] {
                    let lm_pt = &flat[lm_idx * dim..(lm_idx + 1) * dim];
                    let mut col = vec![0.0_f64; n];

                    for i in 0..n {
                        let pi = &flat[i * dim..(i + 1) * dim];
                        col[i] = eval_kernel_fast(family, variance, &inv_l2, pi, lm_pt);
                    }

                    k_nm_cols.push(col);
                }

                let (u_mat, eigs) = build_nystrom_from_landmarks(
                    n,
                    &landmark_order[..cur_m],
                    &k_nm_cols,
                    noise_variance,
                )?;
                let built_m = cur_m;
                let trailing_eig = eigs.last().copied().unwrap_or(0.0);

                if !options.adaptive_rank_doubling
                    || built_m >= max_m
                    || trailing_eig <= options.rank_tol * noise_variance
                {
                    break (u_mat, eigs, built_m);
                }

                cur_m = (built_m * 2).min(max_m);
                rank_doublings += 1;
            };

            let rank = eigvals.len();
            let max_eig = eigvals.first().copied().unwrap_or(0.0);
            let min_eig = eigvals.last().copied().unwrap_or(0.0);
            let tail_shift = min_eig + noise_variance;
            let inv_tail_scale = 1.0 / tail_shift.max(1e-30);

            let mut prec_diag_delta = Vec::with_capacity(rank);
            let mut inv_eig_plus_noise = Vec::with_capacity(rank);

            for &lam in &eigvals {
                let inv_l = 1.0 / (lam + noise_variance).max(1e-30);
                inv_eig_plus_noise.push(inv_l);
                prec_diag_delta.push(inv_l - inv_tail_scale);
            }

            let mut alpha = vec![0.0_f64; n];

            let (pcg_iterations, pcg_relative_residual) = match options.solve_mode {
                NystromSolveMode::Woodbury => {
                    let mut u_proj = vec![0.0_f64; rank.max(1)];
                    apply_nystrom_preconditioner_into(
                        NystromPrec {
                            n,
                            rank,
                            basis_u: &basis_u,
                            diag_delta: &inv_eig_plus_noise,
                            inv_tail_scale: 0.0,
                        },
                        &centered_y,
                        &mut alpha,
                        &mut u_proj,
                    );
                    (0, 0.0)
                }
                NystromSolveMode::Pcg => {
                    let op = KernelLinOp::new(n, |i, j| {
                        if i == j {
                            variance
                        } else {
                            eval_kernel_pair(&flat, dim, family, variance, &inv_l2, i, j)
                        }
                    });
                    let mut ws = NystromPcgWorkspace::with_capacity(n, rank);
                    let mut empty_scratch = MemBuffer::new(StackReq::EMPTY);

                    let prec = NystromPrec {
                        n,
                        rank,
                        basis_u: &basis_u,
                        diag_delta: &prec_diag_delta,
                        inv_tail_scale,
                    };

                    apply_nystrom_preconditioner_into(
                        prec,
                        &centered_y,
                        &mut alpha,
                        &mut ws.u_proj,
                    );

                    run_pcg_fallback(
                        prec,
                        &centered_y,
                        &mut alpha,
                        options.pcg_tol,
                        options.pcg_max_iters,
                        &mut ws,
                        |p, out| {
                            apply_reg_kernel_op(
                                &op,
                                noise_variance,
                                p,
                                out,
                                exec,
                                &mut empty_scratch,
                            )
                        },
                    )
                }
            };

            let report = NystromFitReport {
                sketch_rank: final_m,
                effective_rank: rank,
                rank_doublings,
                max_eigenvalue: max_eig,
                min_eigenvalue: min_eig,
                pcg_iterations,
                pcg_relative_residual,
            };

            Ok(NystromGp {
                dim,
                n,
                kernel,
                family,
                variance,
                inv_l2,
                noise_variance,
                prior_mean,
                points: flat,
                centered_y,
                alpha,
                rank,
                basis_u,
                eigvals,
                prec_diag_delta,
                inv_eig_plus_noise,
                inv_tail_scale,
                report,
                gemmstone_pcg: None,
            })
        }
    }
}

#[inline]
fn count_rank_doublings(initial_rank: usize, final_rank: usize) -> usize {
    if final_rank <= initial_rank || initial_rank == 0 {
        return 0;
    }

    let mut cur = initial_rank;
    let mut steps = 0_usize;

    while cur < final_rank {
        cur = cur.saturating_mul(2);
        steps += 1;
    }

    steps
}

#[inline]
fn axpy_unrolled4(out: &mut [f64], a: &[f64], scale: f64) {
    let (o4, o_rem) = out.as_chunks_mut::<4>();
    let (a4, a_rem) = a.as_chunks::<4>();

    for (oc, ac) in o4.iter_mut().zip(a4) {
        oc[0] += ac[0] * scale;
        oc[1] += ac[1] * scale;
        oc[2] += ac[2] * scale;
        oc[3] += ac[3] * scale;
    }

    for (o, &x) in o_rem.iter_mut().zip(a_rem) {
        *o += x * scale;
    }
}

#[inline]
fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let (a4, a_rem) = a.as_chunks::<4>();
    let (b4, b_rem) = b.as_chunks::<4>();

    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    for (ac, bc) in a4.iter().zip(b4) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }

    let mut acc = (s0 + s1) + (s2 + s3);

    for (&x, &y) in a_rem.iter().zip(b_rem) {
        acc += x * y;
    }

    acc
}

#[derive(Clone, Copy)]
struct NystromPrec<'a> {
    n: usize,
    rank: usize,
    basis_u: &'a [f64],
    diag_delta: &'a [f64],
    inv_tail_scale: f64,
}

fn apply_nystrom_preconditioner_into(
    prec: NystromPrec<'_>,
    v: &[f64],
    z_out: &mut [f64],
    u_proj_scratch: &mut [f64],
) {
    let NystromPrec {
        n,
        rank,
        basis_u,
        diag_delta: prec_diag_delta,
        inv_tail_scale,
    } = prec;

    if rank == 0 {
        for i in 0..n {
            z_out[i] = v[i] * inv_tail_scale;
        }

        return;
    }

    let u_proj = &mut u_proj_scratch[..rank];
    u_proj.fill(0.0);

    for i in 0..n {
        let vi = v[i];
        let row = &basis_u[i * rank..(i + 1) * rank];
        axpy_unrolled4(u_proj, row, vi);
    }

    for j in 0..rank {
        u_proj[j] *= prec_diag_delta[j];
    }

    for i in 0..n {
        let row = &basis_u[i * rank..(i + 1) * rank];
        z_out[i] = inv_tail_scale * v[i] + dot_unrolled4(row, u_proj);
    }
}

fn apply_reg_kernel_op<F>(
    op: &KernelLinOp<f64, F>,
    noise_variance: f64,
    p: &[f64],
    out: &mut [f64],
    exec: Executor<'_>,
    scratch: &mut MemBuffer,
) where
    F: Fn(usize, usize) -> f64 + Sync,
{
    let stack = MemStack::new(scratch);
    let _ = op.apply(
        VectorView::from_slice(p),
        VectorViewMut::from_slice(out),
        Accum::Replace,
        1.0,
        exec,
        stack,
    );

    for (o, &pi) in out.iter_mut().zip(p.iter()) {
        *o += noise_variance * pi;
    }
}

fn run_pcg_fallback<A>(
    prec: NystromPrec<'_>,
    rhs: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iters: usize,
    ws: &mut NystromPcgWorkspace,
    mut apply_a: A,
) -> (usize, f64)
where
    A: FnMut(&[f64], &mut [f64]),
{
    let n = prec.n;
    let b_norm = dot_unrolled4(rhs, rhs).sqrt();

    if b_norm <= 1e-30 {
        x[..n].fill(0.0);
        return (0, 0.0);
    }

    apply_a(&x[..n], &mut ws.ap[..n]);

    for i in 0..n {
        ws.r[i] = rhs[i] - ws.ap[i];
    }

    let mut rel_res = dot_unrolled4(&ws.r[..n], &ws.r[..n]).sqrt() / b_norm;

    if rel_res <= tol {
        return (0, rel_res);
    }

    apply_nystrom_preconditioner_into(prec, &ws.r[..n], &mut ws.z[..n], &mut ws.u_proj);
    ws.p[..n].copy_from_slice(&ws.z[..n]);
    let mut rz = dot_unrolled4(&ws.r[..n], &ws.z[..n]);
    let mut iters = 0_usize;

    while iters < max_iters {
        if !rz.is_finite() || rz <= 1e-30 {
            break;
        }

        apply_a(&ws.p[..n], &mut ws.ap[..n]);
        let pap = dot_unrolled4(&ws.p[..n], &ws.ap[..n]);

        if !pap.is_finite() || pap <= 1e-30 {
            break;
        }

        let step = rz / pap;
        axpy_unrolled4(&mut x[..n], &ws.p[..n], step);
        axpy_unrolled4(&mut ws.r[..n], &ws.ap[..n], -step);
        iters += 1;

        rel_res = dot_unrolled4(&ws.r[..n], &ws.r[..n]).sqrt() / b_norm;

        if rel_res <= tol {
            break;
        }

        apply_nystrom_preconditioner_into(prec, &ws.r[..n], &mut ws.z[..n], &mut ws.u_proj);

        let rz_new = dot_unrolled4(&ws.r[..n], &ws.z[..n]);
        let beta = rz_new / rz;

        for i in 0..n {
            ws.p[i] = ws.z[i] + beta * ws.p[i];
        }

        rz = rz_new;
    }

    (iters, rel_res)
}

fn build_nystrom_from_landmarks(
    n: usize,
    landmarks: &[usize],
    k_nm_cols: &[Vec<f64>],
    noise_variance: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let m = landmarks.len();
    let mut k_mm = vec![0.0_f64; m * m];

    for i in 0..m {
        for j in 0..=i {
            let v = 0.5 * (k_nm_cols[j][landmarks[i]] + k_nm_cols[i][landmarks[j]]);
            k_mm[i * m + j] = v;
            k_mm[j * m + i] = v;
        }
    }

    let nu = 1e-12 * k_mm[0].abs().max(1.0);
    let mut chol = IncrementalCholesky::with_capacity(m);
    let mut b_work = k_mm.clone();
    let diag_scale = (0..m)
        .map(|i| k_mm[i * m + i].abs())
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let mut jitter = 1e-12 * diag_scale;
    let mut factored = false;

    for _ in 0..10 {
        for i in 0..m {
            b_work[i * m + i] = k_mm[i * m + i] + jitter;
        }

        if chol.factor_dense_in_place(m, &b_work).is_ok() {
            factored = true;
            break;
        }

        b_work.copy_from_slice(&k_mm);
        jitter *= 10.0;
    }

    if !factored {
        return Err(Error::LinearAlgebra(
            "Nyström landmark Gram matrix factorization failed",
        ));
    }

    let mut z_row_major = vec![0.0_f64; n * m];
    let mut row_rhs = vec![0.0_f64; m];

    for i in 0..n {
        for c in 0..m {
            row_rhs[c] = k_nm_cols[c][i];
        }

        chol.solve_lower(&row_rhs, &mut z_row_major[i * m..(i + 1) * m])?;
    }

    let mut gram = vec![0.0_f64; m * m];

    for i in 0..n {
        let zi = &z_row_major[i * m..(i + 1) * m];

        for a in 0..m {
            let za = zi[a];

            if za != 0.0 {
                let g_row = &mut gram[a * m..(a + 1) * m];
                axpy_unrolled4(&mut g_row[..=a], &zi[..=a], za);
            }
        }
    }

    for a in 0..m {
        for b in (a + 1)..m {
            gram[a * m + b] = gram[b * m + a];
        }
    }

    let (sigma_sq, v_mat) = symmetric_jacobi_eigen(&gram, m);
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| sigma_sq[b].total_cmp(&sigma_sq[a]));

    let cutoff = (1e-12 * sigma_sq[order[0]].max(noise_variance)).max(nu);
    let mut kept_indices = Vec::with_capacity(m);
    let mut eigvals = Vec::with_capacity(m);

    for &idx in &order {
        let s2 = sigma_sq[idx];

        if s2 > cutoff {
            let lam = (s2 - nu).max(0.0);

            if lam > 1e-14 * sigma_sq[order[0]].max(1.0) {
                kept_indices.push(idx);
                eigvals.push(lam);
            }
        }
    }

    let rank = kept_indices.len();

    if rank == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut v_scaled = vec![0.0_f64; m * rank];

    for (j, &orig) in kept_indices.iter().enumerate() {
        let inv_sigma = 1.0 / sigma_sq[orig].sqrt();

        for a in 0..m {
            v_scaled[a * rank + j] = v_mat[a * m + orig] * inv_sigma;
        }
    }

    let mut basis_u = vec![0.0_f64; n * rank];

    for i in 0..n {
        let zi = &z_row_major[i * m..(i + 1) * m];
        let ui = &mut basis_u[i * rank..(i + 1) * rank];

        for a in 0..m {
            let za = zi[a];

            if za != 0.0 {
                axpy_unrolled4(ui, &v_scaled[a * rank..(a + 1) * rank], za);
            }
        }
    }

    Ok((basis_u, eigvals))
}

fn symmetric_jacobi_eigen(a_in: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0_f64; m * m];

    for i in 0..m {
        v[i * m + i] = 1.0;
    }

    for _ in 0..60_usize {
        let mut max_off = 0.0_f64;

        for p in 0..m {
            for q in (p + 1)..m {
                max_off = max_off.max(a[p * m + q].abs());
            }
        }

        if max_off <= 1e-13 {
            break;
        }

        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];

                if apq.abs() <= 1e-15 * (a[p * m + p].abs() + a[q * m + q].abs()).max(1e-30) {
                    continue;
                }

                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;

                for k in 0..m {
                    if k == p || k == q {
                        continue;
                    }

                    let akp = a[k * m + p];
                    let akq = a[k * m + q];
                    let new_p = c * akp - s * akq;
                    let new_q = s * akp + c * akq;
                    a[k * m + p] = new_p;
                    a[p * m + k] = new_p;
                    a[k * m + q] = new_q;
                    a[q * m + k] = new_q;
                }

                for k in 0..m {
                    let vkp = v[k * m + p];
                    let vkq = v[k * m + q];
                    v[k * m + p] = c * vkp - s * vkq;
                    v[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    let mut eigs = Vec::with_capacity(m);

    for i in 0..m {
        eigs.push(a[i * m + i]);
    }

    (eigs, v)
}

fn select_farthest_landmarks(
    n: usize,
    dim: usize,
    flat: &[f64],
    count: usize,
    seed: u64,
) -> Vec<usize> {
    let mut selected = Vec::with_capacity(count);
    let mut min_dist2 = vec![f64::INFINITY; n];
    let mut rng = CounterRng::new(seed);
    let mut cur = (rng.next_u64() as usize) % n;

    for _ in 0..count {
        selected.push(cur);
        let pc = &flat[cur * dim..(cur + 1) * dim];
        let mut best_idx = 0_usize;
        let mut best_d2 = -1.0_f64;

        for i in 0..n {
            let pi = &flat[i * dim..(i + 1) * dim];
            let mut d2 = 0.0_f64;

            for a in 0..dim {
                let diff = pi[a] - pc[a];
                d2 += diff * diff;
            }

            if d2 < min_dist2[i] {
                min_dist2[i] = d2;
            }

            if min_dist2[i] > best_d2 {
                best_d2 = min_dist2[i];
                best_idx = i;
            }
        }

        cur = best_idx;
    }

    selected
}

fn project_orth_complement(
    n: usize,
    rank: usize,
    basis_u: &[f64],
    v: &mut [f64],
    u_proj: &mut [f64],
) {
    if rank == 0 {
        return;
    }

    u_proj[..rank].fill(0.0);

    for i in 0..n {
        let vi = v[i];
        axpy_unrolled4(&mut u_proj[..rank], &basis_u[i * rank..(i + 1) * rank], vi);
    }

    for i in 0..n {
        let row = &basis_u[i * rank..(i + 1) * rank];
        v[i] -= dot_unrolled4(row, &u_proj[..rank]);
    }
}

/// Deflated Stochastic Lanczos Quadrature (`SLQ`) on the orthogonal complement
/// $\mathrm{col}(U)^\perp$ of the Nyström eigenbasis $U$.
fn estimate_deflated_slq_log_det<A>(
    n: usize,
    rank: usize,
    basis_u: &[f64],
    noise_variance: f64,
    slq_opts: NystromSlqOptions,
    mut apply_a: A,
) -> f64
where
    A: FnMut(&[f64], &mut [f64]),
{
    let m_probes = slq_opts.num_probes;
    let m_steps = slq_opts
        .lanczos_steps
        .clamp(2, 32)
        .min(n.saturating_sub(rank).max(1));

    let mut rng = CounterRng::new(slq_opts.seed);
    let mut u_proj = vec![0.0_f64; rank.max(1)];
    let mut q_basis = vec![0.0_f64; m_steps * n];
    let mut w = vec![0.0_f64; n];
    let mut alphas = vec![0.0_f64; m_steps];
    let mut betas = vec![0.0_f64; m_steps];

    let mut est_sum = 0.0_f64;

    for _ in 0..m_probes {
        let q0 = &mut q_basis[..n];

        for slot in q0.iter_mut() {
            *slot = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        }

        project_orth_complement(n, rank, basis_u, q0, &mut u_proj);
        let q_norm_sq = dot_unrolled4(q0, q0);

        if q_norm_sq <= 1e-24 {
            continue;
        }

        let inv_norm = 1.0 / q_norm_sq.sqrt();

        for slot in q0.iter_mut() {
            *slot *= inv_norm;
        }

        let mut actual_steps = 0_usize;

        for t in 0..m_steps {
            let vt = &q_basis[t * n..(t + 1) * n];
            apply_a(vt, &mut w);
            project_orth_complement(n, rank, basis_u, &mut w, &mut u_proj);

            let alpha_t = dot_unrolled4(vt, &w);
            alphas[t] = alpha_t;
            actual_steps = t + 1;

            if t + 1 == m_steps {
                break;
            }

            // Full reorthogonalization (tiny m_steps <= 32) prevents Lanczos ghost eigenvalues!
            for s in 0..=t {
                let vs = &q_basis[s * n..(s + 1) * n];
                let h = dot_unrolled4(vs, &w);
                axpy_unrolled4(&mut w, vs, -h);
            }

            let beta_t = dot_unrolled4(&w, &w).sqrt();

            if !beta_t.is_finite() || beta_t <= 1e-12 {
                break;
            }

            betas[t] = beta_t;
            let inv_b = 1.0 / beta_t;
            let next_v = &mut q_basis[(t + 1) * n..(t + 2) * n];

            for i in 0..n {
                next_v[i] = w[i] * inv_b;
            }
        }

        // Eigendecompose the small symmetric tridiagonal matrix T (actual_steps × actual_steps).
        let mut t_mat = vec![0.0_f64; actual_steps * actual_steps];

        for t in 0..actual_steps {
            t_mat[t * actual_steps + t] = alphas[t];

            if t + 1 < actual_steps {
                t_mat[t * actual_steps + (t + 1)] = betas[t];
                t_mat[(t + 1) * actual_steps + t] = betas[t];
            }
        }

        let (eigs, vecs) = symmetric_jacobi_eigen(&t_mat, actual_steps);
        let mut quad = 0.0_f64;

        for l in 0..actual_steps {
            let weight = vecs[l];
            let lam = eigs[l].max(noise_variance).max(1e-30);
            quad += weight * weight * lam.ln();
        }

        est_sum += q_norm_sq * quad;
    }

    est_sum / (m_probes as f64)
}

fn unpack_nystrom_theta(
    theta: &[f64],
    family: KernelFamily,
    is_ard: bool,
    n_ls: usize,
    opt_noise: bool,
    fixed_noise: f64,
) -> (GpKernel, f64) {
    let var = theta[n_ls].exp();
    let noise = if opt_noise {
        theta[n_ls + 1].exp()
    } else {
        fixed_noise
    };

    let kernel = if is_ard {
        let ls: Vec<f64> = theta[..n_ls].iter().map(|&t| t.exp()).collect();

        match family {
            KernelFamily::SquaredExponential => GpKernel::ArdSquaredExponential {
                length_scales: ls,
                variance: var,
            },
            KernelFamily::Matern32 => GpKernel::ArdMatern32 {
                length_scales: ls,
                variance: var,
            },
            KernelFamily::Matern52 => GpKernel::ArdMatern52 {
                length_scales: ls,
                variance: var,
            },
        }
    } else {
        let ls = theta[0].exp();

        match family {
            KernelFamily::SquaredExponential => GpKernel::SquaredExponential {
                length_scale: ls,
                variance: var,
            },
            KernelFamily::Matern32 => GpKernel::Matern32 {
                length_scale: ls,
                variance: var,
            },
            KernelFamily::Matern52 => GpKernel::Matern52 {
                length_scale: ls,
                variance: var,
            },
        }
    };

    (kernel, noise)
}

#[inline]
fn eval_dk_dr2(family: KernelFamily, variance: f64, r2: f64) -> f64 {
    match family {
        KernelFamily::SquaredExponential => -0.5 * variance * (-0.5 * r2).exp(),
        KernelFamily::Matern32 => {
            let s = SQRT_3 * r2.sqrt();
            -1.5 * variance * (-s).exp()
        }
        KernelFamily::Matern52 => {
            let s = SQRT_5 * r2.sqrt();
            -(5.0 / 6.0) * variance * (1.0 + s) * (-s).exp()
        }
    }
}

struct NystromMleObjective<'a> {
    points: &'a [&'a [f64]],
    values: &'a [f64],
    dim: usize,
    family: KernelFamily,
    is_ard: bool,
    n_ls: usize,
    opt_noise: bool,
    fixed_noise: f64,
    inner_opts: NystromGpOptions,
    slq_opts: NystromSlqOptions,
    probes: &'a [f64],
    bounds: &'a Bounds,
}

impl Objective for NystromMleObjective<'_> {
    fn dim(&self) -> usize {
        self.n_ls + 1 + usize::from(self.opt_noise)
    }

    fn eval(&self, theta: &[f64]) -> Result<f64> {
        let (kernel, noise) = unpack_nystrom_theta(
            theta,
            self.family,
            self.is_ard,
            self.n_ls,
            self.opt_noise,
            self.fixed_noise,
        );
        let gp = NystromGp::fit(self.points, self.values, kernel, noise, self.inner_opts)?;
        let lml = gp.log_marginal_likelihood_slq(self.slq_opts)?;

        if !lml.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(-lml)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, theta: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let (kernel, noise) = unpack_nystrom_theta(
            theta,
            self.family,
            self.is_ard,
            self.n_ls,
            self.opt_noise,
            self.fixed_noise,
        );
        let gp = NystromGp::fit(self.points, self.values, kernel, noise, self.inner_opts)?;
        let lml = gp.log_marginal_likelihood_slq(self.slq_opts)?;

        if !lml.is_finite() {
            return Err(Error::NonFinite);
        }

        let n = gp.n;
        let d = self.dim;
        let r = gp.rank;
        let m_probes = self.slq_opts.num_probes;
        let inv_m = 1.0 / (m_probes as f64);

        // Build Hutch++ orthogonal probe vectors q_k = (I - U U^T) z_k and
        // preconditioned probes p_k = P^{-1} q_k = inv_tail_scale * q_k.
        let mut q_probes = vec![0.0_f64; m_probes * n];
        let mut u_proj = vec![0.0_f64; r.max(1)];

        for k in 0..m_probes {
            let dst = &mut q_probes[k * n..(k + 1) * n];
            dst.copy_from_slice(&self.probes[k * n..(k + 1) * n]);
            project_orth_complement(n, r, &gp.basis_u, dst, &mut u_proj);
        }

        // Accumulate d(NLL)/dtheta = 0.5 * (tr(A^{-1} dA/dtheta) - alpha^T (dA/dtheta) alpha)
        // using Hutch++ trace decomposition: exact on col(U) + deflated Rademacher probes on col(U)^perp!
        grad_out.fill(0.0);

        let inv_tail = gp.inv_tail_scale;
        let var = gp.variance;
        let inv_l2 = &gp.inv_l2;
        let flat = &gp.points;

        let mut g_var = 0.0_f64;
        let mut g_ls = vec![0.0_f64; self.n_ls];

        for i in 0..n {
            let pi = &flat[i * d..(i + 1) * d];
            let ai = gp.alpha[i];
            let ui = &gp.basis_u[i * r..(i + 1) * r];

            // Diagonal entry (i == j): dK_ii / d(log var) = var, dK_ii / d(log ls) = 0.
            let mut tr_ii = 0.0_f64;

            for m in 0..r {
                let uim = ui[m];
                tr_ii += uim * uim * gp.inv_eig_plus_noise[m];
            }

            let mut probe_ii = 0.0_f64;

            for k in 0..m_probes {
                let qki = q_probes[k * n + i];
                probe_ii += qki * qki;
            }

            tr_ii += inv_m * inv_tail * probe_ii;
            g_var += 0.5 * (tr_ii - ai * ai) * var;

            // Off-diagonal symmetric pairs (j < i), factor 2.0 cancels 0.5!
            for j in 0..i {
                let pj = &flat[j * d..(j + 1) * d];
                let mut r2 = 0.0_f64;

                for axis in 0..d {
                    let diff = pi[axis] - pj[axis];
                    r2 += diff * diff * inv_l2[axis];
                }

                let k_ij = eval_kernel_from_r2(self.family, var, r2);
                let dk_dr2 = eval_dk_dr2(self.family, var, r2);

                let uj = &gp.basis_u[j * r..(j + 1) * r];
                let mut tr_ij = 0.0_f64;

                for m in 0..r {
                    tr_ij += ui[m] * uj[m] * gp.inv_eig_plus_noise[m];
                }

                let mut probe_ij = 0.0_f64;

                for k in 0..m_probes {
                    probe_ij += q_probes[k * n + i] * q_probes[k * n + j];
                }

                tr_ij += inv_m * inv_tail * probe_ij;
                let w_ij = tr_ij - ai * gp.alpha[j];

                g_var += w_ij * k_ij;

                // dK_ij / d(log l_a) = -2 * (dk/dr2) * (diff_a^2 / l_a^2)
                let ls_coeff = -2.0 * w_ij * dk_dr2;

                if self.is_ard {
                    for axis in 0..d {
                        let diff = pi[axis] - pj[axis];
                        g_ls[axis] += ls_coeff * (diff * diff * inv_l2[axis]);
                    }
                } else {
                    g_ls[0] += ls_coeff * r2;
                }
            }
        }

        grad_out[..self.n_ls].copy_from_slice(&g_ls);
        grad_out[self.n_ls] = g_var;

        if self.opt_noise {
            let alpha_norm_sq = dot_unrolled4(&gp.alpha, &gp.alpha);
            let mut tr_inv_a = 0.0_f64;

            for &inv_l in &gp.inv_eig_plus_noise {
                tr_inv_a += inv_l;
            }

            let mut probe_norm_sq = 0.0_f64;

            for k in 0..m_probes {
                let qk = &q_probes[k * n..(k + 1) * n];
                probe_norm_sq += dot_unrolled4(qk, qk);
            }

            tr_inv_a += inv_m * inv_tail * probe_norm_sq;
            grad_out[self.n_ls + 1] = 0.5 * noise * (tr_inv_a - alpha_norm_sq);
        }

        Ok(-lml)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(self.bounds)
    }
}

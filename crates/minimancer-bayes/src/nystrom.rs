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
use broomstick_interpolation::{GpKernel, GpPrediction};
use gemmstone_core::{
    Accum, Executor, LANE_ALIGN, LinOp, MemBuffer, MemStack, StackReq, VectorView, VectorViewMut,
};
use gemmstone_lowrank::{KernelLinOp, NystromPcg, NystromPcgOptions};
use minimancer_core::{CounterRng, Error, Result};

use crate::cholesky_inc::IncrementalCholesky;
use crate::surrogate::{KernelFamily, eval_kernel_fast, eval_kernel_from_r2, precompute_inv_l2};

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

/// Reusable zero-allocation scratch workspace for warm [`NystromGp`] PCG solves
/// (backed by `gemmstone-core`'s [`MemBuffer`] / [`MemStack`]) and fused
/// `apply_trans` posterior predictions!
pub struct NystromPcgWorkspace {
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    u_proj: Vec<f64>,
    gemmstone_scratch: MemBuffer,
}

impl core::fmt::Debug for NystromPcgWorkspace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NystromPcgWorkspace")
            .field("vec_cap", &self.r.len())
            .field("rank_cap", &self.u_proj.len())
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
        let r_cap = max_rank.max(1);
        let req = gemmstone_pcg_scratch_req(max_points, r_cap);

        Self {
            r: vec![0.0_f64; max_points],
            z: vec![0.0_f64; max_points],
            p: vec![0.0_f64; max_points],
            ap: vec![0.0_f64; max_points],
            u_proj: vec![0.0_f64; r_cap],
            gemmstone_scratch: MemBuffer::new(req),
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

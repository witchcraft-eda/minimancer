//! Large-$N$ Randomized Nyström Preconditioned Conjugate Gradient Gaussian Process
//! ([`NystromGp`]) scaling smoothly past $N = 5{,}000\text{–}10{,}000$ without
//! $O(N^3)$ dense Cholesky blowup or $O(N^2)$ dense matrix storage.
//!
//! Features:
//! - **Incremental rank-doubling sketch retention** (Frangella–Tropp–Udell 2023):
//!   doubles sketch rank $m_0 \to 2 m_0 \to \dots \to m_{\max}$ until the trailing
//!   Nyström eigenvalue drops below `rank_tol * noise_variance`, retaining every
//!   already-computed column of $(\Omega, Y = K \Omega)$ so zero matvecs are wasted.
//! - **Fast $O(N m d + N m^2)$ inducing-landmark Nyström** option for millisecond
//!   fits on $N \ge 10{,}000$ datasets.
//! - **Fused `apply_trans` kernels**: row-major orthonormal eigenbasis $U \in \mathbb{R}^{N \times r}$
//!   fuses $k_*^\top \alpha$ and $U^\top k_*$ in a single streaming pass over training sites
//!   with zero $O(N)$ temporary vector allocations.
//! - **Zero-allocation PCG workspace** ([`NystromPcgWorkspace`]) enforcing `alloc_count == 0`
//!   across warm matrix-free Preconditioned Conjugate Gradient solves and posterior predictions.
//! - Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`, plus optional
//!   deterministic `cauldrun-scheduler` parallel kernel matvecs under `feature = "parallel"`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_interpolation::{GpKernel, GpPrediction};
use minimancer_core::{CounterRng, Error, Result};

use crate::cholesky_inc::IncrementalCholesky;
use crate::surrogate::{KernelFamily, eval_kernel_fast, eval_kernel_from_r2, precompute_inv_l2};

/// Sketch construction strategy for [`NystromGp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NystromSketchKind {
    /// Randomized Gaussian sketch $Y = K \Omega$ with incremental rank-doubling
    /// sketch retention (exact spectral capture without landmark bias).
    Randomized,
    /// Fast $O(N m d + N m^2)$ landmark Nyström selecting $m$ spread training sites
    /// via deterministic farthest-point / stratified seeding.
    InducingLandmarks,
}

/// Linear-system solve mode for computing dual weights $\boldsymbol{\alpha} = (K + \sigma_n^2 I)^{-1}(\mathbf{y} - \bar{y})$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NystromSolveMode {
    /// Exact matrix-free Preconditioned Conjugate Gradient on $(K + \sigma_n^2 I)\boldsymbol{\alpha} = \mathbf{y} - \bar{y}$
    /// accelerated by the Frangella–Tropp–Udell shifted Nyström Woodbury preconditioner.
    Pcg,
    /// Direct $O(N r)$ Nyström-Woodbury solve $(\hat{K} + \sigma_n^2 I)^{-1}(\mathbf{y} - \bar{y})$
    /// requiring zero $O(N^2)$ kernel matrix-vector products.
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
/// and fused `apply_trans` posterior predictions!
#[derive(Clone, Debug, Default)]
pub struct NystromPcgWorkspace {
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    u_proj: Vec<f64>,
}

impl NystromPcgWorkspace {
    /// Pre-allocate scratch for up to `max_points` training sites and up to
    /// `max_rank` retained Nyström basis columns.
    #[must_use]
    pub fn with_capacity(max_points: usize, max_rank: usize) -> Self {
        Self {
            r: vec![0.0_f64; max_points],
            z: vec![0.0_f64; max_points],
            p: vec![0.0_f64; max_points],
            ap: vec![0.0_f64; max_points],
            u_proj: vec![0.0_f64; max_rank.max(1)],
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
    }
}

/// Large-$N$ Randomized Nyström Preconditioned CG Gaussian Process surrogate.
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
    /// Precomputed tail inverse scaling `1.0 / (min_eig + noise)` for Frangella–Tropp–Udell PCG.
    inv_tail_scale: f64,
    /// Fit diagnostics.
    report: NystromFitReport,
}

impl NystromGp {
    /// Fit a [`NystromGp`] sequentially (`#![no_std]` compatible) using randomized
    /// rank-doubling sketching or inducing landmarks plus PCG or Woodbury solve.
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
        Self::fit_impl(points, values, kernel, noise_variance, options, None)
    }

    /// Fit a [`NystromGp`] in parallel across `cauldrun_scheduler::WorkScheduler`,
    /// parallelizing blocked kernel sketch products and matrix-free PCG matvecs
    /// deterministically across threads!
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
        Self::fit_impl(
            points,
            values,
            kernel,
            noise_variance,
            options,
            Some((scheduler, priority)),
        )
    }

    #[cfg(feature = "parallel")]
    fn fit_impl(
        points: &[&[f64]],
        values: &[f64],
        kernel: GpKernel,
        noise_variance: f64,
        options: NystromGpOptions,
        par: Option<(
            &cauldrun_scheduler::WorkScheduler,
            cauldrun_core::JobPriority,
        )>,
    ) -> Result<Self> {
        fit_core(points, values, kernel, noise_variance, options, par)
    }

    #[cfg(not(feature = "parallel"))]
    fn fit_impl(
        points: &[&[f64]],
        values: &[f64],
        kernel: GpKernel,
        noise_variance: f64,
        options: NystromGpOptions,
        _par: Option<()>,
    ) -> Result<Self> {
        fit_core(points, values, kernel, noise_variance, options, None)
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

    /// Borrow the retained descending Nyström eigenvalues $\hat{\lambda}_0 \ge \dots \ge \hat{\lambda}_{r-1} > 0$.
    #[inline]
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigvals
    }

    /// Apply the Frangella–Tropp–Udell Nyström Woodbury preconditioner
    /// $\mathbf{z} = P^{-1} \mathbf{v}$ in $O(N r)$ with **zero heap allocations**
    /// using fused `apply_trans` ($U^\top \mathbf{v}$) and $U$-reconstruction passes.
    pub fn apply_preconditioner_into(
        &self,
        v: &[f64],
        z_out: &mut [f64],
        u_proj_scratch: &mut [f64],
    ) {
        apply_nystrom_preconditioner_into(
            self.n,
            self.rank,
            &self.basis_u,
            &self.prec_diag_delta,
            self.inv_tail_scale,
            v,
            z_out,
            u_proj_scratch,
        );
    }

    /// Solve $(K + \sigma_n^2 I)\mathbf{x} = \mathbf{rhs}$ via preconditioned
    /// Conjugate Gradient reusing `ws` with **zero warm-loop heap allocations**,
    /// writing the solution into `x_out` and returning `(iterations, relative_residual)`.
    ///
    /// # Errors
    ///
    /// Rejects slice length mismatches.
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

        let kctx = KernelCtx {
            n: self.n,
            dim: self.dim,
            family: self.family,
            variance: self.variance,
            inv_l2: &self.inv_l2,
            noise_variance: self.noise_variance,
            flat: &self.points,
        };
        let (iters, rel_res) = run_pcg(
            self.n,
            self.rank,
            &self.basis_u,
            &self.prec_diag_delta,
            self.inv_tail_scale,
            rhs,
            x_out,
            tol,
            max_iters,
            ws,
            |p, out| apply_kernel_vec_serial(&kctx, p, out),
        );

        Ok((iters, rel_res))
    }

    /// Predict posterior mean & conservative PSD Nyström variance at `x` using
    /// a **single fused streaming pass** over all $N$ sites (`mean += k_i * alpha_i`
    /// and fused `apply_trans` `u_proj += k_i * U[i, :]`) with **zero heap allocations**!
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
}

#[cfg(feature = "parallel")]
type ParContext<'a> = Option<(
    &'a cauldrun_scheduler::WorkScheduler,
    cauldrun_core::JobPriority,
)>;
#[cfg(not(feature = "parallel"))]
type ParContext<'a> = Option<()>;

fn fit_core(
    points: &[&[f64]],
    values: &[f64],
    kernel: GpKernel,
    noise_variance: f64,
    options: NystromGpOptions,
    par: ParContext<'_>,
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
    let kctx = KernelCtx {
        n,
        dim,
        family,
        variance,
        inv_l2: &inv_l2,
        noise_variance,
        flat: &flat,
    };

    let max_m = options.max_rank.min(n).max(1);
    let mut cur_m = options.initial_rank.min(max_m).max(1);
    let mut rank_doublings = 0_usize;

    let (basis_u, eigvals, final_m) = match options.sketch_kind {
        NystromSketchKind::Randomized => {
            // Incremental rank-doubling randomized sketch retaining all previous (Omega, Y) columns!
            let mut rng = CounterRng::new(options.seed);
            let mut omega_cols: Vec<Vec<f64>> = Vec::with_capacity(max_m);
            let mut y_cols: Vec<Vec<f64>> = Vec::with_capacity(max_m);

            loop {
                let add_cols = cur_m.saturating_sub(omega_cols.len());

                if add_cols > 0 {
                    let mut delta_omega = vec![0.0_f64; n * add_cols];

                    for slot in &mut delta_omega {
                        *slot = rng.next_normal();
                    }

                    // Normalize each sketch column to O(1) variance.
                    let inv_sqrt_n = 1.0 / (n as f64).sqrt();

                    for slot in &mut delta_omega {
                        *slot *= inv_sqrt_n;
                    }

                    let delta_y = apply_kernel_block(&kctx, &delta_omega, add_cols, par);

                    // Retain columns cleanly for future rank doublings (zero wasted matvecs!).
                    for c in 0..add_cols {
                        let mut om_col = Vec::with_capacity(n);
                        let mut y_col = Vec::with_capacity(n);

                        for i in 0..n {
                            om_col.push(delta_omega[i * add_cols + c]);
                            y_col.push(delta_y[i * add_cols + c]);
                        }

                        omega_cols.push(om_col);
                        y_cols.push(y_col);
                    }
                }

                let (u_mat, eigs) =
                    build_nystrom_from_sketch(n, &omega_cols, &y_cols, noise_variance)?;
                let built_m = omega_cols.len();
                let trailing_eig = eigs.last().copied().unwrap_or(0.0);

                if !options.adaptive_rank_doubling
                    || built_m >= max_m
                    || trailing_eig <= options.rank_tol * noise_variance
                {
                    break (u_mat, eigs, built_m);
                }

                cur_m = (built_m * 2).min(max_m);
                rank_doublings += 1;
            }
        }
        NystromSketchKind::InducingLandmarks => {
            // Fast O(N m d + N m^2) inducing-landmark Nyström with incremental rank doubling!
            let landmark_order = select_farthest_landmarks(n, dim, &flat, max_m, options.seed);
            let mut k_nm_cols: Vec<Vec<f64>> = Vec::with_capacity(max_m);

            loop {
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
            }
        }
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
            // Projected Nyström solve: alpha = U * (Lambda + noise * I)^{-1} * (U^T y).
            // Omits the unprojected orthogonal residual (y_perp / noise), which would otherwise
            // amplify out-of-span kernel noise by 1 / noise when evaluated against exact k_*.
            let mut u_proj = vec![0.0_f64; rank.max(1)];

            apply_nystrom_preconditioner_into(
                n,
                rank,
                &basis_u,
                &inv_eig_plus_noise,
                0.0,
                &centered_y,
                &mut alpha,
                &mut u_proj,
            );

            (0, 0.0)
        }
        NystromSolveMode::Pcg => {
            let mut ws = NystromPcgWorkspace::with_capacity(n, rank);

            // Warm-start PCG with the O(N r) Woodbury solution!
            apply_nystrom_preconditioner_into(
                n,
                rank,
                &basis_u,
                &prec_diag_delta,
                inv_tail_scale,
                &centered_y,
                &mut alpha,
                &mut ws.u_proj,
            );

            #[cfg(feature = "parallel")]
            if let Some((sched, prio)) = par {
                run_pcg(
                    n,
                    rank,
                    &basis_u,
                    &prec_diag_delta,
                    inv_tail_scale,
                    &centered_y,
                    &mut alpha,
                    options.pcg_tol,
                    options.pcg_max_iters,
                    &mut ws,
                    |p, out| apply_kernel_vec_parallel(&kctx, p, out, sched, prio),
                )
            } else {
                run_pcg(
                    n,
                    rank,
                    &basis_u,
                    &prec_diag_delta,
                    inv_tail_scale,
                    &centered_y,
                    &mut alpha,
                    options.pcg_tol,
                    options.pcg_max_iters,
                    &mut ws,
                    |p, out| apply_kernel_vec_serial(&kctx, p, out),
                )
            }

            #[cfg(not(feature = "parallel"))]
            run_pcg(
                n,
                rank,
                &basis_u,
                &prec_diag_delta,
                inv_tail_scale,
                &centered_y,
                &mut alpha,
                options.pcg_tol,
                options.pcg_max_iters,
                &mut ws,
                |p, out| apply_kernel_vec_serial(&kctx, p, out),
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
    })
}

/// Fused 4-way unrolled AXPY `out[j] += a[j] * scale`.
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

/// Fused 4-way unrolled dot product.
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

/// Apply Nyström Woodbury preconditioner in $O(N r)$ with zero allocations:
/// `z = U * diag(prec_diag_delta) * (U^T v) + inv_tail_scale * v`.
#[allow(clippy::too_many_arguments)]
fn apply_nystrom_preconditioner_into(
    n: usize,
    rank: usize,
    basis_u: &[f64],
    prec_diag_delta: &[f64],
    inv_tail_scale: f64,
    v: &[f64],
    z_out: &mut [f64],
    u_proj_scratch: &mut [f64],
) {
    if rank == 0 {
        for i in 0..n {
            z_out[i] = v[i] * inv_tail_scale;
        }

        return;
    }

    let u_proj = &mut u_proj_scratch[..rank];
    u_proj.fill(0.0);

    // 1. Fused apply_trans: u_proj = U^T v (contiguous row-major U traversal!).
    for i in 0..n {
        let vi = v[i];
        let row = &basis_u[i * rank..(i + 1) * rank];
        axpy_unrolled4(u_proj, row, vi);
    }

    // 2. Diagonal scaling in r-space.
    for j in 0..rank {
        u_proj[j] *= prec_diag_delta[j];
    }

    // 3. Reconstruct z = inv_tail_scale * v + U * u_proj.
    for i in 0..n {
        let row = &basis_u[i * rank..(i + 1) * rank];
        z_out[i] = inv_tail_scale * v[i] + dot_unrolled4(row, u_proj);
    }
}

struct KernelCtx<'a> {
    n: usize,
    dim: usize,
    family: KernelFamily,
    variance: f64,
    inv_l2: &'a [f64],
    noise_variance: f64,
    flat: &'a [f64],
}

/// Compute `Y = K * Omega` (`n * m`, row-major) without materializing `K`.
fn apply_kernel_block(
    ctx: &KernelCtx<'_>,
    omega: &[f64],
    m: usize,
    par: ParContext<'_>,
) -> Vec<f64> {
    let n = ctx.n;
    let dim = ctx.dim;

    #[cfg(feature = "parallel")]
    if let Some((sched, prio)) = par {
        let tile = 64_usize;
        let n_tiles = n.div_ceil(tile);
        let tile_blocks = sched.par_map_indexed(n_tiles, prio, |t_idx, _| {
            let i0 = t_idx * tile;
            let i1 = (i0 + tile).min(n);
            let mut local = vec![0.0_f64; (i1 - i0) * m];

            for i in i0..i1 {
                let pi = &ctx.flat[i * dim..(i + 1) * dim];
                let out_i = &mut local[(i - i0) * m..(i - i0 + 1) * m];

                for j in 0..n {
                    let pj = &ctx.flat[j * dim..(j + 1) * dim];
                    let k = if i == j {
                        ctx.variance
                    } else {
                        eval_kernel_fast(ctx.family, ctx.variance, ctx.inv_l2, pi, pj)
                    };
                    let om_j = &omega[j * m..(j + 1) * m];
                    axpy_unrolled4(out_i, om_j, k);
                }
            }

            local
        });

        let mut y = Vec::with_capacity(n * m);

        for blk in tile_blocks {
            y.extend_from_slice(&blk);
        }

        return y;
    }

    #[cfg(not(feature = "parallel"))]
    let _ = par;

    let mut y = vec![0.0_f64; n * m];

    for i in 0..n {
        let pi = &ctx.flat[i * dim..(i + 1) * dim];
        let om_i = &omega[i * m..(i + 1) * m];
        axpy_unrolled4(&mut y[i * m..(i + 1) * m], om_i, ctx.variance);

        for j in (i + 1)..n {
            let pj = &ctx.flat[j * dim..(j + 1) * dim];
            let k = eval_kernel_fast(ctx.family, ctx.variance, ctx.inv_l2, pi, pj);
            let (left, right) = y.split_at_mut(j * m);
            let om_j = &omega[j * m..(j + 1) * m];
            axpy_unrolled4(&mut left[i * m..(i + 1) * m], om_j, k);
            axpy_unrolled4(&mut right[0..m], om_i, k);
        }
    }

    y
}

/// Matrix-free symmetric kernel matvec `out = (K + noise * I) * p` (zero allocations).
fn apply_kernel_vec_serial(ctx: &KernelCtx<'_>, p: &[f64], out: &mut [f64]) {
    let n = ctx.n;
    let dim = ctx.dim;
    let diag = ctx.variance + ctx.noise_variance;

    for i in 0..n {
        out[i] = diag * p[i];
    }

    for i in 0..n {
        let pi = &ctx.flat[i * dim..(i + 1) * dim];
        let p_i = p[i];
        let mut acc_i = 0.0_f64;

        for j in (i + 1)..n {
            let pj = &ctx.flat[j * dim..(j + 1) * dim];
            let mut r2 = 0.0_f64;

            for axis in 0..dim {
                let diff = pi[axis] - pj[axis];
                r2 += diff * diff * ctx.inv_l2[axis];
            }

            let k = eval_kernel_from_r2(ctx.family, ctx.variance, r2);
            acc_i += k * p[j];
            out[j] += k * p_i;
        }

        out[i] += acc_i;
    }
}

#[cfg(feature = "parallel")]
fn apply_kernel_vec_parallel(
    ctx: &KernelCtx<'_>,
    p: &[f64],
    out: &mut [f64],
    sched: &cauldrun_scheduler::WorkScheduler,
    prio: cauldrun_core::JobPriority,
) {
    let n = ctx.n;
    let dim = ctx.dim;
    let diag = ctx.variance + ctx.noise_variance;
    let tile = 64_usize;
    let n_tiles = n.div_ceil(tile);

    let blocks = sched.par_map_indexed(n_tiles, prio, |t_idx, _| {
        let i0 = t_idx * tile;
        let i1 = (i0 + tile).min(n);
        let mut local = Vec::with_capacity(i1 - i0);

        for i in i0..i1 {
            let pi = &ctx.flat[i * dim..(i + 1) * dim];
            let mut acc = diag * p[i];

            for j in 0..n {
                if i == j {
                    continue;
                }

                let pj = &ctx.flat[j * dim..(j + 1) * dim];
                let mut r2 = 0.0_f64;

                for axis in 0..dim {
                    let diff = pi[axis] - pj[axis];
                    r2 += diff * diff * ctx.inv_l2[axis];
                }

                acc += eval_kernel_from_r2(ctx.family, ctx.variance, r2) * p[j];
            }

            local.push(acc);
        }

        local
    });

    let mut pos = 0_usize;

    for blk in blocks {
        let len = blk.len();
        out[pos..pos + len].copy_from_slice(&blk);
        pos += len;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pcg<A>(
    n: usize,
    rank: usize,
    basis_u: &[f64],
    prec_diag_delta: &[f64],
    inv_tail_scale: f64,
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

    apply_nystrom_preconditioner_into(
        n,
        rank,
        basis_u,
        prec_diag_delta,
        inv_tail_scale,
        &ws.r[..n],
        &mut ws.z[..n],
        &mut ws.u_proj,
    );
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

        apply_nystrom_preconditioner_into(
            n,
            rank,
            basis_u,
            prec_diag_delta,
            inv_tail_scale,
            &ws.r[..n],
            &mut ws.z[..n],
            &mut ws.u_proj,
        );

        let rz_new = dot_unrolled4(&ws.r[..n], &ws.z[..n]);
        let beta = rz_new / rz;

        for i in 0..n {
            ws.p[i] = ws.z[i] + beta * ws.p[i];
        }

        rz = rz_new;
    }

    (iters, rel_res)
}

/// Stabilized randomized Nyström factorization (Tropp et al. / Frangella et al. Alg. 2.1):
/// given retained sketch columns `(omega_cols, y_cols)`, returns `(U_row_major, eigvals)`.
fn build_nystrom_from_sketch(
    n: usize,
    omega_cols: &[Vec<f64>],
    y_cols: &[Vec<f64>],
    noise_variance: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let m = omega_cols.len();

    // Compute Frobenius norm of Y for stabilizing shift nu = sqrt(n) * eps * ||Y||_F.
    let mut y_frob_sq = 0.0_f64;

    for col in y_cols {
        y_frob_sq += dot_unrolled4(col, col);
    }

    let nu = (n as f64).sqrt() * f64::EPSILON * y_frob_sq.sqrt().max(1.0);

    // Build shifted Y_nu (column-major) and small m x m symmetric Gram B = Omega^T Y_nu.
    let mut y_nu: Vec<Vec<f64>> = Vec::with_capacity(m);

    for c in 0..m {
        let mut col = Vec::with_capacity(n);

        for i in 0..n {
            col.push(y_cols[c][i] + nu * omega_cols[c][i]);
        }

        y_nu.push(col);
    }

    let mut b_mat = vec![0.0_f64; m * m];

    for i in 0..m {
        for j in 0..=i {
            let v = 0.5
                * (dot_unrolled4(&omega_cols[i], &y_nu[j])
                    + dot_unrolled4(&omega_cols[j], &y_nu[i]));
            b_mat[i * m + j] = v;
            b_mat[j * m + i] = v;
        }
    }

    factor_z_into_eigenbasis(n, m, &y_nu, &b_mat, nu, noise_variance)
}

/// Inducing-landmark Nyström factorization from retained columns `K_{NM}`:
/// builds orthonormal eigenbasis `(U_row_major, eigvals)` of $K_{NM} K_{MM}^{-1} K_{MN}$.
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
    factor_z_into_eigenbasis(n, m, k_nm_cols, &k_mm, nu, noise_variance)
}

/// Common core: Cholesky-factor `B = C C^T`, solve `Z = Y_nu C^{-T}`, eigendecompose
/// `Z^T Z = V Sigma^2 V^T` via cyclic Jacobi, and form row-major orthonormal `U = Z V Sigma^{-1}`.
fn factor_z_into_eigenbasis(
    n: usize,
    m: usize,
    y_cols: &[Vec<f64>],
    b_mat: &[f64],
    nu: f64,
    noise_variance: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut chol = IncrementalCholesky::with_capacity(m);
    let mut b_work = b_mat.to_vec();
    let diag_scale = (0..m)
        .map(|i| b_mat[i * m + i].abs())
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let mut jitter = 1e-12 * diag_scale;
    let mut factored = false;

    for _ in 0..10 {
        for i in 0..m {
            b_work[i * m + i] = b_mat[i * m + i] + jitter;
        }

        if chol.factor_dense_in_place(m, &b_work).is_ok() {
            factored = true;
            break;
        }

        b_work.copy_from_slice(b_mat);
        jitter *= 10.0;
    }

    if !factored {
        return Err(Error::LinearAlgebra(
            "Nyström Gram matrix factorization failed",
        ));
    }

    // Solve Z = Y * C^{-T}: each row i of Z satisfies C * z_i = y_i.
    let mut z_row_major = vec![0.0_f64; n * m];
    let mut row_rhs = vec![0.0_f64; m];

    for i in 0..n {
        for c in 0..m {
            row_rhs[c] = y_cols[c][i];
        }

        chol.solve_lower(&row_rhs, &mut z_row_major[i * m..(i + 1) * m])?;
    }

    // Form small m x m symmetric Gram matrix G = Z^T Z.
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

    // Sort eigenvalues descending and retain strictly positive spectrum.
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

    // Pre-scale V_scaled[col_in_z, j] = V[col_in_z, kept[j]] / sigma[kept[j]].
    let mut v_scaled = vec![0.0_f64; m * rank];

    for (j, &orig) in kept_indices.iter().enumerate() {
        let inv_sigma = 1.0 / sigma_sq[orig].sqrt();

        for a in 0..m {
            v_scaled[a * rank + j] = v_mat[a * m + orig] * inv_sigma;
        }
    }

    // Form row-major U = Z * V_scaled (n x rank).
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

/// Classic cyclic Jacobi eigendecomposition for a small symmetric `m x m` matrix
/// returning `(eigenvalues, eigenvectors_row_major)` (`V^T V = I`, `A V = V diag(eig)`).
fn symmetric_jacobi_eigen(a_in: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0_f64; m * m];

    for i in 0..m {
        v[i * m + i] = 1.0;
    }

    let max_sweeps = 60_usize;

    for _ in 0..max_sweeps {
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

/// Deterministic farthest-point landmark ordering of length `count` (`count <= n`)
/// in $O(n \cdot \text{count} \cdot d)$ time with zero randomness drift.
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

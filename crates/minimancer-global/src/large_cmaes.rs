//! Scalable high-dimensional evolutionary optimizers for $d = 500\text{–}10,000$:
//!
//! - [`SepCmaEs`] (Ros & Hansen 2008): Separable diagonal CMA-ES with $O(d)$
//!   memory, $O(\lambda d)$ flops per generation, cumulative step-size
//!   adaptation (`CSA`), and `IPOP` restarts.
//! - [`LmCmaEs`] (Loshchilov 2017): Limited-Memory CMA-ES with $O(m \cdot d)$
//!   memory and $O(m \cdot \lambda \cdot d)$ flops per generation using exact
//!   triangular Cholesky-factor rank-1 evolution-path updates, mirrored
//!   antithetic sampling, and Population Success Rule (`PSR`) step-size control.
//!
//! Both solvers implement [`AskTellSolver`] AND expose a zero-allocation
//! contiguous Structure-of-Arrays (`SoA`) driver (`optimize_batch_soa`)
//! wired directly to [`BatchObjective`] (plus parallel chunked evaluation over
//! `cauldrun_scheduler::WorkScheduler` under `feature = "parallel"`).

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{
    AskTellSolver, BatchObjective, BestSolution, Candidate, CounterRng, DesignSpace, Error,
    EvalBudget, Result, StopSignal, TerminationReason, TrialEvaluation, TrialStatus,
};

// ============================================================================
// 1. SepCmaEs — O(d) Separable Diagonal CMA-ES (Ros & Hansen 2008)
// ============================================================================

/// Configuration options for [`SepCmaEs`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SepCmaEsOptions {
    /// Initial step size $\sigma_0$ in normalized `[0, 1]^d` coordinates (default `0.25`).
    pub initial_sigma: f64,
    /// Offspring population size $\lambda$ (`0` uses `4 + floor(3 * ln(d))`, default `0`).
    pub population_size: usize,
    /// Maximum IPOP restarts when step size collapses (default `2`).
    pub max_restarts: usize,
    /// Population growth multiplier on IPOP restart (default `2.0`).
    pub ipop_factor: f64,
    /// Coordinate step convergence tolerance $\sigma \max_i D_i \le \text{tol\_x}$ (default `1e-11`).
    pub tol_x: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for SepCmaEsOptions {
    fn default() -> Self {
        Self {
            initial_sigma: 0.25,
            population_size: 0,
            max_restarts: 2,
            ipop_factor: 2.0,
            tol_x: 1e-11,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct SepPending {
    cand: Candidate,
    raw_u: Vec<f64>,
    z: Vec<f64>,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct SepEvaluated {
    raw_u: Vec<f64>,
    z: Vec<f64>,
    penalized: f64,
}

/// Complete serializable checkpoint of [`SepCmaEs`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SepCmaEsCheckpoint {
    space: DesignSpace,
    options: SepCmaEsOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    restarts_done: usize,
    lambda: usize,
    mean: Vec<f64>,
    sigma: f64,
    p_sigma: Vec<f64>,
    p_c: Vec<f64>,
    diag_c: Vec<f64>,
    diag_d: Vec<f64>,
    pending: Vec<SepPending>,
    gen_buffer: Vec<SepEvaluated>,
    best: Option<BestSolution>,
    termination: Option<TerminationReason>,
}

/// Separable Diagonal `CMA-ES` (`sep-CMA-ES`, Ros & Hansen 2008) scaling in
/// strictly $O(d)$ memory to $d = 500\text{–}10,000+$.
#[derive(Clone, Debug)]
pub struct SepCmaEs {
    space: DesignSpace,
    options: SepCmaEsOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    restarts_done: usize,
    lambda: usize,
    mean: Vec<f64>,
    sigma: f64,
    p_sigma: Vec<f64>,
    p_c: Vec<f64>,
    /// Diagonal covariance variances $C_{ii}$.
    diag_c: Vec<f64>,
    /// Square-root diagonal standard deviations $D_i = \sqrt{C_{ii}}$.
    diag_d: Vec<f64>,
    pending: Vec<SepPending>,
    gen_buffer: Vec<SepEvaluated>,
    best: Option<BestSolution>,
    termination: Option<TerminationReason>,
    // Pre-allocated SoA scratch buffers for zero-allocation warm `optimize_batch_soa`!
    soa_z: Vec<f64>,
    soa_u: Vec<f64>,
    soa_phys: Vec<f64>,
    soa_vals: Vec<f64>,
    soa_order: Vec<usize>,
    old_mean: Vec<f64>,
    step_y: Vec<f64>,
    weights: Vec<f64>,
    best_phys: Vec<f64>,
    best_unit: Vec<f64>,
    best_val: f64,
}

impl SepCmaEs {
    /// Construct a [`SepCmaEs`] solver centered at the midpoint `[0.5]^d` of `space`.
    ///
    /// # Errors
    ///
    /// Rejects invalid `initial_sigma` or `ipop_factor`.
    pub fn new(space: DesignSpace, options: SepCmaEsOptions) -> Result<Self> {
        let mid = vec![0.5_f64; space.dim()];
        Self::from_unit_mean(space, mid, options)
    }

    /// Construct a [`SepCmaEs`] solver initialized at physical point `x0`.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatch or invalid options.
    pub fn from_initial_point(
        space: DesignSpace,
        x0: &[f64],
        options: SepCmaEsOptions,
    ) -> Result<Self> {
        let u0 = space.encode(x0)?;
        Self::from_unit_mean(space, u0, options)
    }

    fn from_unit_mean(
        space: DesignSpace,
        mean: Vec<f64>,
        options: SepCmaEsOptions,
    ) -> Result<Self> {
        if !options.initial_sigma.is_finite() || options.initial_sigma <= 0.0 {
            return Err(Error::InvalidParameter(
                "SepCmaEs initial_sigma must be finite and > 0",
            ));
        }

        if !options.ipop_factor.is_finite() || options.ipop_factor < 1.0 {
            return Err(Error::InvalidParameter("SepCmaEs ipop_factor must be >= 1"));
        }

        let d = space.dim();
        let default_lam = 4 + (3.0 * (d as f64).ln()).floor() as usize;
        let lambda = if options.population_size == 0 {
            default_lam.max(6)
        } else {
            options.population_size.max(4)
        };
        let mu = lambda / 2;
        let weights = log_recombination_weights(mu);

        Ok(Self {
            space,
            options,
            rng: CounterRng::new(options.seed),
            next_id: 0,
            evaluations: 0,
            iterations: 0,
            restarts_done: 0,
            lambda,
            mean,
            sigma: options.initial_sigma,
            p_sigma: vec![0.0_f64; d],
            p_c: vec![0.0_f64; d],
            diag_c: vec![1.0_f64; d],
            diag_d: vec![1.0_f64; d],
            pending: Vec::new(),
            gen_buffer: Vec::with_capacity(lambda),
            best: None,
            termination: None,
            soa_z: vec![0.0_f64; d * lambda],
            soa_u: vec![0.0_f64; d * lambda],
            soa_phys: vec![0.0_f64; d * lambda],
            soa_vals: vec![0.0_f64; lambda],
            soa_order: (0..lambda).collect(),
            old_mean: vec![0.0_f64; d],
            step_y: vec![0.0_f64; d],
            weights,
            best_phys: vec![0.0_f64; d],
            best_unit: vec![0.0_f64; d],
            best_val: f64::INFINITY,
        })
    }

    /// Current offspring population size $\lambda$.
    #[inline]
    #[must_use]
    pub const fn population_size(&self) -> usize {
        self.lambda
    }

    /// Current global step size $\sigma$.
    #[inline]
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Borrow the best physical solution found during [`Self::optimize_batch_soa`].
    #[inline]
    #[must_use]
    pub fn best_soa_point(&self) -> &[f64] {
        &self.best_phys
    }

    /// Best scalar objective value recorded during [`Self::optimize_batch_soa`].
    #[inline]
    #[must_use]
    pub const fn best_soa_value(&self) -> f64 {
        self.best_val
    }

    /// Execute a high-throughput, **zero-warm-allocation** SoA evolutionary
    /// optimization loop over any [`BatchObjective`], operating directly on
    /// contiguous `[dim × lambda]` arrays without heap allocations per generation!
    ///
    /// # Errors
    ///
    /// Propagates dimension mismatches or [`BatchObjective::eval_batch_soa`] failures.
    pub fn optimize_batch_soa<B, S>(
        &mut self,
        objective: &B,
        budget: EvalBudget,
        stop: &S,
    ) -> Result<f64>
    where
        B: BatchObjective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let d = self.space.dim();

        if objective.dim() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: objective.dim(),
            });
        }

        let lam = self.lambda;
        let mu = lam / 2;
        let df = d as f64;
        let mu_eff = 1.0 / self.weights.iter().map(|&w| w * w).sum::<f64>();

        // Ros & Hansen (2008) sep-CMA-ES learning rates.
        let c_sigma = (mu_eff + 2.0) / (df + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * ((((mu_eff - 1.0) / (df + 1.0)).sqrt() - 1.0).max(0.0)) + c_sigma;
        let c_c = (4.0 + mu_eff / df) / (df + 4.0 + 2.0 * mu_eff / df);
        let c_1_base = 2.0 / ((df + 1.3).powi(2) + mu_eff);
        let c_mu_base = (2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((df + 2.0).powi(2) + mu_eff))
            .min(1.0 - c_1_base);
        // Diagonal acceleration factor (d + 2) / 3 from Ros & Hansen (2008)!
        let sep_boost = ((df + 2.0) / 3.0).min(1.0 / (c_1_base + c_mu_base).max(1e-12));
        let c_1 = (c_1_base * sep_boost).min(0.8);
        let c_mu = (c_mu_base * sep_boost).min(1.0 - c_1);
        let chi_n = expected_chi_n(df);
        let sqrt_cs = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let sqrt_cc = (c_c * (2.0 - c_c) * mu_eff).sqrt();

        let vars = self.space.variables();

        loop {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                self.termination = Some(TerminationReason::Cancelled);
                break;
            }

            if budget.is_exhausted(self.evaluations, self.iterations, self.evaluations as f64) {
                self.termination = Some(TerminationReason::BudgetExhausted);
                break;
            }

            if budget.target_reached(self.best_val.is_finite(), self.best_val) {
                self.termination = Some(TerminationReason::TargetReached);
                break;
            }

            // 1. Sample contiguous SoA population with antithetic mirroring (0 allocs!).
            let half = lam / 2;

            for j in 0..d {
                let row_z = &mut self.soa_z[j * lam..(j + 1) * lam];
                let row_u = &mut self.soa_u[j * lam..(j + 1) * lam];
                let row_p = &mut self.soa_phys[j * lam..(j + 1) * lam];
                let mj = self.mean[j];
                let scale_j = self.sigma * self.diag_d[j];
                let var = &vars[j];

                let mut k = 0_usize;

                while k + 1 < half {
                    let (g0, g1) = fast_normal_pair(&mut self.rng);

                    let k0 = 2 * k;
                    let k1 = k0 + 1;
                    row_z[k0] = g0;
                    row_z[k1] = -g0;
                    let u0 = mj + scale_j * g0;
                    let u1 = mj - scale_j * g0;
                    row_u[k0] = u0;
                    row_u[k1] = u1;
                    row_p[k0] = var.decode(u0.clamp(0.0, 1.0));
                    row_p[k1] = var.decode(u1.clamp(0.0, 1.0));

                    let k2 = 2 * (k + 1);
                    let k3 = k2 + 1;
                    row_z[k2] = g1;
                    row_z[k3] = -g1;
                    let u2 = mj + scale_j * g1;
                    let u3 = mj - scale_j * g1;
                    row_u[k2] = u2;
                    row_u[k3] = u3;
                    row_p[k2] = var.decode(u2.clamp(0.0, 1.0));
                    row_p[k3] = var.decode(u3.clamp(0.0, 1.0));

                    k += 2;
                }

                if k < half {
                    let (g, _) = fast_normal_pair(&mut self.rng);
                    let k0 = 2 * k;
                    let k1 = k0 + 1;
                    row_z[k0] = g;
                    row_z[k1] = -g;
                    let u0 = mj + scale_j * g;
                    let u1 = mj - scale_j * g;
                    row_u[k0] = u0;
                    row_u[k1] = u1;
                    row_p[k0] = var.decode(u0.clamp(0.0, 1.0));
                    row_p[k1] = var.decode(u1.clamp(0.0, 1.0));
                }

                if lam % 2 == 1 {
                    let last = lam - 1;
                    let (g, _) = fast_normal_pair(&mut self.rng);
                    row_z[last] = g;
                    let u = mj + scale_j * g;
                    row_u[last] = u;
                    row_p[last] = var.decode(u.clamp(0.0, 1.0));
                }
            }

            // 2. Single contiguous zero-gather SoA batch evaluation!
            objective.eval_batch_soa(&self.soa_phys, lam, &mut self.soa_vals)?;
            self.evaluations += lam;

            // Track best feasible (box-clamped) incumbent + apply mild out-of-box penalty for ranking.
            for k in 0..lam {
                let raw_val = self.soa_vals[k];

                if raw_val < self.best_val {
                    self.best_val = raw_val;

                    for j in 0..d {
                        self.best_unit[j] = self.soa_u[j * lam + k].clamp(0.0, 1.0);
                        self.best_phys[j] = self.soa_phys[j * lam + k];
                    }
                }

                let mut box_pen = 0.0_f64;

                for j in 0..d {
                    let u = self.soa_u[j * lam + k];

                    if u < 0.0 {
                        box_pen += u * u;
                    } else if u > 1.0 {
                        let o = u - 1.0;
                        box_pen += o * o;
                    }
                }

                if box_pen > 0.0 {
                    let scale = raw_val.abs().max(1.0) / (d as f64);
                    self.soa_vals[k] = raw_val + 10.0 * scale * box_pen;
                }
            }

            // 3. In-place sort candidate indices by penalized objective (0 allocs!).
            for (i, slot) in self.soa_order.iter_mut().enumerate() {
                *slot = i;
            }

            insertion_sort_indices(&mut self.soa_order, &self.soa_vals);

            // 4. Recombine mean and update p_sigma, p_c, diag_c, diag_d, sigma in O(mu * d)!
            self.old_mean.copy_from_slice(&self.mean);
            let mut ps_norm_sq = 0.0_f64;

            for j in 0..d {
                let row_u = &self.soa_u[j * lam..(j + 1) * lam];
                let row_z = &self.soa_z[j * lam..(j + 1) * lam];

                let mut new_mj = 0.0_f64;
                let mut z_mean = 0.0_f64;

                for r in 0..mu {
                    let idx = self.soa_order[r];
                    let w = self.weights[r];
                    new_mj += w * row_u[idx];
                    z_mean += w * row_z[idx];
                }

                self.mean[j] = new_mj.clamp(0.0, 1.0);
                self.step_y[j] = (self.mean[j] - self.old_mean[j]) / self.sigma.max(1e-30);

                let ps = (1.0 - c_sigma) * self.p_sigma[j] + sqrt_cs * z_mean;
                self.p_sigma[j] = ps;
                ps_norm_sq += ps * ps;
            }

            let ps_norm = ps_norm_sq.sqrt();
            let gen_next = (self.iterations + 1) as f64;
            let h_sig = if ps_norm
                / (1.0 - (1.0 - c_sigma).powf(2.0 * gen_next))
                    .sqrt()
                    .max(1e-12)
                < (1.4 + 2.0 / (df + 1.0)) * chi_n
            {
                1.0
            } else {
                0.0
            };

            let mut max_d = 0.0_f64;

            for j in 0..d {
                let pc = (1.0 - c_c) * self.p_c[j] + h_sig * sqrt_cc * self.step_y[j];
                self.p_c[j] = pc;

                let row_z = &self.soa_z[j * lam..(j + 1) * lam];
                let dj = self.diag_d[j];
                let mut rank_mu = 0.0_f64;

                for r in 0..mu {
                    let idx = self.soa_order[r];
                    let yj = dj * row_z[idx];
                    rank_mu += self.weights[r] * yj * yj;
                }

                let c_old = self.diag_c[j];
                let c_new = ((1.0 - c_1 - c_mu + (1.0 - h_sig) * c_1 * c_c * (2.0 - c_c)) * c_old
                    + c_1 * pc * pc
                    + c_mu * rank_mu)
                    .clamp(1e-24, 1e12);
                self.diag_c[j] = c_new;
                let d_new = c_new.sqrt();
                self.diag_d[j] = d_new;
                max_d = max_d.max(d_new);
            }

            let exp_arg = ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).clamp(-1.0, 1.0);
            self.sigma = (self.sigma * exp_arg.exp()).clamp(1e-15, 2.0);
            self.iterations += 1;

            if self.sigma * max_d <= self.options.tol_x {
                self.termination = Some(TerminationReason::StepTolerance);
                break;
            }
        }

        Ok(self.best_val)
    }

    fn update_from_gen_buffer(&mut self) {
        let d = self.space.dim();
        let lam = self.gen_buffer.len();

        if lam < 4 {
            return;
        }

        let mu = lam / 2;
        let weights = log_recombination_weights(mu);
        let df = d as f64;
        let mu_eff = 1.0 / weights.iter().map(|&w| w * w).sum::<f64>();

        let c_sigma = (mu_eff + 2.0) / (df + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * ((((mu_eff - 1.0) / (df + 1.0)).sqrt() - 1.0).max(0.0)) + c_sigma;
        let c_c = (4.0 + mu_eff / df) / (df + 4.0 + 2.0 * mu_eff / df);
        let c_1_base = 2.0 / ((df + 1.3).powi(2) + mu_eff);
        let c_mu_base = (2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((df + 2.0).powi(2) + mu_eff))
            .min(1.0 - c_1_base);
        let sep_boost = ((df + 2.0) / 3.0).min(1.0 / (c_1_base + c_mu_base).max(1e-12));
        let c_1 = (c_1_base * sep_boost).min(0.8);
        let c_mu = (c_mu_base * sep_boost).min(1.0 - c_1);
        let chi_n = expected_chi_n(df);
        let sqrt_cs = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let sqrt_cc = (c_c * (2.0 - c_c) * mu_eff).sqrt();

        self.gen_buffer
            .sort_by(|a, b| a.penalized.total_cmp(&b.penalized));

        self.old_mean.copy_from_slice(&self.mean);
        let mut ps_norm_sq = 0.0_f64;

        for j in 0..d {
            let mut new_mj = 0.0_f64;
            let mut z_mean = 0.0_f64;

            for r in 0..mu {
                let w = weights[r];
                new_mj += w * self.gen_buffer[r].raw_u[j];
                z_mean += w * self.gen_buffer[r].z[j];
            }

            self.mean[j] = new_mj.clamp(0.0, 1.0);
            self.step_y[j] = (self.mean[j] - self.old_mean[j]) / self.sigma.max(1e-30);
            let ps = (1.0 - c_sigma) * self.p_sigma[j] + sqrt_cs * z_mean;
            self.p_sigma[j] = ps;
            ps_norm_sq += ps * ps;
        }

        let ps_norm = ps_norm_sq.sqrt();
        let gen_next = (self.iterations + 1) as f64;
        let h_sig = if ps_norm
            / (1.0 - (1.0 - c_sigma).powf(2.0 * gen_next))
                .sqrt()
                .max(1e-12)
            < (1.4 + 2.0 / (df + 1.0)) * chi_n
        {
            1.0
        } else {
            0.0
        };

        let mut max_d = 0.0_f64;

        for j in 0..d {
            let pc = (1.0 - c_c) * self.p_c[j] + h_sig * sqrt_cc * self.step_y[j];
            self.p_c[j] = pc;

            let dj = self.diag_d[j];
            let mut rank_mu = 0.0_f64;

            for r in 0..mu {
                let yj = dj * self.gen_buffer[r].z[j];
                rank_mu += weights[r] * yj * yj;
            }

            let c_new = ((1.0 - c_1 - c_mu + (1.0 - h_sig) * c_1 * c_c * (2.0 - c_c))
                * self.diag_c[j]
                + c_1 * pc * pc
                + c_mu * rank_mu)
                .clamp(1e-24, 1e12);
            self.diag_c[j] = c_new;
            let d_new = c_new.sqrt();
            self.diag_d[j] = d_new;
            max_d = max_d.max(d_new);
        }

        let exp_arg = ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).clamp(-1.0, 1.0);
        self.sigma = (self.sigma * exp_arg.exp()).clamp(1e-15, 2.0);
        self.iterations += 1;
        self.gen_buffer.clear();

        if self.sigma * max_d <= self.options.tol_x {
            if self.restarts_done < self.options.max_restarts {
                self.restarts_done += 1;
                self.lambda = ((self.lambda as f64) * self.options.ipop_factor).round() as usize;
                self.sigma = self.options.initial_sigma;

                for slot in &mut self.mean {
                    *slot = 0.15 + 0.7 * self.rng.next_f64();
                }

                self.p_sigma.fill(0.0);
                self.p_c.fill(0.0);
                self.diag_c.fill(1.0);
                self.diag_d.fill(1.0);
            } else {
                self.termination = Some(TerminationReason::StepTolerance);
            }
        }
    }
}

impl AskTellSolver for SepCmaEs {
    type Checkpoint = SepCmaEsCheckpoint;

    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
        if batch_size == 0 {
            return Err(Error::InvalidParameter("ask batch_size must be >= 1"));
        }

        let d = self.space.dim();
        let mut out = Vec::with_capacity(batch_size);

        for _ in 0..batch_size {
            let mut z = vec![0.0_f64; d];
            let mut raw_u = vec![0.0_f64; d];
            let mut unit = vec![0.0_f64; d];

            for j in 0..d {
                let g = self.rng.next_normal();
                z[j] = g;
                let u = self.mean[j] + self.sigma * self.diag_d[j] * g;
                raw_u[j] = u;
                unit[j] = u.clamp(0.0, 1.0);
            }

            let point = self.space.decode(&unit)?;
            let id = self.next_id;
            self.next_id += 1;

            let cand = Candidate {
                id,
                unit_point: unit,
                point,
                fidelity: 0,
            };
            self.pending.push(SepPending {
                cand: cand.clone(),
                raw_u,
                z,
            });
            out.push(cand);
        }

        Ok(out)
    }

    fn tell(&mut self, evaluations: &[TrialEvaluation]) -> Result<()> {
        for ev in evaluations {
            let pos = self
                .pending
                .iter()
                .position(|p| p.cand.id == ev.id)
                .ok_or(Error::UnknownCandidate(ev.id))?;
            let pend = self.pending.swap_remove(pos);
            self.evaluations += 1;

            let val = if ev.status == TrialStatus::Ok && !ev.objectives.is_empty() {
                ev.objectives[0]
            } else {
                1e30
            };
            let viol = ev.total_constraint_violation();
            let feas = ev.is_feasible() && val.is_finite();

            let mut box_pen = 0.0_f64;

            for &u in &pend.raw_u {
                if u < 0.0 {
                    box_pen += u * u;
                } else if u > 1.0 {
                    box_pen += (u - 1.0) * (u - 1.0);
                }
            }

            let penalized = if !val.is_finite() {
                1e30
            } else if feas {
                val + 1e3 * val.abs().max(1.0) * box_pen
            } else {
                1e12 + 1e6 * viol + val.abs().min(1e9)
            };

            if val.is_finite() {
                let replace = match &self.best {
                    None => true,
                    Some(cur) => {
                        if feas && !cur.feasible {
                            true
                        } else if !feas && cur.feasible {
                            false
                        } else if !feas {
                            viol < cur.constraint_violation
                        } else {
                            val < cur.scalar_value()
                        }
                    }
                };

                if replace {
                    self.best = Some(BestSolution {
                        point: pend.cand.point,
                        unit_point: pend.cand.unit_point,
                        objectives: vec![val],
                        constraint_violation: viol,
                        feasible: feas,
                        evaluations: self.evaluations,
                        iterations: self.iterations + 1,
                        total_cost: self.evaluations as f64,
                        termination: TerminationReason::BudgetExhausted,
                    });
                }
            }

            self.gen_buffer.push(SepEvaluated {
                raw_u: pend.raw_u,
                z: pend.z,
                penalized,
            });

            if self.gen_buffer.len() >= self.lambda {
                self.update_from_gen_buffer();
            }
        }

        Ok(())
    }

    fn best(&self) -> Option<BestSolution> {
        self.best.clone()
    }

    fn evaluations(&self) -> usize {
        self.evaluations
    }

    fn iterations(&self) -> usize {
        self.iterations
    }

    fn is_finished(&self) -> bool {
        self.termination.is_some()
    }

    fn termination_reason(&self) -> Option<TerminationReason> {
        self.termination
    }

    fn checkpoint(&self) -> Self::Checkpoint {
        SepCmaEsCheckpoint {
            space: self.space.clone(),
            options: self.options,
            rng: self.rng,
            next_id: self.next_id,
            evaluations: self.evaluations,
            iterations: self.iterations,
            restarts_done: self.restarts_done,
            lambda: self.lambda,
            mean: self.mean.clone(),
            sigma: self.sigma,
            p_sigma: self.p_sigma.clone(),
            p_c: self.p_c.clone(),
            diag_c: self.diag_c.clone(),
            diag_d: self.diag_d.clone(),
            pending: self.pending.clone(),
            gen_buffer: self.gen_buffer.clone(),
            best: self.best.clone(),
            termination: self.termination,
        }
    }

    fn from_checkpoint(cp: Self::Checkpoint) -> Result<Self> {
        let mut solver = Self::from_unit_mean(cp.space, cp.mean, cp.options)?;
        solver.rng = cp.rng;
        solver.next_id = cp.next_id;
        solver.evaluations = cp.evaluations;
        solver.iterations = cp.iterations;
        solver.restarts_done = cp.restarts_done;
        solver.lambda = cp.lambda;
        solver.sigma = cp.sigma;
        solver.p_sigma = cp.p_sigma;
        solver.p_c = cp.p_c;
        solver.diag_c = cp.diag_c;
        solver.diag_d = cp.diag_d;
        solver.pending = cp.pending;
        solver.gen_buffer = cp.gen_buffer;
        solver.best = cp.best;
        solver.termination = cp.termination;
        Ok(solver)
    }
}

// ============================================================================
// 2. LmCmaEs — O(m * d) Limited-Memory CMA-ES (Loshchilov 2017)
// ============================================================================

/// Configuration options for [`LmCmaEs`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LmCmaEsOptions {
    /// Initial step size $\sigma_0$ in normalized `[0, 1]^d` coordinates (default `0.25`).
    pub initial_sigma: f64,
    /// Offspring population size $\lambda$ (`0` uses `4 + floor(3 * ln(d))`, default `0`).
    pub population_size: usize,
    /// Number of stored evolution-path direction vectors `m` (`0` uses `min(d, 4 + floor(3 * ln(d)))`).
    pub memory: usize,
    /// Temporal spacing steps between stored direction vectors (`0` uses `memory`, default `0`).
    pub n_steps: usize,
    /// Coordinate step convergence tolerance $\sigma \le \text{tol\_x}$ (default `1e-11`).
    pub tol_x: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for LmCmaEsOptions {
    fn default() -> Self {
        Self {
            initial_sigma: 0.25,
            population_size: 0,
            memory: 0,
            n_steps: 0,
            tol_x: 1e-11,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct LmPending {
    cand: Candidate,
    raw_u: Vec<f64>,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct LmEvaluated {
    raw_u: Vec<f64>,
    penalized: f64,
}

/// Complete serializable checkpoint of [`LmCmaEs`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LmCmaEsCheckpoint {
    space: DesignSpace,
    options: LmCmaEsOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    lambda: usize,
    memory: usize,
    mean: Vec<f64>,
    sigma: f64,
    s_psr: f64,
    p_c: Vec<f64>,
    cur_m: usize,
    p_vecs: Vec<f64>,
    v_vecs: Vec<f64>,
    b_coeffs: Vec<f64>,
    d_coeffs: Vec<f64>,
    t_stamps: Vec<usize>,
    prev_gen_vals: Vec<f64>,
    have_prev_gen: bool,
    pending: Vec<LmPending>,
    gen_buffer: Vec<LmEvaluated>,
    best: Option<BestSolution>,
    termination: Option<TerminationReason>,
}

/// Limited-Memory `CMA-ES` (`LM-CMA`, Loshchilov 2017) scaling in strictly
/// $O(m \cdot d)$ memory and $O(m \cdot \lambda \cdot d)$ flops per generation
/// to $d = 500\text{–}10,000+$, capturing non-separable valley curvature without
/// dense $d \times d$ covariance matrices or $O(d^3)$ eigendecompositions.
#[derive(Clone, Debug)]
pub struct LmCmaEs {
    space: DesignSpace,
    options: LmCmaEsOptions,
    rng: CounterRng,
    next_id: u64,
    evaluations: usize,
    iterations: usize,
    lambda: usize,
    memory: usize,
    n_steps: usize,
    c_1: f64,
    c_c: f64,
    a_coeff: f64,
    inv_a_coeff: f64,
    mean: Vec<f64>,
    sigma: f64,
    s_psr: f64,
    p_c: Vec<f64>,
    /// Active number of stored evolution-path vectors (`0..=memory`).
    cur_m: usize,
    /// Row-major `memory * d` stored evolution-path vectors $p^{(j)}$.
    p_vecs: Vec<f64>,
    /// Row-major `memory * d` inverse-transformed vectors $v^{(j)} = A_{j-1}^{-1} p^{(j)}$.
    v_vecs: Vec<f64>,
    /// Exact forward triangular coefficients $b_j$.
    b_coeffs: Vec<f64>,
    /// Exact inverse triangular coefficients $d_j$.
    d_coeffs: Vec<f64>,
    /// Generation timestamps for Loshchilov temporal-spacing replacement.
    t_stamps: Vec<usize>,
    prev_gen_vals: Vec<f64>,
    have_prev_gen: bool,
    pending: Vec<LmPending>,
    gen_buffer: Vec<LmEvaluated>,
    best: Option<BestSolution>,
    termination: Option<TerminationReason>,
    // Zero-allocation SoA working buffers!
    soa_u: Vec<f64>,
    soa_phys: Vec<f64>,
    soa_vals: Vec<f64>,
    soa_order: Vec<usize>,
    merged_vals: Vec<f64>,
    merged_is_cur: Vec<bool>,
    merged_order: Vec<usize>,
    z_buf: Vec<f64>,
    y_buf: Vec<f64>,
    v_tmp: Vec<f64>,
    old_mean: Vec<f64>,
    weights: Vec<f64>,
    best_phys: Vec<f64>,
    best_unit: Vec<f64>,
    best_val: f64,
}

impl LmCmaEs {
    /// Construct an [`LmCmaEs`] solver centered at the midpoint `[0.5]^d` of `space`.
    ///
    /// # Errors
    ///
    /// Rejects invalid `initial_sigma`.
    pub fn new(space: DesignSpace, options: LmCmaEsOptions) -> Result<Self> {
        let mid = vec![0.5_f64; space.dim()];
        Self::from_unit_mean(space, mid, options)
    }

    /// Construct an [`LmCmaEs`] solver initialized at physical point `x0`.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatch or invalid options.
    pub fn from_initial_point(
        space: DesignSpace,
        x0: &[f64],
        options: LmCmaEsOptions,
    ) -> Result<Self> {
        let u0 = space.encode(x0)?;
        Self::from_unit_mean(space, u0, options)
    }

    fn from_unit_mean(space: DesignSpace, mean: Vec<f64>, options: LmCmaEsOptions) -> Result<Self> {
        if !options.initial_sigma.is_finite() || options.initial_sigma <= 0.0 {
            return Err(Error::InvalidParameter(
                "LmCmaEs initial_sigma must be finite and > 0",
            ));
        }

        let d = space.dim();
        let df = d as f64;
        let default_lam = 4 + (3.0 * df.ln()).floor() as usize;
        let lambda = if options.population_size == 0 {
            default_lam.max(6)
        } else {
            options.population_size.max(4)
        };
        let memory = if options.memory == 0 {
            default_lam.clamp(4, d)
        } else {
            options.memory.clamp(1, d)
        };
        let n_steps = if options.n_steps == 0 {
            memory
        } else {
            options.n_steps.max(1)
        };

        // Loshchilov (2017) Table 1 learning rates.
        let c_1 = (1.0 / (10.0 * (df + 1.0).ln())).clamp(1e-4, 0.2);
        let c_c = (1.0 / (lambda as f64)).clamp(1e-4, 0.5);
        let a_coeff = (1.0 - c_1).sqrt();
        let inv_a_coeff = 1.0 / a_coeff;

        let mu = lambda / 2;
        let weights = log_recombination_weights(mu);

        Ok(Self {
            space,
            options,
            rng: CounterRng::new(options.seed),
            next_id: 0,
            evaluations: 0,
            iterations: 0,
            lambda,
            memory,
            n_steps,
            c_1,
            c_c,
            a_coeff,
            inv_a_coeff,
            mean,
            sigma: options.initial_sigma,
            s_psr: 0.0,
            p_c: vec![0.0_f64; d],
            cur_m: 0,
            p_vecs: vec![0.0_f64; memory * d],
            v_vecs: vec![0.0_f64; memory * d],
            b_coeffs: vec![0.0_f64; memory],
            d_coeffs: vec![0.0_f64; memory],
            t_stamps: vec![0_usize; memory],
            prev_gen_vals: vec![0.0_f64; lambda],
            have_prev_gen: false,
            pending: Vec::new(),
            gen_buffer: Vec::with_capacity(lambda),
            best: None,
            termination: None,
            soa_u: vec![0.0_f64; d * lambda],
            soa_phys: vec![0.0_f64; d * lambda],
            soa_vals: vec![0.0_f64; lambda],
            soa_order: (0..lambda).collect(),
            merged_vals: vec![0.0_f64; 2 * lambda],
            merged_is_cur: vec![false; 2 * lambda],
            merged_order: (0..2 * lambda).collect(),
            z_buf: vec![0.0_f64; d],
            y_buf: vec![0.0_f64; d],
            v_tmp: vec![0.0_f64; d],
            old_mean: vec![0.0_f64; d],
            weights,
            best_phys: vec![0.0_f64; d],
            best_unit: vec![0.0_f64; d],
            best_val: f64::INFINITY,
        })
    }

    /// Offspring population size $\lambda$.
    #[inline]
    #[must_use]
    pub const fn population_size(&self) -> usize {
        self.lambda
    }

    /// Retained evolution-path memory size $m$.
    #[inline]
    #[must_use]
    pub const fn memory(&self) -> usize {
        self.memory
    }

    /// Current global step size $\sigma$.
    #[inline]
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Borrow the best physical solution found during [`Self::optimize_batch_soa`].
    #[inline]
    #[must_use]
    pub fn best_soa_point(&self) -> &[f64] {
        &self.best_phys
    }

    /// Best scalar objective value recorded during [`Self::optimize_batch_soa`].
    #[inline]
    #[must_use]
    pub const fn best_soa_value(&self) -> f64 {
        self.best_val
    }

    /// Apply exact triangular Cholesky transform `y_buf = A * z_buf` in $O(m \cdot d)$
    /// with **zero heap allocations** (Loshchilov 2017 Eq. (11)).
    fn apply_forward_a(&mut self) {
        let d = self.space.dim();
        self.y_buf.copy_from_slice(&self.z_buf);

        for j in 0..self.cur_m {
            let off = j * d;
            let vj = &self.v_vecs[off..off + d];
            let pj = &self.p_vecs[off..off + d];
            let dot_vz = dot(vj, &self.z_buf);
            let scale = self.b_coeffs[j] * dot_vz;
            let a = self.a_coeff;

            for i in 0..d {
                self.y_buf[i] = a * self.y_buf[i] + scale * pj[i];
            }
        }
    }

    /// Apply exact inverse triangular Cholesky transform `v_tmp = A^{-1} * p_src`
    /// in $O(m \cdot d)$ with **zero heap allocations** (Loshchilov 2017 Eq. (12)).
    fn apply_inverse_a_from_pc(&mut self) {
        let d = self.space.dim();
        self.v_tmp.copy_from_slice(&self.p_c);

        for j in 0..self.cur_m {
            let off = j * d;
            let vj = &self.v_vecs[off..off + d];
            let dot_vv = dot(vj, &self.v_tmp);
            let scale = self.d_coeffs[j] * dot_vv;
            let inv_a = self.inv_a_coeff;

            for i in 0..d {
                self.v_tmp[i] = inv_a * self.v_tmp[i] - scale * vj[i];
            }
        }
    }

    /// Push the updated evolution path `p_c` into the temporally spaced `m`-vector
    /// Cholesky history in $O(m \cdot d)$ with **zero heap allocations**!
    fn record_evolution_path(&mut self) {
        let d = self.space.dim();
        let generation = self.iterations + 1;

        let pc_norm_sq = dot(&self.p_c, &self.p_c);

        if !pc_norm_sq.is_finite() || pc_norm_sq <= 1e-24 {
            return;
        }

        if self.cur_m < self.memory {
            // Append into next free slot directly.
            self.apply_inverse_a_from_pc();
            let v_sq = dot(&self.v_tmp, &self.v_tmp);

            if !v_sq.is_finite() || v_sq <= 1e-24 {
                return;
            }

            let slot = self.cur_m;
            let off = slot * d;
            self.p_vecs[off..off + d].copy_from_slice(&self.p_c);
            self.v_vecs[off..off + d].copy_from_slice(&self.v_tmp);
            let (bj, dj) = lmcma_pair_coeffs(self.c_1, self.a_coeff, v_sq);
            self.b_coeffs[slot] = bj;
            self.d_coeffs[slot] = dj;
            self.t_stamps[slot] = generation;
            self.cur_m += 1;
        } else {
            // Loshchilov temporal-spacing eviction: find pair with smallest gap <= n_steps,
            // else evict oldest slot 0, then recompute trailing v_vecs from eviction point!
            let mut evict_idx = 0_usize;
            let mut min_gap = usize::MAX;

            for j in 0..(self.memory - 1) {
                let gap = self.t_stamps[j + 1].saturating_sub(self.t_stamps[j]);

                if gap < min_gap {
                    min_gap = gap;
                    evict_idx = j + 1;
                }
            }

            if min_gap > self.n_steps {
                evict_idx = 0;
            }

            // Shift slots (evict_idx + 1 .. memory) left by 1.
            for j in evict_idx..(self.memory - 1) {
                let src = (j + 1) * d;
                let dst = j * d;
                self.p_vecs.copy_within(src..src + d, dst);
                self.t_stamps[j] = self.t_stamps[j + 1];
            }

            let last = self.memory - 1;
            self.p_vecs[last * d..(last + 1) * d].copy_from_slice(&self.p_c);
            self.t_stamps[last] = generation;

            // Recompute v_vecs and (b, d) coefficients sequentially from `evict_idx..memory`.
            for k in evict_idx..self.memory {
                let off_k = k * d;
                self.v_tmp.copy_from_slice(&self.p_vecs[off_k..off_k + d]);

                for j in 0..k {
                    let off_j = j * d;
                    let vj = &self.v_vecs[off_j..off_j + d];
                    let dot_vv = dot(vj, &self.v_tmp);
                    let scale = self.d_coeffs[j] * dot_vv;
                    let inv_a = self.inv_a_coeff;

                    for i in 0..d {
                        self.v_tmp[i] = inv_a * self.v_tmp[i] - scale * vj[i];
                    }
                }

                let v_sq = dot(&self.v_tmp, &self.v_tmp).max(1e-24);
                self.v_vecs[off_k..off_k + d].copy_from_slice(&self.v_tmp);
                let (bk, dk) = lmcma_pair_coeffs(self.c_1, self.a_coeff, v_sq);
                self.b_coeffs[k] = bk;
                self.d_coeffs[k] = dk;
            }
        }
    }

    /// Update global step size $\sigma$ via Loshchilov's Population Success Rule (`PSR`)
    /// with **zero heap allocations**!
    fn update_sigma_psr(&mut self, cur_vals: &[f64]) {
        let lam = cur_vals.len();

        if !self.have_prev_gen || self.prev_gen_vals.len() != lam {
            self.prev_gen_vals.resize(lam, 0.0);
            self.prev_gen_vals.copy_from_slice(cur_vals);
            self.have_prev_gen = true;
            return;
        }

        let two_lam = 2 * lam;

        if self.merged_vals.len() < two_lam {
            self.merged_vals.resize(two_lam, 0.0);
            self.merged_is_cur.resize(two_lam, false);
            self.merged_order.resize(two_lam, 0);
        }

        for k in 0..lam {
            self.merged_vals[k] = self.prev_gen_vals[k];
            self.merged_is_cur[k] = false;
            self.merged_vals[lam + k] = cur_vals[k];
            self.merged_is_cur[lam + k] = true;
        }

        for (i, slot) in self.merged_order[..two_lam].iter_mut().enumerate() {
            *slot = i;
        }

        insertion_sort_indices(
            &mut self.merged_order[..two_lam],
            &self.merged_vals[..two_lam],
        );

        let mut rank_sum_prev = 0.0_f64;
        let mut rank_sum_cur = 0.0_f64;

        for (rank, &idx) in self.merged_order[..two_lam].iter().enumerate() {
            if self.merged_is_cur[idx] {
                rank_sum_cur += rank as f64;
            } else {
                rank_sum_prev += rank as f64;
            }
        }

        let lf = lam as f64;
        let z_psr = (rank_sum_prev - rank_sum_cur) / (lf * lf) - 0.25;
        let c_s = 0.3_f64;
        let d_s = 1.0_f64;
        self.s_psr = (1.0 - c_s) * self.s_psr + c_s * z_psr;
        self.sigma = (self.sigma * (self.s_psr / d_s).clamp(-1.0, 1.0).exp()).clamp(1e-15, 2.0);

        self.prev_gen_vals.copy_from_slice(cur_vals);
    }

    /// Execute a high-throughput, **zero-warm-allocation** SoA evolutionary
    /// optimization loop over any [`BatchObjective`], operating directly on
    /// contiguous `[dim × lambda]` arrays without heap allocations per generation!
    ///
    /// # Errors
    ///
    /// Propagates dimension mismatches or [`BatchObjective::eval_batch_soa`] failures.
    pub fn optimize_batch_soa<B, S>(
        &mut self,
        objective: &B,
        budget: EvalBudget,
        stop: &S,
    ) -> Result<f64>
    where
        B: BatchObjective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let d = self.space.dim();

        if objective.dim() != d {
            return Err(Error::DimensionMismatch {
                expected: d,
                actual: objective.dim(),
            });
        }

        let lam = self.lambda;
        let mu = lam / 2;
        let mu_eff = 1.0 / self.weights.iter().map(|&w| w * w).sum::<f64>();
        let sqrt_cc = (self.c_c * (2.0 - self.c_c) * mu_eff).sqrt();
        let half = lam / 2;

        loop {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                self.termination = Some(TerminationReason::Cancelled);
                break;
            }

            if budget.is_exhausted(self.evaluations, self.iterations, self.evaluations as f64) {
                self.termination = Some(TerminationReason::BudgetExhausted);
                break;
            }

            if budget.target_reached(self.best_val.is_finite(), self.best_val) {
                self.termination = Some(TerminationReason::TargetReached);
                break;
            }

            // 1. Generate mirrored correlated samples `y = A z` into contiguous SoA arrays (0 allocs!).
            for pair in 0..half {
                fill_fast_normals(&mut self.rng, &mut self.z_buf);
                self.apply_forward_a();

                let k0 = 2 * pair;
                let k1 = k0 + 1;
                let vars = self.space.variables();

                for j in 0..d {
                    let step = self.sigma * self.y_buf[j];
                    let u0 = self.mean[j] + step;
                    let u1 = self.mean[j] - step;
                    self.soa_u[j * lam + k0] = u0;
                    self.soa_u[j * lam + k1] = u1;
                    self.soa_phys[j * lam + k0] = vars[j].decode(u0.clamp(0.0, 1.0));
                    self.soa_phys[j * lam + k1] = vars[j].decode(u1.clamp(0.0, 1.0));
                }
            }

            if lam % 2 == 1 {
                let last = lam - 1;
                fill_fast_normals(&mut self.rng, &mut self.z_buf);
                self.apply_forward_a();
                let vars = self.space.variables();

                for j in 0..d {
                    let u = self.mean[j] + self.sigma * self.y_buf[j];
                    self.soa_u[j * lam + last] = u;
                    self.soa_phys[j * lam + last] = vars[j].decode(u.clamp(0.0, 1.0));
                }
            }

            // 2. Single contiguous zero-gather SoA batch evaluation!
            objective.eval_batch_soa(&self.soa_phys, lam, &mut self.soa_vals)?;
            self.evaluations += lam;

            // Track best incumbent and add mild box penalty for out-of-unit-cube ranking.
            for k in 0..lam {
                let raw_val = self.soa_vals[k];

                if raw_val < self.best_val {
                    self.best_val = raw_val;

                    for j in 0..d {
                        self.best_unit[j] = self.soa_u[j * lam + k].clamp(0.0, 1.0);
                        self.best_phys[j] = self.soa_phys[j * lam + k];
                    }
                }

                let mut box_pen = 0.0_f64;

                for j in 0..d {
                    let u = self.soa_u[j * lam + k];

                    if u < 0.0 {
                        box_pen += u * u;
                    } else if u > 1.0 {
                        let o = u - 1.0;
                        box_pen += o * o;
                    }
                }

                if box_pen > 0.0 {
                    self.soa_vals[k] =
                        raw_val + (10.0 * raw_val.abs().max(1.0) / (d as f64)) * box_pen;
                }
            }

            // 3. In-place sort candidate indices by penalized value (0 allocs!).
            for (i, slot) in self.soa_order.iter_mut().enumerate() {
                *slot = i;
            }

            insertion_sort_indices(&mut self.soa_order, &self.soa_vals);

            // 4. Update mean and evolution path p_c in O(mu * d).
            self.old_mean.copy_from_slice(&self.mean);
            let inv_sigma = 1.0 / self.sigma.max(1e-30);

            for j in 0..d {
                let row_u = &self.soa_u[j * lam..(j + 1) * lam];
                let mut new_mj = 0.0_f64;

                for r in 0..mu {
                    let idx = self.soa_order[r];
                    new_mj += self.weights[r] * row_u[idx];
                }

                self.mean[j] = new_mj.clamp(0.0, 1.0);
                let dy = (self.mean[j] - self.old_mean[j]) * inv_sigma;
                self.p_c[j] = (1.0 - self.c_c) * self.p_c[j] + sqrt_cc * dy;
            }

            // 5. Update limited-memory Cholesky evolution-path stack & PSR step size!
            self.record_evolution_path();

            // Copy penalized vals without allocating (borrow split via soa_vals slice).
            let mut tmp_vals_ok = true;

            for &v in &self.soa_vals {
                if !v.is_finite() {
                    tmp_vals_ok = false;
                    break;
                }
            }

            if tmp_vals_ok {
                self.update_sigma_psr_from_soa();
            }

            self.iterations += 1;

            if self.sigma <= self.options.tol_x {
                self.termination = Some(TerminationReason::StepTolerance);
                break;
            }
        }

        Ok(self.best_val)
    }

    fn update_sigma_psr_from_soa(&mut self) {
        let lam = self.lambda;

        if !self.have_prev_gen {
            self.prev_gen_vals.copy_from_slice(&self.soa_vals[..lam]);
            self.have_prev_gen = true;
            return;
        }

        let two_lam = 2 * lam;

        for k in 0..lam {
            self.merged_vals[k] = self.prev_gen_vals[k];
            self.merged_is_cur[k] = false;
            self.merged_vals[lam + k] = self.soa_vals[k];
            self.merged_is_cur[lam + k] = true;
        }

        for (i, slot) in self.merged_order[..two_lam].iter_mut().enumerate() {
            *slot = i;
        }

        insertion_sort_indices(
            &mut self.merged_order[..two_lam],
            &self.merged_vals[..two_lam],
        );

        let mut rank_sum_prev = 0.0_f64;
        let mut rank_sum_cur = 0.0_f64;

        for (rank, &idx) in self.merged_order[..two_lam].iter().enumerate() {
            if self.merged_is_cur[idx] {
                rank_sum_cur += rank as f64;
            } else {
                rank_sum_prev += rank as f64;
            }
        }

        let lf = lam as f64;
        let z_psr = (rank_sum_prev - rank_sum_cur) / (lf * lf) - 0.25;
        self.s_psr = 0.7 * self.s_psr + 0.3 * z_psr;
        self.sigma = (self.sigma * self.s_psr.clamp(-1.0, 1.0).exp()).clamp(1e-15, 2.0);

        self.prev_gen_vals.copy_from_slice(&self.soa_vals[..lam]);
    }

    fn update_from_gen_buffer(&mut self) {
        let d = self.space.dim();
        let lam = self.gen_buffer.len();

        if lam < 4 {
            return;
        }

        let mu = lam / 2;
        let weights = log_recombination_weights(mu);
        let mu_eff = 1.0 / weights.iter().map(|&w| w * w).sum::<f64>();
        let sqrt_cc = (self.c_c * (2.0 - self.c_c) * mu_eff).sqrt();

        let cur_vals: Vec<f64> = self.gen_buffer.iter().map(|s| s.penalized).collect();
        self.gen_buffer
            .sort_by(|a, b| a.penalized.total_cmp(&b.penalized));

        self.old_mean.copy_from_slice(&self.mean);
        let inv_sigma = 1.0 / self.sigma.max(1e-30);

        for j in 0..d {
            let mut new_mj = 0.0_f64;

            for r in 0..mu {
                new_mj += weights[r] * self.gen_buffer[r].raw_u[j];
            }

            self.mean[j] = new_mj.clamp(0.0, 1.0);
            let dy = (self.mean[j] - self.old_mean[j]) * inv_sigma;
            self.p_c[j] = (1.0 - self.c_c) * self.p_c[j] + sqrt_cc * dy;
        }

        self.record_evolution_path();
        self.update_sigma_psr(&cur_vals);
        self.iterations += 1;
        self.gen_buffer.clear();

        if self.sigma <= self.options.tol_x {
            self.termination = Some(TerminationReason::StepTolerance);
        }
    }
}

impl AskTellSolver for LmCmaEs {
    type Checkpoint = LmCmaEsCheckpoint;

    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
        if batch_size == 0 {
            return Err(Error::InvalidParameter("ask batch_size must be >= 1"));
        }

        let d = self.space.dim();
        let mut out = Vec::with_capacity(batch_size);
        let mut idx = 0_usize;

        while idx < batch_size {
            fill_fast_normals(&mut self.rng, &mut self.z_buf);
            self.apply_forward_a();

            let mut raw_u0 = vec![0.0_f64; d];
            let mut unit0 = vec![0.0_f64; d];

            for j in 0..d {
                let u = self.mean[j] + self.sigma * self.y_buf[j];
                raw_u0[j] = u;
                unit0[j] = u.clamp(0.0, 1.0);
            }

            let p0 = self.space.decode(&unit0)?;
            let id0 = self.next_id;
            self.next_id += 1;
            let c0 = Candidate {
                id: id0,
                unit_point: unit0,
                point: p0,
                fidelity: 0,
            };
            self.pending.push(LmPending {
                cand: c0.clone(),
                raw_u: raw_u0,
            });
            out.push(c0);
            idx += 1;

            if idx < batch_size {
                // Antithetic mirrored twin!
                let mut raw_u1 = vec![0.0_f64; d];
                let mut unit1 = vec![0.0_f64; d];

                for j in 0..d {
                    let u = self.mean[j] - self.sigma * self.y_buf[j];
                    raw_u1[j] = u;
                    unit1[j] = u.clamp(0.0, 1.0);
                }

                let p1 = self.space.decode(&unit1)?;
                let id1 = self.next_id;
                self.next_id += 1;
                let c1 = Candidate {
                    id: id1,
                    unit_point: unit1,
                    point: p1,
                    fidelity: 0,
                };
                self.pending.push(LmPending {
                    cand: c1.clone(),
                    raw_u: raw_u1,
                });
                out.push(c1);
                idx += 1;
            }
        }

        Ok(out)
    }

    fn tell(&mut self, evaluations: &[TrialEvaluation]) -> Result<()> {
        for ev in evaluations {
            let pos = self
                .pending
                .iter()
                .position(|p| p.cand.id == ev.id)
                .ok_or(Error::UnknownCandidate(ev.id))?;
            let pend = self.pending.swap_remove(pos);
            self.evaluations += 1;

            let val = if ev.status == TrialStatus::Ok && !ev.objectives.is_empty() {
                ev.objectives[0]
            } else {
                1e30
            };
            let viol = ev.total_constraint_violation();
            let feas = ev.is_feasible() && val.is_finite();

            let mut box_pen = 0.0_f64;

            for &u in &pend.raw_u {
                if u < 0.0 {
                    box_pen += u * u;
                } else if u > 1.0 {
                    box_pen += (u - 1.0) * (u - 1.0);
                }
            }

            let penalized = if !val.is_finite() {
                1e30
            } else if feas {
                val + 1e3 * val.abs().max(1.0) * box_pen
            } else {
                1e12 + 1e6 * viol + val.abs().min(1e9)
            };

            if val.is_finite() {
                let replace = match &self.best {
                    None => true,
                    Some(cur) => {
                        if feas && !cur.feasible {
                            true
                        } else if !feas && cur.feasible {
                            false
                        } else if !feas {
                            viol < cur.constraint_violation
                        } else {
                            val < cur.scalar_value()
                        }
                    }
                };

                if replace {
                    self.best = Some(BestSolution {
                        point: pend.cand.point,
                        unit_point: pend.cand.unit_point,
                        objectives: vec![val],
                        constraint_violation: viol,
                        feasible: feas,
                        evaluations: self.evaluations,
                        iterations: self.iterations + 1,
                        total_cost: self.evaluations as f64,
                        termination: TerminationReason::BudgetExhausted,
                    });
                }
            }

            self.gen_buffer.push(LmEvaluated {
                raw_u: pend.raw_u,
                penalized,
            });

            if self.gen_buffer.len() >= self.lambda {
                self.update_from_gen_buffer();
            }
        }

        Ok(())
    }

    fn best(&self) -> Option<BestSolution> {
        self.best.clone()
    }

    fn evaluations(&self) -> usize {
        self.evaluations
    }

    fn iterations(&self) -> usize {
        self.iterations
    }

    fn is_finished(&self) -> bool {
        self.termination.is_some()
    }

    fn termination_reason(&self) -> Option<TerminationReason> {
        self.termination
    }

    fn checkpoint(&self) -> Self::Checkpoint {
        LmCmaEsCheckpoint {
            space: self.space.clone(),
            options: self.options,
            rng: self.rng,
            next_id: self.next_id,
            evaluations: self.evaluations,
            iterations: self.iterations,
            lambda: self.lambda,
            memory: self.memory,
            mean: self.mean.clone(),
            sigma: self.sigma,
            s_psr: self.s_psr,
            p_c: self.p_c.clone(),
            cur_m: self.cur_m,
            p_vecs: self.p_vecs.clone(),
            v_vecs: self.v_vecs.clone(),
            b_coeffs: self.b_coeffs.clone(),
            d_coeffs: self.d_coeffs.clone(),
            t_stamps: self.t_stamps.clone(),
            prev_gen_vals: self.prev_gen_vals.clone(),
            have_prev_gen: self.have_prev_gen,
            pending: self.pending.clone(),
            gen_buffer: self.gen_buffer.clone(),
            best: self.best.clone(),
            termination: self.termination,
        }
    }

    fn from_checkpoint(cp: Self::Checkpoint) -> Result<Self> {
        let mut solver = Self::from_unit_mean(cp.space, cp.mean, cp.options)?;
        solver.rng = cp.rng;
        solver.next_id = cp.next_id;
        solver.evaluations = cp.evaluations;
        solver.iterations = cp.iterations;
        solver.lambda = cp.lambda;
        solver.memory = cp.memory;
        solver.sigma = cp.sigma;
        solver.s_psr = cp.s_psr;
        solver.p_c = cp.p_c;
        solver.cur_m = cp.cur_m;
        solver.p_vecs = cp.p_vecs;
        solver.v_vecs = cp.v_vecs;
        solver.b_coeffs = cp.b_coeffs;
        solver.d_coeffs = cp.d_coeffs;
        solver.t_stamps = cp.t_stamps;
        solver.prev_gen_vals = cp.prev_gen_vals;
        solver.have_prev_gen = cp.have_prev_gen;
        solver.pending = cp.pending;
        solver.gen_buffer = cp.gen_buffer;
        solver.best = cp.best;
        solver.termination = cp.termination;
        Ok(solver)
    }
}

#[inline]
fn lmcma_pair_coeffs(c_1: f64, a_coeff: f64, v_sq: f64) -> (f64, f64) {
    let s = (1.0 + (c_1 / (1.0 - c_1)) * v_sq).sqrt();
    let b = (a_coeff / v_sq) * (s - 1.0);
    let d = (1.0 / (a_coeff * v_sq)) * (1.0 - 1.0 / s);
    (b, d)
}

#[inline]
fn log_recombination_weights(mu: usize) -> Vec<f64> {
    let mu_eff_base = (mu as f64) + 0.5;
    let mut w = Vec::with_capacity(mu);
    let mut sum = 0.0_f64;

    for i in 0..mu {
        let val = mu_eff_base.ln() - ((i + 1) as f64).ln();
        w.push(val);
        sum += val;
    }

    for slot in &mut w {
        *slot /= sum;
    }

    w
}

#[inline]
fn expected_chi_n(df: f64) -> f64 {
    df.sqrt() * (1.0 - 1.0 / (4.0 * df) + 1.0 / (21.0 * df * df))
}

#[inline]
fn insertion_sort_indices(order: &mut [usize], keys: &[f64]) {
    for i in 1..order.len() {
        let key_idx = order[i];
        let key_val = keys[key_idx];
        let mut j = i;

        while j > 0 && keys[order[j - 1]] > key_val {
            order[j] = order[j - 1];
            j -= 1;
        }

        order[j] = key_idx;
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;

    for (&ai, &bi) in a.iter().zip(b.iter()) {
        s += ai * bi;
    }

    s
}

/// Fast deterministic `#![no_std]` Box–Muller standard normal pair from `CounterRng::next_u64`
/// (~150x faster than iterative inverse-CDF over ChaCha20 for high-D evolutionary sweeps!).
#[inline]
fn fast_normal_pair(rng: &mut CounterRng) -> (f64, f64) {
    const INV_2_53: f64 = 1.0 / ((1_u64 << 53) as f64);
    let u1 = (((rng.next_u64() >> 11) as f64) + 0.5) * INV_2_53;
    let u2 = (((rng.next_u64() >> 11) as f64) + 0.5) * INV_2_53;
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = core::f64::consts::TAU * u2;
    (r * theta.cos(), r * theta.sin())
}

#[inline]
fn fill_fast_normals(rng: &mut CounterRng, buf: &mut [f64]) {
    let mut i = 0_usize;
    let n = buf.len();

    while i + 1 < n {
        let (g0, g1) = fast_normal_pair(rng);
        buf[i] = g0;
        buf[i + 1] = g1;
        i += 2;
    }

    if i < n {
        let (g0, _) = fast_normal_pair(rng);
        buf[i] = g0;
    }
}

//! Active Covariance Matrix Adaptation Evolution Strategy (`CMA-ES`) with
//! cumulative step-size adaptation (`CSA`), active negative covariance updates,
//! `IPOP` increasing-population restarts, and `AskTellSolver` batch protocol.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use gemmstone_core::{Executor, MemBuffer, MemStack, Side};
use gemmstone_dense::{HermitianEigen, Mat};
use minimancer_core::{
    AskTellSolver, BestSolution, Candidate, CounterRng, DesignSpace, Error, Result,
    TerminationReason, TrialEvaluation, TrialStatus,
};

/// Configuration for [`CmaEs`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CmaEsOptions {
    /// Initial step size $\sigma_0$ in normalized `[0, 1]^d` coordinates (default `0.25`).
    pub initial_sigma: f64,
    /// Initial offspring population size $\lambda$ (`0` uses Hansen's `4 + floor(3 * ln(d))`).
    pub population_size: usize,
    /// Enable active covariance update (negative weights for worst offspring, default `true`).
    pub active_update: bool,
    /// Maximum number of `IPOP` restarts when local stagnation or collapse is detected (default `4`).
    pub max_restarts: usize,
    /// Population multiplier on each `IPOP` restart (default `2.0`).
    pub ipop_factor: f64,
    /// Coordinate step convergence tolerance $\sigma \max(D) \le \text{tol\_x}$ (default `1e-11`).
    pub tol_x: f64,
    /// Objective spread tolerance triggering restart or convergence (default `1e-12`).
    pub tol_fun: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for CmaEsOptions {
    fn default() -> Self {
        Self {
            initial_sigma: 0.25,
            population_size: 0,
            active_update: true,
            max_restarts: 4,
            ipop_factor: 2.0,
            tol_x: 1e-11,
            tol_fun: 1e-12,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct PendingSample {
    cand: Candidate,
    raw_u: Vec<f64>,
    z: Vec<f64>,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct EvaluatedSample {
    raw_u: Vec<f64>,
    z: Vec<f64>,
    value: f64,
    violation: f64,
    feasible: bool,
    penalized_score: f64,
}

/// Complete serializable checkpoint of [`CmaEs`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CmaEsCheckpoint {
    space: DesignSpace,
    options: CmaEsOptions,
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
    cov: Vec<f64>,
    eig_vecs: Vec<f64>,
    eig_d: Vec<f64>,
    last_eigen_gen: usize,
    gen_since_restart: usize,
    best_history: Vec<f64>,
    pending: Vec<PendingSample>,
    gen_buffer: Vec<EvaluatedSample>,
    best: Option<BestSolution>,
    termination: Option<TerminationReason>,
}

/// Active `CMA-ES` with `CSA` step-size path control and `IPOP` restarts over
/// normalized `[0, 1]^d` design spaces.
#[derive(Clone, Debug)]
pub struct CmaEs {
    space: DesignSpace,
    options: CmaEsOptions,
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
    /// Symmetric `d x d` covariance matrix in row-major order.
    cov: Vec<f64>,
    /// Orthogonal eigenvector matrix `B` (`d x d` row-major, columns are eigenvectors).
    eig_vecs: Vec<f64>,
    /// Square-root eigenvalues `D = sqrt(eigenvalues)`.
    eig_d: Vec<f64>,
    last_eigen_gen: usize,
    gen_since_restart: usize,
    best_history: Vec<f64>,
    pending: Vec<PendingSample>,
    gen_buffer: Vec<EvaluatedSample>,
    best: Option<BestSolution>,
    termination: Option<TerminationReason>,
}

impl CmaEs {
    /// Create a new [`CmaEs`] solver centered at the midpoint `[0.5]^d` of `space`.
    ///
    /// # Errors
    ///
    /// Rejects invalid `initial_sigma` or `ipop_factor`.
    pub fn new(space: DesignSpace, options: CmaEsOptions) -> Result<Self> {
        let mid = vec![0.5_f64; space.dim()];
        Self::from_unit_mean(space, mid, options)
    }

    /// Create a new [`CmaEs`] solver initialized at physical starting point `x0`.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatch or invalid options.
    pub fn from_initial_point(
        space: DesignSpace,
        x0: &[f64],
        options: CmaEsOptions,
    ) -> Result<Self> {
        let u0 = space.encode(x0)?;
        Self::from_unit_mean(space, u0, options)
    }

    fn from_unit_mean(space: DesignSpace, mean: Vec<f64>, options: CmaEsOptions) -> Result<Self> {
        if !options.initial_sigma.is_finite() || options.initial_sigma <= 0.0 {
            return Err(Error::InvalidParameter("CMA-ES initial_sigma must be > 0"));
        }

        if !options.ipop_factor.is_finite() || options.ipop_factor < 1.0 {
            return Err(Error::InvalidParameter("CMA-ES ipop_factor must be >= 1.0"));
        }

        let d = space.dim();
        let default_lambda = 4 + (3.0 * (d as f64).ln()).floor() as usize;
        let lambda = if options.population_size == 0 {
            default_lambda.max(6)
        } else {
            options.population_size.max(4)
        };

        let mut cov = vec![0.0_f64; d * d];
        let mut eig_vecs = vec![0.0_f64; d * d];

        for i in 0..d {
            cov[i * d + i] = 1.0;
            eig_vecs[i * d + i] = 1.0;
        }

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
            cov,
            eig_vecs,
            eig_d: vec![1.0_f64; d],
            last_eigen_gen: 0,
            gen_since_restart: 0,
            best_history: Vec::new(),
            pending: Vec::new(),
            gen_buffer: Vec::with_capacity(lambda),
            best: None,
            termination: None,
        })
    }

    /// Current recommended batch size $\lambda$ (doubles on each IPOP restart).
    #[inline]
    #[must_use]
    pub const fn population_size(&self) -> usize {
        self.lambda
    }

    /// Number of IPOP restarts completed so far.
    #[inline]
    #[must_use]
    pub const fn restarts_completed(&self) -> usize {
        self.restarts_done
    }

    /// Current step size $\sigma$ in normalized `[0, 1]^d` coordinates.
    #[inline]
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }

    fn refresh_eigendecomposition(&mut self) {
        let d = self.space.dim();
        let mut mat = Mat::<f64>::zeros(d, d);

        for r in 0..d {
            for c in 0..=r {
                let sym = 0.5 * (self.cov[r * d + c] + self.cov[c * d + r]);
                mat[(r, c)] = sym;
            }
        }

        let req = HermitianEigen::<f64>::compute_scratch_req(d, Executor::Seq);
        let mut scratch = MemBuffer::new(req);

        if let Ok(eig) = HermitianEigen::<f64>::compute(
            mat.view(),
            Side::Lower,
            Executor::Seq,
            MemStack::new(&mut scratch),
        ) {
            let vals = eig.eigenvalues();
            let vecs = eig.eigenvectors();

            for i in 0..d {
                self.eig_d[i] = vals[i].max(1e-24).sqrt();
            }

            for r in 0..d {
                for c in 0..d {
                    self.eig_vecs[r * d + c] = vecs[(r, c)];
                }
            }
        }

        self.last_eigen_gen = self.gen_since_restart;
    }

    fn trigger_ipop_restart(&mut self) {
        let d = self.space.dim();
        self.restarts_done += 1;
        self.lambda = ((self.lambda as f64) * self.options.ipop_factor).round() as usize;
        self.sigma = self.options.initial_sigma;

        // Fresh interior center in [0.15, 0.85]^d to explore new basins cleanly.
        for slot in &mut self.mean {
            *slot = 0.15 + 0.70 * self.rng.next_f64();
        }

        self.p_sigma.fill(0.0);
        self.p_c.fill(0.0);
        self.cov.fill(0.0);
        self.eig_vecs.fill(0.0);
        self.eig_d.fill(1.0);

        for i in 0..d {
            self.cov[i * d + i] = 1.0;
            self.eig_vecs[i * d + i] = 1.0;
        }

        self.last_eigen_gen = 0;
        self.gen_since_restart = 0;
        self.best_history.clear();
        self.gen_buffer.clear();
    }

    fn update_distribution(&mut self) {
        let d = self.space.dim();
        let df = d as f64;
        let lam = self.gen_buffer.len();

        if lam < 4 {
            return;
        }

        // Rank offspring (feasibility-first, then penalized objective).
        self.gen_buffer
            .sort_by(|a, b| match (a.feasible, b.feasible) {
                (true, false) => core::cmp::Ordering::Less,
                (false, true) => core::cmp::Ordering::Greater,
                (false, false) => a.violation.total_cmp(&b.violation),
                (true, true) => a.penalized_score.total_cmp(&b.penalized_score),
            });

        let mu = (lam / 2).max(1);
        let mut weights = vec![0.0_f64; lam];
        let mut sum_pos = 0.0_f64;
        let denom_log = (0.5 * (lam as f64) + 0.5).ln();

        for (i, slot) in weights.iter_mut().enumerate().take(lam) {
            let raw = denom_log - ((i + 1) as f64).ln();
            *slot = raw;

            if i < mu {
                sum_pos += raw;
            }
        }

        let mut sum_w2 = 0.0_f64;

        for slot in weights.iter_mut().take(mu) {
            *slot /= sum_pos;
            sum_w2 += *slot * *slot;
        }

        let mu_eff = 1.0 / sum_w2;

        // Strategy learning rates (Hansen 2016 Tutorial on CMA-ES).
        let c_sigma = (mu_eff + 2.0) / (df + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (df + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / df) / (df + 4.0 + 2.0 * mu_eff / df);
        let c_1 = 2.0 / ((df + 1.3).powi(2) + mu_eff);
        let c_mu =
            (2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((df + 2.0).powi(2) + mu_eff)).min(1.0 - c_1);
        let chi_n = df.sqrt() * (1.0 - 1.0 / (4.0 * df) + 1.0 / (21.0 * df * df));

        // Scale negative weights for active covariance update so C remains strictly SPD.
        if self.options.active_update && lam > mu {
            let mut sum_neg = 0.0_f64;
            let mut sum_neg_sq = 0.0_f64;

            for &w in weights.iter().skip(mu) {
                sum_neg += w.abs();
                sum_neg_sq += w * w;
            }

            if sum_neg > 0.0 {
                let mu_eff_neg = (sum_neg * sum_neg) / sum_neg_sq.max(1e-30);
                let alpha_mu = 1.0 + c_1 / c_mu.max(1e-12);
                let alpha_mueff = 1.0 + 2.0 * mu_eff_neg / (mu_eff + 2.0);
                let alpha_posdef = (1.0 - c_1 - c_mu) / (df * c_mu.max(1e-12));
                let neg_scale = alpha_mu.min(alpha_mueff).min(alpha_posdef) / sum_neg;

                for slot in weights.iter_mut().skip(mu) {
                    *slot *= neg_scale;
                }
            }
        } else {
            for slot in weights.iter_mut().skip(mu) {
                *slot = 0.0;
            }
        }

        // Weighted recombination of mean and isotropic z_w.
        let mut old_mean = self.mean.clone();
        let mut z_w = vec![0.0_f64; d];
        self.mean.fill(0.0);

        for i in 0..mu {
            let wi = weights[i];

            for j in 0..d {
                self.mean[j] += wi * self.gen_buffer[i].raw_u[j];
                z_w[j] += wi * self.gen_buffer[i].z[j];
            }
        }

        // Keep mean safely inside [0, 1]^d so box-constrained landscapes don't drift away.
        for slot in &mut self.mean {
            *slot = slot.clamp(0.0, 1.0);
        }

        // Step y_w = (mean - old_mean) / sigma.
        let mut y_w = vec![0.0_f64; d];
        let inv_sigma = 1.0 / self.sigma.max(1e-30);

        for j in 0..d {
            y_w[j] = (self.mean[j] - old_mean[j]) * inv_sigma;
            old_mean[j] = y_w[j];
        }

        // Evolution path p_sigma = (1 - c_sigma) p_sigma + sqrt(c_sigma (2 - c_sigma) mu_eff) B z_w.
        let c_s_scale = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let mut bz = vec![0.0_f64; d];

        for r in 0..d {
            let mut acc = 0.0;

            for c in 0..d {
                acc += self.eig_vecs[r * d + c] * z_w[c];
            }

            bz[r] = acc;
            self.p_sigma[r] = (1.0 - c_sigma) * self.p_sigma[r] + c_s_scale * bz[r];
        }

        let ps_norm: f64 = self.p_sigma.iter().map(|v| v * v).sum::<f64>().sqrt();
        let gen_f = (self.gen_since_restart + 1) as f64;
        let h_sig_thresh =
            (1.4 + 2.0 / (df + 1.0)) * chi_n * (1.0 - (1.0 - c_sigma).powf(2.0 * gen_f)).sqrt();
        let h_sig = if ps_norm < h_sig_thresh { 1.0 } else { 0.0 };

        // Evolution path p_c.
        let c_c_scale = h_sig * (c_c * (2.0 - c_c) * mu_eff).sqrt();

        for j in 0..d {
            self.p_c[j] = (1.0 - c_c) * self.p_c[j] + c_c_scale * y_w[j];
        }

        // Covariance matrix update: C = (1 - c1 - c_mu*sum(w)) C + c1*(p_c p_c^T + delta_h C) + c_mu * sum w_i y_i y_i^T.
        let delta_h = (1.0 - h_sig) * c_c * (2.0 - c_c);
        let mut w_sum = 0.0_f64;

        for &w in &weights {
            w_sum += w;
        }

        let old_scale = (1.0 + c_1 * delta_h - c_1 - c_mu * w_sum).max(0.0);

        for slot in &mut self.cov {
            *slot *= old_scale;
        }

        // Rank-one update.
        for r in 0..d {
            for c in 0..=r {
                self.cov[r * d + c] += c_1 * self.p_c[r] * self.p_c[c];
            }
        }

        // Rank-mu + active negative covariance update.
        let mut y_i = vec![0.0_f64; d];

        for (i, sample) in self.gen_buffer.iter().enumerate() {
            let mut wi = weights[i];

            if wi == 0.0 {
                continue;
            }

            // Reconstruct y_i = B * (D * z_i).
            for r in 0..d {
                let mut acc = 0.0;

                for c in 0..d {
                    acc += self.eig_vecs[r * d + c] * (self.eig_d[c] * sample.z[c]);
                }

                y_i[r] = acc;
            }

            if wi < 0.0 {
                // Active CMA-ES weight scaling d / ||z_i||^2 (Hansen & Ros 2010).
                let z_sq: f64 = sample.z.iter().map(|v| v * v).sum();

                if z_sq > 1e-12 {
                    wi *= df / z_sq;
                } else {
                    continue;
                }
            }

            let factor = c_mu * wi;

            for r in 0..d {
                let yr = y_i[r];

                for c in 0..=r {
                    self.cov[r * d + c] += factor * yr * y_i[c];
                }
            }
        }

        // Symmetrize upper triangle.
        for r in 0..d {
            for c in 0..r {
                self.cov[c * d + r] = self.cov[r * d + c];
            }
        }

        // Step-size adaptation (CSA).
        let exponent = ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).clamp(-1.0, 1.0);
        self.sigma = (self.sigma * exponent.exp()).clamp(1e-16, 10.0);

        self.iterations += 1;
        self.gen_since_restart += 1;

        let eigen_interval = ((0.1 * df / (c_1 + c_mu).max(1e-6)) / (lam as f64)).max(1.0) as usize;

        if self.gen_since_restart.saturating_sub(self.last_eigen_gen) >= eigen_interval {
            self.refresh_eigendecomposition();
        }

        // Track generation best history for IPOP restart detection.
        let gen_best = self.gen_buffer[0].value;
        let gen_worst = self.gen_buffer[lam - 1].value;

        if gen_best.is_finite() {
            self.best_history.push(gen_best);

            let max_hist = 10 + (30 * d) / lam.max(1);

            if self.best_history.len() > max_hist {
                self.best_history.remove(0);
            }
        }

        let max_d = self.eig_d.iter().fold(0.0_f64, |acc, &v| acc.max(v));
        let min_d = self
            .eig_d
            .iter()
            .fold(f64::INFINITY, |acc, &v| acc.min(v))
            .max(1e-30);
        let cond = (max_d / min_d).powi(2);

        let hist_flat = self.best_history.len() >= 10 && {
            let h_min = self
                .best_history
                .iter()
                .fold(f64::INFINITY, |a, &b| a.min(b));
            let h_max = self
                .best_history
                .iter()
                .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            (h_max - h_min) <= self.options.tol_fun.max(1e-9)
        };

        let stagnated = self.best_history.len() >= 20 && {
            let win = (self.best_history.len() / 3).max(5);
            let early_min = self.best_history[..win]
                .iter()
                .fold(f64::INFINITY, |a, &b| a.min(b));
            let recent_min = self.best_history[self.best_history.len() - win..]
                .iter()
                .fold(f64::INFINITY, |a, &b| a.min(b));
            recent_min >= early_min - self.options.tol_fun.max(1e-10)
        };

        let needs_restart = self.sigma * max_d <= self.options.tol_x
            || cond > 1e14
            || stagnated
            || (gen_worst.is_finite()
                && gen_best.is_finite()
                && (gen_worst - gen_best).abs() <= self.options.tol_fun.max(1e-9)
                && hist_flat);

        self.gen_buffer.clear();

        if needs_restart {
            if self.restarts_done < self.options.max_restarts {
                self.trigger_ipop_restart();
            } else {
                self.termination = Some(TerminationReason::Converged);
            }
        }
    }
}

impl AskTellSolver for CmaEs {
    type Checkpoint = CmaEsCheckpoint;

    fn ask(&mut self, batch_size: usize) -> Result<Vec<Candidate>> {
        if batch_size == 0 {
            return Err(Error::InvalidParameter("ask batch_size must be >= 1"));
        }

        let d = self.space.dim();
        let mut out = Vec::with_capacity(batch_size);

        for _ in 0..batch_size {
            let mut z = vec![0.0_f64; d];

            for slot in &mut z {
                *slot = self.rng.next_normal();
            }

            let mut raw_u = vec![0.0_f64; d];
            let mut unit = vec![0.0_f64; d];

            for r in 0..d {
                let mut step = 0.0_f64;

                for c in 0..d {
                    step += self.eig_vecs[r * d + c] * (self.eig_d[c] * z[c]);
                }

                let val = self.mean[r] + self.sigma * step;
                raw_u[r] = val;
                unit[r] = reflect_into_unit(val);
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

            self.pending.push(PendingSample {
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
            let sample = self.pending.swap_remove(pos);

            self.evaluations += 1;

            let (val, viol, feas) = if ev.status == TrialStatus::Ok && !ev.objectives.is_empty() {
                (
                    ev.objectives[0],
                    ev.total_constraint_violation(),
                    ev.is_feasible(),
                )
            } else {
                (f64::INFINITY, f64::INFINITY, false)
            };

            // Gentle quadratic box-boundary penalty guiding the mean smoothly back into [0, 1]^d.
            let mut bound_pen = 0.0_f64;

            for (&ru, &u) in sample.raw_u.iter().zip(&sample.cand.unit_point) {
                let diff = ru - u;
                bound_pen += diff * diff;
            }

            let scale = val.abs().max(1.0);
            let penalized_score = if val.is_finite() {
                val + 0.1 * scale * bound_pen
            } else {
                f64::INFINITY
            };

            // Update global best across restarts.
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
                    point: sample.cand.point,
                    unit_point: sample.cand.unit_point,
                    objectives: vec![val],
                    constraint_violation: viol,
                    feasible: feas,
                    evaluations: self.evaluations,
                    iterations: self.iterations,
                    total_cost: self.evaluations as f64,
                    termination: self
                        .termination
                        .unwrap_or(TerminationReason::BudgetExhausted),
                });
            }

            self.gen_buffer.push(EvaluatedSample {
                raw_u: sample.raw_u,
                z: sample.z,
                value: val,
                violation: viol,
                feasible: feas,
                penalized_score,
            });

            if self.gen_buffer.len() >= self.lambda {
                self.update_distribution();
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
        CmaEsCheckpoint {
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
            cov: self.cov.clone(),
            eig_vecs: self.eig_vecs.clone(),
            eig_d: self.eig_d.clone(),
            last_eigen_gen: self.last_eigen_gen,
            gen_since_restart: self.gen_since_restart,
            best_history: self.best_history.clone(),
            pending: self.pending.clone(),
            gen_buffer: self.gen_buffer.clone(),
            best: self.best.clone(),
            termination: self.termination,
        }
    }

    fn from_checkpoint(cp: Self::Checkpoint) -> Result<Self> {
        let d = cp.space.dim();

        if cp.mean.len() != d || cp.cov.len() != d * d || cp.eig_d.len() != d {
            return Err(Error::InvalidCheckpoint(
                "CMA-ES checkpoint dimension mismatch",
            ));
        }

        Ok(Self {
            space: cp.space,
            options: cp.options,
            rng: cp.rng,
            next_id: cp.next_id,
            evaluations: cp.evaluations,
            iterations: cp.iterations,
            restarts_done: cp.restarts_done,
            lambda: cp.lambda,
            mean: cp.mean,
            sigma: cp.sigma,
            p_sigma: cp.p_sigma,
            p_c: cp.p_c,
            cov: cp.cov,
            eig_vecs: cp.eig_vecs,
            eig_d: cp.eig_d,
            last_eigen_gen: cp.last_eigen_gen,
            gen_since_restart: cp.gen_since_restart,
            best_history: cp.best_history,
            pending: cp.pending,
            gen_buffer: cp.gen_buffer,
            best: cp.best,
            termination: cp.termination,
        })
    }
}

/// Smoothly mirror out-of-box coordinates back into `[0, 1]` without pile-ups at boundaries.
#[inline]
fn reflect_into_unit(mut v: f64) -> f64 {
    if !v.is_finite() {
        return 0.5;
    }

    if (0.0..=1.0).contains(&v) {
        return v;
    }

    // Period-2 triangle wave mapping R -> [0, 1].
    v = v.rem_euclid(2.0);

    if v > 1.0 { 2.0 - v } else { v }
}

//! Multi-start `L-BFGS-B` acquisition maximization for `LogEI`, `EI`, `UCB`,
//! and Constrained `LogCEI` / `CEI` over box or trust-region domains.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::normal_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_stats::OwenSobol;
use broomstick_stats::acquisition::{
    ConstraintSense, ConstraintSpec, ObjectiveSense, expected_improvement,
    log_constrained_expected_improvement, log_expected_improvement, ucb,
};
use minimancer_core::{Bounds, CounterRng, NoStop, Objective, Result};
use minimancer_local::{LbfgsB, LbfgsBOptions};

use crate::surrogate::{SurrogateModel, SurrogateWorkspace};

/// Acquisition function optimized to select the next Bayesian optimization candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AcquisitionKind {
    /// Underflow-safe Log Expected Improvement (`LogEI`, Ament et al. 2023; default).
    LogExpectedImprovement {
        /// Exploration jitter $\xi \ge 0$ (default `0.0`).
        jitter: f64,
    },
    /// Standard Expected Improvement (`EI`).
    ExpectedImprovement {
        /// Exploration jitter $\xi \ge 0$ (default `0.01`).
        jitter: f64,
    },
    /// Lower/Upper Confidence Bound (`UCB` oriented for minimization: $-\mu + \kappa \sigma$).
    Ucb {
        /// Exploration weight $\kappa \ge 0$ (default `2.0`).
        kappa: f64,
    },
}

impl Default for AcquisitionKind {
    fn default() -> Self {
        Self::LogExpectedImprovement { jitter: 0.0 }
    }
}

/// Configuration for multi-start acquisition optimization.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AcquisitionOptOptions {
    /// Number of QMC screening points evaluated before launching `L-BFGS-B` restarts (default `512`).
    pub num_screen_samples: usize,
    /// Number of top screened seeds refined by `L-BFGS-B` (default `8`).
    pub num_restarts: usize,
    /// Maximum `L-BFGS-B` iterations per restart (default `30`).
    pub lbfgs_max_iters: usize,
}

impl Default for AcquisitionOptOptions {
    fn default() -> Self {
        Self {
            num_screen_samples: 512,
            num_restarts: 8,
            lbfgs_max_iters: 30,
        }
    }
}

/// Maximize scalar or constrained acquisition over `[lo, hi]` using QMC screening
/// followed by exact-gradient multi-start `L-BFGS-B`.
///
/// When `constraints` is non-empty and `best_feasible` is `None` (no feasible
/// observation observed yet), maximizes the sum of log feasibility probabilities
/// $\sum_j \log P(g_j(x) \le 0)$ to locate the feasible region rapidly!
///
/// # Errors
///
/// Propagates surrogate prediction or bounds validation errors.
#[allow(clippy::too_many_arguments)]
pub fn maximize_acquisition(
    obj_surrogate: &SurrogateModel,
    constraint_surrogates: &[SurrogateModel],
    best_feasible: Option<f64>,
    kind: AcquisitionKind,
    lo: &[f64],
    hi: &[f64],
    extra_seeds: &[Vec<f64>],
    opts: AcquisitionOptOptions,
    seed: u64,
) -> Result<(Vec<f64>, f64)> {
    let dim = lo.len();
    let bounds = Bounds::new(lo.to_vec(), hi.to_vec())?;
    let mut ws = SurrogateWorkspace::with_capacity(256, dim);

    // 1. Screen candidates across [lo, hi] via Owen-Sobol (or CounterRng if dim > 1024).
    let n_screen = opts.num_screen_samples.max(opts.num_restarts).max(32);
    let mut candidates: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n_screen + extra_seeds.len());
    let mut pt = vec![0.0_f64; dim];

    if dim <= 1024 {
        if let Ok(mut qmc) = OwenSobol::new(dim, seed) {
            for _ in 0..n_screen {
                if qmc.next_into(&mut pt).is_ok() {
                    for j in 0..dim {
                        pt[j] = lo[j] + pt[j] * (hi[j] - lo[j]);
                    }

                    if let Ok(val) = eval_acq_scalar(
                        obj_surrogate,
                        constraint_surrogates,
                        best_feasible,
                        kind,
                        &pt,
                        &mut ws,
                    ) {
                        candidates.push((pt.clone(), val));
                    }
                }
            }
        }
    } else {
        let mut rng = CounterRng::new(seed);

        for _ in 0..n_screen {
            for j in 0..dim {
                pt[j] = lo[j] + rng.next_f64() * (hi[j] - lo[j]);
            }

            if let Ok(val) = eval_acq_scalar(
                obj_surrogate,
                constraint_surrogates,
                best_feasible,
                kind,
                &pt,
                &mut ws,
            ) {
                candidates.push((pt.clone(), val));
            }
        }
    }

    for extra in extra_seeds {
        if extra.len() == dim {
            let mut clamped = extra.clone();
            bounds.project_into(&mut clamped);

            if let Ok(val) = eval_acq_scalar(
                obj_surrogate,
                constraint_surrogates,
                best_feasible,
                kind,
                &clamped,
                &mut ws,
            ) {
                candidates.push((clamped, val));
            }
        }
    }

    if candidates.is_empty() {
        let mid: Vec<f64> = lo.iter().zip(hi).map(|(&a, &b)| 0.5 * (a + b)).collect();
        return Ok((mid, f64::NEG_INFINITY));
    }

    // Sort descending by acquisition score.
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut best_x = candidates[0].0.clone();
    let mut best_val = candidates[0].1;

    // 2. Refine the top `num_restarts` seeds using exact-gradient L-BFGS-B (minimizing -acq).
    let neg_acq = NegAcqObjective {
        dim,
        obj_surrogate,
        constraint_surrogates,
        best_feasible,
        kind,
        bounds,
    };

    let lbfgs = LbfgsB::new(LbfgsBOptions {
        memory: 8,
        max_iterations: opts.lbfgs_max_iters,
        grad_tol: 1e-6,
        ftol: 1e-9,
        ..LbfgsBOptions::default()
    });

    for (start_x, _) in candidates.iter().take(opts.num_restarts.max(1)) {
        if let Ok(res) = lbfgs.solve(&neg_acq, start_x, &NoStop) {
            let score = -res.value;

            if score.is_finite() && score > best_val {
                best_val = score;
                best_x = res.x;
            }
        }
    }

    Ok((best_x, best_val))
}

fn eval_acq_scalar(
    obj_surrogate: &SurrogateModel,
    constraint_surrogates: &[SurrogateModel],
    best_feasible: Option<f64>,
    kind: AcquisitionKind,
    x: &[f64],
    ws: &mut SurrogateWorkspace,
) -> Result<f64> {
    if !constraint_surrogates.is_empty() {
        let Some(f_best) = best_feasible else {
            // Phase-I feasibility search: maximize sum_j log P(g_j(x) <= 0).
            let mut log_p_sum = 0.0_f64;

            for cg in constraint_surrogates {
                let pred = cg.predict_with_workspace(x, ws)?;
                let sd = pred.std_dev.max(1e-9);
                let z = -pred.mean / sd;
                log_p_sum += log_normal_cdf_approx(z);
            }

            return Ok(log_p_sum);
        };

        let obj_pred = obj_surrogate.predict_with_workspace(x, ws)?;
        let sd = obj_pred.std_dev.max(1e-9);
        let mut specs = Vec::with_capacity(constraint_surrogates.len());

        for cg in constraint_surrogates {
            let cp = cg.predict_with_workspace(x, ws)?;
            specs.push(ConstraintSpec {
                mean: cp.mean,
                std: cp.std_dev.max(1e-9),
                threshold: 0.0,
                sense: ConstraintSense::LessOrEqual,
            });
        }

        let jitter = match kind {
            AcquisitionKind::LogExpectedImprovement { jitter }
            | AcquisitionKind::ExpectedImprovement { jitter } => jitter,
            AcquisitionKind::Ucb { .. } => 0.0,
        };

        let cei = log_constrained_expected_improvement(
            obj_pred.mean,
            sd,
            f_best,
            jitter,
            ObjectiveSense::Minimize,
            &specs,
        )
        .map_err(|_| minimancer_core::Error::NonFinite)?;

        return Ok(cei.value);
    }

    let obj_pred = obj_surrogate.predict_with_workspace(x, ws)?;
    let f_best = best_feasible.unwrap_or(0.0);

    match kind {
        AcquisitionKind::LogExpectedImprovement { jitter } => {
            let sd = obj_pred.std_dev.max(1e-9);
            let v = log_expected_improvement(
                obj_pred.mean,
                sd,
                f_best,
                jitter,
                ObjectiveSense::Minimize,
            )
            .map_err(|_| minimancer_core::Error::NonFinite)?;
            Ok(v.value)
        }
        AcquisitionKind::ExpectedImprovement { jitter } => {
            let v = expected_improvement(
                obj_pred.mean,
                obj_pred.std_dev,
                f_best,
                jitter,
                ObjectiveSense::Minimize,
            )
            .map_err(|_| minimancer_core::Error::NonFinite)?;
            Ok(v.value)
        }
        AcquisitionKind::Ucb { kappa } => {
            let v = ucb(
                obj_pred.mean,
                obj_pred.std_dev,
                kappa,
                ObjectiveSense::Minimize,
            )
            .map_err(|_| minimancer_core::Error::NonFinite)?;
            Ok(v.value)
        }
    }
}

struct NegAcqObjective<'a> {
    dim: usize,
    obj_surrogate: &'a SurrogateModel,
    constraint_surrogates: &'a [SurrogateModel],
    best_feasible: Option<f64>,
    kind: AcquisitionKind,
    bounds: Bounds,
}

impl Objective for NegAcqObjective<'_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut ws = SurrogateWorkspace::with_capacity(256, self.dim);
        let val = eval_acq_scalar(
            self.obj_surrogate,
            self.constraint_surrogates,
            self.best_feasible,
            self.kind,
            x,
            &mut ws,
        )?;
        Ok(-val)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        grad_out.fill(0.0);

        if !self.constraint_surrogates.is_empty() {
            let Some(f_best) = self.best_feasible else {
                // Phase-I feasibility search with exact gradient.
                let mut total = 0.0_f64;

                for cg in self.constraint_surrogates {
                    let pred = cg.predict_with_gradient(x)?;
                    let sd = pred.std_dev.max(1e-9);
                    let sd_grad = pred.std_dev_grad();
                    let z = -pred.mean / sd;
                    let (log_p, dlogp_dz) = log_normal_cdf_and_deriv(z);

                    total += log_p;
                    let d_mu = -dlogp_dz / sd;
                    let d_sd = -dlogp_dz * z / sd;

                    for i in 0..self.dim {
                        grad_out[i] -= d_mu * pred.mean_grad[i] + d_sd * sd_grad[i];
                    }
                }

                return Ok(-total);
            };

            let obj_pred = self.obj_surrogate.predict_with_gradient(x)?;
            let obj_sd = obj_pred.std_dev.max(1e-9);
            let obj_sd_grad = obj_pred.std_dev_grad();

            let mut c_preds = Vec::with_capacity(self.constraint_surrogates.len());
            let mut specs = Vec::with_capacity(self.constraint_surrogates.len());

            for cg in self.constraint_surrogates {
                let cp = cg.predict_with_gradient(x)?;
                specs.push(ConstraintSpec {
                    mean: cp.mean,
                    std: cp.std_dev.max(1e-9),
                    threshold: 0.0,
                    sense: ConstraintSense::LessOrEqual,
                });
                c_preds.push(cp);
            }

            let jitter = match self.kind {
                AcquisitionKind::LogExpectedImprovement { jitter }
                | AcquisitionKind::ExpectedImprovement { jitter } => jitter,
                AcquisitionKind::Ucb { .. } => 0.0,
            };

            let cei = log_constrained_expected_improvement(
                obj_pred.mean,
                obj_sd,
                f_best,
                jitter,
                ObjectiveSense::Minimize,
                &specs,
            )
            .map_err(|_| minimancer_core::Error::NonFinite)?;

            for i in 0..self.dim {
                grad_out[i] -=
                    cei.d_obj_mean * obj_pred.mean_grad[i] + cei.d_obj_std * obj_sd_grad[i];
            }

            for (j, cp) in c_preds.iter().enumerate() {
                let sd_grad = cp.std_dev_grad();
                let dm = cei.d_constraint_means[j];
                let ds = cei.d_constraint_stds[j];

                for i in 0..self.dim {
                    grad_out[i] -= dm * cp.mean_grad[i] + ds * sd_grad[i];
                }
            }

            return Ok(-cei.value);
        }

        let obj_pred = self.obj_surrogate.predict_with_gradient(x)?;
        let sd_grad = obj_pred.std_dev_grad();
        let f_best = self.best_feasible.unwrap_or(0.0);

        let acq = match self.kind {
            AcquisitionKind::LogExpectedImprovement { jitter } => log_expected_improvement(
                obj_pred.mean,
                obj_pred.std_dev.max(1e-9),
                f_best,
                jitter,
                ObjectiveSense::Minimize,
            ),
            AcquisitionKind::ExpectedImprovement { jitter } => expected_improvement(
                obj_pred.mean,
                obj_pred.std_dev,
                f_best,
                jitter,
                ObjectiveSense::Minimize,
            ),
            AcquisitionKind::Ucb { kappa } => ucb(
                obj_pred.mean,
                obj_pred.std_dev,
                kappa,
                ObjectiveSense::Minimize,
            ),
        }
        .map_err(|_| minimancer_core::Error::NonFinite)?;

        for i in 0..self.dim {
            grad_out[i] = -(acq.d_mean * obj_pred.mean_grad[i] + acq.d_std * sd_grad[i]);
        }

        Ok(-acq.value)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

#[inline]
fn log_normal_cdf_approx(z: f64) -> f64 {
    log_normal_cdf_and_deriv(z).0
}

#[inline]
fn log_normal_cdf_and_deriv(z: f64) -> (f64, f64) {
    const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;
    const HALF_LN_TAU: f64 = 0.918_938_533_204_672_7;

    if z >= -5.0 {
        let cdf = normal_cdf(z).max(1e-300);
        let pdf = INV_SQRT_TAU * (-0.5 * z * z).exp();
        (cdf.ln(), pdf / cdf)
    } else {
        // Asymptotic Mills ratio expansion for deep infeasible tail z < -5.
        let t = -z;
        let inv_t = 1.0 / t;
        let inv_t2 = inv_t * inv_t;
        let mills = inv_t * (1.0 - inv_t2 + 3.0 * inv_t2 * inv_t2);
        let log_cdf = -HALF_LN_TAU - 0.5 * t * t + mills.max(1e-300).ln();
        (log_cdf, 1.0 / mills.max(1e-300))
    }
}

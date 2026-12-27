//! Multi-start `L-BFGS-B` acquisition maximization for `LogEI`, `EI`, `UCB`,
//! and Constrained `LogCEI` / `CEI` over box or trust-region domains with
//! reusable zero-allocation [`AcquisitionWorkspace`] (`LbfgsBWorkspace` +
//! `SurrogateWorkspace` reused across all restarts and evaluations!).

use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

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
use minimancer_local::{LbfgsB, LbfgsBOptions, LbfgsBWorkspace};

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

/// Reusable scratch buffers guaranteeing **zero warm-loop heap allocations**
/// across multi-start QMC screening and `L-BFGS-B` acquisition refinement!
pub struct AcquisitionWorkspace {
    dim: usize,
    max_restarts: usize,
    surrogate_ws: SurrogateWorkspace,
    lbfgs_ws: LbfgsBWorkspace,
    pt_buf: Vec<f64>,
    top_pts: Vec<f64>,
    top_scores: Vec<f64>,
    obj_mean_grad: Vec<f64>,
    obj_sd_grad: Vec<f64>,
    c_specs: Vec<ConstraintSpec>,
    c_mean_grads: Vec<f64>,
    c_sd_grads: Vec<f64>,
    best_x: Vec<f64>,
}

impl AcquisitionWorkspace {
    /// Pre-allocate scratch for `dim` variables, up to `max_obs_rows` surrogate
    /// rows, `max_constraints` inequality constraints, and `max_restarts` local restarts.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0`.
    pub fn with_capacity(
        dim: usize,
        max_obs_rows: usize,
        max_constraints: usize,
        max_restarts: usize,
    ) -> Result<Self> {
        let mr = max_restarts.max(1);
        let lbfgs_ws = LbfgsBWorkspace::new(dim, 8)?;

        Ok(Self {
            dim,
            max_restarts: mr,
            surrogate_ws: SurrogateWorkspace::with_capacity(max_obs_rows.max(16), dim),
            lbfgs_ws,
            pt_buf: vec![0.0_f64; dim],
            top_pts: vec![0.0_f64; mr * dim],
            top_scores: vec![f64::NEG_INFINITY; mr],
            obj_mean_grad: vec![0.0_f64; dim],
            obj_sd_grad: vec![0.0_f64; dim],
            c_specs: Vec::with_capacity(max_constraints),
            c_mean_grads: vec![0.0_f64; max_constraints * dim],
            c_sd_grads: vec![0.0_f64; max_constraints * dim],
            best_x: vec![0.0_f64; dim],
        })
    }

    /// Borrow the best point found by the most recent [`maximize_acquisition_with_workspace`] call.
    #[inline]
    #[must_use]
    pub fn best_x(&self) -> &[f64] {
        &self.best_x
    }

    fn ensure_constraints(&mut self, n_cons: usize) {
        if self.c_specs.capacity() < n_cons {
            self.c_specs.reserve(n_cons - self.c_specs.len());
        }

        let need = n_cons * self.dim;

        if self.c_mean_grads.len() < need {
            self.c_mean_grads.resize(need, 0.0);
        }

        if self.c_sd_grads.len() < need {
            self.c_sd_grads.resize(need, 0.0);
        }
    }

    fn ensure_restarts(&mut self, k: usize) {
        if k > self.max_restarts {
            self.max_restarts = k;
            self.top_pts.resize(k * self.dim, 0.0);
            self.top_scores.resize(k, f64::NEG_INFINITY);
        }
    }
}

/// Maximize scalar or constrained acquisition over `bounds` using QMC/RNG
/// screening followed by exact-gradient multi-start `L-BFGS-B`, reusing `ws`
/// with **zero warm-loop heap allocations** (writing the optimum into `ws.best_x()`).
///
/// # Errors
///
/// Propagates surrogate prediction or dimension errors.
#[allow(clippy::too_many_arguments)]
pub fn maximize_acquisition_with_workspace(
    obj_surrogate: &SurrogateModel,
    constraint_surrogates: &[SurrogateModel],
    best_feasible: Option<f64>,
    kind: AcquisitionKind,
    bounds: &Bounds,
    extra_seeds: &[&[f64]],
    opts: AcquisitionOptOptions,
    seed: u64,
    mut qmc: Option<&mut OwenSobol>,
    ws: &mut AcquisitionWorkspace,
) -> Result<f64> {
    let dim = bounds.dim();
    let lo = bounds.lower();
    let hi = bounds.upper();
    let k_restarts = opts.num_restarts.max(1);
    let n_screen = opts.num_screen_samples.max(k_restarts).max(32);

    ws.ensure_restarts(k_restarts);
    ws.ensure_constraints(constraint_surrogates.len());

    let mut top_len = 0_usize;
    let mut min_top_score = f64::NEG_INFINITY;
    let mut rng = CounterRng::new(seed);

    // 1. Streaming top-K screening (zero Vec<(Vec<f64>, f64)> allocations!).
    for _ in 0..n_screen {
        if let Some(seq) = qmc.as_deref_mut() {
            if seq.next_into(&mut ws.pt_buf[..dim]).is_err() {
                for slot in &mut ws.pt_buf[..dim] {
                    *slot = rng.next_f64();
                }
            }
        } else {
            for slot in &mut ws.pt_buf[..dim] {
                *slot = rng.next_f64();
            }
        }

        for j in 0..dim {
            ws.pt_buf[j] = lo[j] + ws.pt_buf[j] * (hi[j] - lo[j]);
        }

        if let Ok(val) = eval_acq_scalar(
            obj_surrogate,
            constraint_surrogates,
            best_feasible,
            kind,
            &ws.pt_buf[..dim],
            &mut ws.surrogate_ws,
            &mut ws.c_specs,
        ) && val.is_finite()
            && (top_len < k_restarts || val > min_top_score)
        {
            min_top_score = insert_top_k(
                dim,
                k_restarts,
                &ws.pt_buf[..dim],
                val,
                &mut ws.top_pts,
                &mut ws.top_scores,
                &mut top_len,
            );
        }
    }

    for &extra in extra_seeds {
        if extra.len() == dim {
            for j in 0..dim {
                ws.pt_buf[j] = extra[j].clamp(lo[j], hi[j]);
            }

            if let Ok(val) = eval_acq_scalar(
                obj_surrogate,
                constraint_surrogates,
                best_feasible,
                kind,
                &ws.pt_buf[..dim],
                &mut ws.surrogate_ws,
                &mut ws.c_specs,
            ) && val.is_finite()
                && (top_len < k_restarts || val > min_top_score)
            {
                min_top_score = insert_top_k(
                    dim,
                    k_restarts,
                    &ws.pt_buf[..dim],
                    val,
                    &mut ws.top_pts,
                    &mut ws.top_scores,
                    &mut top_len,
                );
            }
        }
    }

    if top_len == 0 {
        for j in 0..dim {
            ws.best_x[j] = 0.5 * (lo[j] + hi[j]);
        }

        return Ok(f64::NEG_INFINITY);
    }

    // Sort retained top-K seeds descending by score in place (zero allocs, deterministic restart order).
    for i in 1..top_len {
        let mut j = i;

        while j > 0 && ws.top_scores[j] > ws.top_scores[j - 1] {
            ws.top_scores.swap(j, j - 1);

            for c in 0..dim {
                ws.top_pts.swap(j * dim + c, (j - 1) * dim + c);
            }

            j -= 1;
        }
    }

    ws.best_x.copy_from_slice(&ws.top_pts[0..dim]);
    let mut best_val = ws.top_scores[0];

    // 2. Refine the top `top_len` seeds reusing ONE `LbfgsBWorkspace` and `SurrogateWorkspace`!
    let lbfgs = LbfgsB::new(LbfgsBOptions {
        memory: 8,
        max_iterations: opts.lbfgs_max_iters,
        grad_tol: 1e-8,
        ftol: 1e-12,
        ..LbfgsBOptions::default()
    });

    // Borrow scratch slices cleanly via RefCell (pure safe Rust, zero allocations!).
    let scratch_cell = RefCell::new(AcqEvalScratch {
        surrogate_ws: &mut ws.surrogate_ws,
        obj_mean_grad: &mut ws.obj_mean_grad,
        obj_sd_grad: &mut ws.obj_sd_grad,
        c_specs: &mut ws.c_specs,
        c_mean_grads: &mut ws.c_mean_grads,
        c_sd_grads: &mut ws.c_sd_grads,
    });

    let neg_acq = NegAcqObjective {
        dim,
        obj_surrogate,
        constraint_surrogates,
        best_feasible,
        kind,
        bounds,
        scratch: &scratch_cell,
    };

    for r in 0..top_len {
        let start = &ws.top_pts[r * dim..(r + 1) * dim];

        if let Ok(summary) =
            lbfgs.solve_in_place(&neg_acq, start, Some(bounds), &NoStop, &mut ws.lbfgs_ws)
        {
            let score = -summary.value;

            if score.is_finite() && score > best_val {
                best_val = score;
                ws.best_x.copy_from_slice(ws.lbfgs_ws.current_x());
            }
        }
    }

    Ok(best_val)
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
    let max_obs = obj_surrogate
        .obs_rows()
        .max(
            constraint_surrogates
                .iter()
                .map(SurrogateModel::obs_rows)
                .max()
                .unwrap_or(0),
        )
        .max(64);
    let mut ws = AcquisitionWorkspace::with_capacity(
        dim,
        max_obs,
        constraint_surrogates.len(),
        opts.num_restarts.max(1),
    )?;
    let mut qmc = if dim <= 1024 {
        OwenSobol::new(dim, seed).ok()
    } else {
        None
    };
    let extra_refs: Vec<&[f64]> = extra_seeds.iter().map(Vec::as_slice).collect();

    let best_val = maximize_acquisition_with_workspace(
        obj_surrogate,
        constraint_surrogates,
        best_feasible,
        kind,
        &bounds,
        &extra_refs,
        opts,
        seed,
        qmc.as_mut(),
        &mut ws,
    )?;

    Ok((ws.best_x, best_val))
}

#[inline]
fn insert_top_k(
    dim: usize,
    k: usize,
    pt: &[f64],
    score: f64,
    top_pts: &mut [f64],
    top_scores: &mut [f64],
    len: &mut usize,
) -> f64 {
    if *len < k {
        let slot = *len;
        top_pts[slot * dim..(slot + 1) * dim].copy_from_slice(pt);
        top_scores[slot] = score;
        *len += 1;

        if *len < k {
            return f64::NEG_INFINITY;
        }
    } else {
        let mut min_idx = 0_usize;
        let mut min_s = top_scores[0];

        for (i, &s) in top_scores.iter().enumerate().take(*len).skip(1) {
            if s < min_s {
                min_s = s;
                min_idx = i;
            }
        }

        if score <= min_s {
            return min_s;
        }

        top_pts[min_idx * dim..(min_idx + 1) * dim].copy_from_slice(pt);
        top_scores[min_idx] = score;
    }

    let mut min_s = top_scores[0];

    for &s in top_scores.iter().take(*len).skip(1) {
        if s < min_s {
            min_s = s;
        }
    }

    min_s
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_acq_scalar(
    obj_surrogate: &SurrogateModel,
    constraint_surrogates: &[SurrogateModel],
    best_feasible: Option<f64>,
    kind: AcquisitionKind,
    x: &[f64],
    ws: &mut SurrogateWorkspace,
    specs_buf: &mut Vec<ConstraintSpec>,
) -> Result<f64> {
    if !constraint_surrogates.is_empty() {
        let Some(f_best) = best_feasible else {
            // Phase-I feasibility search: maximize sum_j log P(g_j(x) <= 0)
            // with a smooth prior-variance floor so near-zero posterior variance spikes
            // around infeasible sites cannot trap L-BFGS-B!
            let mut log_p_sum = 0.0_f64;

            for cg in constraint_surrogates {
                let pred = cg.predict_with_workspace(x, ws)?;
                let floor_var = 2.5e-3 * cg.kernel().variance().max(1e-12);
                let sd = (pred.variance + floor_var).sqrt();
                let z = -pred.mean / sd;
                log_p_sum += log_normal_cdf_approx(z);
            }

            return Ok(log_p_sum);
        };

        let obj_pred = obj_surrogate.predict_with_workspace(x, ws)?;
        let sd = obj_pred.std_dev.max(1e-9);
        specs_buf.clear();

        for cg in constraint_surrogates {
            let cp = cg.predict_with_workspace(x, ws)?;
            specs_buf.push(ConstraintSpec {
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
            specs_buf,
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

struct AcqEvalScratch<'a> {
    surrogate_ws: &'a mut SurrogateWorkspace,
    obj_mean_grad: &'a mut [f64],
    obj_sd_grad: &'a mut [f64],
    c_specs: &'a mut Vec<ConstraintSpec>,
    c_mean_grads: &'a mut [f64],
    c_sd_grads: &'a mut [f64],
}

struct NegAcqObjective<'a, 'b> {
    dim: usize,
    obj_surrogate: &'a SurrogateModel,
    constraint_surrogates: &'a [SurrogateModel],
    best_feasible: Option<f64>,
    kind: AcquisitionKind,
    bounds: &'a Bounds,
    scratch: &'b RefCell<AcqEvalScratch<'a>>,
}

impl Objective for NegAcqObjective<'_, '_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut guard = self.scratch.borrow_mut();
        let sc = &mut *guard;
        let val = eval_acq_scalar(
            self.obj_surrogate,
            self.constraint_surrogates,
            self.best_feasible,
            self.kind,
            x,
            sc.surrogate_ws,
            sc.c_specs,
        )?;
        Ok(-val)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let d = self.dim;
        grad_out[..d].fill(0.0);
        let mut guard = self.scratch.borrow_mut();
        let sc = &mut *guard;

        if !self.constraint_surrogates.is_empty() {
            let Some(f_best) = self.best_feasible else {
                // Phase-I feasibility search with exact zero-alloc gradient and smooth variance floor.
                let mut total = 0.0_f64;

                for cg in self.constraint_surrogates {
                    let pred = cg.predict_with_gradient_with_workspace(x, sc.surrogate_ws)?;
                    let floor_var = 2.5e-3 * cg.kernel().variance().max(1e-12);
                    let sd = (pred.variance + floor_var).sqrt();
                    let z = -pred.mean / sd;
                    let (log_p, dlogp_dz) = log_normal_cdf_and_deriv(z);

                    total += log_p;
                    let d_mu = -dlogp_dz / sd;
                    let d_var = -0.5 * dlogp_dz * z / (sd * sd);
                    let mg = sc.surrogate_ws.mean_grad(d);
                    let vg = sc.surrogate_ws.variance_grad(d);

                    for i in 0..d {
                        grad_out[i] -= d_mu * mg[i] + d_var * vg[i];
                    }
                }

                return Ok(-total);
            };

            let obj_pred = self
                .obj_surrogate
                .predict_with_gradient_with_workspace(x, sc.surrogate_ws)?;
            let obj_sd = obj_pred.std_dev.max(1e-9);
            sc.obj_mean_grad[..d].copy_from_slice(sc.surrogate_ws.mean_grad(d));
            sc.obj_sd_grad[..d].copy_from_slice(sc.surrogate_ws.std_dev_grad(d));

            sc.c_specs.clear();

            for (j, cg) in self.constraint_surrogates.iter().enumerate() {
                let cp = cg.predict_with_gradient_with_workspace(x, sc.surrogate_ws)?;
                sc.c_specs.push(ConstraintSpec {
                    mean: cp.mean,
                    std: cp.std_dev.max(1e-9),
                    threshold: 0.0,
                    sense: ConstraintSense::LessOrEqual,
                });
                sc.c_mean_grads[j * d..(j + 1) * d].copy_from_slice(sc.surrogate_ws.mean_grad(d));
                sc.c_sd_grads[j * d..(j + 1) * d].copy_from_slice(sc.surrogate_ws.std_dev_grad(d));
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
                sc.c_specs,
            )
            .map_err(|_| minimancer_core::Error::NonFinite)?;

            for i in 0..d {
                grad_out[i] -=
                    cei.d_obj_mean * sc.obj_mean_grad[i] + cei.d_obj_std * sc.obj_sd_grad[i];
            }

            for j in 0..self.constraint_surrogates.len() {
                let dm = cei.d_constraint_means[j];
                let ds = cei.d_constraint_stds[j];
                let mg = &sc.c_mean_grads[j * d..(j + 1) * d];
                let sg = &sc.c_sd_grads[j * d..(j + 1) * d];

                for i in 0..d {
                    grad_out[i] -= dm * mg[i] + ds * sg[i];
                }
            }

            return Ok(-cei.value);
        }

        let obj_pred = self
            .obj_surrogate
            .predict_with_gradient_with_workspace(x, sc.surrogate_ws)?;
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

        let mg = sc.surrogate_ws.mean_grad(d);
        let sg = sc.surrogate_ws.std_dev_grad(d);

        for i in 0..d {
            grad_out[i] = -(acq.d_mean * mg[i] + acq.d_std * sg[i]);
        }

        Ok(-acq.value)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(self.bounds)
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

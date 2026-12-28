//! Ask-tell projected L-BFGS-B local polish state machine for
//! [`crate::DifferentialEvolution`] (`SHADE` / `L-SHADE`).
//!
//! Operates strictly through the [`minimancer_core::AskTellSolver`] candidate
//! protocol in unit space `[0, 1]^d` using 3-point central/boundary finite
//! differences (providing both second-order accurate gradients and free diagonal
//! Hessian curvature on iteration 0), two-loop L-BFGS curvature updates, and
//! projected Armijo backtracking line search.
//!
//! Because every evaluation passes through `ask`/`tell` with purely deterministic
//! arithmetic, polish trajectories are 100% bit-identical across synchronous,
//! single-threaded parallel, and multi-threaded `cauldrun` execution, and
//! round-trip cleanly through `serde` checkpoints even mid-polish.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

/// Role of a pending candidate emitted by [`DePolishState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum PolishCandidateKind {
    /// Central or 3-point boundary finite-difference probe `idx` (`0..2*dim`).
    GradProbe(usize),
    /// Projected line-search trial `idx` in the current wave.
    LineTrial(usize),
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum PolishPhase {
    EvalGrad {
        next_probe: usize,
        probes_done: usize,
        failed: bool,
        f_plus: Vec<Option<f64>>,
        f_minus: Vec<Option<f64>>,
        h_used: Vec<f64>,
        /// `0` = central `[x+h, x-h]`, `+1` = forward `[x+h, x+2h]`, `-1` = backward `[x-h, x-2h]`.
        stencil: Vec<i8>,
    },
    LineSearch {
        dir: Vec<f64>,
        /// Optional fresh local diagonal-Newton direction evaluated alongside the
        /// full L-BFGS step on wave 0 (+1 eval) so separable basins snap to
        /// machine precision without being slowed by stale nonlinear secants.
        alt_dir: Option<Vec<f64>>,
        g_dot_dir: f64,
        wave: usize,
        alphas: Vec<f64>,
        next_trial: usize,
        trials_done: usize,
        best_f: Option<f64>,
        best_alpha: f64,
        best_x: Vec<f64>,
    },
}

/// Complete serializable state for one ask-tell projected L-BFGS-B local polish episode.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct DePolishState {
    dim: usize,
    x: Vec<f64>,
    f: f64,
    x_prev: Vec<f64>,
    g_prev: Vec<f64>,
    g: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(default))]
    diag_h_prev: Vec<f64>,
    diag_h: Vec<f64>,
    iter: usize,
    max_iters: usize,
    h_step: f64,
    s_hist: Vec<Vec<f64>>,
    y_hist: Vec<Vec<f64>>,
    rho_hist: Vec<f64>,
    phase: PolishPhase,
    finished: bool,
}

impl DePolishState {
    const LBFGS_MEMORY: usize = 8;

    /// Start a new polish episode at feasible unit-space point `x0` with value `f0`.
    pub(crate) fn new(x0: Vec<f64>, f0: f64, max_iters: usize) -> Self {
        let dim = x0.len();
        let h_step = 1.0e-5_f64;
        let phase = Self::make_grad_phase(&x0, h_step);

        Self {
            dim,
            x: x0,
            f: f0,
            x_prev: Vec::new(),
            g_prev: Vec::new(),
            g: vec![0.0; dim],
            diag_h_prev: Vec::new(),
            diag_h: vec![0.0; dim],
            iter: 0,
            max_iters: max_iters.max(1),
            h_step,
            s_hist: Vec::with_capacity(Self::LBFGS_MEMORY),
            y_hist: Vec::with_capacity(Self::LBFGS_MEMORY),
            rho_hist: Vec::with_capacity(Self::LBFGS_MEMORY),
            phase,
            finished: false,
        }
    }

    #[inline]
    pub(crate) const fn is_finished(&self) -> bool {
        self.finished
    }

    fn make_grad_phase(x: &[f64], h_base: f64) -> PolishPhase {
        let dim = x.len();
        let mut h_used = vec![h_base; dim];
        let mut stencil = vec![0_i8; dim];

        for j in 0..dim {
            let xj = x[j];

            if xj >= h_base && xj <= 1.0 - h_base {
                stencil[j] = 0;
                h_used[j] = h_base;
            } else if xj < h_base {
                stencil[j] = 1;
                h_used[j] = h_base.min(0.45 * (1.0 - xj)).max(1e-8);
            } else {
                stencil[j] = -1;
                h_used[j] = h_base.min(0.45 * xj).max(1e-8);
            }
        }

        PolishPhase::EvalGrad {
            next_probe: 0,
            probes_done: 0,
            failed: false,
            f_plus: vec![None; dim],
            f_minus: vec![None; dim],
            h_used,
            stencil,
        }
    }

    /// Emit up to `max_count` unit-space probe candidates for the current polish phase.
    pub(crate) fn ask(&mut self, max_count: usize) -> Vec<(Vec<f64>, PolishCandidateKind)> {
        if self.finished || max_count == 0 {
            return Vec::new();
        }

        let dim = self.dim;
        let mut out = Vec::new();

        match &mut self.phase {
            PolishPhase::EvalGrad {
                next_probe,
                h_used,
                stencil,
                ..
            } => {
                let total = 2 * dim;

                while out.len() < max_count && *next_probe < total {
                    let probe_idx = *next_probe;
                    *next_probe += 1;

                    let axis = probe_idx / 2;
                    let is_second = (probe_idx & 1) == 1;
                    let h = h_used[axis];
                    let mut u = self.x.clone();

                    u[axis] = match (stencil[axis], is_second) {
                        (0, false) => (self.x[axis] + h).clamp(0.0, 1.0),
                        (0, true) => (self.x[axis] - h).clamp(0.0, 1.0),
                        (1, false) => (self.x[axis] + h).clamp(0.0, 1.0),
                        (1, true) => (self.x[axis] + 2.0 * h).clamp(0.0, 1.0),
                        (_, false) => (self.x[axis] - h).clamp(0.0, 1.0),
                        (_, true) => (self.x[axis] - 2.0 * h).clamp(0.0, 1.0),
                    };

                    out.push((u, PolishCandidateKind::GradProbe(probe_idx)));
                }
            }
            PolishPhase::LineSearch {
                dir,
                alt_dir,
                wave,
                alphas,
                next_trial,
                ..
            } => {
                let has_alt = *wave == 0 && alt_dir.is_some();
                let total_trials = alphas.len() + usize::from(has_alt);

                while out.len() < max_count && *next_trial < total_trials {
                    let idx = *next_trial;
                    *next_trial += 1;

                    let mut u = vec![0.0_f64; dim];

                    if idx < alphas.len() {
                        let alpha = alphas[idx];

                        for j in 0..dim {
                            u[j] = (self.x[j] + alpha * dir[j]).clamp(0.0, 1.0);
                        }
                    } else if let Some(ad) = alt_dir {
                        for j in 0..dim {
                            u[j] = (self.x[j] + ad[j]).clamp(0.0, 1.0);
                        }
                    }

                    out.push((u, PolishCandidateKind::LineTrial(idx)));
                }
            }
        }

        out
    }

    /// Record one completed candidate evaluation and advance the state machine
    /// when the current phase finishes.
    pub(crate) fn tell_one(
        &mut self,
        kind: PolishCandidateKind,
        unit: &[f64],
        value: f64,
        feasible: bool,
    ) {
        if self.finished {
            return;
        }

        let valid = feasible && value.is_finite();

        let grad_ready = match (&mut self.phase, kind) {
            (
                PolishPhase::EvalGrad {
                    probes_done,
                    failed,
                    f_plus,
                    f_minus,
                    ..
                },
                PolishCandidateKind::GradProbe(probe_idx),
            ) => {
                let axis = probe_idx / 2;

                if valid && axis < self.dim {
                    if (probe_idx & 1) == 0 {
                        f_plus[axis] = Some(value);
                    } else {
                        f_minus[axis] = Some(value);
                    }
                } else {
                    *failed = true;
                }

                *probes_done += 1;
                *probes_done >= 2 * self.dim
            }
            (
                PolishPhase::LineSearch {
                    alt_dir,
                    wave,
                    alphas,
                    trials_done,
                    best_f,
                    best_alpha,
                    best_x,
                    ..
                },
                PolishCandidateKind::LineTrial(idx),
            ) => {
                let has_alt = *wave == 0 && alt_dir.is_some();
                let total_trials = alphas.len() + usize::from(has_alt);

                if valid && idx < total_trials && best_f.is_none_or(|bf| value < bf) {
                    *best_f = Some(value);
                    *best_alpha = if idx < alphas.len() { alphas[idx] } else { 1.0 };
                    best_x.clear();
                    best_x.extend_from_slice(unit);
                }

                *trials_done += 1;

                if *trials_done >= total_trials {
                    self.advance_line_search();
                }

                false
            }
            _ => false,
        };

        if grad_ready {
            self.advance_after_grad();
        }
    }

    fn advance_after_grad(&mut self) {
        let dim = self.dim;

        let (failed, f_plus, f_minus, h_used, stencil) = match &self.phase {
            PolishPhase::EvalGrad {
                failed,
                f_plus,
                f_minus,
                h_used,
                stencil,
                ..
            } => (
                *failed,
                f_plus.clone(),
                f_minus.clone(),
                h_used.clone(),
                stencil.clone(),
            ),
            PolishPhase::LineSearch { .. } => return,
        };

        if failed {
            self.finished = true;
            return;
        }

        let f0 = self.f;

        for j in 0..dim {
            let h = h_used[j];
            let (Some(f1), Some(f2)) = (f_plus[j], f_minus[j]) else {
                self.finished = true;
                return;
            };

            if !f1.is_finite() || !f2.is_finite() {
                self.finished = true;
                return;
            }

            let (gj, hjj) = match stencil[j] {
                0 => ((f1 - f2) / (2.0 * h), (f1 - 2.0 * f0 + f2) / (h * h)),
                1 => (
                    (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h),
                    (f0 - 2.0 * f1 + f2) / (h * h),
                ),
                _ => (
                    (3.0 * f0 - 4.0 * f1 + f2) / (2.0 * h),
                    (f0 - 2.0 * f1 + f2) / (h * h),
                ),
            };

            if !gj.is_finite() {
                self.finished = true;
                return;
            }

            self.g[j] = gj;
            self.diag_h[j] = if hjj.is_finite() { hjj } else { 0.0 };
        }

        // Record L-BFGS curvature pair (s, y) from the previous accepted step.
        if !self.x_prev.is_empty() && !self.g_prev.is_empty() {
            let mut s = vec![0.0_f64; dim];
            let mut y = vec![0.0_f64; dim];
            let mut sy = 0.0_f64;
            let mut ss = 0.0_f64;
            let mut yy = 0.0_f64;

            for j in 0..dim {
                s[j] = self.x[j] - self.x_prev[j];
                y[j] = self.g[j] - self.g_prev[j];
                sy += s[j] * y[j];
                ss += s[j] * s[j];
                yy += y[j] * y[j];
            }

            if sy > 1e-14 * (ss * yy).sqrt() && sy.is_finite() {
                if self.s_hist.len() == Self::LBFGS_MEMORY {
                    self.s_hist.remove(0);
                    self.y_hist.remove(0);
                    self.rho_hist.remove(0);
                }

                self.s_hist.push(s);
                self.y_hist.push(y);
                self.rho_hist.push(1.0 / sy);
            }
        }

        // Check projected gradient optimality on [0, 1]^d.
        let mut pg_inf = 0.0_f64;

        for j in 0..dim {
            let active_lo = self.x[j] <= 1e-15 && self.g[j] > 0.0;
            let active_hi = self.x[j] >= 1.0 - 1e-15 && self.g[j] < 0.0;

            if !active_lo && !active_hi {
                pg_inf = pg_inf.max(self.g[j].abs());
            }
        }

        if pg_inf <= 1e-10 * (1.0 + self.f.abs()) {
            self.finished = true;
            return;
        }

        let (dir, alt_dir, g_dot_dir) = self.compute_search_direction();

        if !g_dot_dir.is_finite() || g_dot_dir >= 0.0 {
            self.finished = true;
            return;
        }

        // First wave evaluates the full unit L-BFGS step (plus optional fresh
        // diagonal-Newton trial when L-BFGS history is active).
        self.phase = PolishPhase::LineSearch {
            dir,
            alt_dir,
            g_dot_dir,
            wave: 0,
            alphas: vec![1.0],
            next_trial: 0,
            trials_done: 0,
            best_f: None,
            best_alpha: 0.0,
            best_x: Vec::new(),
        };
    }

    fn compute_search_direction(&self) -> (Vec<f64>, Option<Vec<f64>>, f64) {
        let dim = self.dim;
        let mut free = vec![true; dim];
        let mut g_free = vec![0.0_f64; dim];

        for j in 0..dim {
            let active_lo = self.x[j] <= 1e-15 && self.g[j] > 0.0;
            let active_hi = self.x[j] >= 1.0 - 1e-15 && self.g[j] < 0.0;

            if active_lo || active_hi {
                free[j] = false;
            } else {
                g_free[j] = self.g[j];
            }
        }

        // Build safe positive diagonal inverse-Hessian preconditioner from the
        // 3-point central/boundary stencil whenever curvature is well-conditioned.
        let mut pos_h: Vec<f64> = (0..dim)
            .filter(|&j| free[j] && self.diag_h[j] > 1e-8)
            .map(|j| self.diag_h[j])
            .collect();
        let inv_diag: Option<Vec<f64>> = if !pos_h.is_empty() {
            pos_h.sort_by(f64::total_cmp);
            let med_h = pos_h[pos_h.len() / 2];
            let h_floor = (1e-3 * med_h).max(1e-6);
            let h_ceil = (1e6 * med_h).max(1e6);
            let mut d = vec![0.0_f64; dim];

            for j in 0..dim {
                if free[j] {
                    let hj = if self.diag_h[j] > h_floor {
                        self.diag_h[j].min(h_ceil)
                    } else {
                        med_h
                    };
                    d[j] = 1.0 / hj;
                }
            }

            Some(d)
        } else {
            None
        };

        let mut dir = vec![0.0_f64; dim];

        if self.s_hist.is_empty() {
            // Iteration 0: safeguarded diagonal-Newton step from free 3-point curvature.
            if let Some(ref inv_d) = inv_diag {
                for j in 0..dim {
                    if free[j] {
                        dir[j] = -g_free[j] * inv_d[j];
                    }
                }
            } else {
                let g_norm: f64 = g_free.iter().map(|&v| v * v).sum::<f64>().sqrt();
                let scale = if g_norm > 1.0 { 0.05 / g_norm } else { 0.05 };

                for j in 0..dim {
                    if free[j] {
                        dir[j] = -scale * g_free[j];
                    }
                }
            }
        } else {
            // Diagonally preconditioned projected L-BFGS two-loop recursion on
            // the free subspace: exact on separable basins while learning full
            // off-diagonal curvature via (s, y) pairs on coupled valleys.
            let m = self.s_hist.len();
            let mut q = g_free.clone();
            let mut alpha = vec![0.0_f64; m];

            for i in (0..m).rev() {
                let mut dot = 0.0_f64;

                for j in 0..dim {
                    if free[j] {
                        dot += self.s_hist[i][j] * q[j];
                    }
                }

                alpha[i] = self.rho_hist[i] * dot;

                for j in 0..dim {
                    if free[j] {
                        q[j] -= alpha[i] * self.y_hist[i][j];
                    }
                }
            }

            let mut r = vec![0.0_f64; dim];

            if let Some(ref inv_d) = inv_diag {
                for j in 0..dim {
                    if free[j] {
                        r[j] = inv_d[j] * q[j];
                    }
                }
            } else {
                let last = m - 1;
                let mut sy = 0.0_f64;
                let mut yy = 0.0_f64;

                for j in 0..dim {
                    if free[j] {
                        sy += self.s_hist[last][j] * self.y_hist[last][j];
                        yy += self.y_hist[last][j] * self.y_hist[last][j];
                    }
                }

                let gamma = if sy > 1e-16 && yy > 1e-16 {
                    (sy / yy).clamp(1e-10, 1e6)
                } else {
                    1.0
                };

                for j in 0..dim {
                    if free[j] {
                        r[j] = gamma * q[j];
                    }
                }
            }

            for i in 0..m {
                let mut dot = 0.0_f64;

                for j in 0..dim {
                    if free[j] {
                        dot += self.y_hist[i][j] * r[j];
                    }
                }

                let beta = self.rho_hist[i] * dot;

                for j in 0..dim {
                    if free[j] {
                        r[j] += self.s_hist[i][j] * (alpha[i] - beta);
                    }
                }
            }

            for j in 0..dim {
                if free[j] {
                    dir[j] = -r[j];
                }
            }
        }

        // Verify strict descent; fall back to scaled negative gradient if needed.
        let mut g_dot_dir: f64 = (0..dim).map(|j| self.g[j] * dir[j]).sum();

        if !g_dot_dir.is_finite() || g_dot_dir >= -1e-15 {
            let g_norm: f64 = g_free.iter().map(|&v| v * v).sum::<f64>().sqrt();

            if g_norm <= 1e-15 {
                return (vec![0.0; dim], None, 0.0);
            }

            let scale = (0.02 / g_norm).min(1.0);

            for j in 0..dim {
                dir[j] = if free[j] { -scale * g_free[j] } else { 0.0 };
            }

            g_dot_dir = (0..dim).map(|j| self.g[j] * dir[j]).sum();
        }

        // Cap step infinity norm inside [0, 1]^d so local polish never jumps across basins.
        let max_step = 0.18_f64;
        let dir_inf = dir.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

        if dir_inf > max_step {
            let s = max_step / dir_inf;

            for v in &mut dir {
                *v *= s;
            }

            g_dot_dir *= s;
        }

        // When L-BFGS history is active and fresh positive diagonal curvature is
        // available, also propose a safeguarded diagonal Halley / Newton step
        // (using the exact cubic Hermite third-derivative estimate from
        // (x_prev, g_prev, diag_h_prev) and (x, g, diag_h) at zero extra evals).
        let alt_dir = if !self.s_hist.is_empty()
            && let Some(ref inv_d) = inv_diag
        {
            let has_hermite = self.x_prev.len() == dim
                && self.g_prev.len() == dim
                && self.diag_h_prev.len() == dim;
            let mut d_alt = vec![0.0_f64; dim];

            for j in 0..dim {
                if !free[j] {
                    continue;
                }

                let gj = g_free[j];
                let h1 = 1.0 / inv_d[j];
                let d_newton = -gj / h1;
                let mut dj = d_newton;

                if has_hermite && self.diag_h[j] > 0.0 && self.diag_h_prev[j] > 0.0 {
                    let sj = self.x[j] - self.x_prev[j];

                    if sj.abs() > 1e-8 && gj != 0.0 {
                        // Exact cubic Hermite interpolant p(t) of f'(x_prev + t * sj)
                        // matching (g0, sj*h0) at t=0 and (gj, sj*h1) at t=1.
                        let g0 = self.g_prev[j];
                        let h0 = self.diag_h_prev[j];
                        let c0 = g0;
                        let c1 = sj * h0;
                        let c2 = 3.0 * (gj - g0) - sj * (2.0 * h0 + h1);
                        let c3 = 2.0 * (g0 - gj) + sj * (h0 + h1);

                        let mut t = 1.0 + d_newton / sj;
                        let mut ok = t.is_finite();

                        for _ in 0..5 {
                            if !ok {
                                break;
                            }

                            let pt = ((c3 * t + c2) * t + c1) * t + c0;
                            let dpt = (3.0 * c3 * t + 2.0 * c2) * t + c1;

                            if !dpt.is_finite() || dpt.abs() <= 1e-18 {
                                ok = false;
                                break;
                            }

                            t -= pt / dpt;
                            ok = t.is_finite();
                        }

                        if ok {
                            let d_hermite = (t - 1.0) * sj;
                            let ratio = d_hermite / d_newton;

                            if ratio.is_finite() && (0.5..=1.5).contains(&ratio) {
                                dj = d_hermite;
                            }
                        }
                    }
                }

                d_alt[j] = dj;
            }

            let alt_inf = d_alt.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

            if alt_inf > max_step {
                let s = max_step / alt_inf;

                for v in &mut d_alt {
                    *v *= s;
                }
            }

            let diff_inf = dir
                .iter()
                .zip(&d_alt)
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
            let g_dot_alt: f64 = (0..dim).map(|j| self.g[j] * d_alt[j]).sum();

            if g_dot_alt.is_finite() && g_dot_alt < -1e-15 && diff_inf > 1e-4 * dir_inf.max(1e-12) {
                Some(d_alt)
            } else {
                None
            }
        } else {
            None
        };

        (dir, alt_dir, g_dot_dir)
    }

    fn advance_line_search(&mut self) {
        let (dir, g_dot_dir, wave, best_f, best_alpha, best_x) = match &self.phase {
            PolishPhase::LineSearch {
                dir,
                g_dot_dir,
                wave,
                best_f,
                best_alpha,
                best_x,
                ..
            } => (
                dir.clone(),
                *g_dot_dir,
                *wave,
                *best_f,
                *best_alpha,
                best_x.clone(),
            ),
            PolishPhase::EvalGrad { .. } => return,
        };

        let (armijo, strict_improve) = match best_f {
            Some(bf) if bf.is_finite() && !best_x.is_empty() => {
                (bf <= self.f + 1e-4 * best_alpha * g_dot_dir, bf < self.f)
            }
            _ => (false, false),
        };

        if let Some(bf) = best_f
            && (armijo || (wave >= 2 && strict_improve))
        {
            let f_old = self.f;
            let mut step_inf = 0.0_f64;

            for j in 0..self.dim {
                step_inf = step_inf.max((best_x[j] - self.x[j]).abs());
            }

            self.x_prev = self.x.clone();
            self.g_prev = self.g.clone();
            self.diag_h_prev = self.diag_h.clone();
            self.x = best_x;
            self.f = bf;
            self.iter += 1;

            let df = (f_old - self.f).abs();
            let ftol = 1e-14 * (1.0 + f_old.abs());

            if self.iter >= self.max_iters || step_inf <= 1e-12 || df <= ftol {
                self.finished = true;
                return;
            }

            // Keep finite-difference step in the sweet spot [2e-6, 1e-5] where
            // both gradient truncation error and second-derivative cancellation
            // stay minimal even when |f| ~ 100.
            self.h_step = (0.05 * step_inf).clamp(2e-6, 1e-5);
            self.phase = Self::make_grad_phase(&self.x, self.h_step);
            return;
        }

        // Backtracking wave failed to improve on full step -> launch compact parallel backtrack wave.
        let next_alphas = match wave {
            0 => vec![0.5, 0.25, 0.1, 0.02],
            1 => vec![5e-3, 1e-3, 1e-4, 1e-5],
            _ => {
                self.finished = true;
                return;
            }
        };

        self.phase = PolishPhase::LineSearch {
            dir,
            alt_dir: None,
            g_dot_dir,
            wave: wave + 1,
            alphas: next_alphas,
            next_trial: 0,
            trials_done: 0,
            best_f: None,
            best_alpha: 0.0,
            best_x: Vec::new(),
        };
    }
}

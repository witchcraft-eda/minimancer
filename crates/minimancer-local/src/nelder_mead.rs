//! Adaptive Nelder–Mead simplex derivative-free solver (Gao–Han dimension-scaled
//! parameters) with box-bound projection and zero warm-loop heap allocations.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use minimancer_core::{
    Bounds, Error, Objective, OptimizationResult, Result, StopSignal, TerminationReason,
};

/// Configuration for [`NelderMead`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NelderMeadOptions {
    /// Maximum simplex iterations (default `2000`).
    pub max_iterations: usize,
    /// Maximum function evaluations (`0` = unlimited, default `0`).
    pub max_evaluations: usize,
    /// Relative initial simplex step size along nonzero coordinates (default `0.05`).
    pub initial_step_fraction: f64,
    /// Absolute initial simplex step for zero coordinates (default `0.0025`).
    pub initial_zero_step: f64,
    /// Simplex vertex diameter tolerance (default `1e-8`).
    pub x_tol: f64,
    /// Simplex function-value spread tolerance (default `1e-10`).
    pub f_tol: f64,
    /// Use Gao–Han (2012) dimension-adaptive reflection/contraction coefficients (default `true`).
    pub adaptive: bool,
}

impl Default for NelderMeadOptions {
    fn default() -> Self {
        Self {
            max_iterations: 2000,
            max_evaluations: 0,
            initial_step_fraction: 0.05,
            initial_zero_step: 0.0025,
            x_tol: 1e-8,
            f_tol: 1e-10,
            adaptive: true,
        }
    }
}

/// Summary of a zero-allocation [`NelderMead::solve_in_place`] run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NelderMeadStepSummary {
    /// Best objective value $f(x^*)$.
    pub value: f64,
    /// Function evaluations performed.
    pub evaluations: usize,
    /// Iterations completed.
    pub iterations: usize,
    /// Termination status.
    pub termination: TerminationReason,
}

/// Pre-allocated simplex buffers guaranteeing **zero heap allocations** inside
/// warm [`NelderMead`] iterations.
pub struct NelderMeadWorkspace {
    dim: usize,
    vertices: Vec<f64>,
    values: Vec<f64>,
    order: Vec<usize>,
    centroid: Vec<f64>,
    trial: Vec<f64>,
    expanded: Vec<f64>,
    best_x: Vec<f64>,
}

impl NelderMeadWorkspace {
    /// Allocate reusable simplex buffers for `dim` variables.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0`.
    pub fn new(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(Error::InvalidParameter(
                "NelderMeadWorkspace requires dim >= 1",
            ));
        }

        let n_verts = dim + 1;

        Ok(Self {
            dim,
            vertices: vec![0.0_f64; n_verts * dim],
            values: vec![0.0_f64; n_verts],
            order: (0..n_verts).collect(),
            centroid: vec![0.0_f64; dim],
            trial: vec![0.0_f64; dim],
            expanded: vec![0.0_f64; dim],
            best_x: vec![0.0_f64; dim],
        })
    }

    /// Borrow the best point found in the last solve.
    #[inline]
    #[must_use]
    pub fn best_x(&self) -> &[f64] {
        &self.best_x
    }
}

/// Adaptive Nelder–Mead derivative-free local optimizer with box-bound projection.
#[derive(Clone, Copy, Debug, Default)]
pub struct NelderMead {
    options: NelderMeadOptions,
}

impl NelderMead {
    /// Construct a new Nelder–Mead solver with explicit [`NelderMeadOptions`].
    #[must_use]
    pub const fn new(options: NelderMeadOptions) -> Self {
        Self { options }
    }

    /// Borrow active solver options.
    #[inline]
    #[must_use]
    pub const fn options(&self) -> &NelderMeadOptions {
        &self.options
    }

    /// Minimize `problem` starting from `x0`.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions or objective evaluation failures.
    pub fn solve<P, S>(&self, problem: &P, x0: &[f64], stop: &S) -> Result<OptimizationResult>
    where
        P: Objective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let mut ws = NelderMeadWorkspace::new(problem.dim())?;
        let summary = self.solve_in_place(problem, x0, problem.bounds(), stop, &mut ws)?;

        Ok(OptimizationResult {
            x: ws.best_x.clone(),
            value: summary.value,
            grad_norm: f64::NAN,
            constraint_violation: 0.0,
            evaluations: summary.evaluations,
            gradient_evaluations: 0,
            iterations: summary.iterations,
            termination: summary.termination,
        })
    }

    /// Minimize `problem` into a pre-allocated [`NelderMeadWorkspace`] with **zero
    /// heap allocations** during the entire simplex search loop.
    ///
    /// # Errors
    ///
    /// Rejects dimension mismatches or evaluation failures.
    pub fn solve_in_place<P, S>(
        &self,
        problem: &P,
        x0: &[f64],
        bounds: Option<&Bounds>,
        stop: &S,
        ws: &mut NelderMeadWorkspace,
    ) -> Result<NelderMeadStepSummary>
    where
        P: Objective + ?Sized,
        S: StopSignal + ?Sized,
    {
        let n = problem.dim();

        if x0.len() != n || ws.dim != n {
            return Err(Error::DimensionMismatch {
                expected: n,
                actual: x0.len(),
            });
        }

        let n_verts = n + 1;
        let nf = n as f64;
        let alpha = 1.0_f64;
        let (gamma, rho, sigma) = if self.options.adaptive && n >= 2 {
            (1.0 + 2.0 / nf, 0.75 - 1.0 / (2.0 * nf), 1.0 - 1.0 / nf)
        } else {
            (2.0, 0.5, 0.5)
        };

        // Initialize vertex 0 at projected x0.
        ws.vertices[0..n].copy_from_slice(x0);

        if let Some(b) = bounds {
            b.project_into(&mut ws.vertices[0..n]);
        }

        let mut evaluations = 0usize;
        ws.values[0] = problem.eval(&ws.vertices[0..n])?;
        evaluations += 1;

        // Build remaining n axis-aligned simplex vertices inside bounds.
        for j in 0..n {
            let v_off = (j + 1) * n;
            ws.vertices.copy_within(0..n, v_off);

            let base = ws.vertices[j];
            let mut step = if base.abs() > 1e-12 {
                self.options.initial_step_fraction * base.abs()
            } else {
                self.options.initial_zero_step
            };

            if let Some(b) = bounds {
                let lo = b.lower()[j];
                let hi = b.upper()[j];

                if hi.is_finite() && base + step > hi {
                    step = -step;
                }

                if lo.is_finite() && base + step < lo {
                    step = 0.5 * (hi.min(base + step.abs()) - base);
                }

                ws.vertices[v_off + j] = (base + step).clamp(lo, hi);
            } else {
                ws.vertices[v_off + j] = base + step;
            }

            ws.values[j + 1] = problem.eval(&ws.vertices[v_off..v_off + n])?;
            evaluations += 1;
        }

        for (i, slot) in ws.order.iter_mut().enumerate().take(n_verts) {
            *slot = i;
        }

        let mut iterations = 0usize;
        let mut termination = TerminationReason::BudgetExhausted;

        while iterations < self.options.max_iterations {
            stop.wait_if_paused();

            if stop.is_cancelled() {
                termination = TerminationReason::Cancelled;
                break;
            }

            if self.options.max_evaluations > 0 && evaluations >= self.options.max_evaluations {
                termination = TerminationReason::BudgetExhausted;
                break;
            }

            sort_simplex_order(&mut ws.order, &ws.values);

            let i_best = ws.order[0];
            let i_second_worst = ws.order[n - 1];
            let i_worst = ws.order[n];

            let f_best = ws.values[i_best];
            let f_second_worst = ws.values[i_second_worst];
            let f_worst = ws.values[i_worst];

            // Check simplex diameter and value spread.
            let mut max_dx = 0.0_f64;
            let best_off = i_best * n;

            for &v_idx in &ws.order[1..] {
                let v_off = v_idx * n;

                for j in 0..n {
                    let d = (ws.vertices[v_off + j] - ws.vertices[best_off + j]).abs();

                    if d > max_dx {
                        max_dx = d;
                    }
                }
            }

            if max_dx <= self.options.x_tol
                && (f_worst - f_best).abs() <= self.options.f_tol * (1.0 + f_best.abs())
            {
                termination = TerminationReason::Converged;
                break;
            }

            // Compute centroid of best n vertices (excluding worst).
            ws.centroid.fill(0.0);

            for &v_idx in &ws.order[..n] {
                let v_off = v_idx * n;

                for j in 0..n {
                    ws.centroid[j] += ws.vertices[v_off + j];
                }
            }

            let inv_n = 1.0 / nf;

            for c in &mut ws.centroid {
                *c *= inv_n;
            }

            let worst_off = i_worst * n;

            // Reflection.
            for j in 0..n {
                ws.trial[j] =
                    ws.centroid[j] + alpha * (ws.centroid[j] - ws.vertices[worst_off + j]);
            }

            if let Some(b) = bounds {
                b.project_into(&mut ws.trial);
            }

            let f_refl = problem.eval(&ws.trial).unwrap_or(f64::INFINITY);
            evaluations += 1;

            if f_refl < f_second_worst && f_refl >= f_best {
                ws.vertices[worst_off..worst_off + n].copy_from_slice(&ws.trial);
                ws.values[i_worst] = f_refl;
            } else if f_refl < f_best {
                // Expansion.
                for j in 0..n {
                    ws.expanded[j] = ws.centroid[j] + gamma * (ws.trial[j] - ws.centroid[j]);
                }

                if let Some(b) = bounds {
                    b.project_into(&mut ws.expanded);
                }

                let f_exp = problem.eval(&ws.expanded).unwrap_or(f64::INFINITY);
                evaluations += 1;

                if f_exp < f_refl {
                    ws.vertices[worst_off..worst_off + n].copy_from_slice(&ws.expanded);
                    ws.values[i_worst] = f_exp;
                } else {
                    ws.vertices[worst_off..worst_off + n].copy_from_slice(&ws.trial);
                    ws.values[i_worst] = f_refl;
                }
            } else {
                // Contraction (outside if f_refl < f_worst, else inside).
                let outside = f_refl < f_worst;

                if outside {
                    for j in 0..n {
                        ws.expanded[j] = ws.centroid[j] + rho * (ws.trial[j] - ws.centroid[j]);
                    }
                } else {
                    for j in 0..n {
                        ws.expanded[j] =
                            ws.centroid[j] + rho * (ws.vertices[worst_off + j] - ws.centroid[j]);
                    }
                }

                if let Some(b) = bounds {
                    b.project_into(&mut ws.expanded);
                }

                let f_cont = problem.eval(&ws.expanded).unwrap_or(f64::INFINITY);
                evaluations += 1;

                let accept_cont = if outside {
                    f_cont <= f_refl
                } else {
                    f_cont < f_worst
                };

                if accept_cont {
                    ws.vertices[worst_off..worst_off + n].copy_from_slice(&ws.expanded);
                    ws.values[i_worst] = f_cont;
                } else {
                    // Shrink all vertices toward the best vertex.
                    for k in 1..n_verts {
                        let v_idx = ws.order[k];
                        let v_off = v_idx * n;

                        for j in 0..n {
                            let b_j = ws.vertices[best_off + j];
                            let v_j = b_j + sigma * (ws.vertices[v_off + j] - b_j);
                            ws.vertices[v_off + j] = match bounds {
                                Some(b) => v_j.clamp(b.lower()[j], b.upper()[j]),
                                None => v_j,
                            };
                        }

                        ws.values[v_idx] = problem
                            .eval(&ws.vertices[v_off..v_off + n])
                            .unwrap_or(f64::INFINITY);
                        evaluations += 1;
                    }
                }
            }

            iterations += 1;
        }

        sort_simplex_order(&mut ws.order, &ws.values);

        let i_best = ws.order[0];
        let best_off = i_best * n;
        ws.best_x
            .copy_from_slice(&ws.vertices[best_off..best_off + n]);

        Ok(NelderMeadStepSummary {
            value: ws.values[i_best],
            evaluations,
            iterations,
            termination,
        })
    }
}

/// Zero-allocation in-place insertion sort on simplex vertex indices.
fn sort_simplex_order(order: &mut [usize], values: &[f64]) {
    for i in 1..order.len() {
        let cur = order[i];
        let cur_val = values[cur];
        let mut j = i;

        while j > 0 && values[order[j - 1]] > cur_val {
            order[j] = order[j - 1];
            j -= 1;
        }

        order[j] = cur;
    }
}

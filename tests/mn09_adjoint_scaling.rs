//! Sprint MN09 High-Dimensional Adjoint vs. Finite-Difference Verification Suite
//! and Counting-Allocator Zero-Allocation Tests.
//!
//! Covers:
//! 1. High-dimensional scaling sweep ($P = 20, 64, 200$) proving `< 1e-6`
//!    solution parity and `>= 10x` (at $P = 20$) to `>= 100x` (at $P = 200$)
//!    fewer forward evaluations with $O(1)$ forward-solve scaling via
//!    [`AdjointEvalStats`];
//! 2. Multi-corner op-amp sizing proxy ($M = 6$ specs, $P = 40$ sizing params)
//!    solved via `GaussNewtonSolver` (Stage 2.5 damped SVD polish), `SqpSolver`,
//!    and `InteriorPointSolver`;
//! 3. RF varactor / matching network array ($P = 100$) solved via `L-BFGS-B`
//!    (both direct `AdjointObjective` and `MultiOutputAdjointProblem` VJP);
//! 4. PDN decap placement proxy ($P = 200$) solved via `L-BFGS-B`,
//!    `IncrementalGek` direct batch/single-point `(y, grad)` ingestion, and
//!    `MultiFidelityGek` direct adjoint ingestion;
//! 5. Counting-allocator verification proving strictly `0` warm-loop heap
//!    allocations in all core adjoint adapters and workspace-backed solvers.

#![cfg(all(feature = "std", feature = "local", feature = "bayes"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use minimancer::local::{LmOptions, LmSolver, LmWorkspace};
use minimancer::{
    AdjointDriver, AdjointEvalStats, AdjointObjective, AdjointToConstrainedProblem,
    AdjointToLeastSquares, AdjointToScalarProblem, AskTellSolver, BayesianOptimizer, BoOptions,
    Bounds, ConstrainedProblem, DerivativeChecker, DesignSpace, GaussNewtonOptions,
    GaussNewtonSolver, GpFitOptions, GpKernel, IncrementalGek, IncrementalGp, InteriorPointOptions,
    LbfgsB, LbfgsBOptions, LbfgsBWorkspace, LeastSquaresAdjointObjective, LeastSquaresResidual,
    MultiFidelityBayesianOptimizer, MultiFidelityBoOptions, MultiFidelityGekAdjointOptions,
    MultiOutputAdjointProblem, NoStop, Objective, Result, SqpOptions, SqpSolver,
    SurrogateWorkspace, VariableSpec, WeightedAdjointObjective, fit_adjoint_gek,
    fit_adjoint_gek_mle, fit_adjoint_multi_fidelity_gek, minimize_adjoint_lbfgsb,
    solve_adjoint_gauss_newton, solve_adjoint_interior_point, solve_adjoint_sqp,
};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

// SAFETY: Delegates directly to `std::alloc::System` and increments a
// thread-local allocation counter only while `TRACKING` is enabled.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: Forwarding directly to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarding directly to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: Forwarding directly to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn assert_zero_allocs<T>(label: &str, f: impl FnOnce() -> T) -> T {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));

    let out = f();

    TRACKING.with(|t| t.set(false));
    let count = ALLOC_COUNT.with(Cell::get);

    assert_eq!(
        count, 0,
        "expected 0 warm-loop heap allocations in '{label}', observed {count}"
    );

    out
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());

    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc.max((x - y).abs()))
}

/// Value-only FD wrapper counting every forward evaluation on any
/// `AdjointObjective` while forcing finite-difference gradients
/// (`has_gradient() == false`).
struct FdObjectiveWrapper<'a, P: AdjointObjective> {
    inner: &'a P,
    forward_evals: AtomicUsize,
}

impl<'a, P: AdjointObjective> FdObjectiveWrapper<'a, P> {
    fn new(inner: &'a P) -> Self {
        Self {
            inner,
            forward_evals: AtomicUsize::new(0),
        }
    }

    fn forward_evals(&self) -> usize {
        self.forward_evals.load(Ordering::Relaxed)
    }
}

impl<P: AdjointObjective> Objective for FdObjectiveWrapper<'_, P> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        self.forward_evals.fetch_add(1, Ordering::Relaxed);
        self.inner.eval_value(x)
    }

    fn bounds(&self) -> Option<&Bounds> {
        self.inner.bounds()
    }
}

/// Value-only FD wrapper forcing finite-difference Jacobians on a
/// `MultiOutputAdjointProblem` while counting every forward call.
struct FdLeastSquaresWrapper<'a, P: MultiOutputAdjointProblem> {
    inner: &'a P,
    forward_evals: AtomicUsize,
}

impl<'a, P: MultiOutputAdjointProblem> FdLeastSquaresWrapper<'a, P> {
    fn new(inner: &'a P) -> Self {
        Self {
            inner,
            forward_evals: AtomicUsize::new(0),
        }
    }

    fn forward_evals(&self) -> usize {
        self.forward_evals.load(Ordering::Relaxed)
    }
}

impl<P: MultiOutputAdjointProblem> LeastSquaresResidual for FdLeastSquaresWrapper<'_, P> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn num_residuals(&self) -> usize {
        self.inner.num_outputs()
    }

    fn eval_residuals(&self, x: &[f64], residuals_out: &mut [f64]) -> Result<()> {
        self.forward_evals.fetch_add(1, Ordering::Relaxed);
        self.inner.eval_outputs(x, residuals_out)
    }

    fn bounds(&self) -> Option<&Bounds> {
        self.inner.bounds()
    }
}

/// Value-only FD wrapper forcing finite-difference gradients and constraint
/// Jacobians on a constrained `MultiOutputAdjointProblem`.
struct FdConstrainedWrapper<'a, P: MultiOutputAdjointProblem> {
    inner: &'a P,
    num_equalities: usize,
    num_inequalities: usize,
    forward_evals: AtomicUsize,
}

impl<'a, P: MultiOutputAdjointProblem> FdConstrainedWrapper<'a, P> {
    fn new(inner: &'a P, num_equalities: usize, num_inequalities: usize) -> Self {
        assert_eq!(inner.num_outputs(), 1 + num_equalities + num_inequalities);

        Self {
            inner,
            num_equalities,
            num_inequalities,
            forward_evals: AtomicUsize::new(0),
        }
    }

    fn forward_evals(&self) -> usize {
        self.forward_evals.load(Ordering::Relaxed)
    }

    fn eval_buf(&self, x: &[f64]) -> Result<Vec<f64>> {
        self.forward_evals.fetch_add(1, Ordering::Relaxed);
        let mut out = vec![0.0_f64; self.inner.num_outputs()];
        self.inner.eval_outputs(x, &mut out)?;
        Ok(out)
    }
}

impl<P: MultiOutputAdjointProblem> ConstrainedProblem for FdConstrainedWrapper<'_, P> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn num_inequalities(&self) -> usize {
        self.num_inequalities
    }

    fn num_equalities(&self) -> usize {
        self.num_equalities
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        Ok(self.eval_buf(x)?[0])
    }

    fn eval_inequalities(&self, x: &[f64], g_out: &mut [f64]) -> Result<()> {
        let out = self.eval_buf(x)?;
        let start = 1 + self.num_equalities;
        g_out.copy_from_slice(&out[start..start + self.num_inequalities]);
        Ok(())
    }

    fn eval_equalities(&self, x: &[f64], h_out: &mut [f64]) -> Result<()> {
        let out = self.eval_buf(x)?;
        h_out.copy_from_slice(&out[1..1 + self.num_equalities]);
        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        self.inner.bounds()
    }
}

// ============================================================================
// Benchmark Model 1: High-Dimensional Coupled EDA Sizing Proxy (P = 20, 64, 200)
// ============================================================================

struct CoupledSizingProxy {
    dim: usize,
    targets: Vec<f64>,
    weights: Vec<f64>,
    bounds: Bounds,
    inner_forwards: AtomicUsize,
    inner_adjoints: AtomicUsize,
}

impl CoupledSizingProxy {
    fn new(dim: usize) -> Self {
        let targets: Vec<f64> = (0..dim)
            .map(|j| {
                let phase = (j as f64) * 0.37;
                // Intentionally place two coordinates slightly past box bounds so
                // box-constrained active-set projection is exercised cleanly.
                if j == 0 {
                    0.05
                } else if j == dim - 1 {
                    3.25
                } else {
                    0.8 + 1.4 * (0.5 + 0.5 * phase.sin())
                }
            })
            .collect();
        let weights: Vec<f64> = (0..dim)
            .map(|j| 0.8 + 1.2 * ((j % 7) as f64) / 6.0)
            .collect();
        let bounds = Bounds::new(vec![0.2; dim], vec![3.0; dim]).unwrap();

        Self {
            dim,
            targets,
            weights,
            bounds,
            inner_forwards: AtomicUsize::new(0),
            inner_adjoints: AtomicUsize::new(0),
        }
    }

    fn initial_point(&self) -> Vec<f64> {
        (0..self.dim)
            .map(|j| {
                let shift = if j % 2 == 0 { 0.45 } else { -0.4 };
                (self.targets[j] + shift).clamp(0.25, 2.95)
            })
            .collect()
    }

    fn eval_core(&self, x: &[f64], grad_out: Option<&mut [f64]>) -> Result<f64> {
        let p = self.dim;
        let mut f = 0.0_f64;

        if let Some(g) = grad_out {
            g.fill(0.0);

            for j in 0..p {
                let d = x[j] - self.targets[j];
                let w = self.weights[j];
                let e = (0.35 * d).exp();

                f += 0.5 * w * d * d + 0.08 * (e - 0.35 * d - 1.0);
                g[j] += w * d + 0.08 * 0.35 * (e - 1.0);
            }

            for j in 0..(p - 1) {
                let di = x[j] - self.targets[j];
                let dj = x[j + 1] - self.targets[j + 1];
                let diff = dj - 0.45 * di;

                f += 0.15 * diff * diff;
                g[j] += 0.30 * diff * (-0.45);
                g[j + 1] += 0.30 * diff;
            }
        } else {
            for j in 0..p {
                let d = x[j] - self.targets[j];
                let w = self.weights[j];
                let e = (0.35 * d).exp();

                f += 0.5 * w * d * d + 0.08 * (e - 0.35 * d - 1.0);
            }

            for j in 0..(p - 1) {
                let di = x[j] - self.targets[j];
                let dj = x[j + 1] - self.targets[j + 1];
                let diff = dj - 0.45 * di;

                f += 0.15 * diff * diff;
            }
        }

        Ok(f)
    }
}

impl AdjointObjective for CoupledSizingProxy {
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval_value(&self, x: &[f64]) -> Result<f64> {
        self.inner_forwards.fetch_add(1, Ordering::Relaxed);
        self.eval_core(x, None)
    }

    fn eval_value_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        self.inner_forwards.fetch_add(1, Ordering::Relaxed);
        self.inner_adjoints.fetch_add(1, Ordering::Relaxed);
        self.eval_core(x, Some(grad_out))
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

// ============================================================================
// Benchmark Model 2: Multi-Corner Op-Amp Sizing Proxy (M = 6 specs, P = 40)
// ============================================================================

/// Stage 2.5 damped SVD least-squares multi-corner op-amp spec proxy:
/// 6 coupled nonlinear corner specs (DC gain TT/SS, GBW SS, PM FF, slew rate,
/// CMRR) over 40 transistor/compensation sizing parameters.
struct MultiCornerOpAmpSpecs {
    dim: usize,
    num_specs: usize,
    x_ref: Vec<f64>,
    lin: Vec<f64>,
    quad: Vec<f64>,
    bounds: Bounds,
}

impl MultiCornerOpAmpSpecs {
    fn new(dim: usize, num_specs: usize) -> Self {
        let x_ref: Vec<f64> = (0..dim)
            .map(|j| 1.0 + 0.5 * ((j as f64) * 0.29).sin())
            .collect();
        let mut lin = vec![0.0_f64; num_specs * dim];
        let mut quad = vec![0.0_f64; num_specs * dim];
        let scale = 1.0 / (dim as f64).sqrt();

        for k in 0..num_specs {
            for j in 0..dim {
                let angle = ((k + 1) as f64) * ((j + 1) as f64) * 0.41;
                lin[k * dim + j] = scale * (0.7 * angle.cos() + 0.3 * (0.5 * angle).sin());
                quad[k * dim + j] = 0.08 * scale * (angle * 1.3).sin();
            }
        }

        let bounds = Bounds::new(vec![0.2; dim], vec![3.5; dim]).unwrap();

        Self {
            dim,
            num_specs,
            x_ref,
            lin,
            quad,
            bounds,
        }
    }

    fn initial_point(&self) -> Vec<f64> {
        (0..self.dim)
            .map(|j| {
                let offset = 0.45 * (((j as f64) * 0.63).cos());
                (self.x_ref[j] + offset).clamp(0.25, 3.45)
            })
            .collect()
    }

    fn eval_spec_u(&self, k: usize, x: &[f64]) -> f64 {
        let row = k * self.dim;
        let mut u = 0.0_f64;

        for j in 0..self.dim {
            let d = x[j] - self.x_ref[j];
            u += self.lin[row + j] * d + self.quad[row + j] * d * d;
        }

        u
    }
}

impl MultiOutputAdjointProblem for MultiCornerOpAmpSpecs {
    fn dim(&self) -> usize {
        self.dim
    }

    fn num_outputs(&self) -> usize {
        self.num_specs
    }

    fn eval_outputs(&self, x: &[f64], outputs_out: &mut [f64]) -> Result<()> {
        for (k, slot) in outputs_out.iter_mut().enumerate().take(self.num_specs) {
            let u = self.eval_spec_u(k, x);
            *slot = u.tanh() + 0.35 * u;
        }

        Ok(())
    }

    fn vjp(&self, x: &[f64], weights: &[f64], out_grad: &mut [f64]) -> Result<()> {
        out_grad.fill(0.0);

        for (k, &wk) in weights.iter().enumerate().take(self.num_specs) {
            if wk == 0.0 {
                continue;
            }

            let u = self.eval_spec_u(k, x);
            let th = u.tanh();
            let dr_du = (1.0 - th * th) + 0.35;
            let coeff = wk * dr_du;
            let row = k * self.dim;

            for j in 0..self.dim {
                let d = x[j] - self.x_ref[j];
                let du_dxj = self.lin[row + j] + 2.0 * self.quad[row + j] * d;
                out_grad[j] += coeff * du_dxj;
            }
        }

        Ok(())
    }

    fn jacobian_rows(&self, x: &[f64], jac_out: &mut [f64]) -> Result<()> {
        for k in 0..self.num_specs {
            let u = self.eval_spec_u(k, x);
            let th = u.tanh();
            let dr_du = (1.0 - th * th) + 0.35;
            let row = k * self.dim;

            for j in 0..self.dim {
                let d = x[j] - self.x_ref[j];
                let du_dxj = self.lin[row + j] + 2.0 * self.quad[row + j] * d;
                jac_out[row + j] = dr_du * du_dxj;
            }
        }

        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

/// Constrained multi-corner op-amp sizing problem:
/// - `P = 40` sizing variables,
/// - `output[0]`: convex power + area objective,
/// - `output[1]`: 1 nonlinear bias-current balance equality `h_0(x) = 0`,
/// - `outputs[2..7]`: 5 multi-corner spec inequalities `g_0..g_4(x) <= 0`.
struct MultiCornerOpAmpConstrained {
    dim: usize,
    x_nom: Vec<f64>,
    cost_w: Vec<f64>,
    spec_a: Vec<f64>,
    spec_rhs: [f64; 5],
    bounds: Bounds,
}

impl MultiCornerOpAmpConstrained {
    fn new(dim: usize) -> Self {
        let x_nom: Vec<f64> = (0..dim)
            .map(|j| 1.2 + 0.35 * ((j as f64) * 0.31).sin())
            .collect();
        let cost_w: Vec<f64> = (0..dim)
            .map(|j| 1.0 + 0.5 * ((j % 5) as f64) / 4.0)
            .collect();
        let mut spec_a = vec![0.0_f64; 5 * dim];
        let inv_sqrt = 1.0 / (dim as f64).sqrt();

        for k in 0..5 {
            for j in 0..dim {
                let angle = ((k + 1) as f64) * ((j + 1) as f64) * 0.37;
                spec_a[k * dim + j] = inv_sqrt * (0.6 + 0.4 * angle.cos());
            }
        }

        // Choose RHS targets so several multi-corner spec constraints are
        // actively binding at the constrained minimum while keeping a smooth
        // Slater interior!
        let mut nom_dot = [0.0_f64; 5];

        for k in 0..5 {
            let mut acc = 0.0_f64;

            for j in 0..dim {
                acc += spec_a[k * dim + j] * x_nom[j];
            }

            nom_dot[k] = acc;
        }

        let spec_rhs = [
            nom_dot[0] + 0.35,
            nom_dot[1] + 0.25,
            nom_dot[2] + 0.15,
            nom_dot[3] - 0.10,
            nom_dot[4] - 0.20,
        ];
        let bounds = Bounds::new(vec![0.3; dim], vec![3.0; dim]).unwrap();

        Self {
            dim,
            x_nom,
            cost_w,
            spec_a,
            spec_rhs,
            bounds,
        }
    }

    fn initial_point(&self) -> Vec<f64> {
        (0..self.dim)
            .map(|j| (self.x_nom[j] + 0.2).clamp(0.4, 2.8))
            .collect()
    }
}

impl MultiOutputAdjointProblem for MultiCornerOpAmpConstrained {
    fn dim(&self) -> usize {
        self.dim
    }

    fn num_outputs(&self) -> usize {
        7
    }

    fn eval_outputs(&self, x: &[f64], outputs_out: &mut [f64]) -> Result<()> {
        let p = self.dim;

        // Output 0: convex area + power + smooth neighbor-matching penalty.
        let mut obj = 0.0_f64;

        for j in 0..p {
            let d = x[j] - self.x_nom[j];
            obj += 0.5 * self.cost_w[j] * d * d + 0.15 * x[j];
        }

        for j in 0..(p - 1) {
            let diff = x[j + 1] - x[j];
            obj += 0.05 * diff * diff;
        }

        outputs_out[0] = obj;

        // Output 1 (equality h_0 = 0): smooth DC bias balance sum(x_j^2) / p - target = 0.
        let mut sq_sum = 0.0_f64;
        let mut nom_sq_sum = 0.0_f64;

        for j in 0..p {
            sq_sum += x[j] * x[j];
            nom_sq_sum += self.x_nom[j] * self.x_nom[j];
        }

        outputs_out[1] = (sq_sum - (nom_sq_sum + 0.25 * (p as f64))) / (p as f64);

        // Outputs 2..7 (5 multi-corner spec inequalities g_k(x) <= 0):
        // g_k(x) = spec_rhs[k] - sum_j a_{kj} x_j - 0.02 * sum_j (x_j - x_nom[j])^2 <= 0.
        for k in 0..5 {
            let mut lin = 0.0_f64;
            let mut quad = 0.0_f64;

            for j in 0..p {
                let d = x[j] - self.x_nom[j];
                lin += self.spec_a[k * p + j] * x[j];
                quad += d * d;
            }

            outputs_out[2 + k] = self.spec_rhs[k] - lin - (0.02 / (p as f64)) * quad;
        }

        Ok(())
    }

    fn vjp(&self, x: &[f64], weights: &[f64], out_grad: &mut [f64]) -> Result<()> {
        let p = self.dim;
        out_grad.fill(0.0);

        // Output 0 cotangent contribution.
        let w0 = weights[0];

        if w0 != 0.0 {
            for j in 0..p {
                let d = x[j] - self.x_nom[j];
                out_grad[j] += w0 * (self.cost_w[j] * d + 0.15);
            }

            for j in 0..(p - 1) {
                let diff = x[j + 1] - x[j];
                out_grad[j] -= w0 * 0.10 * diff;
                out_grad[j + 1] += w0 * 0.10 * diff;
            }
        }

        // Output 1 (equality) cotangent contribution.
        let w1 = weights[1];

        if w1 != 0.0 {
            let scale = 2.0 * w1 / (p as f64);

            for j in 0..p {
                out_grad[j] += scale * x[j];
            }
        }

        // Outputs 2..7 (inequalities) cotangent contributions.
        for k in 0..5 {
            let wk = weights[2 + k];

            if wk == 0.0 {
                continue;
            }

            let q_scale = 0.04 / (p as f64);

            for j in 0..p {
                let d = x[j] - self.x_nom[j];
                let dg_dxj = -self.spec_a[k * p + j] - q_scale * d;
                out_grad[j] += wk * dg_dxj;
            }
        }

        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

// ============================================================================
// Benchmark Model 3: RF Varactor / Matching Network Array (P = 100)
// ============================================================================

/// Multi-band RF varactor/matching network array with `P = 100` capacitance
/// controls and `M = 16` frequency-band reflection mismatch residuals, plus a
/// strictly convex scalarized matching objective.
struct RfVaractorMatchingArray {
    dim: usize,
    num_bands: usize,
    c_nom: Vec<f64>,
    band_coupling: Vec<f64>,
    bounds: Bounds,
}

impl RfVaractorMatchingArray {
    fn new(dim: usize, num_bands: usize) -> Self {
        let c_nom: Vec<f64> = (0..dim)
            .map(|j| 0.7 + 1.1 * (0.5 + 0.5 * ((j as f64) * 0.23).sin()))
            .collect();
        let mut band_coupling = vec![0.0_f64; num_bands * dim];
        let inv_sqrt = 1.0 / (dim as f64).sqrt();

        for b in 0..num_bands {
            for j in 0..dim {
                let omega = 0.19 * ((b + 1) as f64) * ((j + 1) as f64);
                band_coupling[b * dim + j] = inv_sqrt * omega.cos();
            }
        }

        let bounds = Bounds::new(vec![0.15; dim], vec![3.0; dim]).unwrap();

        Self {
            dim,
            num_bands,
            c_nom,
            band_coupling,
            bounds,
        }
    }

    fn initial_point(&self) -> Vec<f64> {
        (0..self.dim)
            .map(|j| {
                let pert = 0.35 * ((j as f64) * 0.71).sin();
                (self.c_nom[j] + pert).clamp(0.2, 2.95)
            })
            .collect()
    }
}

impl MultiOutputAdjointProblem for RfVaractorMatchingArray {
    fn dim(&self) -> usize {
        self.dim
    }

    fn num_outputs(&self) -> usize {
        self.num_bands
    }

    fn eval_outputs(&self, x: &[f64], outputs_out: &mut [f64]) -> Result<()> {
        let p = self.dim;

        for (b, slot) in outputs_out.iter_mut().enumerate().take(self.num_bands) {
            let row = b * p;
            let mut acc = 0.0_f64;

            for j in 0..p {
                let d = x[j] - self.c_nom[j];
                acc += self.band_coupling[row + j] * d;
            }

            // Smooth bounded reflection coefficient S_11(omega_b).
            *slot = acc + 0.15 * acc.tanh();
        }

        Ok(())
    }

    fn vjp(&self, x: &[f64], weights: &[f64], out_grad: &mut [f64]) -> Result<()> {
        let p = self.dim;
        out_grad.fill(0.0);

        for (b, &wb) in weights.iter().enumerate().take(self.num_bands) {
            if wb == 0.0 {
                continue;
            }

            let row = b * p;
            let mut acc = 0.0_f64;

            for j in 0..p {
                let d = x[j] - self.c_nom[j];
                acc += self.band_coupling[row + j] * d;
            }

            let th = acc.tanh();
            let dr_da = 1.0 + 0.15 * (1.0 - th * th);
            let coeff = wb * dr_da;

            for j in 0..p {
                out_grad[j] += coeff * self.band_coupling[row + j];
            }
        }

        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

/// Strictly convex scalar RF varactor array objective combining the 16-band
/// VJP reflection loss with per-varactor Q-loss and ladder coupling.
struct RfVaractorScalarAdjoint {
    array: RfVaractorMatchingArray,
}

impl AdjointObjective for RfVaractorScalarAdjoint {
    fn dim(&self) -> usize {
        self.array.dim
    }

    fn eval_value(&self, x: &[f64]) -> Result<f64> {
        let p = self.array.dim;
        let m = self.array.num_bands;
        let mut bands = [0.0_f64; 32];
        self.array.eval_outputs(x, &mut bands[..m])?;

        let mut f = 0.5 * bands[..m].iter().map(|&r| r * r).sum::<f64>();

        for j in 0..p {
            let d = x[j] - self.array.c_nom[j];
            let w = 0.6 + 0.4 * ((j % 4) as f64) / 3.0;
            f += 0.5 * w * d * d;
        }

        for j in 0..(p - 1) {
            let diff = (x[j + 1] - self.array.c_nom[j + 1]) - (x[j] - self.array.c_nom[j]);
            f += 0.12 * diff * diff;
        }

        Ok(f)
    }

    fn eval_value_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let p = self.array.dim;
        let m = self.array.num_bands;
        let mut bands = [0.0_f64; 32];
        self.array.eval_outputs(x, &mut bands[..m])?;

        // Single VJP computes J^T r across all 16 RF bands in O(1) adjoint solves!
        self.array.vjp(x, &bands[..m], grad_out)?;

        let mut f = 0.5 * bands[..m].iter().map(|&r| r * r).sum::<f64>();

        for j in 0..p {
            let d = x[j] - self.array.c_nom[j];
            let w = 0.6 + 0.4 * ((j % 4) as f64) / 3.0;
            f += 0.5 * w * d * d;
            grad_out[j] += w * d;
        }

        for j in 0..(p - 1) {
            let diff = (x[j + 1] - self.array.c_nom[j + 1]) - (x[j] - self.array.c_nom[j]);
            f += 0.12 * diff * diff;
            grad_out[j] -= 0.24 * diff;
            grad_out[j + 1] += 0.24 * diff;
        }

        Ok(f)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.array.bounds)
    }
}

// ============================================================================
// Benchmark Model 4: PDN Decap Placement Proxy (20 x 10 grid, P = 200)
// ============================================================================

struct PdnDecapProxy {
    rows: usize,
    cols: usize,
    targets: Vec<f64>,
    hotspots: Vec<f64>,
    coupling: f64,
    bounds: Bounds,
}

impl PdnDecapProxy {
    fn new(rows: usize, cols: usize, coupling: f64) -> Self {
        let dim = rows * cols;
        let mut targets = vec![0.0_f64; dim];
        let mut hotspots = vec![0.0_f64; dim];

        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let rx = (r as f64) / (rows.max(1) as f64);
                let cx = (c as f64) / (cols.max(1) as f64);
                let spot = (-(rx - 0.35).powi(2) - (cx - 0.60).powi(2)).exp();
                targets[idx] = 0.6 + 1.8 * spot + 0.25 * (3.0 * rx + 2.0 * cx).sin();
                hotspots[idx] = 0.7 + 1.5 * spot;
            }
        }

        let bounds = Bounds::new(vec![0.05; dim], vec![4.5; dim]).unwrap();

        Self {
            rows,
            cols,
            targets,
            hotspots,
            coupling,
            bounds,
        }
    }

    fn initial_point(&self) -> Vec<f64> {
        let dim = self.rows * self.cols;

        (0..dim)
            .map(|j| {
                let pert = 0.4 * ((j as f64) * 0.53).cos();
                (self.targets[j] + pert).clamp(0.1, 4.4)
            })
            .collect()
    }
}

impl AdjointObjective for PdnDecapProxy {
    fn dim(&self) -> usize {
        self.rows * self.cols
    }

    fn eval_value(&self, x: &[f64]) -> Result<f64> {
        let rows = self.rows;
        let cols = self.cols;
        let mut f = 0.0_f64;

        for idx in 0..(rows * cols) {
            let d = x[idx] - self.targets[idx];
            let s = 0.5 * d;
            f += 0.5 * self.hotspots[idx] * d * d + 0.12 * s.cosh().ln();
        }

        if self.coupling > 0.0 {
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    let di = x[idx] - self.targets[idx];

                    if c + 1 < cols {
                        let dj = x[idx + 1] - self.targets[idx + 1];
                        let diff = dj - di;
                        f += 0.5 * self.coupling * diff * diff;
                    }

                    if r + 1 < rows {
                        let dj = x[idx + cols] - self.targets[idx + cols];
                        let diff = dj - di;
                        f += 0.5 * self.coupling * diff * diff;
                    }
                }
            }
        }

        Ok(f)
    }

    fn eval_value_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let rows = self.rows;
        let cols = self.cols;
        let mut f = 0.0_f64;
        grad_out.fill(0.0);

        for idx in 0..(rows * cols) {
            let d = x[idx] - self.targets[idx];
            let s = 0.5 * d;
            f += 0.5 * self.hotspots[idx] * d * d + 0.12 * s.cosh().ln();
            grad_out[idx] += self.hotspots[idx] * d + 0.06 * s.tanh();
        }

        if self.coupling > 0.0 {
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    let di = x[idx] - self.targets[idx];

                    if c + 1 < cols {
                        let dj = x[idx + 1] - self.targets[idx + 1];
                        let diff = dj - di;
                        f += 0.5 * self.coupling * diff * diff;
                        grad_out[idx] -= self.coupling * diff;
                        grad_out[idx + 1] += self.coupling * diff;
                    }

                    if r + 1 < rows {
                        let dj = x[idx + cols] - self.targets[idx + cols];
                        let diff = dj - di;
                        f += 0.5 * self.coupling * diff * diff;
                        grad_out[idx] -= self.coupling * diff;
                        grad_out[idx + cols] += self.coupling * diff;
                    }
                }
            }
        }

        Ok(f)
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

// ============================================================================
// Tests & Verification Suite
// ============================================================================

#[test]
fn adjoint_lbfgsb_high_dim_scaling_parity_and_forward_eval_reduction() {
    let opts = LbfgsBOptions {
        memory: 10,
        max_iterations: 200,
        grad_tol: 1e-8,
        ftol: 1e-15,
        step_tol: 1e-14,
        ..LbfgsBOptions::default()
    };

    let mut adj_forwards_by_dim = Vec::new();

    for &(dim, min_speedup) in &[(20_usize, 10.0_f64), (64, 50.0), (200, 100.0)] {
        // Arrange
        let problem = CoupledSizingProxy::new(dim);
        let x0 = problem.initial_point();

        if dim == 20 {
            let check = DerivativeChecker::default()
                .check_adjoint_objective(&problem, &x0)
                .unwrap();
            assert!(check.passed, "derivative check failed: {check:?}");
        }

        let fd_prob = FdObjectiveWrapper::new(&problem);

        // Act
        let (res_adj, stats_adj) = minimize_adjoint_lbfgsb(&problem, &x0, opts, &NoStop).unwrap();
        let res_fd = LbfgsB::new(opts).solve(&fd_prob, &x0, &NoStop).unwrap();
        let fd_forwards = fd_prob.forward_evals();
        let speedup = stats_adj.forward_speedup_vs(fd_forwards);

        // Assert
        assert!(
            res_adj.termination.is_converged() && res_fd.termination.is_converged(),
            "P={dim}: adj={:?}, fd={:?}",
            res_adj.termination,
            res_fd.termination
        );

        let f_diff = (res_adj.value - res_fd.value).abs();
        let x_diff = max_abs_diff(&res_adj.x, &res_fd.x);

        assert!(
            f_diff < 1e-6 && x_diff < 1e-6,
            "P={dim} parity failed: f_diff={f_diff:.3e}, x_diff={x_diff:.3e}"
        );
        assert_eq!(
            stats_adj.forward_evals, stats_adj.adjoint_evals,
            "P={dim}: L-BFGS-B adjoint path must fuse every call into 1 fwd + 1 adj"
        );
        assert!(
            speedup >= min_speedup,
            "P={dim}: expected >= {min_speedup}x fewer forward evals, got {speedup:.1}x (adj={}, fd={})",
            stats_adj.forward_evals,
            fd_forwards
        );

        println!(
            "[MN09 L-BFGS-B Scaling] P={dim:>3}: adj_fwd={:>3}, adj_back={:>3}, fd_fwd={:>6}, speedup={speedup:>6.1}x, f_diff={f_diff:.2e}, x_diff={x_diff:.2e}",
            stats_adj.forward_evals, stats_adj.adjoint_evals, fd_forwards
        );

        adj_forwards_by_dim.push(stats_adj.forward_evals);
    }

    // Verify O(1) forward-solve scaling as P grows 10x from 20 -> 200.
    assert!(
        adj_forwards_by_dim[2] <= 3 * adj_forwards_by_dim[0],
        "expected O(1) adjoint forward scaling across P=20..200: {adj_forwards_by_dim:?}"
    );
}

#[test]
fn multi_corner_opamp_sizing_gauss_newton_sqp_and_ipopt_parity() {
    // Part A: Stage 2.5 Gauss–Newton damped SVD polish (M = 6 specs, P = 40 params).
    let opamp_ls = MultiCornerOpAmpSpecs::new(40, 6);
    let x0_ls = opamp_ls.initial_point();

    let jac_check = DerivativeChecker::default()
        .check_multi_output_adjoint(&opamp_ls, &x0_ls)
        .unwrap();
    assert!(
        jac_check.passed,
        "op-amp jacobian check failed: {jac_check:?}"
    );

    let vjp_check = DerivativeChecker::default()
        .check_vjp(&opamp_ls, &x0_ls, &[1.0, -0.5, 0.25, 2.0, -1.5, 0.75])
        .unwrap();
    assert!(vjp_check.passed, "op-amp VJP check failed: {vjp_check:?}");

    let gn_opts = GaussNewtonOptions {
        max_iterations: 60,
        grad_tol: 1e-10,
        cost_tol: 1e-22,
        ..GaussNewtonOptions::default()
    };
    let fd_ls = FdLeastSquaresWrapper::new(&opamp_ls);

    let (res_gn_adj, stats_gn) =
        solve_adjoint_gauss_newton(&opamp_ls, &x0_ls, gn_opts, &NoStop).unwrap();
    let res_gn_fd = GaussNewtonSolver::new(gn_opts)
        .solve(&fd_ls, &x0_ls, &NoStop)
        .unwrap();

    let gn_fd_fwd = fd_ls.forward_evals();
    let gn_speedup = stats_gn.forward_speedup_vs(gn_fd_fwd);
    let gn_f_diff = (res_gn_adj.value - res_gn_fd.value).abs();
    let gn_x_diff = max_abs_diff(&res_gn_adj.x, &res_gn_fd.x);

    assert!(
        res_gn_adj.value < 1e-18 && res_gn_fd.value < 1e-18,
        "op-amp GN failed to converge: adj={}, fd={}",
        res_gn_adj.value,
        res_gn_fd.value
    );
    assert!(
        gn_f_diff < 1e-6 && gn_x_diff < 1e-6,
        "op-amp GN parity mismatch: f_diff={gn_f_diff:.3e}, x_diff={gn_x_diff:.3e}"
    );
    assert_eq!(
        stats_gn.adjoint_evals,
        6 * res_gn_adj.gradient_evaluations,
        "expected M=6 adjoint solves per Jacobian evaluation"
    );
    assert!(
        gn_speedup >= 25.0,
        "op-amp GN (P=40, M=6) expected >= 25x speedup, got {gn_speedup:.1}x (adj={}, fd={})",
        stats_gn.forward_evals,
        gn_fd_fwd
    );

    println!(
        "[MN09 OpAmp GaussNewton] P=40, M=6: adj_fwd={}, adj_back={}, fd_fwd={}, speedup={gn_speedup:.1}x, f_diff={gn_f_diff:.2e}, x_diff={gn_x_diff:.2e}",
        stats_gn.forward_evals, stats_gn.adjoint_evals, gn_fd_fwd
    );

    // Part B: Constrained Op-Amp Sizing via SQP & Interior-Point (P = 40, 1 eq + 5 ineq).
    let opamp_nlp = MultiCornerOpAmpConstrained::new(40);
    let x0_nlp = opamp_nlp.initial_point();

    let nlp_check = DerivativeChecker::default()
        .check_multi_output_adjoint(&opamp_nlp, &x0_nlp)
        .unwrap();
    assert!(
        nlp_check.passed,
        "op-amp NLP jacobian check failed: {nlp_check:?}"
    );

    let sqp_opts = SqpOptions {
        kkt_tol: 1e-8,
        max_iterations: 120,
        ..SqpOptions::default()
    };
    let fd_nlp = FdConstrainedWrapper::new(&opamp_nlp, 1, 5);

    let (res_sqp_adj, stats_sqp) =
        solve_adjoint_sqp(&opamp_nlp, 1, 5, &x0_nlp, sqp_opts, &NoStop).unwrap();
    let res_sqp_fd = SqpSolver::new(sqp_opts)
        .solve(&fd_nlp, &x0_nlp, &NoStop)
        .unwrap();

    let sqp_fd_fwd = fd_nlp.forward_evals();
    let sqp_speedup = stats_sqp.forward_speedup_vs(sqp_fd_fwd);
    let sqp_f_diff = (res_sqp_adj.value - res_sqp_fd.value).abs();
    let sqp_x_diff = max_abs_diff(&res_sqp_adj.x, &res_sqp_fd.x);

    assert!(
        res_sqp_adj.kkt_residual < 1e-7 && res_sqp_fd.kkt_residual < 1e-7,
        "op-amp SQP KKT too large: adj={:.3e}, fd={:.3e}",
        res_sqp_adj.kkt_residual,
        res_sqp_fd.kkt_residual
    );
    assert!(
        sqp_f_diff < 1e-6 && sqp_x_diff < 1e-6,
        "op-amp SQP parity mismatch: f_diff={sqp_f_diff:.3e}, x_diff={sqp_x_diff:.3e}"
    );
    assert!(
        sqp_speedup >= 40.0,
        "op-amp SQP (P=40, M=7) expected >= 40x speedup, got {sqp_speedup:.1}x (adj={}, fd={})",
        stats_sqp.forward_evals,
        sqp_fd_fwd
    );

    println!(
        "[MN09 OpAmp SQP]         P=40, M=7: adj_fwd={}, adj_back={}, fd_fwd={}, speedup={sqp_speedup:.1}x, f_diff={sqp_f_diff:.2e}, x_diff={sqp_x_diff:.2e}",
        stats_sqp.forward_evals, stats_sqp.adjoint_evals, sqp_fd_fwd
    );

    // Part C: Verify InteriorPointSolver adjoint wiring matches SQP optimum with zero FD.
    let ip_opts = InteriorPointOptions {
        kkt_tol: 1e-7,
        max_iterations: 150,
        ..InteriorPointOptions::default()
    };

    let (res_ip_adj, stats_ip) =
        solve_adjoint_interior_point(&opamp_nlp, 1, 5, &x0_nlp, ip_opts, &NoStop).unwrap();
    let ip_f_diff = (res_ip_adj.value - res_sqp_adj.value).abs();
    let ip_x_diff = max_abs_diff(&res_ip_adj.x, &res_sqp_adj.x);
    let ip_speedup = stats_ip.forward_speedup_vs(sqp_fd_fwd);

    assert!(
        res_ip_adj.kkt_residual < 1e-6,
        "op-amp IPOPT KKT too large: {:.3e}",
        res_ip_adj.kkt_residual
    );
    assert!(
        ip_f_diff < 1e-6 && ip_x_diff < 1e-5,
        "op-amp IPOPT vs SQP mismatch: f_diff={ip_f_diff:.3e}, x_diff={ip_x_diff:.3e}"
    );
    assert!(
        stats_ip.forward_evals < 120,
        "op-amp IPOPT should use O(1) forward solves per iter, got {}",
        stats_ip.forward_evals
    );

    println!(
        "[MN09 OpAmp IPOPT]       P=40, M=7: adj_fwd={}, adj_back={}, vs_fd_sqp={ip_speedup:.1}x, f_diff={ip_f_diff:.2e}, x_diff={ip_x_diff:.2e}",
        stats_ip.forward_evals, stats_ip.adjoint_evals
    );

    // Verify AdjointDriver builder produces bit-identical results.
    let driver = AdjointDriver::new()
        .with_gauss_newton_options(gn_opts)
        .with_sqp_options(sqp_opts);
    let (drv_res, drv_stats) = driver
        .solve_sqp(&opamp_nlp, 1, 5, &x0_nlp, &NoStop)
        .unwrap();
    assert_eq!(drv_res.value, res_sqp_adj.value);
    assert_eq!(drv_stats, stats_sqp);
}

#[test]
fn rf_varactor_matching_array_p100_lbfgsb_parity_and_vjp_speedup() {
    // Arrange
    let array = RfVaractorMatchingArray::new(100, 16);
    let x0 = array.initial_point();

    let vjp_weights: Vec<f64> = (0..16)
        .map(|k| if k % 2 == 0 { 1.0 } else { -0.5 })
        .collect();
    let vjp_check = DerivativeChecker::default()
        .check_vjp(&array, &x0, &vjp_weights)
        .unwrap();
    assert!(vjp_check.passed, "RF array VJP check failed: {vjp_check:?}");

    let scalar_rf = RfVaractorScalarAdjoint { array };
    let fd_rf = FdObjectiveWrapper::new(&scalar_rf);
    let opts = LbfgsBOptions {
        memory: 10,
        max_iterations: 200,
        grad_tol: 1e-8,
        ftol: 1e-15,
        step_tol: 1e-14,
        ..LbfgsBOptions::default()
    };

    // Act
    let (res_adj, stats_adj) = minimize_adjoint_lbfgsb(&scalar_rf, &x0, opts, &NoStop).unwrap();
    let res_fd = LbfgsB::new(opts).solve(&fd_rf, &x0, &NoStop).unwrap();
    let fd_fwd = fd_rf.forward_evals();
    let speedup = stats_adj.forward_speedup_vs(fd_fwd);
    let f_diff = (res_adj.value - res_fd.value).abs();
    let x_diff = max_abs_diff(&res_adj.x, &res_fd.x);

    // Assert
    assert!(res_adj.termination.is_converged() && res_fd.termination.is_converged());
    assert!(
        f_diff < 1e-6 && x_diff < 1e-6,
        "RF P=100 parity failed: f_diff={f_diff:.3e}, x_diff={x_diff:.3e}"
    );
    assert!(
        speedup >= 100.0,
        "RF P=100 expected >= 100x fewer forward evals, got {speedup:.1}x (adj={}, fd={})",
        stats_adj.forward_evals,
        fd_fwd
    );

    println!(
        "[MN09 RF Varactor]       P=100: adj_fwd={}, adj_back={}, fd_fwd={}, speedup={speedup:.1}x, f_diff={f_diff:.2e}, x_diff={x_diff:.2e}",
        stats_adj.forward_evals, stats_adj.adjoint_evals, fd_fwd
    );

    // Also verify LeastSquaresAdjointObjective (1 forward + 1 VJP across M=16 bands)
    // driven directly through minimize_adjoint_lbfgsb.
    let ls_vjp_obj = LeastSquaresAdjointObjective::new(&scalar_rf.array);
    let (res_vjp, stats_vjp) = minimize_adjoint_lbfgsb(&ls_vjp_obj, &x0, opts, &NoStop).unwrap();

    assert!(
        res_vjp.value < 1e-12,
        "RF 16-band VJP least-squares failed to converge: val={:.3e}",
        res_vjp.value
    );
    assert_eq!(
        stats_vjp.forward_evals, stats_vjp.adjoint_evals,
        "VJP least-squares must execute exactly 1 adjoint solve per forward eval regardless of M=16"
    );
}

#[test]
fn pdn_decap_placement_p200_lbfgsb_and_incremental_gek_adjoint_ingestion() {
    // Part A: L-BFGS-B on 20x10 = 200-parameter PDN decap placement proxy.
    let pdn = PdnDecapProxy::new(20, 10, 0.08);
    let x0 = pdn.initial_point();
    let fd_pdn = FdObjectiveWrapper::new(&pdn);
    let opts = LbfgsBOptions {
        memory: 12,
        max_iterations: 200,
        grad_tol: 1e-8,
        ftol: 1e-15,
        step_tol: 1e-14,
        ..LbfgsBOptions::default()
    };

    let (res_adj, stats_adj) = minimize_adjoint_lbfgsb(&pdn, &x0, opts, &NoStop).unwrap();
    let res_fd = LbfgsB::new(opts).solve(&fd_pdn, &x0, &NoStop).unwrap();

    let fd_fwd = fd_pdn.forward_evals();
    let speedup = stats_adj.forward_speedup_vs(fd_fwd);
    let f_diff = (res_adj.value - res_fd.value).abs();
    let x_diff = max_abs_diff(&res_adj.x, &res_fd.x);

    assert!(res_adj.termination.is_converged() && res_fd.termination.is_converged());
    assert!(
        f_diff < 1e-6 && x_diff < 1e-6,
        "PDN P=200 parity failed: f_diff={f_diff:.3e}, x_diff={x_diff:.3e}"
    );
    assert!(
        speedup >= 100.0,
        "PDN P=200 expected >= 100x fewer forward evals, got {speedup:.1}x (adj={}, fd={})",
        stats_adj.forward_evals,
        fd_fwd
    );

    println!(
        "[MN09 PDN L-BFGS-B]      P=200: adj_fwd={}, adj_back={}, fd_fwd={}, speedup={speedup:.1}x, f_diff={f_diff:.2e}, x_diff={x_diff:.2e}",
        stats_adj.forward_evals, stats_adj.adjoint_evals, fd_fwd
    );

    // Part B: Direct batch + incremental single-point `(y, grad)` ingestion into
    // `IncrementalGek` at P = 200 (5 sites = 1,005 scalar+gradient observations
    // from only 5 forward + 5 adjoint solves vs 2,005 FD forward solves!).
    let sites: Vec<Vec<f64>> = (0..5)
        .map(|s| {
            (0..200)
                .map(|j| {
                    let delta = 0.08 * (((s + 1) as f64) * 0.43 + (j as f64) * 0.27).sin();
                    (pdn.targets[j] + delta).clamp(0.1, 4.4)
                })
                .collect()
        })
        .collect();
    let init_refs: Vec<&[f64]> = sites[..3].iter().map(Vec::as_slice).collect();
    let kernel = GpKernel::Matern52 {
        length_scale: 12.0,
        variance: 8.0,
    };

    let (mut gek, stats_fit) =
        fit_adjoint_gek(&pdn, &init_refs, kernel.clone(), 1e-6, 1e-5, 6).unwrap();
    let mut ws = SurrogateWorkspace::with_capacity(6 * 201, 200);
    let (_, stats_s3) = gek.append_adjoint_site(&pdn, &sites[3], &mut ws).unwrap();
    let (_, stats_s4) = gek.append_adjoint_site(&pdn, &sites[4], &mut ws).unwrap();
    let total_gek_stats = stats_fit.merge(stats_s3).merge(stats_s4);

    assert_eq!(gek.num_sites(), 5);
    assert_eq!(gek.obs_rows(), 5 * 201);
    assert_eq!(total_gek_stats, AdjointEvalStats::new(5, 5));

    // Verify exact posterior gradient & value interpolation at ingested site 4.
    let mut true_g4 = vec![0.0_f64; 200];
    let true_y4 = pdn.eval_value_and_grad(&sites[4], &mut true_g4).unwrap();
    let pred_s4 = gek
        .predict_with_gradient_with_workspace(&sites[4], &mut ws)
        .unwrap();
    assert!(
        (pred_s4.mean - true_y4).abs() < 1e-3,
        "GEK value interpolation error at site 4: {}",
        (pred_s4.mean - true_y4).abs()
    );
    assert!(
        max_abs_diff(ws.mean_grad(200), &true_g4) < 1e-3,
        "GEK gradient interpolation error at site 4: {}",
        max_abs_diff(ws.mean_grad(200), &true_g4)
    );

    // Equivalent central-FD gradient collection for 5 sites in P=200 takes 5*(2*200+1) = 2005 forward evals.
    let equivalent_fd_evals = 5 * (2 * 200 + 1);
    let gek_speedup = total_gek_stats.forward_speedup_vs(equivalent_fd_evals);
    assert!(
        gek_speedup >= 400.0,
        "expected >= 400x GEK ingestion speedup, got {gek_speedup:.1}x"
    );

    // Compare GEK prediction accuracy vs value-only 5-point GP at an unseen PDN query.
    let query: Vec<f64> = (0..200)
        .map(|j| {
            (0.5 * sites[0][j] + 0.5 * sites[4][j] + 0.015 * ((j as f64) * 0.19).cos())
                .clamp(0.1, 4.4)
        })
        .collect();
    let true_val = pdn.eval_value(&query).unwrap();
    let gek_pred = gek.predict_with_workspace(&query, &mut ws).unwrap();

    let all_refs: Vec<&[f64]> = sites.iter().map(Vec::as_slice).collect();
    let gp_vals: Vec<f64> = sites.iter().map(|s| pdn.eval_value(s).unwrap()).collect();
    let gp = IncrementalGp::fit(&all_refs, &gp_vals, kernel, 1e-6, 6).unwrap();
    let gp_pred = gp.predict_with_workspace(&query, &mut ws).unwrap();

    let gek_err = (gek_pred.mean - true_val).abs();
    let gp_err = (gp_pred.mean - true_val).abs();

    assert!(
        gek_err < 0.25 * gp_err && gek_err < 0.05,
        "200-D adjoint GEK should dramatically outperform 5-pt GP: gek_err={gek_err:.4e}, gp_err={gp_err:.4e}"
    );

    println!(
        "[MN09 PDN GEK]           P=200: sites=5 (obs=1005), adj_fwd={}, eq_fd={equivalent_fd_evals}, speedup={gek_speedup:.1}x, gek_err={gek_err:.3e} vs gp_err={gp_err:.3e}",
        total_gek_stats.forward_evals
    );

    // Part C: Multi-Fidelity GEK direct adjoint ingestion (low-fidelity lumped
    // PDN vs high-fidelity 2D coupled PDN, P = 16).
    let low_pdn = PdnDecapProxy::new(4, 4, 0.0);
    let high_pdn = PdnDecapProxy::new(4, 4, 0.12);
    let mf_sites: Vec<Vec<f64>> = (0..8)
        .map(|s| {
            (0..16)
                .map(|j| {
                    let delta = 0.2 * (((s + 1) as f64) * 0.51 + (j as f64) * 0.33).sin();
                    (high_pdn.targets[j] + delta).clamp(0.1, 4.4)
                })
                .collect()
        })
        .collect();
    let low_refs: Vec<&[f64]> = mf_sites.iter().map(Vec::as_slice).collect();
    let high_refs: Vec<&[f64]> = mf_sites[..3].iter().map(Vec::as_slice).collect();

    let mf_opts = MultiFidelityGekAdjointOptions::new(
        GpKernel::Matern52 {
            length_scale: 2.5,
            variance: 2.0,
        },
        GpKernel::Matern52 {
            length_scale: 2.5,
            variance: 0.4,
        },
    );

    let (mf_gek, low_stats, high_stats) =
        fit_adjoint_multi_fidelity_gek(&low_pdn, &high_pdn, &low_refs, &high_refs, &mf_opts)
            .unwrap();

    assert_eq!(low_stats, AdjointEvalStats::new(8, 8));
    assert_eq!(high_stats, AdjointEvalStats::new(3, 3));

    let mf_query: Vec<f64> = (0..16)
        .map(|j| (high_pdn.targets[j] + 0.06 * ((j as f64) * 0.29).cos()).clamp(0.1, 4.4))
        .collect();
    let mf_true = high_pdn.eval_value(&mf_query).unwrap();
    let mf_pred = mf_gek.predict(&mf_query).unwrap();
    let mf_err = (mf_pred.mean - mf_true).abs();

    assert!(
        mf_err < 0.05 && mf_pred.variance >= 0.0,
        "MF-GEK adjoint prediction error too high: err={mf_err:.4e}, pred={mf_pred:?}"
    );
}

#[test]
fn core_adjoint_adapters_and_workspace_solvers_perform_zero_warm_heap_allocations() {
    // 1. AdjointToScalarProblem + LbfgsB::solve_adjoint_in_place (P = 20).
    let scalar_prob = CoupledSizingProxy::new(20);
    let x0_scalar = scalar_prob.initial_point();
    let scalar_adapter = AdjointToScalarProblem::new(&scalar_prob);
    let mut grad_20 = vec![0.0_f64; 20];
    let mut lbfgs_ws = LbfgsBWorkspace::new(20, 8).unwrap();
    let lbfgs = LbfgsB::new(LbfgsBOptions {
        memory: 8,
        max_iterations: 100,
        grad_tol: 1e-8,
        ..LbfgsBOptions::default()
    });

    let (summary, stats) = assert_zero_allocs(
        "AdjointToScalarProblem + LbfgsB::solve_adjoint_in_place (P=20)",
        || {
            let _ = scalar_adapter.eval(&x0_scalar).unwrap();
            let _ = scalar_adapter
                .eval_with_grad(&x0_scalar, &mut grad_20)
                .unwrap();

            lbfgs
                .solve_adjoint_in_place(&scalar_prob, &x0_scalar, None, &NoStop, &mut lbfgs_ws)
                .unwrap()
        },
    );

    assert!(summary.termination.is_converged());
    assert!(stats.forward_evals > 0 && stats.forward_evals == stats.adjoint_evals);

    // 2. AdjointToLeastSquares (custom jacobian_rows AND default vjp-based jacobian_rows)
    //    + LmSolver::solve_adjoint_in_place (P = 40, M = 6).
    let opamp_ls = MultiCornerOpAmpSpecs::new(40, 6);
    let x0_ls = opamp_ls.initial_point();
    let ls_adapter = AdjointToLeastSquares::new(&opamp_ls);
    let mut res_6 = [0.0_f64; 6];
    let mut jac_6x40 = vec![0.0_f64; 6 * 40];
    let mut lm_ws = LmWorkspace::new(40, 6).unwrap();
    let lm = LmSolver::new(LmOptions {
        max_iterations: 40,
        cost_tol: 1e-20,
        ..LmOptions::default()
    });

    let (lm_sum, lm_stats) = assert_zero_allocs(
        "AdjointToLeastSquares + LmSolver::solve_adjoint_in_place (P=40, M=6)",
        || {
            ls_adapter.eval_residuals(&x0_ls, &mut res_6).unwrap();
            ls_adapter.eval_jacobian(&x0_ls, &mut jac_6x40).unwrap();

            lm.solve_adjoint_in_place(&opamp_ls, &x0_ls, None, &NoStop, &mut lm_ws)
                .unwrap()
        },
    );

    assert!(lm_sum.cost < 1e-16);
    assert!(lm_stats.forward_evals > 0 && lm_stats.adjoint_evals > 0);

    // 3. AdjointToConstrainedProblem fused & individual hooks (P = 40, M = 7 <= 64).
    let opamp_nlp = MultiCornerOpAmpConstrained::new(40);
    let x0_nlp = opamp_nlp.initial_point();
    let nlp_adapter = AdjointToConstrainedProblem::new(&opamp_nlp, 1, 5).unwrap();
    let mut grad_40 = vec![0.0_f64; 40];
    let mut h_1 = [0.0_f64; 1];
    let mut g_5 = [0.0_f64; 5];
    let mut jh_40 = vec![0.0_f64; 40];
    let mut jg_200 = vec![0.0_f64; 5 * 40];

    assert_zero_allocs(
        "AdjointToConstrainedProblem (all value/grad/jacobian/fused hooks, P=40, M=7)",
        || {
            let _ = nlp_adapter.eval_objective(&x0_nlp).unwrap();
            let _ = nlp_adapter
                .eval_objective_grad(&x0_nlp, &mut grad_40)
                .unwrap();
            nlp_adapter.eval_equalities(&x0_nlp, &mut h_1).unwrap();
            nlp_adapter.eval_inequalities(&x0_nlp, &mut g_5).unwrap();
            nlp_adapter
                .eval_equality_jacobian(&x0_nlp, &mut jh_40)
                .unwrap();
            nlp_adapter
                .eval_inequality_jacobian(&x0_nlp, &mut jg_200)
                .unwrap();
            let _ = nlp_adapter
                .eval_all_values(&x0_nlp, &mut h_1, &mut g_5)
                .unwrap();
            let _ = nlp_adapter
                .eval_all_values_and_obj_grad(&x0_nlp, &mut grad_40, &mut h_1, &mut g_5)
                .unwrap();
            nlp_adapter
                .eval_constraint_jacobians(&x0_nlp, &mut jh_40, &mut jg_200)
                .unwrap();
        },
    );

    assert_eq!(nlp_adapter.stats(), AdjointEvalStats::new(6, 14));

    // 4. WeightedAdjointObjective + LeastSquaresAdjointObjective + default jacobian_rows (P = 100, M = 16).
    let rf = RfVaractorMatchingArray::new(100, 16);
    let x0_rf = rf.initial_point();
    let weighted_rf = WeightedAdjointObjective::new(&rf, vec![0.25; 16]).unwrap();
    let ls_scalar_rf = LeastSquaresAdjointObjective::new(&rf);
    let mut grad_100 = vec![0.0_f64; 100];
    let mut jac_16x100 = vec![0.0_f64; 16 * 100];

    assert_zero_allocs(
        "WeightedAdjointObjective + LeastSquaresAdjointObjective + default jacobian_rows (P=100, M=16)",
        || {
            let _ = weighted_rf.eval_value(&x0_rf).unwrap();
            let _ = weighted_rf
                .eval_value_and_grad(&x0_rf, &mut grad_100)
                .unwrap();
            let _ = ls_scalar_rf.eval_value(&x0_rf).unwrap();
            let _ = ls_scalar_rf
                .eval_value_and_grad(&x0_rf, &mut grad_100)
                .unwrap();
            rf.jacobian_rows(&x0_rf, &mut jac_16x100).unwrap();
        },
    );

    // 5. IncrementalGek::append_adjoint_site with pre-reserved capacity (P = 16).
    let small_pdn = PdnDecapProxy::new(4, 4, 0.08);
    let init_pts: Vec<Vec<f64>> = (0..3)
        .map(|s| {
            (0..16)
                .map(|j| {
                    (small_pdn.targets[j]
                        + 0.15 * (((s + 1) as f64) * 0.4 + (j as f64) * 0.2).sin())
                    .clamp(0.1, 4.4)
                })
                .collect()
        })
        .collect();
    let init_refs: Vec<&[f64]> = init_pts.iter().map(Vec::as_slice).collect();
    let new_pt: Vec<f64> = (0..16)
        .map(|j| (small_pdn.targets[j] + 0.07 * ((j as f64) * 0.35).cos()).clamp(0.1, 4.4))
        .collect();

    let (mut gek, _) = IncrementalGek::fit_adjoint(
        &small_pdn,
        &init_refs,
        GpKernel::Matern52 {
            length_scale: 2.0,
            variance: 2.0,
        },
        1e-6,
        1e-5,
        8,
    )
    .unwrap();
    let mut gek_ws = SurrogateWorkspace::with_capacity(8 * 17, 16);

    let (appended_y, appended_stats) =
        assert_zero_allocs("IncrementalGek::append_adjoint_site (P=16)", || {
            gek.append_adjoint_site(&small_pdn, &new_pt, &mut gek_ws)
                .unwrap()
        });

    assert!(appended_y.is_finite());
    assert_eq!(appended_stats, AdjointEvalStats::new(1, 1));
    assert_eq!(gek.num_sites(), 4);
}

#[test]
fn adjoint_gek_mle_batch_and_bo_candidate_ingestion_wire_zero_fd() {
    // Arrange
    let low_pdn = PdnDecapProxy::new(2, 2, 0.0);
    let high_pdn = PdnDecapProxy::new(2, 2, 0.12);
    let pts: Vec<Vec<f64>> = (0..6)
        .map(|s| {
            (0..4)
                .map(|j| {
                    let delta = 0.25 * (((s + 1) as f64) * 0.61 + (j as f64) * 0.43).sin();
                    (high_pdn.targets[j] + delta).clamp(0.1, 4.4)
                })
                .collect()
        })
        .collect();
    let init_refs: Vec<&[f64]> = pts[..4].iter().map(Vec::as_slice).collect();
    let extra_refs: Vec<&[f64]> = pts[4..].iter().map(Vec::as_slice).collect();

    // Act: fit_adjoint_gek_mle + append_adjoint_sites_batch.
    let (mut gek, fit_stats) = fit_adjoint_gek_mle(
        &high_pdn,
        &init_refs,
        GpKernel::Matern52 {
            length_scale: 1.5,
            variance: 1.5,
        },
        1e-6,
        1e-5,
        GpFitOptions::default().with_max_iters(20),
        8,
    )
    .unwrap();
    let mut ws = SurrogateWorkspace::with_capacity(8 * 5, 4);
    let batch_stats = gek
        .append_adjoint_sites_batch(&high_pdn, &extra_refs, &mut ws)
        .unwrap();

    // Assert
    assert_eq!(fit_stats, AdjointEvalStats::new(4, 4));
    assert_eq!(batch_stats, AdjointEvalStats::new(2, 2));
    assert_eq!(gek.num_sites(), 6);

    // Verify BayesianOptimizer and MultiFidelityBayesianOptimizer candidate adjoint helpers.
    let space = DesignSpace::new(vec![VariableSpec::continuous(0.1, 4.4); 4]).unwrap();
    let mut bo = BayesianOptimizer::new(
        space.clone(),
        BoOptions {
            num_initial_points: 3,
            use_gradients: true,
            seed: 13,
            ..BoOptions::default()
        },
    )
    .unwrap();

    let batch = bo.ask(3).unwrap();
    let mut bo_evals = Vec::with_capacity(batch.len());
    let mut bo_stats = AdjointEvalStats::default();

    for cand in &batch {
        let (ev, st) = bo.evaluate_adjoint_candidate(&high_pdn, cand).unwrap();
        assert!(ev.gradient.is_some());
        bo_stats = bo_stats.merge(st);
        bo_evals.push(ev);
    }

    bo.tell(&bo_evals).unwrap();
    assert_eq!(bo_stats, AdjointEvalStats::new(3, 3));

    let mut mf = MultiFidelityBayesianOptimizer::new(
        space,
        MultiFidelityBoOptions {
            num_initial_low: 4,
            num_initial_high: 2,
            seed: 17,
            ..MultiFidelityBoOptions::default()
        },
    )
    .unwrap();

    let mf_batch = mf.ask(6).unwrap();
    let mut mf_evals = Vec::with_capacity(mf_batch.len());
    let mut low_st = AdjointEvalStats::default();
    let mut high_st = AdjointEvalStats::default();

    for cand in &mf_batch {
        let (ev, ls, hs) = mf
            .evaluate_adjoint_candidate(&low_pdn, &high_pdn, cand)
            .unwrap();
        assert!(ev.gradient.is_some());
        low_st = low_st.merge(ls);
        high_st = high_st.merge(hs);
        mf_evals.push(ev);
    }

    mf.tell(&mf_evals).unwrap();
    assert_eq!(low_st, AdjointEvalStats::new(4, 4));
    assert_eq!(high_st, AdjointEvalStats::new(2, 2));
    assert!(mf.model().is_some());
}

//! Comprehensive MN10 verification suite:
//! - Matrix-free `TrustRegionNewtonCg` and `LimitedMemorySr1TrustRegion` on
//!   high-D Rosenbrock (`n = 5,000–20,000`), negative-curvature saddle escape,
//!   and PDE-like banded quadratics with Jacobi preconditioning.
//! - Directional FD HVP adapter (`FdHvpObjective`).
//! - Matrix-free Byrd–Omojokun `TruncatedNewtonSqp` on high-D nonlinearly
//!   constrained problems (`P = 500–2,000`).
//! - Compact L-BFGS / L-SR1 bordered sparse KKT IPOPT scaling to `P = 5,000–20,000`.
//! - Wächter–Biegler Feasibility Restoration counterexample & local infeasibility
//!   certification.
//! - Gebremedhin–Manne–Pothen symmetric Star & Acyclic `SparseHessianColoring`
//!   exact recovery (`< 1e-12` parity) on banded, 2D-grid, and circuit star-bus graphs.

use std::time::Instant;

use minimancer_core::{
    Bounds, ConstrainedHvp, ConstrainedProblem, DiagonalPreconditioner, FdHvpMode, FdHvpObjective,
    HessianVectorProduct, NoStop, Objective, Result, SparseConstrainedProblem, SparseEntry,
    SparseToConstrainedHvp, TerminationReason,
};
use minimancer_local::{
    ColoringKind, HessianApproximation, InteriorPointOptions, InteriorPointSolver,
    LimitedMemorySr1Options, LimitedMemorySr1TrustRegion, SparseHessianColoring,
    SparseHessianRecoveryWorkspace, TruncatedNewtonSqp, TruncatedNewtonSqpOptions,
    TrustRegionNewtonCg, TrustRegionNewtonCgOptions, VertexOrdering,
};

struct BlockRosenbrock {
    n: usize,
}

impl Objective for BlockRosenbrock {
    fn dim(&self) -> usize {
        self.n
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut s = 0.0;

        for i in (0..self.n).step_by(2) {
            let a = x[i + 1] - x[i] * x[i];
            let b = 1.0 - x[i];
            s += 100.0 * a * a + b * b;
        }

        Ok(s)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64> {
        let mut s = 0.0;

        for i in (0..self.n).step_by(2) {
            let a = x[i + 1] - x[i] * x[i];
            let b = 1.0 - x[i];
            s += 100.0 * a * a + b * b;
            g[i] = -400.0 * x[i] * a - 2.0 * b;
            g[i + 1] = 200.0 * a;
        }

        Ok(s)
    }
}

impl HessianVectorProduct for BlockRosenbrock {
    fn eval_hvp(&self, x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<()> {
        for i in (0..self.n).step_by(2) {
            let h00 = 1200.0 * x[i] * x[i] - 400.0 * x[i + 1] + 2.0;
            let h01 = -400.0 * x[i];
            let h11 = 200.0;
            hv[i] = h00 * v[i] + h01 * v[i + 1];
            hv[i + 1] = h01 * v[i] + h11 * v[i + 1];
        }

        Ok(())
    }
}

#[test]
fn newton_cg_and_lsr1_scale_to_large_rosenbrock_in_linear_memory() {
    // Arrange
    let n = if cfg!(debug_assertions) {
        5_000
    } else {
        20_000
    };
    let prob = BlockRosenbrock { n };
    let mut x0 = vec![0.0_f64; n];

    for i in (0..n).step_by(2) {
        x0[i] = -1.2;
        x0[i + 1] = 1.0;
    }

    let ncg = TrustRegionNewtonCg::new(TrustRegionNewtonCgOptions {
        grad_tol: 1e-8,
        max_iterations: 200,
        escape_saddle_points: false,
        ..TrustRegionNewtonCgOptions::default()
    });
    let lsr1 = LimitedMemorySr1TrustRegion::new(LimitedMemorySr1Options {
        memory: 8,
        grad_tol: 1e-7,
        max_iterations: 500,
        ..LimitedMemorySr1Options::default()
    });

    // Act
    let t0 = Instant::now();
    let res_ncg = ncg.solve(&prob, &x0, &NoStop).unwrap();
    let dt_ncg = t0.elapsed();

    let t1 = Instant::now();
    let res_lsr1 = lsr1.solve(&prob, &x0, &NoStop).unwrap();
    let dt_lsr1 = t1.elapsed();

    // Assert
    assert!(
        res_ncg.value < 1e-12 && res_ncg.grad_norm < 1e-8,
        "Newton-CG failed on {n}D Rosenbrock: f={:.3e}, gn={:.3e}, iters={}, dt={:.3}s",
        res_ncg.value,
        res_ncg.grad_norm,
        res_ncg.iterations,
        dt_ncg.as_secs_f64()
    );
    assert!(
        res_lsr1.value < 1e-8 && res_lsr1.grad_norm < 1e-6,
        "L-SR1 failed on {n}D Rosenbrock: f={:.3e}, gn={:.3e}, iters={}, dt={:.3}s",
        res_lsr1.value,
        res_lsr1.grad_norm,
        res_lsr1.iterations,
        dt_lsr1.as_secs_f64()
    );
}

/// Nonconvex Mexican-hat / double-well saddle objective:
/// $f(x) = \sum_{i=0}^{n/2-1} \left(\frac{1}{2} x_{2i}^2 - \frac{1}{2} x_{2i+1}^2 + \frac{1}{4} x_{2i+1}^4\right)$
/// Exact saddle at $x = 0$ ($f = 0, \nabla f = 0, \lambda_{\min} = -1$);
/// global minima at $x_{2i} = 0, x_{2i+1} = \pm 1$ with $f^* = -0.25 \cdot (n/2)$.
struct NonconvexSaddleObjective {
    n: usize,
}

impl Objective for NonconvexSaddleObjective {
    fn dim(&self) -> usize {
        self.n
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut s = 0.0;

        for i in (0..self.n).step_by(2) {
            let a = x[i];
            let b = x[i + 1];
            s += 0.5 * a * a - 0.5 * b * b + 0.25 * b * b * b * b;
        }

        Ok(s)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64> {
        let mut s = 0.0;

        for i in (0..self.n).step_by(2) {
            let a = x[i];
            let b = x[i + 1];
            let b2 = b * b;
            s += 0.5 * a * a - 0.5 * b2 + 0.25 * b2 * b2;
            g[i] = a;
            g[i + 1] = -b + b * b2;
        }

        Ok(s)
    }
}

impl HessianVectorProduct for NonconvexSaddleObjective {
    fn eval_hvp(&self, x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<()> {
        for i in (0..self.n).step_by(2) {
            let b = x[i + 1];
            hv[i] = v[i];
            hv[i + 1] = (-1.0 + 3.0 * b * b) * v[i + 1];
        }

        Ok(())
    }
}

#[test]
fn newton_cg_and_lsr1_escape_nonconvex_saddle_points() {
    // Arrange
    let n = 20_usize;
    let prob = NonconvexSaddleObjective { n };
    let f_star = -0.25 * ((n / 2) as f64);

    // 1. Exact zero-gradient saddle point x0 = 0!
    let x_exact_saddle = vec![0.0_f64; n];
    let ncg = TrustRegionNewtonCg::new(TrustRegionNewtonCgOptions {
        grad_tol: 1e-8,
        escape_saddle_points: true,
        second_order_tol: 1e-6,
        max_iterations: 200,
        ..TrustRegionNewtonCgOptions::default()
    });

    // Act
    let res_exact = ncg.solve(&prob, &x_exact_saddle, &NoStop).unwrap();

    // Assert
    assert!(
        (res_exact.value - f_star).abs() < 1e-8 && res_exact.grad_norm < 1e-8,
        "Newton-CG failed to escape exact saddle x=0: f={:.6e} (target {f_star}), gn={:.3e}",
        res_exact.value,
        res_exact.grad_norm
    );

    // 2. Near-saddle start where negative curvature dominates: both Newton-CG and L-SR1 escape!
    let mut x_near_saddle = vec![0.0_f64; n];

    for i in (0..n).step_by(2) {
        x_near_saddle[i] = 0.5;
        x_near_saddle[i + 1] = 1e-4 * if (i / 2) % 2 == 0 { 1.0 } else { -1.0 };
    }

    let lsr1 = LimitedMemorySr1TrustRegion::new(LimitedMemorySr1Options {
        memory: 8,
        grad_tol: 1e-8,
        max_iterations: 400,
        ..LimitedMemorySr1Options::default()
    });

    let res_lsr1 = lsr1.solve(&prob, &x_near_saddle, &NoStop).unwrap();

    assert!(
        (res_lsr1.value - f_star).abs() < 1e-7 && res_lsr1.grad_norm < 1e-7,
        "L-SR1 failed to escape near-saddle: f={:.6e} (target {f_star}), gn={:.3e}",
        res_lsr1.value,
        res_lsr1.grad_norm
    );
}

/// Anisotropic 1D PDE-like tridiagonal quadratic with wide stiffness scaling.
struct BandedPdeQuadratic {
    n: usize,
    diag: Vec<f64>,
    rhs: Vec<f64>,
}

impl BandedPdeQuadratic {
    fn new(n: usize) -> Self {
        let diag: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / (n.max(1) as f64);
                2.5 + 100.0 * t * t
            })
            .collect();
        let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.037).sin()).collect();
        Self { n, diag, rhs }
    }
}

impl Objective for BandedPdeQuadratic {
    fn dim(&self) -> usize {
        self.n
    }

    fn eval(&self, x: &[f64]) -> Result<f64> {
        let mut f = 0.0;

        for i in 0..self.n {
            let mut ax = self.diag[i] * x[i];

            if i > 0 {
                ax -= 0.5 * x[i - 1];
            }

            if i + 1 < self.n {
                ax -= 0.5 * x[i + 1];
            }

            f += 0.5 * x[i] * ax - self.rhs[i] * x[i];
        }

        Ok(f)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn eval_with_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64> {
        let mut f = 0.0;

        for i in 0..self.n {
            let mut ax = self.diag[i] * x[i];

            if i > 0 {
                ax -= 0.5 * x[i - 1];
            }

            if i + 1 < self.n {
                ax -= 0.5 * x[i + 1];
            }

            f += 0.5 * x[i] * ax - self.rhs[i] * x[i];
            g[i] = ax - self.rhs[i];
        }

        Ok(f)
    }
}

impl HessianVectorProduct for BandedPdeQuadratic {
    fn eval_hvp(&self, _x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<()> {
        for i in 0..self.n {
            let mut av = self.diag[i] * v[i];

            if i > 0 {
                av -= 0.5 * v[i - 1];
            }

            if i + 1 < self.n {
                av -= 0.5 * v[i + 1];
            }

            hv[i] = av;
        }

        Ok(())
    }
}

#[test]
fn preconditioned_newton_cg_accelerates_banded_pde_and_fd_hvp_matches_exact() {
    // Arrange
    let n = 5_000_usize;
    let pde = BandedPdeQuadratic::new(n);
    let x0 = vec![0.0_f64; n];
    let prec = DiagonalPreconditioner::from_diag(&pde.diag).unwrap();

    let ncg = TrustRegionNewtonCg::new(TrustRegionNewtonCgOptions {
        grad_tol: 1e-9,
        initial_trust_radius: 100.0,
        max_trust_radius: 1e5,
        escape_saddle_points: false,
        ..TrustRegionNewtonCgOptions::default()
    });

    // Act
    let mut ws_unprec = minimancer_local::TrustRegionNewtonCgWorkspace::new(n).unwrap();
    let sum_unprec = ncg
        .solve_in_place(&pde, &x0, &NoStop, &mut ws_unprec)
        .unwrap();

    let mut ws_prec = minimancer_local::TrustRegionNewtonCgWorkspace::new(n).unwrap();
    let sum_prec = ncg
        .solve_in_place_with_preconditioner(&pde, Some(&prec), &x0, &NoStop, &mut ws_prec)
        .unwrap();

    // Assert
    assert!(sum_unprec.grad_norm < 1e-8);
    assert!(sum_prec.grad_norm < 1e-8);
    assert!(
        sum_prec.cg_iterations < sum_unprec.cg_iterations / 2,
        "expected Jacobi preconditioning to cut CG iters > 2x: prec={} vs unprec={}",
        sum_prec.cg_iterations,
        sum_unprec.cg_iterations
    );

    // Verify FdHvpObjective matches exact HVP to < 1e-9 and solves Rosenbrock seamlessly!
    let rosen = BlockRosenbrock { n: 20 };
    let fd_central = FdHvpObjective::new(BlockRosenbrock { n: 20 }).with_mode(FdHvpMode::Central);
    let x_probe: Vec<f64> = (0..20).map(|i| -0.7 + 0.1 * (i as f64)).collect();
    let v_probe: Vec<f64> = (0..20).map(|i| ((i as f64) + 1.0).cos()).collect();
    let mut hv_exact = vec![0.0_f64; 20];
    let mut hv_fd = vec![0.0_f64; 20];

    rosen.eval_hvp(&x_probe, &v_probe, &mut hv_exact).unwrap();
    fd_central.eval_hvp(&x_probe, &v_probe, &mut hv_fd).unwrap();

    let max_err = hv_exact
        .iter()
        .zip(hv_fd.iter())
        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(max_err < 1e-7, "FdHvpObjective central error={max_err:.3e}");

    let res_fd = TrustRegionNewtonCg::new(TrustRegionNewtonCgOptions {
        grad_tol: 1e-7,
        max_iterations: 200,
        escape_saddle_points: false,
        ..TrustRegionNewtonCgOptions::default()
    })
    .solve(&fd_central, &[-1.2, 1.0].repeat(10), &NoStop)
    .unwrap();
    assert!(res_fd.value < 1e-10, "fd_hvp rosenbrock f={}", res_fd.value);
}

/// High-D nonlinearly constrained problem for `TruncatedNewtonSqp` (P = 500–2,000).
struct HighDimNonlinearEqProblem {
    n: usize,
    m_h: usize,
    targets: Vec<f64>,
}

impl HighDimNonlinearEqProblem {
    fn new(n: usize) -> Self {
        let m_h = n / 2;
        let targets: Vec<f64> = (0..n)
            .map(|i| 0.5 + 0.3 * ((i as f64) * 0.05).sin())
            .collect();
        Self { n, m_h, targets }
    }
}

impl ConstrainedProblem for HighDimNonlinearEqProblem {
    fn dim(&self) -> usize {
        self.n
    }

    fn num_inequalities(&self) -> usize {
        0
    }

    fn num_equalities(&self) -> usize {
        self.m_h
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        let mut f = 0.0;

        for i in 0..self.n {
            let d = x[i] - self.targets[i];
            let x2 = x[i] * x[i];
            f += 0.5 * d * d + 0.02 * x2 * x2;
        }

        for i in 1..self.n {
            let diff = x[i] - x[i - 1];
            f += 0.05 * diff * diff;
        }

        Ok(f)
    }

    fn eval_objective_grad(&self, x: &[f64], grad: &mut [f64]) -> Result<f64> {
        let mut f = 0.0;

        for i in 0..self.n {
            let d = x[i] - self.targets[i];
            let x2 = x[i] * x[i];
            f += 0.5 * d * d + 0.02 * x2 * x2;
            grad[i] = d + 0.08 * x[i] * x2;
        }

        for i in 1..self.n {
            let diff = x[i] - x[i - 1];
            f += 0.05 * diff * diff;
            grad[i] += 0.1 * diff;
            grad[i - 1] -= 0.1 * diff;
        }

        Ok(f)
    }

    fn eval_inequalities(&self, _x: &[f64], _g: &mut [f64]) -> Result<()> {
        Ok(())
    }

    fn eval_equalities(&self, x: &[f64], h: &mut [f64]) -> Result<()> {
        for k in 0..self.m_h {
            let a = x[2 * k];
            let b = x[2 * k + 1];
            h[k] = a + b + 0.1 * a * a - 1.0;
        }

        Ok(())
    }

    fn has_analytic_derivatives(&self) -> bool {
        true
    }
}

impl ConstrainedHvp for HighDimNonlinearEqProblem {
    fn eval_lagrangian_hvp(
        &self,
        x: &[f64],
        obj_factor: f64,
        lambda_h: &[f64],
        _lambda_g: &[f64],
        v: &[f64],
        hv: &mut [f64],
    ) -> Result<()> {
        for i in 0..self.n {
            let mut diag = obj_factor * (1.0 + 0.24 * x[i] * x[i]);

            if i > 0 {
                diag += obj_factor * 0.1;
            }

            if i + 1 < self.n {
                diag += obj_factor * 0.1;
            }

            if i % 2 == 0 && i / 2 < self.m_h {
                diag += 0.2 * lambda_h[i / 2];
            }

            let mut acc = diag * v[i];

            if i > 0 {
                acc -= obj_factor * 0.1 * v[i - 1];
            }

            if i + 1 < self.n {
                acc -= obj_factor * 0.1 * v[i + 1];
            }

            hv[i] = acc;
        }

        Ok(())
    }

    fn eval_jvp(&self, x: &[f64], v: &[f64], jh_v: &mut [f64], _jg_v: &mut [f64]) -> Result<()> {
        for k in 0..self.m_h {
            jh_v[k] = (1.0 + 0.2 * x[2 * k]) * v[2 * k] + v[2 * k + 1];
        }

        Ok(())
    }

    fn eval_vjp(&self, x: &[f64], u_h: &[f64], _u_g: &[f64], jtu: &mut [f64]) -> Result<()> {
        jtu.fill(0.0);

        for k in 0..self.m_h {
            jtu[2 * k] = (1.0 + 0.2 * x[2 * k]) * u_h[k];
            jtu[2 * k + 1] = u_h[k];
        }

        Ok(())
    }
}

#[test]
fn truncated_newton_sqp_solves_high_dim_nonlinear_constrained_problems() {
    // Arrange: 1,000-D (2,000-D in release) nonlinearly equality-constrained problem
    let n = if cfg!(debug_assertions) { 1_000 } else { 2_000 };
    let prob = HighDimNonlinearEqProblem::new(n);
    let x0 = vec![0.1_f64; n];
    let solver = TruncatedNewtonSqp::new(TruncatedNewtonSqpOptions {
        kkt_tol: 1e-8,
        max_iterations: 100,
        ..TruncatedNewtonSqpOptions::default()
    });

    // Act
    let res = solver.solve(&prob, &x0, &NoStop).unwrap();

    // Assert
    assert!(
        res.kkt_residual < 1e-7,
        "TruncatedNewtonSqp {n}D eq KKT too large: {:.3e} (p={:.3e}, d={:.3e}, iters={})",
        res.kkt_residual,
        res.primal_feasibility,
        res.dual_feasibility,
        res.iterations
    );

    // Also verify mixed equality + inequality + box-constrained 500-D NLP via SparseToConstrainedHvp!
    let sparse_500 = LargeSparseNlpForCompactQn::new(500);
    let hvp_500 = SparseToConstrainedHvp::new(sparse_500);
    let x0_500 = vec![0.35_f64; 500];
    let res_500 = TruncatedNewtonSqp::new(TruncatedNewtonSqpOptions {
        kkt_tol: 1e-6,
        max_iterations: 150,
        ..TruncatedNewtonSqpOptions::default()
    })
    .solve(&hvp_500, &x0_500, &NoStop)
    .unwrap();

    assert!(
        res_500.kkt_residual < 1e-5,
        "TruncatedNewtonSqp 500D mixed KKT too large: {:.3e} (p={:.3e}, d={:.3e}, c={:.3e}, iters={}, term={:?})",
        res_500.kkt_residual,
        res_500.primal_feasibility,
        res_500.dual_feasibility,
        res_500.complementarity,
        res_500.iterations,
        res_500.termination
    );
}

struct LargeSparseNlpForCompactQn {
    n: usize,
    m_h: usize,
    m_g: usize,
    targets: Vec<f64>,
    eq_rhs: Vec<f64>,
    bounds: Bounds,
    jac_pat: Vec<SparseEntry>,
    hess_pat: Vec<SparseEntry>,
}

impl LargeSparseNlpForCompactQn {
    fn new(n: usize) -> Self {
        let m_h = n / 2;
        let m_g = n / 5;
        let targets: Vec<f64> = (0..n)
            .map(|i| {
                let wave = 0.2 * ((i as f64) * 0.013).sin();
                if i % 2 == 0 { 0.9 + wave } else { 0.1 + wave }
            })
            .collect();
        let eq_rhs: Vec<f64> = (0..m_h)
            .map(|k| 1.0 + 0.15 * ((k as f64) * 0.021).cos())
            .collect();
        let bounds = Bounds::new(vec![0.15; n], vec![0.85; n]).unwrap();

        let mut jac_pat = Vec::with_capacity(2 * m_h + 2 * m_g);

        for k in 0..m_h {
            jac_pat.push(SparseEntry::new(k, 2 * k));
            jac_pat.push(SparseEntry::new(k, 2 * k + 1));
        }

        for j in 0..m_g {
            jac_pat.push(SparseEntry::new(m_h + j, 5 * j));
            jac_pat.push(SparseEntry::new(m_h + j, 5 * j + 1));
        }

        let mut hess_pat = Vec::with_capacity(2 * n - 1);

        for i in 0..n {
            hess_pat.push(SparseEntry::new(i, i));

            if i > 0 {
                hess_pat.push(SparseEntry::new(i, i - 1));
            }
        }

        Self {
            n,
            m_h,
            m_g,
            targets,
            eq_rhs,
            bounds,
            jac_pat,
            hess_pat,
        }
    }
}

impl SparseConstrainedProblem for LargeSparseNlpForCompactQn {
    fn dim(&self) -> usize {
        self.n
    }

    fn num_inequalities(&self) -> usize {
        self.m_g
    }

    fn num_equalities(&self) -> usize {
        self.m_h
    }

    fn jacobian_pattern(&self) -> &[SparseEntry] {
        &self.jac_pat
    }

    fn hessian_lower_pattern(&self) -> &[SparseEntry] {
        &self.hess_pat
    }

    fn eval_objective_and_grad(&self, x: &[f64], grad: &mut [f64]) -> Result<f64> {
        let mut f = 0.0;

        for i in 0..self.n {
            let d = x[i] - self.targets[i];
            let x2 = x[i] * x[i];
            f += 0.5 * d * d + 0.01 * x2 * x2;
            grad[i] = d + 0.04 * x[i] * x2;
        }

        for i in 1..self.n {
            let diff = x[i] - x[i - 1];
            f += 0.05 * diff * diff;
            grad[i] += 0.1 * diff;
            grad[i - 1] -= 0.1 * diff;
        }

        Ok(f)
    }

    fn eval_constraints(&self, x: &[f64], h: &mut [f64], g: &mut [f64]) -> Result<()> {
        for k in 0..self.m_h {
            h[k] = x[2 * k] + x[2 * k + 1] + 0.05 * x[2 * k] * x[2 * k] - self.eq_rhs[k];
        }

        for j in 0..self.m_g {
            g[j] = x[5 * j] - 0.5 * x[5 * j + 1] - 0.15;
        }

        Ok(())
    }

    fn eval_jacobian_values(&self, x: &[f64], vals: &mut [f64]) -> Result<()> {
        let mut idx = 0;

        for k in 0..self.m_h {
            vals[idx] = 1.0 + 0.1 * x[2 * k];
            vals[idx + 1] = 1.0;
            idx += 2;
        }

        for _ in 0..self.m_g {
            vals[idx] = 1.0;
            vals[idx + 1] = -0.5;
            idx += 2;
        }

        Ok(())
    }

    fn eval_hessian_values(
        &self,
        x: &[f64],
        obj_f: f64,
        lh: &[f64],
        _lg: &[f64],
        vals: &mut [f64],
    ) -> Result<()> {
        let mut idx = 0;

        for (i, &xi) in x.iter().enumerate() {
            let mut d = obj_f * (1.0 + 0.12 * xi * xi);

            if i > 0 {
                d += obj_f * 0.1;
            }

            if i + 1 < self.n {
                d += obj_f * 0.1;
            }

            if i % 2 == 0 && i / 2 < self.m_h {
                d += 0.1 * lh[i / 2];
            }

            vals[idx] = d;
            idx += 1;

            if i > 0 {
                vals[idx] = -0.1 * obj_f;
                idx += 1;
            }
        }

        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

#[cfg(feature = "sparse")]
#[test]
fn ipopt_compact_lbfgs_and_lsr1_scale_to_large_sparse_nlps_in_linear_memory() {
    // Arrange: P = 5,000 in debug, P = 10,000 in release (zero O(n^2) BFGS!)
    let n = if cfg!(debug_assertions) {
        5_000
    } else {
        10_000
    };
    let prob = LargeSparseNlpForCompactQn::new(n);
    let x0 = vec![0.3_f64; n];

    for (label, approx) in [
        (
            "Compact L-BFGS",
            HessianApproximation::LimitedMemoryBfgs { memory: 6 },
        ),
        (
            "Compact L-SR1",
            HessianApproximation::LimitedMemorySr1 { memory: 6 },
        ),
    ] {
        let solver = InteriorPointSolver::new(InteriorPointOptions {
            kkt_tol: 1e-8,
            max_iterations: 150,
            hessian_approximation: approx,
            ..InteriorPointOptions::default()
        });

        // Act
        let t0 = Instant::now();
        let res = solver.solve_sparse(&prob, &x0, &NoStop).unwrap();
        let dt = t0.elapsed();

        // Assert
        assert!(
            res.kkt_residual < 1e-7,
            "{label} {n}D IPOPT KKT too large: {:.3e} (p={:.3e}, d={:.3e}, c={:.3e}, iters={}, dt={:.3}s)",
            res.kkt_residual,
            res.primal_feasibility,
            res.dual_feasibility,
            res.complementarity,
            res.iterations,
            dt.as_secs_f64()
        );
    }
}

/// Classic Wächter–Biegler (2000) counterexample where standard SQP and
/// line-search interior-point methods fail/stall at $x_1 < 0$ without
/// feasibility restoration:
///
/// $$\min x_1 \quad \text{s.t.} \quad x_1^2 - x_2 - 1 = 0, \;\; x_1 - x_3 - 0.5 = 0, \;\; x_2 \ge 0, \;\; x_3 \ge 0$$
///
/// Unique optimum: $x^* = (1, 0, 0.5)$, $f^* = 1.0$.
struct WaechterBieglerCounterexample {
    bounds: Bounds,
}

impl WaechterBieglerCounterexample {
    fn new() -> Self {
        Self {
            bounds: Bounds::new(
                vec![f64::NEG_INFINITY, 0.0, 0.0],
                vec![f64::INFINITY, f64::INFINITY, f64::INFINITY],
            )
            .unwrap(),
        }
    }
}

impl ConstrainedProblem for WaechterBieglerCounterexample {
    fn dim(&self) -> usize {
        3
    }

    fn num_inequalities(&self) -> usize {
        0
    }

    fn num_equalities(&self) -> usize {
        2
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        Ok(x[0])
    }

    fn eval_objective_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64> {
        g[0] = 1.0;
        g[1] = 0.0;
        g[2] = 0.0;
        Ok(x[0])
    }

    fn eval_inequalities(&self, _x: &[f64], _g: &mut [f64]) -> Result<()> {
        Ok(())
    }

    fn eval_equalities(&self, x: &[f64], h: &mut [f64]) -> Result<()> {
        h[0] = x[0] * x[0] - x[1] - 1.0;
        h[1] = x[0] - x[2] - 0.5;
        Ok(())
    }

    fn eval_equality_jacobian(&self, x: &[f64], jh: &mut [f64]) -> Result<()> {
        jh[0] = 2.0 * x[0];
        jh[1] = -1.0;
        jh[2] = 0.0;
        jh[3] = 1.0;
        jh[4] = 0.0;
        jh[5] = -1.0;
        Ok(())
    }

    fn has_analytic_derivatives(&self) -> bool {
        true
    }

    fn has_lagrangian_hessian(&self) -> bool {
        true
    }

    fn eval_lagrangian_hessian(
        &self,
        _x: &[f64],
        _obj_f: f64,
        _lg: &[f64],
        lh: &[f64],
        hess: &mut [f64],
    ) -> Result<()> {
        hess.fill(0.0);
        hess[0] = 2.0 * lh[0];
        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

/// Genuinely infeasible NLP: $x_1^2 + x_2^2 - 1 \le 0$ and $3 - x_1 - x_2 \le 0$.
struct InfeasibleCirclesNlp;

impl ConstrainedProblem for InfeasibleCirclesNlp {
    fn dim(&self) -> usize {
        2
    }

    fn num_inequalities(&self) -> usize {
        2
    }

    fn num_equalities(&self) -> usize {
        0
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        Ok(x[0] * x[0] + x[1] * x[1])
    }

    fn eval_objective_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64> {
        g[0] = 2.0 * x[0];
        g[1] = 2.0 * x[1];
        Ok(x[0] * x[0] + x[1] * x[1])
    }

    fn eval_inequalities(&self, x: &[f64], g: &mut [f64]) -> Result<()> {
        g[0] = x[0] * x[0] + x[1] * x[1] - 1.0;
        g[1] = 3.0 - x[0] - x[1];
        Ok(())
    }

    fn eval_inequality_jacobian(&self, x: &[f64], jg: &mut [f64]) -> Result<()> {
        jg[0] = 2.0 * x[0];
        jg[1] = 2.0 * x[1];
        jg[2] = -1.0;
        jg[3] = -1.0;
        Ok(())
    }

    fn eval_equalities(&self, _x: &[f64], _h: &mut [f64]) -> Result<()> {
        Ok(())
    }

    fn has_analytic_derivatives(&self) -> bool {
        true
    }

    fn has_lagrangian_hessian(&self) -> bool {
        true
    }

    fn eval_lagrangian_hessian(
        &self,
        _x: &[f64],
        sf: f64,
        lg: &[f64],
        _lh: &[f64],
        hess: &mut [f64],
    ) -> Result<()> {
        hess[0] = 2.0 * sf + 2.0 * lg[0];
        hess[1] = 0.0;
        hess[2] = 0.0;
        hess[3] = 2.0 * sf + 2.0 * lg[0];
        Ok(())
    }
}

#[test]
fn ipopt_feasibility_restoration_solves_waechter_biegler_and_certifies_infeasibility() {
    // Arrange
    let wb = WaechterBieglerCounterexample::new();
    let solver = InteriorPointSolver::new(InteriorPointOptions {
        kkt_tol: 1e-8,
        max_iterations: 200,
        ..InteriorPointOptions::default()
    });

    // Act & Assert on classic hostile starting points x_1 < 0!
    for x0 in [[-2.0, 1.0, 1.0], [-2.0, 3.0, 1.0], [-3.0, 0.5, 0.5]] {
        let res = solver.solve(&wb, &x0, &NoStop).unwrap();

        assert!(
            res.kkt_residual < 1e-7,
            "Wächter–Biegler failed from {x0:?}: x={:?}, kkt={:.3e}, term={:?}",
            res.x,
            res.kkt_residual,
            res.termination
        );
        assert!(
            (res.x[0] - 1.0).abs() < 1e-6 && res.x[1].abs() < 1e-6 && (res.x[2] - 0.5).abs() < 1e-6,
            "Wächter–Biegler wrong optimum from {x0:?}: x={:?}",
            res.x
        );
    }

    // Verify genuinely infeasible NLP returns TerminationReason::Infeasible!
    let infeas = InfeasibleCirclesNlp;
    let res_inf = solver.solve(&infeas, &[0.0, 0.0], &NoStop).unwrap();

    assert_eq!(
        res_inf.termination,
        TerminationReason::Infeasible,
        "expected Infeasible certificate, got {:?} (primal={:.3e})",
        res_inf.termination,
        res_inf.primal_feasibility
    );
    assert!(res_inf.primal_feasibility > 0.5);
}

#[test]
fn sparse_hessian_coloring_recovers_exact_hessians_on_banded_grid_and_circuit_graphs() {
    // Helper verifying exact recovery (< 1e-12 parity) and HVP count == num_colors
    // for both Star and Acyclic colorings AND CSR/CSC compressed output!
    let verify_graph = |label: &str,
                        n: usize,
                        pat: &[SparseEntry],
                        max_colors_star: usize,
                        max_colors_acyc: usize| {
        // Assign deterministic asymmetric-looking values per lower-triangular entry (symmetric matrix!).
        let true_vals: Vec<f64> = pat
            .iter()
            .enumerate()
            .map(|(idx, e)| {
                if e.row == e.col {
                    10.0 + ((idx as f64) * 0.17).sin()
                } else {
                    -0.75 + 0.5 * (((e.row * 31 + e.col * 17) as f64) * 0.13).cos()
                }
            })
            .collect();

        let spmv = |v: &[f64], hv: &mut [f64]| -> Result<()> {
            hv.fill(0.0);

            for (e, &val) in pat.iter().zip(true_vals.iter()) {
                hv[e.row] += val * v[e.col];

                if e.row != e.col {
                    hv[e.col] += val * v[e.row];
                }
            }

            Ok(())
        };

        for (kind, max_c) in [
            (ColoringKind::Star, max_colors_star),
            (ColoringKind::Acyclic, max_colors_acyc),
        ] {
            let coloring =
                SparseHessianColoring::analyze(n, pat, kind, VertexOrdering::SmallestLast).unwrap();

            assert!(
                coloring.num_colors() <= max_c,
                "{label} ({kind:?}) used {} colors (expected <= {max_c})",
                coloring.num_colors()
            );

            let mut ws = SparseHessianRecoveryWorkspace::new(&coloring);
            let mut recovered = vec![0.0_f64; pat.len()];
            let mut hvp_calls = 0_usize;

            coloring
                .recover_lower_values_in_place(
                    |v, hv| {
                        hvp_calls += 1;
                        spmv(v, hv)
                    },
                    &mut ws,
                    &mut recovered,
                )
                .unwrap();

            assert_eq!(hvp_calls, coloring.num_colors());

            let max_err = true_vals
                .iter()
                .zip(recovered.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
            assert!(
                max_err < 1e-12,
                "{label} ({kind:?}) recovery error {max_err:.3e}"
            );

            // Verify CSR & Lower-CSC compressed direct recovery parity!
            let csr = coloring.build_symmetric_csr_pattern(pat);
            let mut csr_vals = vec![0.0_f64; csr.indices.len()];
            coloring
                .recover_compressed_in_place(spmv, &csr, &mut ws, &mut csr_vals)
                .unwrap();

            for (slot, &orig_idx) in csr.slot_to_lower.iter().enumerate() {
                assert!((csr_vals[slot] - true_vals[orig_idx]).abs() < 1e-12);
            }

            let csc = coloring.build_lower_csc_pattern(pat);
            let mut csc_vals = vec![0.0_f64; csc.indices.len()];
            coloring
                .recover_compressed_in_place(spmv, &csc, &mut ws, &mut csc_vals)
                .unwrap();

            for (slot, &orig_idx) in csc.slot_to_lower.iter().enumerate() {
                assert!((csc_vals[slot] - true_vals[orig_idx]).abs() < 1e-12);
            }
        }
    };

    // 1. Banded matrix (n = 1,000, half-bandwidth b = 4 -> 9 diagonals, >= 100x compression!)
    let n_band = 1_000_usize;
    let mut pat_band = Vec::new();

    for i in 0..n_band {
        let start = i.saturating_sub(4);

        for j in start..=i {
            pat_band.push(SparseEntry::new(i, j));
        }
    }

    verify_graph("Banded(n=1000,b=4)", n_band, &pat_band, 12, 10);

    // 2. 2D 5-point stencil grid (32 x 32 = 1,024 nodes -> <= 5 colors, > 200x compression!)
    let gx = 32_usize;
    let n_grid = gx * gx;
    let mut pat_grid = Vec::new();

    for r in 0..gx {
        for c in 0..gx {
            let id = r * gx + c;
            pat_grid.push(SparseEntry::new(id, id));

            if c > 0 {
                pat_grid.push(SparseEntry::new(id, id - 1));
            }

            if r > 0 {
                pat_grid.push(SparseEntry::new(id, id - gx));
            }
        }
    }

    verify_graph("Grid2D(32x32)", n_grid, &pat_grid, 6, 5);

    // 3. Circuit star-bus + local ladder graph (1 global VDD hub + 500 device nodes!)
    //    Distance-2 coloring requires 501 colors; Star/Acyclic coloring requires <= 6 colors!
    let n_circ = 501_usize;
    let mut pat_circ = Vec::new();

    for i in 0..n_circ {
        pat_circ.push(SparseEntry::new(i, i));

        if i > 0 {
            // Connect every device node to global power-rail hub 0.
            pat_circ.push(SparseEntry::new(i, 0));
        }

        if i > 1 {
            // Connect local device ladder coupling.
            pat_circ.push(SparseEntry::new(i, i - 1));
        }
    }

    verify_graph("CircuitStarBus(501)", n_circ, &pat_circ, 6, 5);
}

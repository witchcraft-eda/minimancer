//! Counting-allocator verification guaranteeing `alloc_count == 0` inside warm
//! iterations of `LmSolver`, `LbfgsB`, `NelderMead`, and SVD Gauss–Newton steps.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use gemmstone_dense::Mat;
use minimancer_core::{
    Bounds, ConstrainedHvp, ConstrainedProblem, DiagonalPreconditioner, HessianVectorProduct,
    LeastSquaresResidual, NoStop, Objective, Result, SparseConstrainedProblem, SparseEntry,
};
use minimancer_local::{
    ColoringKind, GaussNewtonWorkspace, HessianApproximation, InteriorPointOptions,
    InteriorPointSolver, InteriorPointWorkspace, LbfgsB, LbfgsBOptions, LbfgsBWorkspace,
    LimitedMemorySr1Options, LimitedMemorySr1TrustRegion, LimitedMemorySr1Workspace, LmOptions,
    LmSolver, LmWorkspace, NelderMead, NelderMeadOptions, NelderMeadWorkspace,
    SparseHessianColoring, SparseHessianRecoveryWorkspace, SqpOptions, SqpSolver,
    TruncatedNewtonSqp, TruncatedNewtonSqpOptions, TruncatedNewtonSqpWorkspace,
    TrustRegionNewtonCg, TrustRegionNewtonCgOptions, TrustRegionNewtonCgWorkspace, VertexOrdering,
    compute_svd_regularized_step_with_workspace,
};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

// SAFETY: Delegates directly to `std::alloc::System` and increments a thread-local
// allocation counter only when tracking is active on the current test thread.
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

struct RosenbrockResidual {
    n: usize,
}

impl LeastSquaresResidual for RosenbrockResidual {
    fn dim(&self) -> usize {
        self.n
    }

    fn num_residuals(&self) -> usize {
        self.n
    }

    fn eval_residuals(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        for i in (0..self.n).step_by(2) {
            out[i] = 10.0 * (x[i + 1] - x[i] * x[i]);
            out[i + 1] = 1.0 - x[i];
        }

        Ok(())
    }

    fn has_jacobian(&self) -> bool {
        true
    }

    fn eval_jacobian(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out.fill(0.0);

        for i in (0..self.n).step_by(2) {
            out[i * self.n + i] = -20.0 * x[i];
            out[i * self.n + (i + 1)] = 10.0;
            out[(i + 1) * self.n + i] = -1.0;
        }

        Ok(())
    }
}

struct SmoothRosenbrockObj {
    n: usize,
    bounds: Option<Bounds>,
}

impl Objective for SmoothRosenbrockObj {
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

    fn bounds(&self) -> Option<&Bounds> {
        self.bounds.as_ref()
    }
}

#[test]
fn lm_warm_solve_performs_zero_heap_allocations() {
    let prob = RosenbrockResidual { n: 6 };
    let solver = LmSolver::new(LmOptions::default());
    let mut ws = LmWorkspace::new(6, 6).unwrap();
    let x0 = [-1.2, 1.0, -1.2, 1.0, -1.2, 1.0];

    let summary = assert_zero_allocs("LmSolver::solve_in_place", || {
        solver
            .solve_in_place(&prob, &x0, None, &NoStop, &mut ws)
            .unwrap()
    });

    assert!(summary.cost < 1e-20, "cost={}", summary.cost);
    assert!(summary.iterations > 0);
}

#[test]
fn lbfgsb_unconstrained_and_bounded_warm_solves_perform_zero_heap_allocations() {
    let prob_unc = SmoothRosenbrockObj { n: 8, bounds: None };
    let solver = LbfgsB::new(LbfgsBOptions {
        memory: 8,
        max_iterations: 200,
        grad_tol: 1e-8,
        ..LbfgsBOptions::default()
    });
    let mut ws = LbfgsBWorkspace::new(8, 8).unwrap();
    let x0 = [-1.2, 1.0, -1.2, 1.0, -1.2, 1.0, -1.2, 1.0];

    let summary_unc = assert_zero_allocs("LbfgsB::solve_in_place (unconstrained)", || {
        solver
            .solve_in_place(&prob_unc, &x0, None, &NoStop, &mut ws)
            .unwrap()
    });

    assert!(summary_unc.value < 1e-12, "val={}", summary_unc.value);
    assert!(summary_unc.iterations > 0);

    let bounds = Bounds::new(vec![-2.0; 8], vec![0.8; 8]).unwrap();
    let prob_bnd = SmoothRosenbrockObj {
        n: 8,
        bounds: Some(bounds.clone()),
    };

    let summary_bnd = assert_zero_allocs("LbfgsB::solve_in_place (box-constrained)", || {
        solver
            .solve_in_place(&prob_bnd, &x0, Some(&bounds), &NoStop, &mut ws)
            .unwrap()
    });

    assert!(summary_bnd.grad_norm < 1e-6, "gn={}", summary_bnd.grad_norm);
    assert!(ws.current_x().iter().all(|&xi| (-2.0..=0.8).contains(&xi)));
}

#[test]
fn nelder_mead_and_svd_step_perform_zero_heap_allocations() {
    let prob = SmoothRosenbrockObj { n: 4, bounds: None };
    let nm = NelderMead::new(NelderMeadOptions {
        max_iterations: 400,
        ..NelderMeadOptions::default()
    });
    let mut nm_ws = NelderMeadWorkspace::new(4).unwrap();
    let x0 = [-1.0, 1.0, -1.0, 1.0];

    let nm_sum = assert_zero_allocs("NelderMead::solve_in_place", || {
        nm.solve_in_place(&prob, &x0, None, &NoStop, &mut nm_ws)
            .unwrap()
    });

    assert!(nm_sum.value < 1e-6, "nm_val={}", nm_sum.value);

    let j = Mat::<f64>::from_fn(3, 4, |r, c| match (r, c) {
        (0, 0) => 2.0,
        (0, 1) => 2.0,
        (1, 0) => 0.5,
        (1, 1) => 0.5,
        (1, 2) => 3.0,
        (2, 3) => 1.0e-9,
        _ => 0.0,
    });
    let rhs = [0.16_f64, -0.12, 1.0];
    let mut gn_ws = GaussNewtonWorkspace::new(4, 3).unwrap();
    let mut step = [0.0_f64; 4];

    let info = assert_zero_allocs("compute_svd_regularized_step_with_workspace", || {
        compute_svd_regularized_step_with_workspace(
            j.view(),
            &rhs,
            1e-3,
            0.08,
            &mut gn_ws,
            &mut step,
        )
        .unwrap()
        .unwrap()
    });

    assert_eq!(info.rank, 2);
    assert!(step[3].abs() < 1e-12);
}

#[cfg(feature = "sparse")]
#[test]
fn sparse_kkt_refactor_and_solve_perform_zero_heap_allocations() {
    use minimancer_core::SparseEntry;
    use minimancer_local::SparseKktWorkspace;

    let n = 64_usize;
    let m_h = 32_usize;
    let m_g = 16_usize;
    let m = m_h + m_g;

    let mut hess_pat = Vec::with_capacity(2 * n - 1);

    for i in 0..n {
        hess_pat.push(SparseEntry::new(i, i));

        if i > 0 {
            hess_pat.push(SparseEntry::new(i, i - 1));
        }
    }

    let mut jac_pat = Vec::with_capacity(2 * m);

    for k in 0..m_h {
        jac_pat.push(SparseEntry::new(k, 2 * k));
        jac_pat.push(SparseEntry::new(k, 2 * k + 1));
    }

    for j in 0..m_g {
        jac_pat.push(SparseEntry::new(m_h + j, 4 * j));
        jac_pat.push(SparseEntry::new(m_h + j, 4 * j + 1));
    }

    let mut ws = SparseKktWorkspace::analyze(n, m_h, m_g, &hess_pat, &jac_pat).unwrap();

    let hess_vals: Vec<f64> = hess_pat
        .iter()
        .map(|e| if e.row == e.col { 2.5 } else { -0.2 })
        .collect();
    let jac_vals = vec![1.0_f64; jac_pat.len()];
    let primal_diag = vec![0.5_f64; n];
    let dual_diag: Vec<f64> = (0..m).map(|i| if i < m_h { 0.0 } else { 0.25 }).collect();
    let mut rhs = vec![1.0_f64; n + m];

    let inertia = assert_zero_allocs(
        "SparseKktWorkspace::factor_and_solve (5 warm rounds)",
        || {
            let mut last = (0, 0, 0);

            for _ in 0..5 {
                rhs.fill(1.0);
                last = ws
                    .factor_and_solve(
                        &hess_vals,
                        &jac_vals,
                        &primal_diag,
                        &dual_diag,
                        0.0,
                        0.0,
                        &mut rhs,
                    )
                    .unwrap();
            }

            last
        },
    );

    assert_eq!(inertia, (n, m, 0));
    assert!(rhs.iter().all(|v| v.is_finite()));
}

struct Hs71ZeroAlloc {
    bounds: Bounds,
}

impl ConstrainedProblem for Hs71ZeroAlloc {
    fn dim(&self) -> usize {
        4
    }

    fn num_equalities(&self) -> usize {
        1
    }

    fn num_inequalities(&self) -> usize {
        1
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        Ok(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2])
    }

    fn eval_objective_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64> {
        g[0] = x[3] * (2.0 * x[0] + x[1] + x[2]);
        g[1] = x[0] * x[3];
        g[2] = x[0] * x[3] + 1.0;
        g[3] = x[0] * (x[0] + x[1] + x[2]);
        self.eval_objective(x)
    }

    fn eval_equalities(&self, x: &[f64], h: &mut [f64]) -> Result<()> {
        h[0] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] - 40.0;
        Ok(())
    }

    fn eval_equality_jacobian(&self, x: &[f64], jh: &mut [f64]) -> Result<()> {
        jh[0] = 2.0 * x[0];
        jh[1] = 2.0 * x[1];
        jh[2] = 2.0 * x[2];
        jh[3] = 2.0 * x[3];
        Ok(())
    }

    fn eval_inequalities(&self, x: &[f64], g: &mut [f64]) -> Result<()> {
        g[0] = 25.0 - x[0] * x[1] * x[2] * x[3];
        Ok(())
    }

    fn eval_inequality_jacobian(&self, x: &[f64], jg: &mut [f64]) -> Result<()> {
        jg[0] = -x[1] * x[2] * x[3];
        jg[1] = -x[0] * x[2] * x[3];
        jg[2] = -x[0] * x[1] * x[3];
        jg[3] = -x[0] * x[1] * x[2];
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
        x: &[f64],
        sf: f64,
        lg: &[f64],
        lh: &[f64],
        hess: &mut [f64],
    ) -> Result<()> {
        let l_g = lg[0];
        let l_h = lh[0];

        hess[0] = sf * 2.0 * x[3] + 2.0 * l_h;
        hess[1] = sf * x[3] - l_g * x[2] * x[3];
        hess[2] = sf * x[3] - l_g * x[1] * x[3];
        hess[3] = sf * (2.0 * x[0] + x[1] + x[2]) - l_g * x[1] * x[2];

        hess[4] = hess[1];
        hess[5] = 2.0 * l_h;
        hess[6] = -l_g * x[0] * x[3];
        hess[7] = sf * x[0] - l_g * x[0] * x[2];

        hess[8] = hess[2];
        hess[9] = hess[6];
        hess[10] = 2.0 * l_h;
        hess[11] = sf * x[0] - l_g * x[0] * x[1];

        hess[12] = hess[3];
        hess[13] = hess[7];
        hess[14] = hess[11];
        hess[15] = 2.0 * l_h;

        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

#[test]
fn small_sqp_hs71_performs_zero_per_iteration_heap_allocations() {
    let prob = Hs71ZeroAlloc {
        bounds: Bounds::new(vec![1.0; 4], vec![5.0; 4]).unwrap(),
    };
    let solver = SqpSolver::new(SqpOptions {
        kkt_tol: 1e-10,
        max_iterations: 200,
        use_exact_hessian: true,
        ..SqpOptions::default()
    });
    let x0 = [1.0, 5.0, 5.0, 1.0];

    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));

    let res = solver.solve(&prob, &x0, &NoStop).unwrap();

    TRACKING.with(|t| t.set(false));
    let allocs = ALLOC_COUNT.with(Cell::get);

    // Only the 5 output Vecs of `ConstrainedResult` (x, lambda_g, lambda_h,
    // z_lower, z_upper) are allocated on exit; all SQP/QP iterations are 0-alloc.
    assert_eq!(
        allocs, 5,
        "expected exactly 5 final-result allocs (0 per-iter), observed {allocs}"
    );
    assert!(res.evaluations <= 6, "evals={}", res.evaluations);
    assert!(
        (res.value - 17.014_017_289_156_367).abs() < 1e-12,
        "f={}",
        res.value
    );
    assert!(res.kkt_residual < 1e-10, "kkt={}", res.kkt_residual);
}

struct RosenbrockHvpObj {
    n: usize,
}

impl Objective for RosenbrockHvpObj {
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

impl HessianVectorProduct for RosenbrockHvpObj {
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
fn trust_region_newton_cg_and_lsr1_perform_zero_warm_heap_allocations() {
    // Arrange
    let n = 32_usize;
    let prob = RosenbrockHvpObj { n };
    let mut x0 = vec![0.0_f64; n];

    for i in (0..n).step_by(2) {
        x0[i] = -1.2;
        x0[i + 1] = 1.0;
    }

    let ncg = TrustRegionNewtonCg::new(TrustRegionNewtonCgOptions {
        grad_tol: 1e-8,
        max_iterations: 200,
        ..TrustRegionNewtonCgOptions::default()
    });
    let mut ncg_ws = TrustRegionNewtonCgWorkspace::new(n).unwrap();
    let prec = DiagonalPreconditioner::from_diag(&vec![10.0_f64; n]).unwrap();

    // Act
    let ncg_sum = assert_zero_allocs("TrustRegionNewtonCg::solve_in_place", || {
        ncg.solve_in_place_with_preconditioner(&prob, Some(&prec), &x0, &NoStop, &mut ncg_ws)
            .unwrap()
    });

    // Assert
    assert!(ncg_sum.value < 1e-12, "ncg_val={}", ncg_sum.value);
    assert!(ncg_sum.grad_norm < 1e-8, "ncg_gn={}", ncg_sum.grad_norm);

    // Arrange L-SR1
    let lsr1 = LimitedMemorySr1TrustRegion::new(LimitedMemorySr1Options {
        memory: 8,
        grad_tol: 1e-8,
        max_iterations: 400,
        ..LimitedMemorySr1Options::default()
    });
    let mut lsr1_ws = LimitedMemorySr1Workspace::new(n, 8).unwrap();

    // Act L-SR1
    let lsr1_sum = assert_zero_allocs("LimitedMemorySr1TrustRegion::solve_in_place", || {
        lsr1.solve_in_place(&prob, &x0, &NoStop, &mut lsr1_ws)
            .unwrap()
    });

    // Assert L-SR1
    assert!(lsr1_sum.value < 1e-10, "lsr1_val={}", lsr1_sum.value);
    assert!(lsr1_sum.grad_norm < 1e-7, "lsr1_gn={}", lsr1_sum.grad_norm);
}

struct CoupledQuadraticConstrainedHvp {
    n: usize,
    m_h: usize,
}

impl ConstrainedProblem for CoupledQuadraticConstrainedHvp {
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
        let mut s = 0.0;

        for (i, &xi) in x.iter().enumerate() {
            let t = if i % 2 == 0 { 1.0 } else { -0.5 };
            s += 0.5 * (xi - t) * (xi - t) + 0.02 * xi * xi * xi * xi;
        }

        Ok(s)
    }

    fn eval_objective_grad(&self, x: &[f64], g: &mut [f64]) -> Result<f64> {
        let mut s = 0.0;

        for (i, &xi) in x.iter().enumerate() {
            let t = if i % 2 == 0 { 1.0 } else { -0.5 };
            let d = xi - t;
            let x2 = xi * xi;
            s += 0.5 * d * d + 0.02 * x2 * x2;
            g[i] = d + 0.08 * xi * x2;
        }

        Ok(s)
    }

    fn eval_inequalities(&self, _x: &[f64], _g: &mut [f64]) -> Result<()> {
        Ok(())
    }

    fn eval_equalities(&self, x: &[f64], h: &mut [f64]) -> Result<()> {
        for k in 0..self.m_h {
            h[k] = x[2 * k] + x[2 * k + 1] + 0.1 * x[2 * k] * x[2 * k] - 1.0;
        }

        Ok(())
    }

    fn has_analytic_derivatives(&self) -> bool {
        true
    }
}

impl ConstrainedHvp for CoupledQuadraticConstrainedHvp {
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

            if i % 2 == 0 && i / 2 < self.m_h {
                diag += 0.2 * lambda_h[i / 2];
            }

            hv[i] = diag * v[i];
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
fn truncated_newton_sqp_and_sparse_coloring_perform_zero_warm_heap_allocations() {
    // Arrange TruncatedNewtonSqp
    let prob = CoupledQuadraticConstrainedHvp { n: 40, m_h: 20 };
    let sqp = TruncatedNewtonSqp::new(TruncatedNewtonSqpOptions {
        kkt_tol: 1e-8,
        max_iterations: 80,
        ..TruncatedNewtonSqpOptions::default()
    });
    let mut ws = TruncatedNewtonSqpWorkspace::new(40, 20, 0).unwrap();
    let x0 = vec![0.2_f64; 40];

    // Act
    let sum = assert_zero_allocs("TruncatedNewtonSqp::solve_in_place", || {
        sqp.solve_in_place(&prob, &x0, &NoStop, &mut ws).unwrap()
    });

    // Assert
    assert!(sum.kkt_residual < 1e-7, "kkt={}", sum.kkt_residual);

    // Arrange SparseHessianColoring (Star + Acyclic)
    let n = 64_usize;
    let mut pat = Vec::new();

    for i in 0..n {
        pat.push(SparseEntry::new(i, i));

        if i > 0 {
            pat.push(SparseEntry::new(i, i - 1));
        }
    }

    for kind in [ColoringKind::Star, ColoringKind::Acyclic] {
        let coloring =
            SparseHessianColoring::analyze(n, &pat, kind, VertexOrdering::SmallestLast).unwrap();
        let mut rec_ws = SparseHessianRecoveryWorkspace::new(&coloring);
        let mut vals = vec![0.0_f64; pat.len()];

        // Act
        assert_zero_allocs(
            "SparseHessianColoring::recover_lower_values_in_place",
            || {
                coloring
                    .recover_lower_values_in_place(
                        |v, hv| {
                            for i in 0..n {
                                let mut s = 4.0 * v[i];

                                if i > 0 {
                                    s -= v[i - 1];
                                }

                                if i + 1 < n {
                                    s -= v[i + 1];
                                }

                                hv[i] = s;
                            }

                            Ok(())
                        },
                        &mut rec_ws,
                        &mut vals,
                    )
                    .unwrap();
            },
        );

        // Assert
        for (entry, &v) in pat.iter().zip(vals.iter()) {
            let expected = if entry.row == entry.col { 4.0 } else { -1.0 };
            assert!((v - expected).abs() < 1e-13);
        }
    }
}

struct ZeroAllocSparseNlp {
    n: usize,
    m_h: usize,
    m_g: usize,
    bounds: Bounds,
    jac_pat: Vec<SparseEntry>,
    hess_pat: Vec<SparseEntry>,
}

impl ZeroAllocSparseNlp {
    fn new(n: usize) -> Self {
        let m_h = n / 2;
        let m_g = n / 4;
        let bounds = Bounds::new(vec![0.1; n], vec![1.5; n]).unwrap();
        let mut jac_pat = Vec::with_capacity(2 * m_h + 2 * m_g);

        for k in 0..m_h {
            jac_pat.push(SparseEntry::new(k, 2 * k));
            jac_pat.push(SparseEntry::new(k, 2 * k + 1));
        }

        for j in 0..m_g {
            jac_pat.push(SparseEntry::new(m_h + j, 4 * j));
            jac_pat.push(SparseEntry::new(m_h + j, 4 * j + 1));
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
            bounds,
            jac_pat,
            hess_pat,
        }
    }
}

impl SparseConstrainedProblem for ZeroAllocSparseNlp {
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
            let t = if i % 2 == 0 { 0.8 } else { 0.3 };
            let d = x[i] - t;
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
            h[k] = x[2 * k] + x[2 * k + 1] + 0.05 * x[2 * k] * x[2 * k] - 1.1;
        }

        for j in 0..self.m_g {
            g[j] = x[4 * j] - 0.5 * x[4 * j + 1] - 0.25;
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
fn ipopt_exact_lbfgs_and_lsr1_warm_solves_perform_zero_heap_allocations() {
    let prob = ZeroAllocSparseNlp::new(64);
    let x0 = vec![0.4_f64; 64];

    for (label, approx, use_mehrotra) in [
        ("IPOPT Exact Sparse", HessianApproximation::Auto, false),
        (
            "IPOPT Compact L-BFGS",
            HessianApproximation::LimitedMemoryBfgs { memory: 6 },
            true,
        ),
        (
            "IPOPT Compact L-SR1",
            HessianApproximation::LimitedMemorySr1 { memory: 6 },
            true,
        ),
    ] {
        // Arrange: analyze and warm up SparseLdlt's internal BK buffers once.
        let solver = InteriorPointSolver::new(InteriorPointOptions {
            kkt_tol: 1e-8,
            max_iterations: 150,
            use_mehrotra,
            hessian_approximation: approx,
            ..InteriorPointOptions::default()
        });
        let mut ws = InteriorPointWorkspace::for_sparse(&prob, approx).unwrap();
        let _ = solver
            .solve_sparse_in_place(&prob, &x0, &NoStop, &mut ws)
            .unwrap();

        // Act: full warm IPOPT solve must perform strictly 0 heap allocations!
        let sum = assert_zero_allocs(label, || {
            solver
                .solve_sparse_in_place(&prob, &x0, &NoStop, &mut ws)
                .unwrap()
        });

        // Assert
        assert!(
            sum.kkt_residual < 1e-7,
            "{label} kkt too large: {:.3e} (iters={})",
            sum.kkt_residual,
            sum.iterations
        );
    }
}

struct SparseWaechterBiegler {
    bounds: Bounds,
    jac_pat: Vec<SparseEntry>,
    hess_pat: Vec<SparseEntry>,
}

impl SparseWaechterBiegler {
    fn new() -> Self {
        Self {
            bounds: Bounds::new(
                vec![f64::NEG_INFINITY, 0.0, 0.0],
                vec![f64::INFINITY, f64::INFINITY, f64::INFINITY],
            )
            .unwrap(),
            jac_pat: vec![
                SparseEntry::new(0, 0),
                SparseEntry::new(0, 1),
                SparseEntry::new(1, 0),
                SparseEntry::new(1, 2),
            ],
            hess_pat: vec![SparseEntry::new(0, 0)],
        }
    }
}

impl SparseConstrainedProblem for SparseWaechterBiegler {
    fn dim(&self) -> usize {
        3
    }

    fn num_inequalities(&self) -> usize {
        0
    }

    fn num_equalities(&self) -> usize {
        2
    }

    fn jacobian_pattern(&self) -> &[SparseEntry] {
        &self.jac_pat
    }

    fn hessian_lower_pattern(&self) -> &[SparseEntry] {
        &self.hess_pat
    }

    fn eval_objective_and_grad(&self, x: &[f64], grad: &mut [f64]) -> Result<f64> {
        grad[0] = 1.0;
        grad[1] = 0.0;
        grad[2] = 0.0;
        Ok(x[0])
    }

    fn eval_constraints(&self, x: &[f64], h: &mut [f64], _g: &mut [f64]) -> Result<()> {
        h[0] = x[0] * x[0] - x[1] - 1.0;
        h[1] = x[0] - x[2] - 0.5;
        Ok(())
    }

    fn eval_jacobian_values(&self, x: &[f64], vals: &mut [f64]) -> Result<()> {
        vals[0] = 2.0 * x[0];
        vals[1] = -1.0;
        vals[2] = 1.0;
        vals[3] = -1.0;
        Ok(())
    }

    fn eval_hessian_values(
        &self,
        _x: &[f64],
        _obj_f: f64,
        lh: &[f64],
        _lg: &[f64],
        vals: &mut [f64],
    ) -> Result<()> {
        vals[0] = 2.0 * lh[0];
        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

#[test]
fn ipopt_feasibility_restoration_performs_zero_warm_heap_allocations() {
    // Arrange
    let wb = SparseWaechterBiegler::new();
    let solver = InteriorPointSolver::new(InteriorPointOptions {
        kkt_tol: 1e-8,
        max_iterations: 200,
        ..InteriorPointOptions::default()
    });
    let mut ws = InteriorPointWorkspace::for_sparse(&wb, HessianApproximation::Auto).unwrap();
    let x0 = [-2.0, 1.0, 1.0];

    // Act: full solve including l1 + smooth l2 feasibility restoration must do 0 heap allocs!
    let sum = assert_zero_allocs("IPOPT Wächter–Biegler Restoration", || {
        solver
            .solve_sparse_in_place(&wb, &x0, &NoStop, &mut ws)
            .unwrap()
    });

    // Assert
    assert!(sum.kkt_residual < 1e-7, "kkt={:.3e}", sum.kkt_residual);
    assert!(
        sum.restoration_count >= 1,
        "expected restoration to trigger"
    );
    assert!((ws.current_x()[0] - 1.0).abs() < 1e-6);
}

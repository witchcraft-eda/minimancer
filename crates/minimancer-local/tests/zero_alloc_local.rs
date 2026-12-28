//! Counting-allocator verification guaranteeing `alloc_count == 0` inside warm
//! iterations of `LmSolver`, `LbfgsB`, `NelderMead`, and SVD Gauss–Newton steps.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use gemmstone_dense::Mat;
use minimancer_core::{
    Bounds, ConstrainedProblem, LeastSquaresResidual, NoStop, Objective, Result,
};
use minimancer_local::{
    GaussNewtonWorkspace, LbfgsB, LbfgsBOptions, LbfgsBWorkspace, LmOptions, LmSolver, LmWorkspace,
    NelderMead, NelderMeadOptions, NelderMeadWorkspace, SqpOptions, SqpSolver,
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

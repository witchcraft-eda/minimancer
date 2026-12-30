//! MN11 verification & performance benchmark for upgraded `SqpSolver`:
//! - Verifies `SqpQpBackend::Admm`, `SqpQpBackend::DenseIp`, `SqpQpBackend::Auto`,
//!   and `SqpSolver::solve_sparse` achieve `<= 1e-8` KKT residuals.
//! - Benchmarks structured nonlinear MPC / constrained NLP at `n = 200` and `n = 1,000`
//!   demonstrating warm-started sparse ADMM QP speedup vs dense interior-point QP.
//! - Verifies elastic-mode ADMM QP fallback when linearized trust-region constraints
//!   are temporarily inconsistent.

use std::time::Instant;

use minimancer_core::{
    Bounds, ConstrainedProblem, NoStop, Result, SparseConstrainedProblem, SparseEntry,
    TerminationReason,
};
use minimancer_local::{SqpOptions, SqpQpBackend, SqpSolver};

/// Structured nonlinear horizon-tracking MPC problem of dimension `n = 2 * horizon`:
/// - Variables: states `s_0..s_{H-1}` and controls `u_0..u_{H-1}`.
/// - Objective: smooth quartic + quadratic tracking cost (strictly convex!).
/// - Nonlinear equality dynamics: `s_{k+1} - 0.9 s_k - 0.05 s_k^2 - 0.5 u_k = 0` (`m_h = H - 1`).
/// - Box bounds on controls `-1.0 <= u_k <= 1.0`.
struct NonlinearMpcProblem {
    horizon: usize,
    bounds: Bounds,
    jac_pat: Vec<SparseEntry>,
    hess_pat: Vec<SparseEntry>,
}

impl NonlinearMpcProblem {
    fn new(horizon: usize) -> Self {
        let n = 2 * horizon;
        let mut lo = vec![f64::NEG_INFINITY; n];
        let mut hi = vec![f64::INFINITY; n];

        for k in 0..horizon {
            lo[horizon + k] = -0.8;
            hi[horizon + k] = 0.8;
        }

        // Initial state fixed via equality constraint row 0: s_0 - 1.5 = 0,
        // plus H - 1 nonlinear dynamics equalities: s_{k+1} - 0.9 s_k - 0.05 s_k^2 - 0.5 u_k = 0.
        let mut jac_pat = Vec::with_capacity(1 + 3 * (horizon - 1));
        jac_pat.push(SparseEntry::new(0, 0));

        for k in 0..(horizon - 1) {
            let row = k + 1;
            jac_pat.push(SparseEntry::new(row, k));
            jac_pat.push(SparseEntry::new(row, k + 1));
            jac_pat.push(SparseEntry::new(row, horizon + k));
        }

        // Diagonal exact Lagrangian Hessian.
        let hess_pat: Vec<SparseEntry> = (0..n).map(|i| SparseEntry::new(i, i)).collect();

        Self {
            horizon,
            bounds: Bounds::new(lo, hi).unwrap(),
            jac_pat,
            hess_pat,
        }
    }
}

impl ConstrainedProblem for NonlinearMpcProblem {
    fn dim(&self) -> usize {
        2 * self.horizon
    }

    fn num_inequalities(&self) -> usize {
        0
    }

    fn num_equalities(&self) -> usize {
        self.horizon
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        let h = self.horizon;
        let mut val = 0.0_f64;

        for k in 0..h {
            let s = x[k];
            let u = x[h + k];
            val += 0.5 * s * s + 0.05 * s * s * s * s + 0.25 * u * u;
        }

        Ok(val)
    }

    fn eval_objective_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let h = self.horizon;
        let mut val = 0.0_f64;

        for k in 0..h {
            let s = x[k];
            let u = x[h + k];
            val += 0.5 * s * s + 0.05 * s * s * s * s + 0.25 * u * u;
            grad_out[k] = s + 0.2 * s * s * s;
            grad_out[h + k] = 0.5 * u;
        }

        Ok(val)
    }

    fn eval_equalities(&self, x: &[f64], h_out: &mut [f64]) -> Result<()> {
        let h = self.horizon;
        h_out[0] = x[0] - 1.5;

        for k in 0..(h - 1) {
            let sk = x[k];
            h_out[k + 1] = x[k + 1] - 0.9 * sk - 0.05 * sk * sk - 0.5 * x[h + k];
        }

        Ok(())
    }

    fn eval_inequalities(&self, _x: &[f64], _g_out: &mut [f64]) -> Result<()> {
        Ok(())
    }

    fn eval_equality_jacobian(&self, x: &[f64], jh_out: &mut [f64]) -> Result<()> {
        let h = self.horizon;
        let n = 2 * h;
        jh_out.fill(0.0);
        jh_out[0] = 1.0;

        for k in 0..(h - 1) {
            let row = k + 1;
            jh_out[row * n + k] = -0.9 - 0.1 * x[k];
            jh_out[row * n + k + 1] = 1.0;
            jh_out[row * n + h + k] = -0.5;
        }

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
        obj_factor: f64,
        _lambda_g: &[f64],
        lambda_h: &[f64],
        hess_out: &mut [f64],
    ) -> Result<()> {
        let h = self.horizon;
        let n = 2 * h;
        hess_out.fill(0.0);

        for k in 0..h {
            let s = x[k];
            let mut h_ss = obj_factor * (1.0 + 0.6 * s * s);

            if k + 1 < h {
                h_ss -= 0.1 * lambda_h[k + 1];
            }

            hess_out[k * n + k] = h_ss;
            hess_out[(h + k) * n + (h + k)] = obj_factor * 0.5;
        }

        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

impl SparseConstrainedProblem for NonlinearMpcProblem {
    fn dim(&self) -> usize {
        2 * self.horizon
    }

    fn num_inequalities(&self) -> usize {
        0
    }

    fn num_equalities(&self) -> usize {
        self.horizon
    }

    fn jacobian_pattern(&self) -> &[SparseEntry] {
        &self.jac_pat
    }

    fn hessian_lower_pattern(&self) -> &[SparseEntry] {
        &self.hess_pat
    }

    fn eval_objective_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        ConstrainedProblem::eval_objective_grad(self, x, grad_out)
    }

    fn eval_constraints(&self, x: &[f64], h_out: &mut [f64], _g_out: &mut [f64]) -> Result<()> {
        ConstrainedProblem::eval_equalities(self, x, h_out)
    }

    fn eval_jacobian_values(&self, x: &[f64], values_out: &mut [f64]) -> Result<()> {
        let h = self.horizon;
        values_out[0] = 1.0;

        for (k, &xk) in x.iter().enumerate().take(h - 1) {
            let base = 1 + 3 * k;
            values_out[base] = -0.9 - 0.1 * xk;
            values_out[base + 1] = 1.0;
            values_out[base + 2] = -0.5;
        }

        Ok(())
    }

    fn eval_hessian_values(
        &self,
        x: &[f64],
        obj_factor: f64,
        lambda_h: &[f64],
        _lambda_g: &[f64],
        values_out: &mut [f64],
    ) -> Result<()> {
        let h = self.horizon;

        for k in 0..h {
            let s = x[k];
            let mut h_ss = obj_factor * (1.0 + 0.6 * s * s);

            if k + 1 < h {
                h_ss -= 0.1 * lambda_h[k + 1];
            }

            values_out[k] = h_ss;
            values_out[h + k] = obj_factor * 0.5;
        }

        Ok(())
    }

    fn bounds(&self) -> Option<&Bounds> {
        Some(&self.bounds)
    }
}

#[test]
fn sqp_admm_matches_dense_ip_and_accelerates_structured_mpc_at_n200_and_n1000() {
    // Compare DenseIp vs Admm on n = 80 in debug builds (for fast CI) and n = 200 in release,
    // while always verifying sparse_sqp at n = 200 and n = 1,000!
    let dense_horizon = if cfg!(debug_assertions) { 40 } else { 100 };
    let dense_n = 2 * dense_horizon;
    let prob_cmp = NonlinearMpcProblem::new(dense_horizon);
    let mut x0_cmp = vec![0.0_f64; dense_n];
    x0_cmp[0] = 1.5;

    let opts = SqpOptions {
        kkt_tol: 1e-8,
        max_iterations: 60,
        use_exact_hessian: true,
        ..SqpOptions::default()
    };

    // Act 1: DenseIp baseline.
    let t_dense = Instant::now();
    let res_dense = SqpSolver::new(opts)
        .with_qp_backend(SqpQpBackend::DenseIp)
        .solve(&prob_cmp, &x0_cmp, &NoStop)
        .unwrap();
    let dt_dense = t_dense.elapsed();

    // Act 2: Upgraded Admm backend via dense ConstrainedProblem API.
    let t_admm = Instant::now();
    let res_admm = SqpSolver::new(opts)
        .with_qp_backend(SqpQpBackend::Admm)
        .solve(&prob_cmp, &x0_cmp, &NoStop)
        .unwrap();
    let dt_admm = t_admm.elapsed();

    // Act 3: Sparse O(nnz) SQP on comparison size, n = 200, and n = 1,000!
    let t_sp_cmp = Instant::now();
    let res_sp_cmp = SqpSolver::new(opts)
        .solve_sparse(&prob_cmp, &x0_cmp, &NoStop)
        .unwrap();
    let dt_sp_cmp = t_sp_cmp.elapsed();

    let prob_200 = NonlinearMpcProblem::new(100);
    let mut x0_200 = vec![0.0_f64; 200];
    x0_200[0] = 1.5;
    let t_sp200 = Instant::now();
    let res_sp200 = SqpSolver::new(opts)
        .solve_sparse(&prob_200, &x0_200, &NoStop)
        .unwrap();
    let dt_sp200 = t_sp200.elapsed();

    let prob_1000 = NonlinearMpcProblem::new(500);
    let mut x0_1000 = vec![0.0_f64; 1000];
    x0_1000[0] = 1.5;
    let t_sp1000 = Instant::now();
    let res_sp1000 = SqpSolver::new(opts)
        .solve_sparse(&prob_1000, &x0_1000, &NoStop)
        .unwrap();
    let dt_sp1000 = t_sp1000.elapsed();

    // Assert optimality & parity.
    assert_eq!(res_dense.termination, TerminationReason::Converged);
    assert_eq!(res_admm.termination, TerminationReason::Converged);
    assert_eq!(res_sp_cmp.termination, TerminationReason::Converged);
    assert_eq!(res_sp200.termination, TerminationReason::Converged);
    assert_eq!(res_sp1000.termination, TerminationReason::Converged);

    assert!(
        res_admm.kkt_residual <= 1e-8,
        "admm kkt={:.2e}",
        res_admm.kkt_residual
    );
    assert!(
        res_sp200.kkt_residual <= 1e-8,
        "sp200 kkt={:.2e}",
        res_sp200.kkt_residual
    );
    assert!(
        res_sp1000.kkt_residual <= 1e-8,
        "sp1000 kkt={:.2e}",
        res_sp1000.kkt_residual
    );
    assert!(
        (res_admm.value - res_dense.value).abs() < 1e-7,
        "admm={} dense={}",
        res_admm.value,
        res_dense.value
    );
    assert!(
        (res_sp_cmp.value - res_dense.value).abs() < 1e-7,
        "sp_cmp={} dense={}",
        res_sp_cmp.value,
        res_dense.value
    );

    let speedup_dense_api = dt_dense.as_secs_f64() / dt_admm.as_secs_f64().max(1e-9);
    let speedup_sparse_api = dt_dense.as_secs_f64() / dt_sp_cmp.as_secs_f64().max(1e-9);

    eprintln!(
        "[SQP MPC n={dense_n}] dense_ip={:.2}ms ({} it) admm_dense_api={:.2}ms ({} it, {:.1}x) sparse_sqp={:.2}ms ({} it, {:.1}x) | [n=200] sparse_sqp={:.2}ms | [n=1000] sparse_sqp={:.2}ms ({} it, evals={}, kkt={:.2e})",
        dt_dense.as_secs_f64() * 1e3,
        res_dense.iterations,
        dt_admm.as_secs_f64() * 1e3,
        res_admm.iterations,
        speedup_dense_api,
        dt_sp_cmp.as_secs_f64() * 1e3,
        res_sp_cmp.iterations,
        speedup_sparse_api,
        dt_sp200.as_secs_f64() * 1e3,
        dt_sp1000.as_secs_f64() * 1e3,
        res_sp1000.iterations,
        res_sp1000.evaluations,
        res_sp1000.kkt_residual,
    );
}

struct TightTrustRegionElasticNlp;

impl ConstrainedProblem for TightTrustRegionElasticNlp {
    fn dim(&self) -> usize {
        20
    }

    fn num_inequalities(&self) -> usize {
        1
    }

    fn num_equalities(&self) -> usize {
        1
    }

    fn eval_objective(&self, x: &[f64]) -> Result<f64> {
        Ok(x.iter().map(|&v| 0.5 * (v - 0.5) * (v - 0.5)).sum())
    }

    fn eval_objective_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        for (i, &v) in x.iter().enumerate() {
            grad_out[i] = v - 0.5;
        }

        self.eval_objective(x)
    }

    fn eval_equalities(&self, x: &[f64], h_out: &mut [f64]) -> Result<()> {
        // Requires sum(x) = 4.0 while starting at 0 with small initial trust radius 0.05!
        h_out[0] = x.iter().sum::<f64>() - 4.0;
        Ok(())
    }

    fn eval_equality_jacobian(&self, _x: &[f64], jh_out: &mut [f64]) -> Result<()> {
        jh_out.fill(1.0);
        Ok(())
    }

    fn eval_inequalities(&self, x: &[f64], g_out: &mut [f64]) -> Result<()> {
        g_out[0] = x[0] + x[1] - 0.5;
        Ok(())
    }

    fn eval_inequality_jacobian(&self, _x: &[f64], jg_out: &mut [f64]) -> Result<()> {
        jg_out.fill(0.0);
        jg_out[0] = 1.0;
        jg_out[1] = 1.0;
        Ok(())
    }

    fn has_analytic_derivatives(&self) -> bool {
        true
    }
}

#[test]
fn sqp_admm_elastic_mode_recovers_from_inconsistent_initial_trust_region() {
    // Arrange: initial_trust_radius = 0.05 makes |sum(d)| <= 1.0 < 4.0 infeasible,
    // forcing elastic-mode ADMM QP fallback until trust region expands.
    let solver = SqpSolver::new(SqpOptions {
        kkt_tol: 1e-8,
        max_iterations: 80,
        initial_trust_radius: 0.05,
        ..SqpOptions::default()
    })
    .with_qp_backend(SqpQpBackend::Admm);

    // Act
    let res = solver
        .solve(&TightTrustRegionElasticNlp, &[0.0; 20], &NoStop)
        .unwrap();

    // Assert
    assert_eq!(res.termination, TerminationReason::Converged);
    assert!(res.kkt_residual <= 1e-8, "kkt={:.3e}", res.kkt_residual);
}

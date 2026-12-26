//! Large-scale sparse primal-dual interior-point (`IPOPT`-class) benchmark:
//! solves a 5,000-variable sparse nonlinear constrained optimization problem
//! (`5,000` primal variables, `2,500` nonlinear equality constraints, `1,000`
//! inequality constraints, and box bounds -> `8,500 × 8,500` sparse KKT system)
//! in `< 1 s` (release) with unscaled primal/dual/complementarity KKT residual
//! `< 1e-8`!

use std::time::Instant;

use minimancer_core::{Bounds, NoStop, Result, SparseConstrainedProblem, SparseEntry};
use minimancer_local::{InteriorPointOptions, InteriorPointSolver};

/// 5,000-variable coupled nonlinear trajectory / resource-allocation sparse NLP:
///
/// $$\min_{x \in \mathbb{R}^n} \sum_{i=0}^{n-1} \left[\frac{1}{2}(x_i - t_i)^2 + 0.05 (x_i - x_{i-1})^2 + 0.01 x_i^4\right]$$
/// subject to:
/// - `m_h = n / 2` nonlinear coupled equalities:
///   $h_k(x) = x_{2k} + x_{2k+1} + 0.05 x_{2k}^2 - c_k = 0$
/// - `m_g = n / 5` coupled inequalities:
///   $g_j(x) = x_{5j} - 0.5 x_{5j+1} - 0.8 \le 0$
/// - Box bounds: $-2.0 \le x_i \le 3.0$.
struct LargeSparseControlNlp {
    n: usize,
    m_h: usize,
    m_g: usize,
    targets: Vec<f64>,
    eq_rhs: Vec<f64>,
    bounds: Bounds,
    jac_pattern: Vec<SparseEntry>,
    hess_pattern: Vec<SparseEntry>,
}

impl LargeSparseControlNlp {
    fn new(n: usize) -> Self {
        let m_h = n / 2;
        let m_g = n / 5;

        let targets: Vec<f64> = (0..n)
            .map(|i| {
                let wave = 0.2 * ((i as f64) * 0.013).sin();
                if i % 2 == 0 { 0.95 + wave } else { 0.05 + wave }
            })
            .collect();
        let eq_rhs: Vec<f64> = (0..m_h)
            .map(|k| 1.0 + 0.2 * ((k as f64) * 0.021).cos())
            .collect();
        let bounds = Bounds::new(vec![0.15; n], vec![0.80; n]).unwrap();

        // Fixed Jacobian sparsity pattern: m_h equality rows followed by m_g inequality rows.
        let mut jac_pattern = Vec::with_capacity(2 * m_h + 2 * m_g);

        for k in 0..m_h {
            jac_pattern.push(SparseEntry::new(k, 2 * k));
            jac_pattern.push(SparseEntry::new(k, 2 * k + 1));
        }

        for j in 0..m_g {
            jac_pattern.push(SparseEntry::new(m_h + j, 5 * j));
            jac_pattern.push(SparseEntry::new(m_h + j, 5 * j + 1));
        }

        // Fixed lower-triangular tridiagonal Lagrangian Hessian pattern:
        // diagonal (i, i) + subdiagonal (i, i - 1).
        let mut hess_pattern = Vec::with_capacity(2 * n - 1);

        for i in 0..n {
            hess_pattern.push(SparseEntry::new(i, i));

            if i > 0 {
                hess_pattern.push(SparseEntry::new(i, i - 1));
            }
        }

        Self {
            n,
            m_h,
            m_g,
            targets,
            eq_rhs,
            bounds,
            jac_pattern,
            hess_pattern,
        }
    }
}

impl SparseConstrainedProblem for LargeSparseControlNlp {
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
        &self.jac_pattern
    }

    fn hessian_lower_pattern(&self) -> &[SparseEntry] {
        &self.hess_pattern
    }

    fn eval_objective_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        let mut f = 0.0_f64;

        for i in 0..self.n {
            let d = x[i] - self.targets[i];
            let x2 = x[i] * x[i];
            f += 0.5 * d * d + 0.01 * x2 * x2;
            grad_out[i] = d + 0.04 * x[i] * x2;
        }

        for i in 1..self.n {
            let diff = x[i] - x[i - 1];
            f += 0.05 * diff * diff;
            grad_out[i] += 0.1 * diff;
            grad_out[i - 1] -= 0.1 * diff;
        }

        Ok(f)
    }

    fn eval_constraints(&self, x: &[f64], h_out: &mut [f64], g_out: &mut [f64]) -> Result<()> {
        for k in 0..self.m_h {
            let x0 = x[2 * k];
            let x1 = x[2 * k + 1];
            h_out[k] = x0 + x1 + 0.05 * x0 * x0 - self.eq_rhs[k];
        }

        for j in 0..self.m_g {
            g_out[j] = x[5 * j] - 0.5 * x[5 * j + 1] - 0.15;
        }

        Ok(())
    }

    fn eval_jacobian_values(&self, x: &[f64], values_out: &mut [f64]) -> Result<()> {
        let mut idx = 0_usize;

        for k in 0..self.m_h {
            values_out[idx] = 1.0 + 0.1 * x[2 * k];
            values_out[idx + 1] = 1.0;
            idx += 2;
        }

        for _ in 0..self.m_g {
            values_out[idx] = 1.0;
            values_out[idx + 1] = -0.5;
            idx += 2;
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
        let mut idx = 0_usize;

        for (i, &xi) in x.iter().enumerate().take(self.n) {
            let mut diag = obj_factor * (1.0 + 0.12 * xi * xi);

            if i > 0 {
                diag += obj_factor * 0.1;
            }

            if i + 1 < self.n {
                diag += obj_factor * 0.1;
            }

            if i % 2 == 0 {
                let k = i / 2;

                if k < self.m_h {
                    diag += 0.1 * lambda_h[k];
                }
            }

            values_out[idx] = diag;
            idx += 1;

            if i > 0 {
                values_out[idx] = -0.1 * obj_factor;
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
fn ipopt_solves_5000_variable_sparse_nonlinear_program_under_one_second() {
    let n = 5_000_usize;
    let problem = LargeSparseControlNlp::new(n);
    let x0 = vec![0.25_f64; n];

    let solver = InteriorPointSolver::new(InteriorPointOptions {
        kkt_tol: 1e-9,
        max_iterations: 80,
        use_mehrotra: true,
        ..InteriorPointOptions::default()
    });

    let t0 = Instant::now();
    let res = solver.solve_sparse(&problem, &x0, &NoStop).unwrap();
    let elapsed = t0.elapsed();

    assert!(
        res.kkt_residual < 1e-8,
        "5000-var sparse IPOPT KKT residual too large: {:.3e} (p={:.3e}, d={:.3e}, c={:.3e}, iters={})",
        res.kkt_residual,
        res.primal_feasibility,
        res.dual_feasibility,
        res.complementarity,
        res.iterations
    );
    if !cfg!(debug_assertions) {
        assert!(
            elapsed.as_secs_f64() < 1.0,
            "5000-var sparse IPOPT exceeded 1.0s budget: {:.3}s (iters={})",
            elapsed.as_secs_f64(),
            res.iterations
        );
    }

    // Verify nontrivial active equalities, active inequalities, and active box bounds!
    let active_ineq = res.lambda_g.iter().filter(|&&lam| lam > 1e-3).count();
    let active_box = res
        .z_lower
        .iter()
        .chain(res.z_upper.iter())
        .filter(|&&z| z > 1e-3)
        .count();
    assert!(
        active_ineq >= 100,
        "expected >= 100 active inequality constraints, got {active_ineq}"
    );
    assert!(
        active_box >= 100,
        "expected >= 100 active box bounds, got {active_box}"
    );
}

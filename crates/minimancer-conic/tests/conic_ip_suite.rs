//! Comprehensive `ConicIpSolver` / `ConicIpWorkspace` verification suite:
//! - Linear Programming (LP)
//! - Quadratic Programming (QP) cross-checked against `AdmmQpSolver`
//! - Second-Order Cone Programming (SOCP): LASSO, portfolio risk, high-D SOC (`d = 200`)
//! - Semidefinite Programming (SDP): Max-Cut on C_5, Lyapunov LMI, AND large sparse
//!   banded SDP with automatic Chordal Clique Decomposition + Grone PSD dual completion
//! - Exponential Cone Programming: Maximum Entropy (exact Boltzmann distribution),
//!   Log-Sum-Exp / Geometric Programming, and L2-regularized Logistic Regression
//! - All-cones-combined mixed conic program
//! - Exact Primal Infeasible (Farkas) and Dual Infeasible (unbounded) certificates

use std::time::Instant;

use gemmstone_core::{Executor, MemBuffer, MemStack, Side};
use gemmstone_dense::{HermitianEigen, HermitianEigenWorkspace};
use gemmstone_matrix::Mat;
use minimancer_conic::{
    AdmmQpOptions, AdmmQpProblem, AdmmQpSolver, ConeSpec, ConicIpOptions, ConicIpProblem,
    ConicIpSolver, ConicIpStatus, CscMatrix, psd_smat, psd_svec_index, psd_triangle_dim,
};
use minimancer_core::NoStop;

fn min_sym_eig(r: usize, svec: &[f64]) -> f64 {
    let mut dense = vec![0.0_f64; r * r];
    psd_smat(r, svec, &mut dense).unwrap();
    let mut mat = Mat::zeros(r, r);

    for i in 0..r {
        for j in 0..r {
            mat[(i, j)] = dense[i * r + j];
        }
    }

    let mut ws = HermitianEigenWorkspace::<f64>::new();
    let mut scratch = MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req(r, Executor::Seq));
    let eig = ws
        .compute(
            mat.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut scratch)),
        )
        .unwrap();
    eig.eigenvalues()[0]
}

#[test]
fn conic_ip_solves_lp_and_qp_to_sub_1e8_kkt_residuals() {
    // 1. LP: min -3 x0 - 2 x1 s.t. x0 + x1 <= 4, 2 x0 + x1 <= 6, x0 >= 0, x1 >= 0.
    // Standard conic form A x + s = b, s >= 0:
    //   x0 + x1 + s0 = 4
    //   2 x0 + x1 + s1 = 6
    //   -x0 + s2 = 0
    //   -x1 + s3 = 0
    let p_lp = CscMatrix::zeros(2, 2);
    let q_lp = vec![-3.0, -2.0];
    let a_lp = CscMatrix::from_triplets(
        4,
        2,
        &[
            (0, 0, 1.0),
            (0, 1, 1.0),
            (1, 0, 2.0),
            (1, 1, 1.0),
            (2, 0, -1.0),
            (3, 1, -1.0),
        ],
    )
    .unwrap();
    let b_lp = vec![4.0, 6.0, 0.0, 0.0];
    let prob_lp =
        ConicIpProblem::new(p_lp, q_lp, a_lp, b_lp, vec![ConeSpec::Nonnegative(4)]).unwrap();
    let res_lp = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob_lp, &NoStop)
        .unwrap();

    assert_eq!(res_lp.status, ConicIpStatus::Solved);
    assert!(
        res_lp.primal_residual < 1e-8,
        "p={:.2e}",
        res_lp.primal_residual
    );
    assert!(
        res_lp.dual_residual < 1e-8,
        "d={:.2e}",
        res_lp.dual_residual
    );
    assert!(res_lp.gap_abs < 1e-8, "gap={:.2e}", res_lp.gap_abs);
    assert!((res_lp.x[0] - 2.0).abs() < 1e-7);
    assert!((res_lp.x[1] - 2.0).abs() < 1e-7);
    assert!((res_lp.primal_objective + 10.0).abs() < 1e-8);

    // 2. Convex QP cross-checked against AdmmQpSolver.
    // min 0.5 x^T P x + q^T x s.t. x0 + x1 + x2 = 1, x >= 0.
    let p_qp = CscMatrix::from_upper_triplets(
        3,
        &[
            (0, 0, 4.0),
            (0, 1, 1.0),
            (1, 1, 2.0),
            (1, 2, 0.5),
            (2, 2, 3.0),
        ],
    )
    .unwrap();
    let q_qp = vec![-1.0, -2.0, -1.5];
    let a_conic = CscMatrix::from_triplets(
        4,
        3,
        &[
            (0, 0, 1.0),
            (0, 1, 1.0),
            (0, 2, 1.0),
            (1, 0, -1.0),
            (2, 1, -1.0),
            (3, 2, -1.0),
        ],
    )
    .unwrap();
    let prob_conic_qp = ConicIpProblem::new(
        p_qp.clone(),
        q_qp.clone(),
        a_conic,
        vec![1.0, 0.0, 0.0, 0.0],
        vec![ConeSpec::Zero(1), ConeSpec::Nonnegative(3)],
    )
    .unwrap();
    let t_conic_qp = Instant::now();
    let res_conic = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob_conic_qp, &NoStop)
        .unwrap();
    let dt_conic_qp = t_conic_qp.elapsed();

    eprintln!(
        "[Conic QP] iters={} time={:.1}us p={:.2e} d={:.2e} gap={:.2e}",
        res_conic.iterations,
        dt_conic_qp.as_secs_f64() * 1e6,
        res_conic.primal_residual,
        res_conic.dual_residual,
        res_conic.gap_abs
    );

    let a_admm = CscMatrix::from_triplets(
        4,
        3,
        &[
            (0, 0, 1.0),
            (0, 1, 1.0),
            (0, 2, 1.0),
            (1, 0, 1.0),
            (2, 1, 1.0),
            (3, 2, 1.0),
        ],
    )
    .unwrap();
    let prob_admm = AdmmQpProblem::new(
        p_qp,
        q_qp,
        a_admm,
        vec![1.0, 0.0, 0.0, 0.0],
        vec![1.0, f64::INFINITY, f64::INFINITY, f64::INFINITY],
    )
    .unwrap();
    let res_admm = AdmmQpSolver::new(AdmmQpOptions::default())
        .solve(&prob_admm, &NoStop)
        .unwrap();

    assert_eq!(res_conic.status, ConicIpStatus::Solved);
    assert!(res_conic.primal_residual < 1e-8);
    assert!(res_conic.dual_residual < 1e-8);
    assert!(res_conic.gap_abs < 1e-8);

    for i in 0..3 {
        assert!(
            (res_conic.x[i] - res_admm.x[i]).abs() < 1e-7,
            "x[{i}]: conic={} admm={}",
            res_conic.x[i],
            res_admm.x[i]
        );
    }
}

#[test]
fn conic_ip_solves_socp_portfolio_and_high_dim_200d_lorentz_cone() {
    // 1. Risk-constrained portfolio SOCP:
    // max r^T w  <=>  min -r^T w
    // s.t. sum(w) = 1, w >= 0, ||diag(sigma) w||_2 <= risk_cap.
    // Variables: w in R^5.
    // Cones: Zero(1) [sum w = 1], Nonnegative(5) [-w + s = 0], SecondOrder(6) [(risk_cap, diag(sigma) w) in SOC].
    let r = [0.05, 0.08, 0.12, 0.15, 0.20];
    let sig = [0.05, 0.10, 0.18, 0.25, 0.40];
    let risk_cap = 0.15_f64;

    let mut a_trips = Vec::new();
    let mut b = vec![0.0_f64; 1 + 5 + 6];

    // Row 0: sum(w) = 1
    for j in 0..5 {
        a_trips.push((0, j, 1.0));
    }

    b[0] = 1.0;

    // Rows 1..6: -w + s = 0 => w >= 0
    for j in 0..5 {
        a_trips.push((1 + j, j, -1.0));
    }

    // Rows 6..12: SOC (t = risk_cap, u_j = sig_j * w_j) => -diag(sig) w + s_u = 0, s_t = risk_cap
    b[6] = risk_cap;

    for (j, &sj) in sig.iter().enumerate() {
        a_trips.push((7 + j, j, -sj));
    }

    let prob = ConicIpProblem::new(
        CscMatrix::zeros(5, 5),
        r.iter().map(|&v| -v).collect(),
        CscMatrix::from_triplets(12, 5, &a_trips).unwrap(),
        b,
        vec![
            ConeSpec::Zero(1),
            ConeSpec::Nonnegative(5),
            ConeSpec::SecondOrder(6),
        ],
    )
    .unwrap();

    let res = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob, &NoStop)
        .unwrap();

    assert_eq!(res.status, ConicIpStatus::Solved);
    assert!(res.primal_residual < 1e-8, "p={:.2e}", res.primal_residual);
    assert!(res.dual_residual < 1e-8, "d={:.2e}", res.dual_residual);
    assert!(res.gap_abs < 1e-8, "gap={:.2e}", res.gap_abs);

    let sum_w: f64 = res.x.iter().sum();
    let risk: f64 = res
        .x
        .iter()
        .zip(sig.iter())
        .map(|(&w, &s)| (w * s) * (w * s))
        .sum::<f64>()
        .sqrt();
    assert!((sum_w - 1.0).abs() < 1e-8);
    assert!((risk - risk_cap).abs() < 1e-7, "risk={risk}");

    // 2. High-D SOCP (d = 200): min c^T x s.t. ||x||_2 <= 1.
    // Exact analytical solution: x* = -c / ||c||_2, obj* = -||c||_2.
    let d_u = 199_usize;
    let c: Vec<f64> = (0..d_u).map(|i| ((i as f64 + 1.0) * 0.37).sin()).collect();
    let c_norm: f64 = c.iter().map(|v| v * v).sum::<f64>().sqrt();

    let mut a_hi_trips = Vec::with_capacity(d_u);

    for j in 0..d_u {
        a_hi_trips.push((1 + j, j, -1.0));
    }

    let mut b_hi = vec![0.0_f64; d_u + 1];
    b_hi[0] = 1.0;

    let prob_hi = ConicIpProblem::new(
        CscMatrix::zeros(d_u, d_u),
        c.clone(),
        CscMatrix::from_triplets(d_u + 1, d_u, &a_hi_trips).unwrap(),
        b_hi,
        vec![ConeSpec::SecondOrder(d_u + 1)],
    )
    .unwrap();
    let t_socp = Instant::now();
    let res_hi = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob_hi, &NoStop)
        .unwrap();
    let dt_socp = t_socp.elapsed();

    eprintln!(
        "[Conic SOCP 200D] iters={} time={:.1}us p={:.2e} d={:.2e} gap={:.2e}",
        res_hi.iterations,
        dt_socp.as_secs_f64() * 1e6,
        res_hi.primal_residual,
        res_hi.dual_residual,
        res_hi.gap_abs
    );

    assert_eq!(res_hi.status, ConicIpStatus::Solved);
    assert!(res_hi.primal_residual < 1e-8);
    assert!(res_hi.dual_residual < 1e-8);
    assert!(res_hi.gap_abs < 1e-8);
    assert!(
        (res_hi.primal_objective + c_norm).abs() < 1e-7,
        "obj={} expected={}",
        res_hi.primal_objective,
        -c_norm
    );
}

#[test]
fn conic_ip_solves_max_cut_c5_sdp_and_lyapunov_lmi() {
    // 1. Goemans–Williamson Max-Cut SDP on the 5-cycle C_5!
    // Primal dual-form LMI:
    //   min sum_i y_i  s.t.  diag(y) - L_cut >= 0
    // where L_cut = 1/4 * Laplacian(C_5) (so Max-Cut SDP upper bound = sum_i y_i!).
    // Exact known value for C_5:
    //   lambda_max(L_cut) = (1/4) * (2 - 2 cos(4 pi / 5)) = (5 + sqrt(5)) / 8 = 0.9045084971874737
    //   Max-Cut SDP value = 5 * (5 + sqrt(5)) / 8 = (25 + 5 sqrt(5)) / 8 = 4.5225424859373685!
    let r = 5_usize;
    let m = psd_triangle_dim(r);
    let edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)];

    let mut lap = vec![0.0_f64; r * r];

    for &(u, v) in &edges {
        lap[u * r + u] += 0.25;
        lap[v * r + v] += 0.25;
        lap[u * r + v] -= 0.25;
        lap[v * r + u] -= 0.25;
    }

    // Constraint: S = diag(y) - lap >= 0  <=>  -diag(y) + S = -lap, S in S_+^5.
    let mut a_trips = Vec::new();

    for i in 0..r {
        a_trips.push((psd_svec_index(i, i), i, -1.0));
    }

    let mut b = vec![0.0_f64; m];

    for c in 0..r {
        for row in 0..c {
            b[psd_svec_index(row, c)] = -core::f64::consts::SQRT_2 * lap[row * r + c];
        }

        b[psd_svec_index(c, c)] = -lap[c * r + c];
    }

    let prob = ConicIpProblem::new(
        CscMatrix::zeros(r, r),
        vec![1.0; r],
        CscMatrix::from_triplets(m, r, &a_trips).unwrap(),
        b,
        vec![ConeSpec::PsdTriangle(r)],
    )
    .unwrap();

    let res = ConicIpSolver::new(ConicIpOptions {
        chordal_decomposition: false,
        ..ConicIpOptions::default()
    })
    .solve(&prob, &NoStop)
    .unwrap();

    let expected = (25.0 + 5.0 * 5.0_f64.sqrt()) / 8.0;

    assert_eq!(res.status, ConicIpStatus::Solved);
    assert!(res.primal_residual < 1e-8, "p={:.2e}", res.primal_residual);
    assert!(res.dual_residual < 1e-8, "d={:.2e}", res.dual_residual);
    assert!(res.gap_abs < 1e-8, "gap={:.2e}", res.gap_abs);
    assert!(
        (res.primal_objective - expected).abs() < 1e-7,
        "maxcut={} expected={}",
        res.primal_objective,
        expected
    );
    assert!(min_sym_eig(r, &res.s) >= -1e-8);
    assert!(min_sym_eig(r, &res.z) >= -1e-8);
}

#[test]
fn conic_ip_chordal_clique_decomposition_solves_sparse_banded_sdp_accurately_and_fast() {
    // Arrange: r = 30 sparse tridiagonal banded SDP (chain graph of 30 nodes):
    //   min sum_i x_i  s.t.  diag(x) - L_chain >= 0  (Max-Cut SDP on path P_30, exact optimum = 29.0!).
    // Wait: every tree / bipartite graph with 29 edges has EXACT Max-Cut = 29.0!
    // Check: for path P_r (r - 1 edges, bipartite!), the SDP relaxation is tight with value = r - 1!
    let r = 30_usize;
    let m = psd_triangle_dim(r);

    let mut a_trips = Vec::with_capacity(r);

    for i in 0..r {
        a_trips.push((psd_svec_index(i, i), i, -1.0));
    }

    let mut b = vec![0.0_f64; m];

    for u in 0..(r - 1) {
        let v = u + 1;
        b[psd_svec_index(u, u)] -= 0.25;
        b[psd_svec_index(v, v)] -= 0.25;
        b[psd_svec_index(u, v)] += 0.25 * core::f64::consts::SQRT_2;
    }

    let a_mat = CscMatrix::from_triplets(m, r, &a_trips).unwrap();
    let prob = ConicIpProblem::new(
        CscMatrix::zeros(r, r),
        vec![1.0; r],
        a_mat.clone(),
        b.clone(),
        vec![ConeSpec::PsdTriangle(r)],
    )
    .unwrap();

    // Act
    let t0 = Instant::now();
    let res = ConicIpSolver::new(ConicIpOptions {
        chordal_decomposition: true,
        chordal_min_dim: 6,
        ..ConicIpOptions::default()
    })
    .solve(&prob, &NoStop)
    .unwrap();
    let elapsed = t0.elapsed();

    // Assert: chordal decomposition triggered and solved to exact optimum = (r - 1) = 29.0!
    assert_eq!(res.status, ConicIpStatus::Solved);
    assert_eq!(res.chordal_decomposed_cones, 1);
    assert!(
        res.chordal_total_cliques >= 2,
        "cliques={}",
        res.chordal_total_cliques
    );
    assert!(
        (res.primal_objective - ((r - 1) as f64)).abs() < 1e-6,
        "obj={} expected={}",
        res.primal_objective,
        r - 1
    );

    // Verify FULL ORIGINAL UNDECOMPOSED KKT residuals & full PSD feasibility of S and Grone-completed Z!
    let mut ax = vec![0.0_f64; m];
    a_mat.mul_vec(&res.x, &mut ax);
    let mut full_p_res = 0.0_f64;

    for i in 0..m {
        full_p_res = full_p_res.max((ax[i] + res.s[i] - b[i]).abs());
    }

    let mut atz = vec![0.0_f64; r];
    a_mat.mul_transpose_vec(&res.z, &mut atz);
    let mut full_d_res = 0.0_f64;

    for &v in &atz {
        full_d_res = full_d_res.max((v + 1.0).abs());
    }

    let min_eig_s = min_sym_eig(r, &res.s);
    let min_eig_z = min_sym_eig(r, &res.z);

    assert!(full_p_res < 1e-7, "full_p_res={full_p_res:.3e}");
    assert!(full_d_res < 1e-7, "full_d_res={full_d_res:.3e}");
    assert!(min_eig_s >= -1e-7, "min_eig(S)={min_eig_s:.3e}");
    assert!(min_eig_z >= -1e-7, "min_eig(Z)={min_eig_z:.3e}");

    let t_mono = Instant::now();
    let res_mono = ConicIpSolver::new(ConicIpOptions {
        chordal_decomposition: false,
        ..ConicIpOptions::default()
    })
    .solve(&prob, &NoStop)
    .unwrap();
    let dt_mono = t_mono.elapsed();

    assert_eq!(res_mono.status, ConicIpStatus::Solved);
    assert_eq!(res_mono.chordal_decomposed_cones, 0);
    assert!((res_mono.primal_objective - res.primal_objective).abs() < 1e-6);

    eprintln!(
        "[Chordal SDP r={r}] cliques={} iters={} time={:.2}ms (mono={:.2}ms, {:.1}x) obj={:.8} full_p={:.2e} full_d={:.2e} eigS={:.2e} eigZ={:.2e}",
        res.chordal_total_cliques,
        res.iterations,
        elapsed.as_secs_f64() * 1e3,
        dt_mono.as_secs_f64() * 1e3,
        dt_mono.as_secs_f64() / elapsed.as_secs_f64().max(1e-9),
        res.primal_objective,
        full_p_res,
        full_d_res,
        min_eig_s,
        min_eig_z
    );
}

#[test]
fn conic_ip_solves_exponential_cone_entropy_log_sum_exp_and_logistic_regression() {
    // 1. Maximum Entropy (exact Boltzmann / Gibbs distribution):
    //   max -sum_{i=1}^n p_i ln(p_i)  <=>  min -sum_i t_i
    //   s.t. (t_i, p_i, 1) in K_exp  (i.e. p_i exp(t_i / p_i) <= 1  <=>  t_i <= -p_i ln p_i)
    //        sum_i p_i = 1, sum_i c_i p_i = target.
    // Variables: x = [p_0..p_{n-1}, t_0..t_{n-1}].
    let n_bins = 4_usize;
    let c = [0.0, 1.0, 2.0, 3.0];
    let target = 1.0_f64;

    let n_vars = 2 * n_bins;
    let mut q = vec![0.0_f64; n_vars];

    for i in 0..n_bins {
        q[n_bins + i] = -1.0;
    }

    let mut a_trips = Vec::new();
    let mut b = vec![0.0_f64; 2 + 3 * n_bins];

    // Zero(2): sum p_i = 1, sum c_i p_i = target.
    for (i, &ci) in c.iter().enumerate().take(n_bins) {
        a_trips.push((0, i, 1.0));
        a_trips.push((1, i, ci));
    }

    b[0] = 1.0;
    b[1] = target;

    // For each bin i: s = (t_i, p_i, 1) in K_exp  <=>  -t_i + s_0 = 0, -p_i + s_1 = 0, s_2 = 1.
    let mut cones = vec![ConeSpec::Zero(2)];

    for i in 0..n_bins {
        let base = 2 + 3 * i;
        a_trips.push((base, n_bins + i, -1.0));
        a_trips.push((base + 1, i, -1.0));
        b[base + 2] = 1.0;
        cones.push(ConeSpec::Exponential);
    }

    let prob_ent = ConicIpProblem::new(
        CscMatrix::zeros(n_vars, n_vars),
        q,
        CscMatrix::from_triplets(2 + 3 * n_bins, n_vars, &a_trips).unwrap(),
        b,
        cones,
    )
    .unwrap();

    let t_ent = Instant::now();
    let res_ent = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob_ent, &NoStop)
        .unwrap();
    let dt_ent = t_ent.elapsed();

    eprintln!(
        "[Conic Exp MaxEnt] iters={} time={:.1}us p={:.2e} d={:.2e} gap={:.2e}",
        res_ent.iterations,
        dt_ent.as_secs_f64() * 1e6,
        res_ent.primal_residual,
        res_ent.dual_residual,
        res_ent.gap_abs
    );

    assert_eq!(
        res_ent.status,
        ConicIpStatus::Solved,
        "ent: iters={} p={:.3e} d={:.3e} gap_abs={:.3e} gap_rel={:.3e} p_obj={:.6} d_obj={:.6}",
        res_ent.iterations,
        res_ent.primal_residual,
        res_ent.dual_residual,
        res_ent.gap_abs,
        res_ent.gap_rel,
        res_ent.primal_objective,
        res_ent.dual_objective
    );
    assert!(
        res_ent.primal_residual < 1e-8,
        "p={:.2e}",
        res_ent.primal_residual
    );
    assert!(
        res_ent.dual_residual < 1e-8,
        "d={:.2e}",
        res_ent.dual_residual
    );
    assert!(res_ent.gap_abs < 1e-8, "gap={:.2e}", res_ent.gap_abs);

    // Check Boltzmann ratios p_1/p_0 == p_2/p_1 == p_3/p_2 (since H is smooth,
    // ||p - p*|| ~ sqrt(gap) ~ 7e-5 when gap < 5e-9) and exact Shannon entropy value.
    let p = &res_ent.x[..n_bins];
    let r01 = p[1] / p[0];
    let r12 = p[2] / p[1];
    let r23 = p[3] / p[2];
    assert!((r01 - r12).abs() < 1e-4, "ratios: {r01}, {r12}, {r23}");
    assert!((r12 - r23).abs() < 1e-4, "ratios: {r01}, {r12}, {r23}");
    let shannon: f64 = p.iter().map(|&pi| -pi * pi.ln()).sum();
    assert!((shannon + res_ent.primal_objective).abs() < 1e-8);

    // 2. Log-Sum-Exp / Geometric Programming:
    //   min ln(exp(x0) + exp(x1) + exp(x2)) + a^T x  (with a = [0.2, 0.3, 0.5], sum(a) = 1?
    //   Wait: shift-invariant if sum(a) = -1, so let's add a quadratic term 0.5 ||x||^2:
    //   min 0.5 ||x||^2 + ln(exp(x0) + exp(x1) + exp(x2)) - [1, 0, -1]^T x!)
    // Reformulate epigraph t >= ln(sum exp(x_i)) <=> sum u_i <= 1, (x_i - t, 1, u_i) in K_exp!
    // Exact optimality condition: x_i + softmax(x)_i - target_i = 0!
    let target_g = [1.0, 0.0, -1.0];
    // Vars: [x0, x1, x2, t, u0, u1, u2] (dim 7).
    let p_lse =
        CscMatrix::from_upper_triplets(7, &[(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)]).unwrap();
    let q_lse = vec![-target_g[0], -target_g[1], -target_g[2], 1.0, 0.0, 0.0, 0.0];
    let mut a_lse_trips = Vec::new();
    let mut b_lse = vec![0.0_f64; 1 + 9];

    // Row 0 (Nonneg): u0 + u1 + u2 + s0 = 1 => sum u <= 1.
    a_lse_trips.push((0, 4, 1.0));
    a_lse_trips.push((0, 5, 1.0));
    a_lse_trips.push((0, 6, 1.0));
    b_lse[0] = 1.0;

    // 3 Exponential cones: (x_i - t, 1, u_i) in K_exp => -(x_i - t) + s0 = 0, s1 = 1, -u_i + s2 = 0.
    for i in 0..3 {
        let base = 1 + 3 * i;
        a_lse_trips.push((base, i, -1.0));
        a_lse_trips.push((base, 3, 1.0));
        b_lse[base + 1] = 1.0;
        a_lse_trips.push((base + 2, 4 + i, -1.0));
    }

    let prob_lse = ConicIpProblem::new(
        p_lse,
        q_lse,
        CscMatrix::from_triplets(10, 7, &a_lse_trips).unwrap(),
        b_lse,
        vec![
            ConeSpec::Nonnegative(1),
            ConeSpec::Exponential,
            ConeSpec::Exponential,
            ConeSpec::Exponential,
        ],
    )
    .unwrap();

    let res_lse = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob_lse, &NoStop)
        .unwrap();

    assert_eq!(
        res_lse.status,
        ConicIpStatus::Solved,
        "iters={} p={:.3e} d={:.3e} gap_abs={:.3e} gap_rel={:.3e} p_obj={:.6} d_obj={:.6}",
        res_lse.iterations,
        res_lse.primal_residual,
        res_lse.dual_residual,
        res_lse.gap_abs,
        res_lse.gap_rel,
        res_lse.primal_objective,
        res_lse.dual_objective
    );
    assert!(res_lse.primal_residual < 1e-8);
    assert!(res_lse.dual_residual < 1e-8);
    assert!(res_lse.gap_abs < 1e-8);

    // Verify exact first-order optimality: grad_x (0.5 ||x||^2 + lse(x) - target^T x) = 0!
    let xv = &res_lse.x[..3];
    let ex: [f64; 3] = [xv[0].exp(), xv[1].exp(), xv[2].exp()];
    let sum_ex = ex[0] + ex[1] + ex[2];

    for i in 0..3 {
        let grad_i = xv[i] + ex[i] / sum_ex - target_g[i];
        assert!(grad_i.abs() < 1e-4, "grad[{i}]={grad_i:.3e}");
    }
}

#[test]
fn conic_ip_certifies_primal_and_dual_infeasibility_across_lp_and_socp() {
    // 1. Primal Infeasible SOCP: ||x||_2 <= 1 AND x0 >= 2.
    // Cones: Nonnegative(1) [x0 >= 2 => -x0 + s = -2], SecondOrder(3) [(1, x0, x1) in SOC].
    let a_pinf =
        CscMatrix::from_triplets(4, 2, &[(0, 0, -1.0), (2, 0, -1.0), (3, 1, -1.0)]).unwrap();
    let b_pinf = vec![-2.0, 1.0, 0.0, 0.0];
    let prob_pinf = ConicIpProblem::new(
        CscMatrix::zeros(2, 2),
        vec![1.0, 0.0],
        a_pinf.clone(),
        b_pinf.clone(),
        vec![ConeSpec::Nonnegative(1), ConeSpec::SecondOrder(3)],
    )
    .unwrap();

    let res_pinf = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob_pinf, &NoStop)
        .unwrap();

    assert_eq!(res_pinf.status, ConicIpStatus::PrimalInfeasible);
    let bz: f64 = b_pinf
        .iter()
        .zip(res_pinf.z.iter())
        .map(|(&a, &b)| a * b)
        .sum();
    let mut atz = vec![0.0_f64; 2];
    a_pinf.mul_transpose_vec(&res_pinf.z, &mut atz);
    let atz_inf = atz.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

    assert!((bz + 1.0).abs() < 1e-6, "b^T z = {bz}");
    assert!(atz_inf < 1e-7, "||A^T z||_inf = {atz_inf:.3e}");
    // Verify z in K* (z[0] >= 0 and z[1] >= ||z[2..4]||_2).
    assert!(res_pinf.z[0] >= -1e-8);
    assert!(res_pinf.z[1] + 1e-8 >= (res_pinf.z[2].hypot(res_pinf.z[3])));

    // 2. Dual Infeasible (Unbounded) LP: min -x0 - x1 s.t. x0 >= 0, x1 >= 0.
    let a_dinf = CscMatrix::from_triplets(2, 2, &[(0, 0, -1.0), (1, 1, -1.0)]).unwrap();
    let q_dinf = vec![-1.0, -1.0];
    let prob_dinf = ConicIpProblem::new(
        CscMatrix::zeros(2, 2),
        q_dinf.clone(),
        a_dinf.clone(),
        vec![0.0, 0.0],
        vec![ConeSpec::Nonnegative(2)],
    )
    .unwrap();

    let res_dinf = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob_dinf, &NoStop)
        .unwrap();

    assert_eq!(res_dinf.status, ConicIpStatus::DualInfeasible);
    let qx: f64 = q_dinf
        .iter()
        .zip(res_dinf.x.iter())
        .map(|(&a, &b)| a * b)
        .sum();
    let mut ax = vec![0.0_f64; 2];
    a_dinf.mul_vec(&res_dinf.x, &mut ax);
    let axs_inf = ax
        .iter()
        .zip(res_dinf.s.iter())
        .fold(0.0_f64, |acc, (&a, &s)| acc.max((a + s).abs()));

    assert!((qx + 1.0).abs() < 1e-6, "q^T x = {qx}");
    assert!(axs_inf < 1e-7, "||A x + s||_inf = {axs_inf:.3e}");
    assert!(res_dinf.s[0] >= -1e-8 && res_dinf.s[1] >= -1e-8);
}

#[test]
fn conic_ip_solves_all_five_cone_types_simultaneously() {
    // Combine Zero + Nonnegative + SecondOrder + PsdTriangle(2) + Exponential in one problem!
    // Vars: x = [w0, w1, t_exp, p_exp, a0, a1] (n = 6):
    //   Zero(1):        w0 + w1 = 2
    //   Nonnegative(2): w0 >= 0, w1 >= 0
    //   SecondOrder(3): (3, w0, w1) in SOC
    //   PsdTriangle(2): [[a0, 0.5], [0.5, a1]] >= 0  (minimizing a0 + a1 => a0 = a1 = 0.5!)
    //   Exponential:    (t_exp, p_exp, 1) in K_exp with p_exp = 0.5 (Zero(1) row!) => max t_exp = -0.5 ln 0.5
    let mut a_trips = Vec::new();
    let mut b = vec![0.0_f64; 2 + 2 + 3 + 3 + 3];

    // Zero(2): w0 + w1 = 2, p_exp = 0.5.
    a_trips.push((0, 0, 1.0));
    a_trips.push((0, 1, 1.0));
    b[0] = 2.0;

    a_trips.push((1, 3, 1.0));
    b[1] = 0.5;

    // Nonnegative(2): -w0 + s = 0, -w1 + s = 0.
    a_trips.push((2, 0, -1.0));
    a_trips.push((3, 1, -1.0));

    // SecondOrder(3): (3, w0, w1) in SOC.
    b[4] = 3.0;
    a_trips.push((5, 0, -1.0));
    a_trips.push((6, 1, -1.0));

    // PsdTriangle(2): svec = [a0, sqrt(2)*0.5, a1] => -a0 + s0 = 0, s1 = sqrt(2)*0.5, -a1 + s2 = 0.
    a_trips.push((7, 4, -1.0));
    b[8] = 0.5 * core::f64::consts::SQRT_2;
    a_trips.push((9, 5, -1.0));

    // Exponential: (t_exp, p_exp, 1) in K_exp.
    a_trips.push((10, 2, -1.0));
    a_trips.push((11, 3, -1.0));
    b[12] = 1.0;

    let p = CscMatrix::from_upper_triplets(6, &[(0, 0, 2.0), (1, 1, 2.0)]).unwrap();
    let q = vec![0.0, 0.0, -1.0, 0.0, 1.0, 1.0];

    let prob = ConicIpProblem::new(
        p,
        q,
        CscMatrix::from_triplets(13, 6, &a_trips).unwrap(),
        b,
        vec![
            ConeSpec::Zero(2),
            ConeSpec::Nonnegative(2),
            ConeSpec::SecondOrder(3),
            ConeSpec::PsdTriangle(2),
            ConeSpec::Exponential,
        ],
    )
    .unwrap();

    let res = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob, &NoStop)
        .unwrap();

    assert_eq!(res.status, ConicIpStatus::Solved);
    assert!(res.primal_residual < 1e-8);
    assert!(res.dual_residual < 1e-8);
    assert!(res.gap_abs < 1e-8);
    assert!((res.x[0] - 1.0).abs() < 1e-7);
    assert!((res.x[1] - 1.0).abs() < 1e-7);
    assert!((res.x[2] - (-0.5 * 0.5_f64.ln())).abs() < 1e-7);
    assert!((res.x[4] - 0.5).abs() < 1e-7);
    assert!((res.x[5] - 0.5).abs() < 1e-7);
}

#[test]
fn conic_ip_solves_lasso_socp_lyapunov_lmi_and_logistic_regression_exp_cone() {
    // 1. LASSO via SOCP: min t + lambda * sum_j u_j
    //    s.t. ||A_data x - y_data||_2 <= t,  -u_j <= x_j <= u_j.
    // Variables: [x0, x1, x2, u0, u1, u2, t] (n = 7).
    let a_data = [
        [1.0_f64, 0.2, 0.0],
        [0.0, 1.0, 0.3],
        [0.2, 0.0, 1.0],
        [1.0, -1.0, 0.5],
    ];
    let y_data = [1.5_f64, -0.8, 0.4, 2.0];
    let lam = 0.5_f64;

    let mut q_lasso = vec![0.0_f64; 7];
    q_lasso[3] = lam;
    q_lasso[4] = lam;
    q_lasso[5] = lam;
    q_lasso[6] = 1.0;

    // Cones: Nonnegative(6) [x_j - u_j <= 0, -x_j - u_j <= 0], SecondOrder(5) [(t, A_data x - y_data) in SOC].
    let mut a_trips = Vec::new();
    let mut b_lasso = vec![0.0_f64; 6 + 5];

    for j in 0..3 {
        // x_j - u_j + s = 0
        a_trips.push((2 * j, j, 1.0));
        a_trips.push((2 * j, 3 + j, -1.0));
        // -x_j - u_j + s = 0
        a_trips.push((2 * j + 1, j, -1.0));
        a_trips.push((2 * j + 1, 3 + j, -1.0));
    }

    // SOC(5): s_0 = t => -t + s_0 = 0; s_{1+i} = (A_data x)_i - y_i => -(A_data x)_i + s_{1+i} = -y_i.
    a_trips.push((6, 6, -1.0));

    for i in 0..4 {
        b_lasso[7 + i] = -y_data[i];

        for (j, &aij) in a_data[i].iter().enumerate() {
            if aij != 0.0 {
                a_trips.push((7 + i, j, -aij));
            }
        }
    }

    let prob_lasso = ConicIpProblem::new(
        CscMatrix::zeros(7, 7),
        q_lasso,
        CscMatrix::from_triplets(11, 7, &a_trips).unwrap(),
        b_lasso,
        vec![ConeSpec::Nonnegative(6), ConeSpec::SecondOrder(5)],
    )
    .unwrap();
    let res_lasso = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob_lasso, &NoStop)
        .unwrap();

    assert_eq!(res_lasso.status, ConicIpStatus::Solved);
    assert!(res_lasso.primal_residual < 1e-8);
    assert!(res_lasso.dual_residual < 1e-8);
    assert!(res_lasso.gap_abs < 1e-8);

    // 2. Continuous-time Lyapunov LMI SDP:
    //    For Hurwitz-stable A = [[-1, 0.5], [0, -2]], find symmetric P minimizing tr(P)
    //    subject to P >= I and -(A^T P + P A + I) >= 0.
    // Variables: x = [P00, P01, P11] (n = 3).
    // Two PsdTriangle(2) cones (dim 3 each):
    //   Cone 1 (S1 = P - I >= 0):              -P + S1 = -I
    //   Cone 2 (S2 = -(A^T P + P A) - I >= 0): (A^T P + P A) + S2 = -I
    let r = 2_usize;
    let s2 = core::f64::consts::SQRT_2;
    let a_sys = [[-1.0_f64, 0.5], [0.0, -2.0]];

    // Compute (A^T E_k + E_k A) for basis E_0 = [[1,0],[0,0]], E_1 = [[0,1],[1,0]], E_2 = [[0,0],[0,1]].
    let basis = [
        [[1.0_f64, 0.0], [0.0, 0.0]],
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, 0.0], [0.0, 1.0]],
    ];
    let mut lyap_trips = Vec::new();
    let b_lyap = vec![-1.0, 0.0, -1.0, -1.0, 0.0, -1.0];

    // Cone 1: -svec(P) + S1 = -svec(I)
    lyap_trips.push((0, 0, -1.0));
    lyap_trips.push((1, 1, -s2));
    lyap_trips.push((2, 2, -1.0));

    // Cone 2: svec(A^T P + P A) + S2 = -svec(I)
    for (var_k, e_k) in basis.iter().enumerate() {
        let mut m_k = [[0.0_f64; 2]; 2];

        for i in 0..r {
            for j in 0..r {
                for l in 0..r {
                    m_k[i][j] += a_sys[l][i] * e_k[l][j] + e_k[i][l] * a_sys[l][j];
                }
            }
        }

        if m_k[0][0] != 0.0 {
            lyap_trips.push((3, var_k, m_k[0][0]));
        }

        if m_k[0][1] != 0.0 {
            lyap_trips.push((4, var_k, s2 * m_k[0][1]));
        }

        if m_k[1][1] != 0.0 {
            lyap_trips.push((5, var_k, m_k[1][1]));
        }
    }

    let prob_lyap = ConicIpProblem::new(
        CscMatrix::zeros(3, 3),
        vec![1.0, 0.0, 1.0],
        CscMatrix::from_triplets(6, 3, &lyap_trips).unwrap(),
        b_lyap,
        vec![ConeSpec::PsdTriangle(2), ConeSpec::PsdTriangle(2)],
    )
    .unwrap();
    let res_lyap = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob_lyap, &NoStop)
        .unwrap();

    assert_eq!(res_lyap.status, ConicIpStatus::Solved);
    assert!(res_lyap.primal_residual < 1e-8);
    assert!(res_lyap.dual_residual < 1e-8);
    assert!(res_lyap.gap_abs < 1e-8);
    assert!(min_sym_eig(2, &res_lyap.s[0..3]) >= -1e-8);
    assert!(min_sym_eig(2, &res_lyap.s[3..6]) >= -1e-8);

    // 3. L2-regularized Logistic Regression via Exponential Cones:
    //    min 0.5 * lambda * ||w||^2 + sum_{i=1}^m ln(1 + exp(-y_i a_i^T w))
    //    Epigraph t_i >= ln(1 + exp(z_i)) where z_i = -y_i a_i^T w:
    //      u_i + v_i <= 1,  (z_i - t_i, 1, u_i) in K_exp,  (-t_i, 1, v_i) in K_exp.
    let samples: [([f64; 2], f64); 4] = [
        ([1.0, 0.5], 1.0),
        ([0.8, -0.2], 1.0),
        ([-1.0, 0.3], -1.0),
        ([-0.6, -0.8], -1.0),
    ];
    let reg_lam = 0.5_f64;
    let m_samp = samples.len();
    // Vars: [w0, w1, t_0..t_{m-1}, u_0..u_{m-1}, v_0..v_{m-1}] (n = 2 + 3*m = 14).
    let n_lr = 2 + 3 * m_samp;
    let p_lr = CscMatrix::from_upper_triplets(n_lr, &[(0, 0, reg_lam), (1, 1, reg_lam)]).unwrap();
    let mut q_lr = vec![0.0_f64; n_lr];

    for i in 0..m_samp {
        q_lr[2 + i] = 1.0;
    }

    let mut lr_trips = Vec::new();
    let m_rows_lr = m_samp + 6 * m_samp;
    let mut b_lr = vec![0.0_f64; m_rows_lr];
    let mut cones_lr = vec![ConeSpec::Nonnegative(m_samp)];

    for i in 0..m_samp {
        let t_col = 2 + i;
        let u_col = 2 + m_samp + i;
        let v_col = 2 + 2 * m_samp + i;
        let (feat, label) = samples[i];

        // Nonneg: u_i + v_i + s = 1
        lr_trips.push((i, u_col, 1.0));
        lr_trips.push((i, v_col, 1.0));
        b_lr[i] = 1.0;

        // Exp cone 1: (-label * feat^T w - t_i, 1, u_i) in K_exp
        let r1 = m_samp + 6 * i;
        lr_trips.push((r1, 0, label * feat[0]));
        lr_trips.push((r1, 1, label * feat[1]));
        lr_trips.push((r1, t_col, 1.0));
        b_lr[r1 + 1] = 1.0;
        lr_trips.push((r1 + 2, u_col, -1.0));
        cones_lr.push(ConeSpec::Exponential);

        // Exp cone 2: (-t_i, 1, v_i) in K_exp
        let r2 = r1 + 3;
        lr_trips.push((r2, t_col, 1.0));
        b_lr[r2 + 1] = 1.0;
        lr_trips.push((r2 + 2, v_col, -1.0));
        cones_lr.push(ConeSpec::Exponential);
    }

    let prob_lr = ConicIpProblem::new(
        p_lr,
        q_lr,
        CscMatrix::from_triplets(m_rows_lr, n_lr, &lr_trips).unwrap(),
        b_lr,
        cones_lr,
    )
    .unwrap();
    let res_lr = ConicIpSolver::new(ConicIpOptions::default())
        .solve(&prob_lr, &NoStop)
        .unwrap();

    assert_eq!(res_lr.status, ConicIpStatus::Solved);
    assert!(res_lr.primal_residual < 1e-8);
    assert!(res_lr.dual_residual < 1e-8);
    assert!(res_lr.gap_abs < 1e-8);

    // Verify exact logistic-loss gradient optimality: lam * w + sum (-y_i * sigmoid(-y_i a_i^T w) * a_i) = 0!
    let w0 = res_lr.x[0];
    let w1 = res_lr.x[1];
    let mut grad_w = [reg_lam * w0, reg_lam * w1];

    for (feat, label) in samples {
        let z = -label * (feat[0] * w0 + feat[1] * w1);
        let sig = 1.0 / (1.0 + (-z).exp());
        grad_w[0] += -label * sig * feat[0];
        grad_w[1] += -label * sig * feat[1];
    }

    assert!(grad_w[0].abs() < 1e-4, "grad_w={grad_w:?}");
    assert!(grad_w[1].abs() < 1e-4, "grad_w={grad_w:?}");
}

#[test]
fn conic_ip_certifies_primal_infeasible_sdp() {
    // Primal-infeasible 2x2 SDP: S = [[-1, 0], [0, x0]] >= 0 (top-left entry is -1 < 0!).
    let a = CscMatrix::from_triplets(3, 1, &[(2, 0, -1.0)]).unwrap();
    let b = vec![-1.0, 0.0, 0.0];
    let prob = ConicIpProblem::new(
        CscMatrix::zeros(1, 1),
        vec![1.0],
        a.clone(),
        b.clone(),
        vec![ConeSpec::PsdTriangle(2)],
    )
    .unwrap();

    let res = ConicIpSolver::new(ConicIpOptions {
        chordal_decomposition: false,
        ..ConicIpOptions::default()
    })
    .solve(&prob, &NoStop)
    .unwrap();

    assert_eq!(res.status, ConicIpStatus::PrimalInfeasible);
    let bz: f64 = b.iter().zip(res.z.iter()).map(|(&a, &b)| a * b).sum();
    let mut atz = vec![0.0_f64; 1];
    a.mul_transpose_vec(&res.z, &mut atz);

    assert!((bz + 1.0).abs() < 1e-6, "b^T z = {bz}");
    assert!(atz[0].abs() < 1e-7, "A^T z = {:?}", atz);
    assert!(min_sym_eig(2, &res.z) >= -1e-8);
}

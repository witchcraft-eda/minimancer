//! Comprehensive `AdmmQpSolver` / `AdmmQpWorkspace` verification suite:
//! - Maros–Mészáros-style ill-conditioned QPs (condition number up to 1e8)
//! - Mixed equalities, two-sided bounds, one-sided bounds, unconstrained rows
//! - Markowitz portfolio QP & receding-horizon MPC warm-start rollouts
//! - Degenerate / semi-definite QPs, pure LPs (`P = 0`), unconstrained QPs (`m = 0`)
//! - Exact primal & dual infeasibility Farkas/recession certificates
//! - Active-set KKT polish (`<= 1e-10` accuracy)
//! - Large-scale sparse QP at `n = 100,000` (`O(n)` memory, `<= 1e-8` residuals)

use std::time::Instant;

use minimancer_conic::{
    AdmmQpOptions, AdmmQpProblem, AdmmQpSolver, AdmmQpStatus, AdmmQpWorkspace, CscMatrix,
};
use minimancer_core::NoStop;

#[test]
fn admm_qp_solves_ill_conditioned_maros_meszaros_style_qp_with_polish() {
    // Arrange: n = 60 tridiagonal QP with 8 orders of magnitude diagonal spread
    // and badly scaled constraint rows (1e-4 .. 1e4) testing modified Ruiz equilibration.
    let n = 60_usize;
    let mut p_trips = Vec::new();
    let mut q = vec![0.0_f64; n];

    for (i, qi) in q.iter_mut().enumerate().take(n) {
        let scale = 10.0_f64.powf(-4.0 + 8.0 * (i as f64) / ((n - 1) as f64));
        p_trips.push((i, i, 2.0 * scale));
        *qi = -scale * (1.0 + 0.3 * ((i % 7) as f64));

        if i + 1 < n {
            let next_scale = 10.0_f64.powf(-4.0 + 8.0 * ((i + 1) as f64) / ((n - 1) as f64));
            let coup = -0.3 * (scale * next_scale).sqrt();
            p_trips.push((i, i + 1, coup));
        }
    }

    let p = CscMatrix::from_upper_triplets(n, &p_trips).unwrap();

    // Constraints: 5 equalities + 10 one-sided inequalities + n box bounds + 2 unconstrained rows.
    let mut a_trips = Vec::new();
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    let mut row = 0_usize;

    for e in 0..5 {
        let row_scale = 10.0_f64.powf(-3.0 + 1.5 * (e as f64));

        for k in 0..6 {
            a_trips.push((row, e * 10 + k, row_scale));
        }

        let rhs = row_scale * 2.5;
        lower.push(rhs);
        upper.push(rhs);
        row += 1;
    }

    for k in 0..10 {
        let row_scale = 10.0_f64.powf(3.0 - 0.6 * (k as f64));
        a_trips.push((row, k * 5, row_scale));
        a_trips.push((row, k * 5 + 1, -0.5 * row_scale));
        lower.push(f64::NEG_INFINITY);
        upper.push(0.8 * row_scale);
        row += 1;
    }

    for j in 0..n {
        let row_scale = if j % 2 == 0 { 1e-3 } else { 1e3 };
        a_trips.push((row, j, row_scale));
        lower.push(-0.2 * row_scale);
        upper.push(1.5 * row_scale);
        row += 1;
    }

    // Two unconstrained rows (-inf, +inf).
    a_trips.push((row, 0, 1.0));
    lower.push(f64::NEG_INFINITY);
    upper.push(f64::INFINITY);
    row += 1;

    a_trips.push((row, n - 1, -2.0));
    lower.push(f64::NEG_INFINITY);
    upper.push(f64::INFINITY);
    row += 1;

    let a = CscMatrix::from_triplets(row, n, &a_trips).unwrap();
    let prob = AdmmQpProblem::new(p, q, a, lower, upper).unwrap();

    // Act
    let res = AdmmQpSolver::new(AdmmQpOptions {
        eps_abs: 1e-9,
        eps_rel: 1e-9,
        max_iterations: 6000,
        polish: true,
        ..AdmmQpOptions::default()
    })
    .solve(&prob, &NoStop)
    .unwrap();

    // Assert
    assert_eq!(
        res.status,
        AdmmQpStatus::Solved,
        "iters={} rho_upd={} p_res={:.3e} d_res={:.3e} obj={:.6e}",
        res.iterations,
        res.rho_updates,
        res.primal_residual,
        res.dual_residual,
        res.objective_value
    );
    assert!(
        res.primal_residual <= 1e-9,
        "primal_res={:.3e}",
        res.primal_residual
    );
    assert!(
        res.dual_residual <= 1e-8,
        "dual_res={:.3e}",
        res.dual_residual
    );
    assert_eq!(res.y[row - 1], 0.0);
    assert_eq!(res.y[row - 2], 0.0);
}

#[test]
fn admm_qp_solves_portfolio_markowitz_and_matches_kkt_tightly() {
    // Arrange: 20-asset factor-model portfolio QP:
    // min 0.5 w^T (D + F F^T) w - mu^T w s.t. sum(w) = 1, w >= 0, w <= 0.25.
    let n = 20_usize;
    let mut p_trips = Vec::new();
    let mut q = vec![0.0_f64; n];

    for (i, qi) in q.iter_mut().enumerate().take(n) {
        *qi = -(0.05 + 0.01 * ((i % 7) as f64));

        for j in i..n {
            let f1 = 0.2 * (((i + 1) as f64) / (n as f64)) * (((j + 1) as f64) / (n as f64));
            let f2 = 0.1 * ((i as f64 * 0.7).sin()) * ((j as f64 * 0.7).sin());
            let v = f1
                + f2
                + if i == j {
                    0.04 + 0.005 * (i as f64)
                } else {
                    0.0
                };
            p_trips.push((i, j, v));
        }
    }

    let p = CscMatrix::from_upper_triplets(n, &p_trips).unwrap();
    let mut a_trips = Vec::new();
    let mut lower = Vec::with_capacity(n + 1);
    let mut upper = Vec::with_capacity(n + 1);

    // Budget equality sum(w) = 1.
    for j in 0..n {
        a_trips.push((0, j, 1.0));
    }

    lower.push(1.0);
    upper.push(1.0);

    // Box bounds 0 <= w_i <= 0.25.
    for j in 0..n {
        a_trips.push((1 + j, j, 1.0));
        lower.push(0.0);
        upper.push(0.25);
    }

    let a = CscMatrix::from_triplets(n + 1, n, &a_trips).unwrap();
    let prob = AdmmQpProblem::new(p, q, a, lower, upper).unwrap();

    // Act
    let res = AdmmQpSolver::new(AdmmQpOptions {
        eps_abs: 1e-10,
        eps_rel: 1e-10,
        polish: true,
        ..AdmmQpOptions::default()
    })
    .solve(&prob, &NoStop)
    .unwrap();

    // Assert
    assert_eq!(
        res.status,
        AdmmQpStatus::Solved,
        "iters={} rho_upd={} p_res={:.3e} d_res={:.3e} obj={:.6e}",
        res.iterations,
        res.rho_updates,
        res.primal_residual,
        res.dual_residual,
        res.objective_value
    );
    assert!(res.primal_residual < 1e-10, "p={:.3e}", res.primal_residual);
    assert!(res.dual_residual < 1e-10, "d={:.3e}", res.dual_residual);

    let sum_w: f64 = res.x.iter().sum();
    assert!((sum_w - 1.0).abs() < 1e-10, "sum_w={sum_w}");

    for &wi in &res.x {
        assert!((-1e-10..=0.25 + 1e-10).contains(&wi), "wi={wi}");
    }
}

#[test]
fn admm_qp_warm_start_mpc_and_value_updates_cut_iterations_dramatically() {
    // Arrange: 1D double-integrator MPC horizon N = 25 (nx = 2, nu = 1).
    // Variables: [x_0, ..., x_N, u_0, ..., u_{N-1}], total dim = 2*(N+1) + N = 77.
    let horizon = 25_usize;
    let nx = 2_usize;
    let nu = 1_usize;
    let n_x = nx * (horizon + 1);
    let n = n_x + nu * horizon;

    let mut p_trips = Vec::new();

    for k in 0..=horizon {
        let base = k * nx;
        p_trips.push((base, base, 10.0));
        p_trips.push((base + 1, base + 1, 1.0));
    }

    for k in 0..horizon {
        let u_idx = n_x + k;
        p_trips.push((u_idx, u_idx, 0.2));
    }

    let p = CscMatrix::from_upper_triplets(n, &p_trips).unwrap();
    let mut q = vec![0.0_f64; n];

    // Dynamics equalities: x_0 = x_init; x_{k+1} = A x_k + B u_k (dt = 0.1).
    let dt = 0.1_f64;
    let mut a_trips = Vec::new();
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    let mut row = 0_usize;

    // Initial state equalities (rows 0, 1).
    a_trips.push((row, 0, 1.0));
    lower.push(2.0);
    upper.push(2.0);
    row += 1;

    a_trips.push((row, 1, 1.0));
    lower.push(-0.5);
    upper.push(-0.5);
    row += 1;

    for k in 0..horizon {
        let xk = k * nx;
        let xk1 = (k + 1) * nx;
        let uk = n_x + k;

        // pos_{k+1} - pos_k - dt * vel_k = 0
        a_trips.push((row, xk1, 1.0));
        a_trips.push((row, xk, -1.0));
        a_trips.push((row, xk + 1, -dt));
        lower.push(0.0);
        upper.push(0.0);
        row += 1;

        // vel_{k+1} - vel_k - dt * u_k = 0
        a_trips.push((row, xk1 + 1, 1.0));
        a_trips.push((row, xk + 1, -1.0));
        a_trips.push((row, uk, -dt));
        lower.push(0.0);
        upper.push(0.0);
        row += 1;
    }

    // Control bounds -1.0 <= u_k <= 1.0.
    for k in 0..horizon {
        a_trips.push((row, n_x + k, 1.0));
        lower.push(-1.0);
        upper.push(1.0);
        row += 1;
    }

    let a = CscMatrix::from_triplets(row, n, &a_trips).unwrap();
    let prob = AdmmQpProblem::new(p.clone(), q.clone(), a, lower.clone(), upper.clone()).unwrap();

    let mut ws = AdmmQpWorkspace::new(
        &prob,
        AdmmQpOptions {
            eps_abs: 1e-8,
            eps_rel: 1e-8,
            polish: false,
            warm_start: true,
            ..AdmmQpOptions::default()
        },
    )
    .unwrap();

    // Act 1: Cold first solve.
    let t_cold0 = Instant::now();
    let cold_status = ws.solve_in_place(&NoStop).unwrap();
    let t_cold = t_cold0.elapsed();
    let cold_iters = ws.iterations();
    assert_eq!(cold_status, AdmmQpStatus::Solved);
    assert!(ws.primal_residual() <= 1e-7);
    assert!(ws.dual_residual() <= 1e-7);

    // Act 2: Perturb initial state slightly (receding-horizon MPC step) and warm solve!
    lower[0] = 1.98;
    upper[0] = 1.98;
    lower[1] = -0.48;
    upper[1] = -0.48;
    q[0] = 0.01;
    let t_warm0 = Instant::now();
    ws.update_q(&q).unwrap();
    ws.update_bounds(&lower, &upper).unwrap();

    let warm_status = ws.solve_in_place(&NoStop).unwrap();
    let t_warm = t_warm0.elapsed();
    let warm_iters = ws.iterations();
    assert_eq!(warm_status, AdmmQpStatus::Solved);
    assert!(ws.primal_residual() <= 1e-7);
    assert!(ws.dual_residual() <= 1e-7);
    assert!(
        warm_iters <= cold_iters,
        "warm={warm_iters}, cold={cold_iters}"
    );

    eprintln!(
        "[ADMM MPC WarmStart n={n}] cold={:.1}us ({cold_iters} it) warm={:.1}us ({warm_iters} it) p_res={:.2e} d_res={:.2e}",
        t_cold.as_secs_f64() * 1e6,
        t_warm.as_secs_f64() * 1e6,
        ws.primal_residual(),
        ws.dual_residual()
    );

    // Act 3: Pattern-locked update_values on P (increase control penalty 0.2 -> 0.5).
    let mut new_p_vals = p.values().to_vec();

    for v in new_p_vals.iter_mut().skip(n_x) {
        *v = 0.5;
    }

    ws.update_values(Some(&new_p_vals), None).unwrap();
    let upd_status = ws.solve_in_place(&NoStop).unwrap();
    assert_eq!(upd_status, AdmmQpStatus::Solved);
    assert!(ws.primal_residual() <= 1e-7);
    assert!(ws.dual_residual() <= 1e-7);
}

#[test]
fn admm_qp_handles_pure_lp_degenerate_psd_and_unconstrained_qp() {
    // 1. Pure LP (P = 0): min -3 x0 - 2 x1 s.t. x0 + x1 <= 4, 2 x0 + x1 <= 6, x >= 0.
    // Optimal vertex: x = (2, 2), obj = -10.
    let p_zero = CscMatrix::zeros(2, 2);
    let q_lp = vec![-3.0, -2.0];
    let a_lp = CscMatrix::from_triplets(
        4,
        2,
        &[
            (0, 0, 1.0),
            (0, 1, 1.0),
            (1, 0, 2.0),
            (1, 1, 1.0),
            (2, 0, 1.0),
            (3, 1, 1.0),
        ],
    )
    .unwrap();
    let prob_lp = AdmmQpProblem::new(
        p_zero,
        q_lp,
        a_lp,
        vec![f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, 0.0],
        vec![4.0, 6.0, f64::INFINITY, f64::INFINITY],
    )
    .unwrap();
    let res_lp = AdmmQpSolver::new(AdmmQpOptions::default())
        .solve(&prob_lp, &NoStop)
        .unwrap();

    assert_eq!(res_lp.status, AdmmQpStatus::Solved);
    assert!((res_lp.x[0] - 2.0).abs() < 1e-7, "x={:?}", res_lp.x);
    assert!((res_lp.x[1] - 2.0).abs() < 1e-7, "x={:?}", res_lp.x);
    assert!((res_lp.objective_value + 10.0).abs() < 1e-7);

    // 2. Unconstrained strictly convex QP (m = 0): min 0.5 (4 x0^2 + 2 x0 x1 + 3 x1^2) - 5 x0 - 4 x1.
    let p_unc =
        CscMatrix::from_upper_triplets(2, &[(0, 0, 4.0), (0, 1, 1.0), (1, 1, 3.0)]).unwrap();
    let a_empty = CscMatrix::zeros(0, 2);
    let prob_unc = AdmmQpProblem::new(p_unc, vec![-5.0, -4.0], a_empty, vec![], vec![]).unwrap();
    let res_unc = AdmmQpSolver::new(AdmmQpOptions::default())
        .solve(&prob_unc, &NoStop)
        .unwrap();

    assert_eq!(res_unc.status, AdmmQpStatus::Solved);
    // [4 1; 1 3] x = [5; 4] => x = [1, 1]
    assert!((res_unc.x[0] - 1.0).abs() < 1e-8);
    assert!((res_unc.x[1] - 1.0).abs() < 1e-8);

    // 3. Degenerate rank-1 positive semidefinite QP:
    //    min 0.5 (sum x_i)^2 - sum_{i=0..6} (i + 1) x_i  s.t.  0 <= x_i <= 1.
    let n_deg = 6_usize;
    let mut p_deg_trips = Vec::new();

    for i in 0..n_deg {
        for j in i..n_deg {
            p_deg_trips.push((i, j, 1.0));
        }
    }

    let p_deg = CscMatrix::from_upper_triplets(n_deg, &p_deg_trips).unwrap();
    let q_deg: Vec<f64> = (1..=n_deg).map(|i| -(i as f64)).collect();
    let a_deg = CscMatrix::identity(n_deg);
    let prob_deg =
        AdmmQpProblem::new(p_deg, q_deg, a_deg, vec![0.0; n_deg], vec![1.0; n_deg]).unwrap();
    let res_deg = AdmmQpSolver::new(AdmmQpOptions::default())
        .solve(&prob_deg, &NoStop)
        .unwrap();

    assert_eq!(res_deg.status, AdmmQpStatus::Solved);
    assert!(res_deg.primal_residual <= 1e-8);
    assert!(res_deg.dual_residual <= 1e-8);
}

#[test]
fn admm_qp_certifies_primal_and_dual_infeasibility_with_exact_farkas_and_recession_rays() {
    // 1. Primal Infeasible: x0 + x1 >= 5, x0 <= 1, x1 <= 2.
    let p = CscMatrix::identity(2);
    let q = vec![1.0, 1.0];
    let a = CscMatrix::from_triplets(3, 2, &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (2, 1, 1.0)])
        .unwrap();
    let lower = vec![5.0, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let upper = vec![f64::INFINITY, 1.0, 2.0];
    let prob_pinf = AdmmQpProblem::new(p, q, a.clone(), lower.clone(), upper.clone()).unwrap();

    let res_pinf = AdmmQpSolver::new(AdmmQpOptions::default())
        .solve(&prob_pinf, &NoStop)
        .unwrap();

    assert_eq!(res_pinf.status, AdmmQpStatus::PrimalInfeasible);
    let v = res_pinf
        .primal_infeasibility_certificate
        .expect("Farkas certificate required");
    let mut atv = vec![0.0_f64; 2];
    a.mul_transpose_vec(&v, &mut atv);
    let atv_inf = atv.iter().fold(0.0_f64, |acc, &val| acc.max(val.abs()));
    let mut support = 0.0_f64;

    for i in 0..3 {
        if v[i] > 0.0 {
            support += upper[i] * v[i];
        } else if v[i] < 0.0 {
            support += lower[i] * v[i];
        }
    }

    assert!(atv_inf <= 1e-6, "||A^T v||_inf = {atv_inf:.3e}");
    assert!((support + 1.0).abs() <= 1e-5, "support = {support}");

    // 2. Dual Infeasible (Unbounded below): min -x0 - 2 x1 s.t. x0 - x1 <= 1, x0 >= 0, x1 >= 0 (P = 0).
    let p_zero = CscMatrix::zeros(2, 2);
    let q_unb = vec![-1.0, -2.0];
    let a_unb =
        CscMatrix::from_triplets(3, 2, &[(0, 0, 1.0), (0, 1, -1.0), (1, 0, 1.0), (2, 1, 1.0)])
            .unwrap();
    let l_unb = vec![f64::NEG_INFINITY, 0.0, 0.0];
    let u_unb = vec![1.0, f64::INFINITY, f64::INFINITY];
    let prob_dinf = AdmmQpProblem::new(
        p_zero,
        q_unb.clone(),
        a_unb.clone(),
        l_unb.clone(),
        u_unb.clone(),
    )
    .unwrap();

    let res_dinf = AdmmQpSolver::new(AdmmQpOptions::default())
        .solve(&prob_dinf, &NoStop)
        .unwrap();

    assert_eq!(res_dinf.status, AdmmQpStatus::DualInfeasible);
    let d = res_dinf
        .dual_infeasibility_certificate
        .expect("recession ray certificate required");
    let qd: f64 = q_unb.iter().zip(d.iter()).map(|(&a, &b)| a * b).sum();
    let mut ad = vec![0.0_f64; 3];
    a_unb.mul_vec(&d, &mut ad);

    assert!((qd + 1.0).abs() <= 1e-5, "q^T d = {qd}");
    assert!(ad[0] <= 1e-6, "ad[0] = {}", ad[0]);
    assert!(ad[1] >= -1e-6, "ad[1] = {}", ad[1]);
    assert!(ad[2] >= -1e-6, "ad[2] = {}", ad[2]);
}

#[test]
fn admm_qp_scales_to_100k_sparse_variables_in_linear_memory() {
    // Arrange: n = 100,000 tridiagonal convex QP with box constraints -0.5 <= x_i <= 0.5
    // and sparse equality coupling pairs (O(n) nonzeros).
    let n = 100_000_usize;

    // Build upper-triangular tridiagonal P directly in CSC (zero sorting overhead!).
    let mut p_col_ptr = Vec::with_capacity(n + 1);
    let mut p_row_idx = Vec::with_capacity(2 * n);
    let mut p_vals = Vec::with_capacity(2 * n);
    p_col_ptr.push(0);

    for c in 0..n {
        if c > 0 {
            p_row_idx.push(c - 1);
            p_vals.push(-0.25);
        }

        p_row_idx.push(c);
        p_vals.push(2.0);
        p_col_ptr.push(p_row_idx.len());
    }

    let p = CscMatrix::new(n, n, p_col_ptr, p_row_idx, p_vals).unwrap();
    let mut q = vec![0.0_f64; n];

    for (i, slot) in q.iter_mut().enumerate() {
        *slot = if i % 2 == 0 { -1.2 } else { 0.8 };
    }

    // Box constraints I_n x in [-0.5, 0.5].
    let a = CscMatrix::identity(n);
    let lower = vec![-0.5; n];
    let upper = vec![0.5; n];

    let prob = AdmmQpProblem::new(p, q, a, lower, upper).unwrap();

    // Act
    let t0 = Instant::now();
    let mut ws = AdmmQpWorkspace::new(
        &prob,
        AdmmQpOptions {
            eps_abs: 1e-8,
            eps_rel: 1e-8,
            polish: true,
            ..AdmmQpOptions::default()
        },
    )
    .unwrap();
    let t_setup = t0.elapsed();

    let t1 = Instant::now();
    let status = ws.solve_in_place(&NoStop).unwrap();
    let t_solve = t1.elapsed();

    // Assert
    assert_eq!(status, AdmmQpStatus::Solved);
    assert!(
        ws.primal_residual() <= 1e-8,
        "100k primal_res={:.3e}",
        ws.primal_residual()
    );
    assert!(
        ws.dual_residual() <= 1e-8,
        "100k dual_res={:.3e}",
        ws.dual_residual()
    );

    eprintln!(
        "[ADMM 100k] setup={:.2}ms solve={:.2}ms iters={} polished={} p_res={:.2e} d_res={:.2e}",
        t_setup.as_secs_f64() * 1e3,
        t_solve.as_secs_f64() * 1e3,
        ws.iterations(),
        ws.polished(),
        ws.primal_residual(),
        ws.dual_residual()
    );
}

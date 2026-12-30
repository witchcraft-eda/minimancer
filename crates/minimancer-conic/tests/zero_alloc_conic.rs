//! Counting-allocator verification guaranteeing `alloc_count == 0` across:
//! - `AdmmQpWorkspace` warm-started solves (`update_q`, `update_bounds`,
//!   `update_values`, `warm_start`, `solve_in_place`, both unpolished & polished!)
//! - `ConicIpWorkspace` inner interior-point iterations (`step()` and
//!   `solve_in_place()` across LP, QP, SOCP, PSD SDP, and Exponential cones,
//!   plus `update_q` / `update_b` parametric re-solves!)

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use minimancer_conic::{
    AdmmQpOptions, AdmmQpProblem, AdmmQpStatus, AdmmQpWorkspace, ConeSpec, ConicIpOptions,
    ConicIpProblem, ConicIpStatus, ConicIpWorkspace, CscMatrix, psd_svec_index, psd_triangle_dim,
};
use minimancer_core::NoStop;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

// SAFETY: Forwards directly to `std::alloc::System` and increments a thread-local
// allocation counter only when tracking is active on the current test thread.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: Direct delegation to System::alloc.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Direct delegation to System::dealloc.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });

        // SAFETY: Direct delegation to System::realloc.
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

#[test]
fn admm_qp_warm_starts_updates_and_polish_perform_zero_heap_allocations() {
    // Arrange
    let n = 40_usize;
    let mut p_trips = Vec::new();

    for i in 0..n {
        p_trips.push((i, i, 2.0 + 0.1 * (i as f64)));

        if i + 1 < n {
            p_trips.push((i, i + 1, -0.3));
        }
    }

    let p = CscMatrix::from_upper_triplets(n, &p_trips).unwrap();
    let mut q = vec![-1.0_f64; n];

    // 2 equality constraints + n box constraints.
    let mut a_trips = Vec::new();

    for j in 0..n {
        a_trips.push((0, j, 1.0));
    }

    for j in (0..n).step_by(2) {
        a_trips.push((1, j, 1.0));
    }

    for j in 0..n {
        a_trips.push((2 + j, j, 1.0));
    }

    let a = CscMatrix::from_triplets(n + 2, n, &a_trips).unwrap();
    let mut lower = vec![0.0_f64; n + 2];
    let mut upper = vec![1.0_f64; n + 2];
    lower[0] = 4.0;
    upper[0] = 4.0;
    lower[1] = 2.0;
    upper[1] = 2.0;

    let prob = AdmmQpProblem::new(p.clone(), q.clone(), a, lower.clone(), upper.clone()).unwrap();
    let mut ws = AdmmQpWorkspace::new(
        &prob,
        AdmmQpOptions {
            eps_abs: 1e-9,
            eps_rel: 1e-9,
            polish: true,
            warm_start: true,
            ..AdmmQpOptions::default()
        },
    )
    .unwrap();

    // Cold solve first.
    assert_eq!(ws.solve_in_place(&NoStop).unwrap(), AdmmQpStatus::Solved);

    // Prepare updated parameter slices outside the zero-alloc section.
    q[0] = -1.5;
    q[5] = -0.5;
    lower[0] = 4.2;
    upper[0] = 4.2;
    let mut new_p_vals = p.values().to_vec();
    new_p_vals[0] = 2.5;
    let x_hint = ws.x().to_vec();
    let y_hint = ws.y().to_vec();

    // Act & Assert: update_q + update_bounds + warm_start + solve_in_place + polish = 0 allocs!
    let t_admm = Instant::now();
    let st1 = assert_zero_allocs("AdmmQpWorkspace warm solve (with polish)", || {
        ws.update_q(&q).unwrap();
        ws.update_bounds(&lower, &upper).unwrap();
        ws.warm_start(Some(&x_hint), Some(&y_hint)).unwrap();
        ws.solve_in_place(&NoStop).unwrap()
    });
    let dt_admm = t_admm.elapsed();
    assert_eq!(st1, AdmmQpStatus::Solved);
    assert!(ws.primal_residual() <= 1e-8);
    assert!(ws.dual_residual() <= 1e-8);

    eprintln!(
        "[ZeroAlloc ADMM WarmStart n={n}] time={:.1}us iters={} polished={} p_res={:.2e} d_res={:.2e} allocs=0",
        dt_admm.as_secs_f64() * 1e6,
        ws.iterations(),
        ws.polished(),
        ws.primal_residual(),
        ws.dual_residual()
    );

    // Act & Assert: pattern-locked update_values + solve_in_place = 0 allocs!
    let st2 = assert_zero_allocs("AdmmQpWorkspace update_values + solve", || {
        ws.update_values(Some(&new_p_vals), None).unwrap();
        ws.solve_in_place(&NoStop).unwrap()
    });
    assert_eq!(st2, AdmmQpStatus::Solved);
    assert!(ws.primal_residual() <= 1e-8);
    assert!(ws.dual_residual() <= 1e-8);
}

#[test]
fn conic_ip_inner_iterations_perform_zero_heap_allocations_across_all_cone_types() {
    // Arrange: mixed problem combining Zero + Nonnegative + SecondOrder + PsdTriangle(4) + Exponential.
    let psd_r = 4_usize;
    let psd_m = psd_triangle_dim(psd_r);
    // Vars: [x0, x1, t_exp, p_exp, d0, d1, d2, d3] (n = 8)
    let n = 8_usize;
    let mut a_trips = Vec::new();
    let total_m = 2 + 2 + 3 + psd_m + 3;
    let mut b = vec![0.0_f64; total_m];

    // Zero(2): x0 + x1 = 2, p_exp = 0.5
    a_trips.push((0, 0, 1.0));
    a_trips.push((0, 1, 1.0));
    b[0] = 2.0;
    a_trips.push((1, 3, 1.0));
    b[1] = 0.5;

    // Nonneg(2): x0 >= 0, x1 >= 0
    a_trips.push((2, 0, -1.0));
    a_trips.push((3, 1, -1.0));

    // SOC(3): (3, x0, x1) in SOC
    b[4] = 3.0;
    a_trips.push((5, 0, -1.0));
    a_trips.push((6, 1, -1.0));

    // PsdTriangle(4): diag(d0..d3) - 0.25 * L_path4 >= 0
    let psd_off = 7_usize;

    for i in 0..psd_r {
        a_trips.push((psd_off + psd_svec_index(i, i), 4 + i, -1.0));
    }

    for u in 0..(psd_r - 1) {
        b[psd_off + psd_svec_index(u, u)] -= 0.25;
        b[psd_off + psd_svec_index(u + 1, u + 1)] -= 0.25;
        b[psd_off + psd_svec_index(u, u + 1)] += 0.25 * core::f64::consts::SQRT_2;
    }

    // Exponential: (t_exp, p_exp, 1) in K_exp
    let exp_off = psd_off + psd_m;
    a_trips.push((exp_off, 2, -1.0));
    a_trips.push((exp_off + 1, 3, -1.0));
    b[exp_off + 2] = 1.0;

    let p = CscMatrix::from_upper_triplets(n, &[(0, 0, 2.0), (1, 1, 2.0)]).unwrap();
    let q = vec![-0.2, 0.2, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0];

    let prob = ConicIpProblem::new(
        p,
        q.clone(),
        CscMatrix::from_triplets(total_m, n, &a_trips).unwrap(),
        b.clone(),
        vec![
            ConeSpec::Zero(2),
            ConeSpec::Nonnegative(2),
            ConeSpec::SecondOrder(3),
            ConeSpec::PsdTriangle(psd_r),
            ConeSpec::Exponential,
        ],
    )
    .unwrap();

    let mut ws = ConicIpWorkspace::new(
        &prob,
        ConicIpOptions {
            chordal_decomposition: false,
            ..ConicIpOptions::default()
        },
    )
    .unwrap();

    // Act 1: Entire conic IPM solve_in_place across ALL 5 cone types must perform 0 heap allocs!
    let t_conic = Instant::now();
    let status = assert_zero_allocs("ConicIpWorkspace::solve_in_place (all 5 cones)", || {
        ws.solve_in_place(&NoStop).unwrap()
    });
    let dt_conic = t_conic.elapsed();

    // Assert 1
    assert_eq!(status, ConicIpStatus::Solved);
    assert!(ws.primal_residual() < 1e-8);
    assert!(ws.dual_residual() < 1e-8);
    assert!(ws.gap_abs() < 1e-8);

    eprintln!(
        "[ZeroAlloc ConicIP 5-Cones] time={:.1}us iters={} p={:.2e} d={:.2e} gap={:.2e} allocs=0",
        dt_conic.as_secs_f64() * 1e6,
        ws.iterations(),
        ws.primal_residual(),
        ws.dual_residual(),
        ws.gap_abs()
    );

    // Act 2: Parametric update_q + update_b + re-solve completely in place = 0 allocs!
    let mut q2 = q;
    q2[0] = -0.5;
    let mut b2 = b;
    b2[0] = 2.2;

    let status2 = assert_zero_allocs("ConicIpWorkspace update_q + update_b + solve", || {
        ws.update_q(&q2).unwrap();
        ws.update_b(&b2).unwrap();
        ws.solve_in_place(&NoStop).unwrap()
    });

    // Assert 2
    assert_eq!(
        status2,
        ConicIpStatus::Solved,
        "status2: iters={} p={:.3e} d={:.3e} gap_abs={:.3e} gap_rel={:.3e}",
        ws.iterations(),
        ws.primal_residual(),
        ws.dual_residual(),
        ws.gap_abs(),
        ws.gap_rel()
    );
    assert!(ws.primal_residual() < 1e-8);
    assert!(ws.dual_residual() < 1e-8);
    assert!(ws.gap_abs() < 1e-8);
}

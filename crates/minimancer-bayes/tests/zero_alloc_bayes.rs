//! Counting-allocator verification guaranteeing `alloc_count == 0` in warm
//! $O(N^2)$ `IncrementalCholesky` append/remove/solve and `IncrementalGp` / `IncrementalGek`
//! prediction & incremental observation updates!

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_interpolation::GpKernel;
use broomstick_stats::acquisition::ActiveLearningCriterion;
use broomstick_stats::qmc::OwenSobol;
use minimancer_bayes::{
    AcquisitionKind, AcquisitionOptOptions, AcquisitionWorkspace, HighSigmaScreenWorkspace,
    IncrementalCholesky, IncrementalGek, IncrementalGp, NystromGp, NystromGpOptions,
    NystromPcgWorkspace, NystromSketchKind, NystromSolveMode, SurrogateModel, SurrogateWorkspace,
    maximize_acquisition_with_workspace, screen_gp_pool_with_workspace,
};
use minimancer_core::Bounds;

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

#[test]
fn incremental_cholesky_and_surrogate_hot_loops_perform_zero_heap_allocations() {
    let mut chol = IncrementalCholesky::with_capacity(32);

    for i in 0..16 {
        let mut cross = vec![0.0_f64; i];

        for (j, slot) in cross.iter_mut().enumerate() {
            *slot = (-0.2 * ((i - j) as f64).powi(2)).exp();
        }

        chol.append_row(&cross, 1.01).unwrap();
    }

    let cross_new = [0.1_f64; 16];
    let rhs = [1.0_f64; 17];
    let mut tmp = [0.0_f64; 17];
    let mut sol = [0.0_f64; 17];

    assert_zero_allocs("IncrementalCholesky append + solve + remove", || {
        chol.append_row(&cross_new, 1.05).unwrap();
        chol.solve_spd(&rhs, &mut tmp, &mut sol).unwrap();
        chol.remove_row(5).unwrap();
    });

    // Zero-allocation IncrementalGp predict + append_observation + rollback!
    let pts: Vec<Vec<f64>> = (0..12)
        .map(|i| vec![(i as f64) / 12.0, ((i * 7 % 11) as f64) / 11.0])
        .collect();
    let pt_refs: Vec<&[f64]> = pts.iter().map(Vec::as_slice).collect();
    let vals: Vec<f64> = pts.iter().map(|p| p[0] * p[0] + p[1]).collect();
    let kernel = GpKernel::Matern52 {
        length_scale: 0.4,
        variance: 1.0,
    };

    let mut gp = IncrementalGp::fit(&pt_refs, &vals, kernel.clone(), 1e-4, 32).unwrap();
    let mut ws = SurrogateWorkspace::with_capacity(64, 2);
    let q = [0.35, 0.65];

    let pred = assert_zero_allocs("IncrementalGp predict + append + rollback", || {
        let p0 = gp.predict_with_workspace(&q, &mut ws).unwrap();
        gp.append_observation(&q, p0.mean, &mut ws).unwrap();
        let p1 = gp.predict_with_workspace(&[0.5, 0.5], &mut ws).unwrap();
        gp.rollback(12, &mut ws).unwrap();
        p1
    });

    assert!(pred.mean.is_finite() && pred.variance >= 0.0);

    // Zero-allocation IncrementalGek prediction!
    let grads: Vec<Vec<f64>> = pts.iter().map(|p| vec![2.0 * p[0], 1.0]).collect();
    let grad_refs: Vec<&[f64]> = grads.iter().map(Vec::as_slice).collect();
    let gek = IncrementalGek::fit(&pt_refs, &vals, &grad_refs, kernel, 1e-5, 1e-4, 24).unwrap();

    let gek_pred = assert_zero_allocs("IncrementalGek::predict_with_workspace", || {
        gek.predict_with_workspace(&q, &mut ws).unwrap()
    });

    assert!(gek_pred.mean.is_finite() && gek_pred.variance >= 0.0);

    // Zero-allocation GP & GEK predict_with_gradient_with_workspace!
    let gp_grad_pred = assert_zero_allocs(
        "IncrementalGp::predict_with_gradient_with_workspace",
        || {
            gp.predict_with_gradient_with_workspace(&q, &mut ws)
                .unwrap()
        },
    );
    assert!(gp_grad_pred.mean.is_finite() && ws.mean_grad(2)[0].is_finite());

    let gek_grad_pred = assert_zero_allocs(
        "IncrementalGek::predict_with_gradient_with_workspace",
        || {
            gek.predict_with_gradient_with_workspace(&q, &mut ws)
                .unwrap()
        },
    );
    assert!(gek_grad_pred.mean.is_finite() && ws.std_dev_grad(2)[1].is_finite());

    // Zero-allocation multi-start L-BFGS-B acquisition maximization!
    let surr = SurrogateModel::Gp(gp);
    let bounds = Bounds::new(vec![0.0, 0.0], vec![1.0, 1.0]).unwrap();
    let mut acq_ws = AcquisitionWorkspace::with_capacity(2, 64, 0, 6).unwrap();
    let mut acq_qmc = OwenSobol::new(2, 42).unwrap();
    let acq_opts = AcquisitionOptOptions {
        num_screen_samples: 128,
        num_restarts: 4,
        lbfgs_max_iters: 25,
    };

    let best_acq = assert_zero_allocs(
        "maximize_acquisition_with_workspace (LogEI + L-BFGS-B)",
        || {
            maximize_acquisition_with_workspace(
                &surr,
                &[],
                Some(0.25),
                AcquisitionKind::default(),
                &bounds,
                &[],
                acq_opts,
                42,
                Some(&mut acq_qmc),
                &mut acq_ws,
            )
            .unwrap()
        },
    );
    assert!(best_acq.is_finite() && acq_ws.best_x().len() == 2);

    // Zero-allocation high-sigma streaming surrogate screening (100,000 Gaussian samples)!
    let mut screen_ws = HighSigmaScreenWorkspace::with_capacity(64, 2, 64, 8);
    let mut qmc = OwenSobol::new(2, 99).unwrap();

    let summary = assert_zero_allocs("high_sigma 100k streaming GP screen", || {
        screen_gp_pool_with_workspace(
            &surr,
            2,
            100_000,
            0.0,
            2.0,
            ActiveLearningCriterion::EchardU,
            99,
            Some(&mut qmc),
            &mut screen_ws,
        )
        .unwrap()
    });

    assert_eq!(summary.screened, 100_000);

    // Zero-allocation Nyström PCG solve + fused apply_trans posterior prediction!
    let nystrom = NystromGp::fit(
        &pt_refs,
        &vals,
        GpKernel::Matern52 {
            length_scale: 0.4,
            variance: 1.0,
        },
        1e-3,
        NystromGpOptions {
            initial_rank: 8,
            max_rank: 8,
            adaptive_rank_doubling: false,
            sketch_kind: NystromSketchKind::Randomized,
            solve_mode: NystromSolveMode::Pcg,
            ..NystromGpOptions::default()
        },
    )
    .unwrap();

    let mut nys_ws =
        NystromPcgWorkspace::with_capacity_and_dim(nystrom.len(), nystrom.rank(), nystrom.dim());
    let mut sol_alpha = vec![0.0_f64; nystrom.len()];

    let (pcg_iters, rel_res, nys_pred, nys_grad_pred) = assert_zero_allocs(
        "NystromGp PCG solve + fused predict + analytic grad",
        || {
            let (it, rr) = nystrom
                .solve_pcg_with_workspace(&vals, &mut sol_alpha, 1e-6, 40, &mut nys_ws)
                .unwrap();
            let pred = nystrom.predict_with_workspace(&q, &mut nys_ws).unwrap();
            let gpred = nystrom
                .predict_with_gradient_with_workspace(&q, &mut nys_ws)
                .unwrap();
            (it, rr, pred, gpred)
        },
    );

    assert!(pcg_iters <= 40 && rel_res <= 1e-5 && nys_pred.mean.is_finite());
    assert!(nys_grad_pred.mean.is_finite() && nys_ws.mean_grad(2)[0].is_finite());

    // Zero-allocation SurrogateModel::Nystrom value + gradient prediction!
    let nys_surr = SurrogateModel::Nystrom(Box::new(nystrom));
    let mut nys_surr_ws = SurrogateWorkspace::with_capacity(64, 2);
    // Warm up u_proj once before counting allocations.
    let _ = nys_surr
        .predict_with_gradient_with_workspace(&q, &mut nys_surr_ws)
        .unwrap();

    let surr_gpred = assert_zero_allocs("SurrogateModel::Nystrom predict_with_gradient", || {
        nys_surr
            .predict_with_gradient_with_workspace(&q, &mut nys_surr_ws)
            .unwrap()
    });

    assert!(surr_gpred.mean.is_finite() && nys_surr_ws.variance_grad(2)[0].is_finite());
}

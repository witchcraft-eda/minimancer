//! Counting-allocator verification guaranteeing `alloc_count == 0` in warm
//! contiguous SoA evolutionary loops for `SepCmaEs` and `LmCmaEs`!

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use minimancer_core::{DesignSpace, EvalBudget, FnBatchObjective, NoStop, VariableSpec};
use minimancer_global::{LmCmaEs, LmCmaEsOptions, SepCmaEs, SepCmaEsOptions};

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
fn sep_cmaes_and_lm_cmaes_soa_loops_perform_zero_warm_heap_allocations() {
    // Arrange
    let d = 256;
    let space = DesignSpace::new(vec![VariableSpec::continuous(-5.0, 5.0); d]).unwrap();

    let sphere_soa = FnBatchObjective::new(d, move |coords_soa, batch_size, out| {
        out.fill(0.0);

        for j in 0..d {
            let row = &coords_soa[j * batch_size..(j + 1) * batch_size];
            let shift = 0.25 * (((j % 5) as f64) - 2.0);

            for (slot, &x) in out.iter_mut().zip(row.iter()) {
                let diff = x - shift;
                *slot += diff * diff;
            }
        }

        Ok(())
    });

    let mut sep = SepCmaEs::new(
        space.clone(),
        SepCmaEsOptions {
            population_size: 24,
            initial_sigma: 0.3,
            seed: 7,
            ..SepCmaEsOptions::default()
        },
    )
    .unwrap();

    // Warm up 1 generation so all buffers are hot.
    let _ = sep
        .optimize_batch_soa(&sphere_soa, EvalBudget::max_iterations(1), &NoStop)
        .unwrap();

    // Act & Assert: 20 warm generations with strictly 0 heap allocations!
    let sep_best = assert_zero_allocs("SepCmaEs::optimize_batch_soa (d=256, 20 gens)", || {
        sep.optimize_batch_soa(&sphere_soa, EvalBudget::max_iterations(21), &NoStop)
            .unwrap()
    });
    assert!(sep_best.is_finite());

    let mut lm = LmCmaEs::new(
        space,
        LmCmaEsOptions {
            population_size: 24,
            memory: 10,
            initial_sigma: 0.3,
            seed: 11,
            ..LmCmaEsOptions::default()
        },
    )
    .unwrap();

    let _ = lm
        .optimize_batch_soa(&sphere_soa, EvalBudget::max_iterations(1), &NoStop)
        .unwrap();

    let lm_best = assert_zero_allocs("LmCmaEs::optimize_batch_soa (d=256, 20 gens)", || {
        lm.optimize_batch_soa(&sphere_soa, EvalBudget::max_iterations(21), &NoStop)
            .unwrap()
    });
    assert!(lm_best.is_finite());
}

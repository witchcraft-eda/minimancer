#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use minimancer::{
    CertifiedGlobalMinimizer, CertifiedGlobalOptions, EvalBudget, Interval, MultiTaylorModel,
    NoStop,
};

fn read_clamped_f64(data: &[u8], off: &mut usize) -> f64 {
    if *off + 8 > data.len() {
        return 0.0;
    }

    let mut arr = [0u8; 8];
    arr.copy_from_slice(&data[*off..*off + 8]);
    *off += 8;
    let v = f64::from_le_bytes(arr);

    if v.is_finite() {
        v.clamp(-10.0, 10.0)
    } else {
        0.0
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 48 {
        return;
    }

    let mut off = 0_usize;
    let a0 = read_clamped_f64(data, &mut off);
    let b0 = read_clamped_f64(data, &mut off);
    let a1 = read_clamped_f64(data, &mut off);
    let b1 = read_clamped_f64(data, &mut off);
    let c0 = read_clamped_f64(data, &mut off);
    let c1 = read_clamped_f64(data, &mut off);

    let (lo0, hi0) = if a0 <= b0 { (a0, b0) } else { (b0, a0) };
    let (lo1, hi1) = if a1 <= b1 { (a1, b1) } else { (b1, a1) };

    let Ok(iv0) = Interval::from_bounds(lo0, hi0) else {
        return;
    };
    let Ok(iv1) = Interval::from_bounds(lo1, hi1) else {
        return;
    };

    let solver = CertifiedGlobalMinimizer::new(
        CertifiedGlobalOptions::default()
            .with_tolerances(1e-3, 1e-3)
            .with_max_boxes(128),
    );

    if let Ok(opt) = solver.minimize(
        [iv0, iv1],
        EvalBudget::default(),
        &NoStop,
        |x: &[MultiTaylorModel<f64, 2, 2>; 2]| {
            let t0 = &x[0] - &MultiTaylorModel::constant(c0)?;
            let t1 = &x[1] - &MultiTaylorModel::constant(c1)?;
            Ok(&t0.square() + &t1.square())
        },
    ) {
        // Soundness invariant: witness point value must never violate the certified lower bound!
        let w = opt.witness_point;
        let f_w = (w[0] - c0).powi(2) + (w[1] - c1).powi(2);

        if f_w.is_finite() {
            assert!(opt.lower_bound() <= f_w + 1e-9);
            assert!(opt.lower_bound() <= opt.upper_bound() + 1e-12);
        }
    }
});

#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use minimancer::{DesignSpace, VariableSpec};

fn read_f64(data: &[u8], off: &mut usize) -> f64 {
    if *off + 8 > data.len() {
        return 0.0;
    }

    let mut arr = [0u8; 8];
    arr.copy_from_slice(&data[*off..*off + 8]);
    *off += 8;
    f64::from_le_bytes(arr)
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }

    let n_vars = ((data[0] as usize) % 8).max(1);
    let mut off = 1_usize;
    let mut specs = Vec::with_capacity(n_vars);

    for i in 0..n_vars {
        let kind = data.get(off).copied().unwrap_or(0) % 5;
        off += 1;

        let lo = read_f64(data, &mut off);
        let hi = read_f64(data, &mut off);
        let name = format!("v{i}");

        let spec = match kind {
            0 => VariableSpec::continuous(name, lo, hi),
            1 => VariableSpec::log_scale(name, lo.abs().max(1e-6), hi.abs().max(1e-6)),
            2 => VariableSpec::grid(name, lo, hi, read_f64(data, &mut off).abs()),
            3 => VariableSpec::integer(name, (lo as i64).clamp(-50, 50), (hi as i64).clamp(-50, 50)),
            _ => VariableSpec::categorical(name, ((data.get(off).copied().unwrap_or(2) as usize) % 6).max(1)),
        };

        specs.push(spec);
    }

    let Ok(space) = DesignSpace::new(specs) else {
        return;
    };

    let mut unit = Vec::with_capacity(space.dim());

    for _ in 0..space.dim() {
        unit.push(read_f64(data, &mut off));
    }

    if let Ok(phys) = space.decode(&unit) {
        assert_eq!(phys.len(), space.dim());
        assert!(phys.iter().all(|v| v.is_finite()));

        if let Ok(re_unit) = space.encode(&phys) {
            assert_eq!(re_unit.len(), space.dim());
            assert!(re_unit.iter().all(|v| v.is_finite()));
        }
    }
});

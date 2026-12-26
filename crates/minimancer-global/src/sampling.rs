//! Initial population design-of-experiments samplers (`OwenSobol`, `Sobol`, `LHS`, `Uniform`).

use alloc::vec;
use alloc::vec::Vec;

use broomstick_stats::OwenSobol;
use broomstick_stats::qmc::{Sobol, lhs_into};
use minimancer_core::{CounterRng, Error, Result};

/// Strategy for generating initial normalized `[0, 1]^d` populations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum InitSampling {
    /// Randomized Owen-scrambled Sobol low-discrepancy net (default for `dim <= 1024`).
    #[default]
    OwenSobol,
    /// Gray-code scrambled Sobol low-discrepancy sequence (`dim <= 1024`).
    Sobol,
    /// Stratified Latin Hypercube Sampling (`lhs_into`).
    LatinHypercube,
    /// Stateless counter-based uniform pseudorandom sampling.
    Uniform,
}

/// Generate `count` deterministic points in `[0, 1]^dim` using `strategy`.
///
/// Automatically falls back to [`InitSampling::LatinHypercube`] if a Sobol
/// sequence is requested for `dim > 1024`.
///
/// # Errors
///
/// Rejects `dim == 0`.
pub fn generate_unit_samples(
    strategy: InitSampling,
    count: usize,
    dim: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>> {
    if dim == 0 {
        return Err(Error::InvalidParameter("sampling dimension must be >= 1"));
    }

    if count == 0 {
        return Ok(Vec::new());
    }

    let effective =
        if dim > 1024 && matches!(strategy, InitSampling::OwenSobol | InitSampling::Sobol) {
            InitSampling::LatinHypercube
        } else {
            strategy
        };

    match effective {
        InitSampling::OwenSobol => {
            let mut seq = OwenSobol::new(dim, seed)
                .map_err(|_| Error::InvalidParameter("failed to construct OwenSobol sequence"))?;
            let mut out = Vec::with_capacity(count);
            let mut buf = vec![0.0_f64; dim];

            for _ in 0..count {
                seq.next_into(&mut buf)
                    .map_err(|_| Error::InvalidParameter("OwenSobol sample generation failed"))?;
                out.push(buf.clone());
            }

            Ok(out)
        }
        InitSampling::Sobol => {
            let mut seq = Sobol::with_scramble(dim, seed)
                .map_err(|_| Error::InvalidParameter("failed to construct Sobol sequence"))?;
            seq.seek(1);
            let mut out = Vec::with_capacity(count);
            let mut buf = vec![0.0_f64; dim];

            for _ in 0..count {
                seq.next_into(&mut buf)
                    .map_err(|_| Error::InvalidParameter("Sobol sample generation failed"))?;
                out.push(buf.clone());
            }

            Ok(out)
        }
        InitSampling::LatinHypercube => {
            let mut perm = vec![0usize; count];
            let mut flat = vec![0.0_f64; count * dim];

            lhs_into(count, dim, seed, false, &mut perm, &mut flat)
                .map_err(|_| Error::InvalidParameter("Latin Hypercube generation failed"))?;

            let mut out = Vec::with_capacity(count);

            for i in 0..count {
                out.push(flat[i * dim..(i + 1) * dim].to_vec());
            }

            Ok(out)
        }
        InitSampling::Uniform => {
            let mut rng = CounterRng::new(seed);
            let mut out = Vec::with_capacity(count);

            for _ in 0..count {
                let mut pt = vec![0.0_f64; dim];

                for slot in &mut pt {
                    *slot = rng.next_f64();
                }

                out.push(pt);
            }

            Ok(out)
        }
    }
}

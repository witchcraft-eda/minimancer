//! Deterministic, topology-independent counter-based pseudorandom generator.

use broomstick_core::special::normal_inv_cdf;
use broomstick_stats::qmc::counter_uniform;

/// Deterministic, counter-based PRNG built on a stateless 64-bit mixing bijection.
///
/// Because every sample is a pure function of `(seed, stream, counter)`, parallel
/// workers using independent stream or sample counters produce bit-identical
/// results regardless of thread count or execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CounterRng {
    seed: u64,
    stream: u64,
    counter: u64,
}

impl CounterRng {
    /// Construct a new generator at `counter = 0` on `stream = 0`.
    #[inline]
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            seed,
            stream: 0,
            counter: 0,
        }
    }

    /// Construct a generator pinned to an explicit stream identifier.
    #[inline]
    #[must_use]
    pub const fn with_stream(seed: u64, stream: u64) -> Self {
        Self {
            seed,
            stream,
            counter: 0,
        }
    }

    /// Return the base seed.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Return the stream identifier.
    #[inline]
    #[must_use]
    pub const fn stream(&self) -> u64 {
        self.stream
    }

    /// Return the current monotonic counter.
    #[inline]
    #[must_use]
    pub const fn counter(&self) -> u64 {
        self.counter
    }

    /// Seek directly to `counter` in $O(1)$ time.
    #[inline]
    pub fn seek(&mut self, counter: u64) {
        self.counter = counter;
    }

    /// Derive a domain-separated child generator for an independent sub-task
    /// (for example, a worker lane or restart index).
    #[inline]
    #[must_use]
    pub const fn fork(&self, sub_stream: u64) -> Self {
        let mixed = mix64(
            self.seed
                ^ self.stream.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ sub_stream.wrapping_mul(0xBF58_476D_1CE4_E5B9),
        );

        Self {
            seed: mixed,
            stream: sub_stream,
            counter: 0,
        }
    }

    /// Statelessly evaluate an open-interval uniform in `(0, 1)` for a given
    /// `(sample_idx, dim_idx)` pair using `broomstick_stats::qmc::counter_uniform`.
    #[inline]
    #[must_use]
    pub fn uniform_at(&self, sample_idx: u64, dim_idx: u64) -> f64 {
        let stream_seed = self
            .seed
            .wrapping_add(self.stream.wrapping_mul(0xD1B5_4A32_D192_ED03));

        counter_uniform(stream_seed, sample_idx, dim_idx)
    }

    /// Draw the next 64-bit pseudorandom word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let c = self.counter;
        self.counter = self.counter.wrapping_add(1);

        mix64(
            self.seed
                .wrapping_add(c.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_add(self.stream.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                ^ 0x94D0_49BB_1331_11EB,
        )
    }

    /// Draw the next uniform `f64` strictly inside `(0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let c = self.counter;
        self.counter = self.counter.wrapping_add(1);

        counter_uniform(self.seed, c, self.stream)
    }

    /// Draw a uniform `f64` in `[low, high]`.
    #[inline]
    pub fn next_range(&mut self, low: f64, high: f64) -> f64 {
        low + self.next_f64() * (high - low)
    }

    /// Draw a standard normal $\mathcal{N}(0, 1)$ variate via exact inverse-CDF
    /// transformation of a counter-based uniform variate.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        let u = self.next_f64().clamp(1e-15, 1.0 - 1e-15);
        normal_inv_cdf(u)
    }

    /// Draw a standard Cauchy variate (`tan(pi * (u - 0.5))`), used by `SHADE`
    /// and `L-SHADE` scale-factor sampling.
    #[inline]
    pub fn next_cauchy(&mut self) -> f64 {
        #[cfg(not(feature = "std"))]
        use broomstick_core::Elementary as _;

        let u = self.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let angle = core::f64::consts::PI * (u - 0.5);
        angle.sin() / angle.cos()
    }

    /// Draw an unbiased uniform index in `0..bound` (returns `0` when `bound <= 1`).
    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }

        let bound_u64 = bound as u64;
        let threshold = bound_u64.wrapping_neg() % bound_u64;

        loop {
            let r = self.next_u64();

            if r >= threshold {
                return (r % bound_u64) as usize;
            }
        }
    }

    /// Perform an in-place Fisher–Yates shuffle using this generator.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }

        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

#[inline]
const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

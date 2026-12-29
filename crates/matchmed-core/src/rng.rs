//! Deterministic, zero-dependency pseudorandom number generators.
//!
//! Implements `SplitMix64` for seed expansion and `Xoshiro256PlusPlus`
//! (Blackman & Vigna, 2021) for high-quality statistical simulation with
//! thread-count-invariant per-replication substreams.

use crate::error::{MatchmedError, Result};

/// Golden-ratio odd increment constant used for Weyl-sequence substream seeding.
const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// 64-bit SplitMix64 generator used to expand 64-bit seeds into full 256-bit states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a new `SplitMix64` generator from an arbitrary 64-bit seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generate the next 64-bit pseudorandom integer.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN_GAMMA);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// `xoshiro256++` 256-bit pseudorandom number generator (Blackman & Vigna, 2021).
///
/// Period is $2^{256} - 1$ with 53-bit uniform `f64` generation, unbiased bounded
/// integer generation, Box-Muller standard normals, and standard Gumbel variates.
#[derive(Debug, Clone)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Initialize from a 64-bit seed using [`SplitMix64`].
    #[must_use]
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        // Guarantee non-zero 256-bit state.
        if s == [0, 0, 0, 0] {
            s[0] = GOLDEN_GAMMA;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Deterministically derive an independent substream for a Monte Carlo replication index.
    ///
    /// Identical `(base_seed, replication_index)` pairs always yield bit-for-bit identical
    /// streams regardless of thread count or scheduling order.
    #[must_use]
    pub fn from_replication(base_seed: u64, replication_index: u64) -> Self {
        let mixed = base_seed ^ replication_index.wrapping_mul(GOLDEN_GAMMA);
        let mut sm = SplitMix64::new(mixed);
        // Extra mix step prevents correlation across adjacent indices.
        let refined_seed = sm.next_u64() ^ replication_index.rotate_left(31);
        Self::seed_from_u64(refined_seed)
    }

    /// Return the next 64-bit pseudorandom integer.
    #[inline]
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Return a uniform `f64` in `[0.0, 1.0)` with full 53-bit significand precision.
    #[inline]
    #[must_use]
    pub fn next_f64_unit(&mut self) -> f64 {
        // Use the top 53 bits divided by 2^53.
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Return a uniform `f64` strictly inside `(0.0, 1.0)` (safe for logarithms).
    #[inline]
    #[must_use]
    pub fn next_f64_open01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (((self.next_u64() >> 11) as f64) + 0.5) * SCALE
    }

    /// Return an unbiased uniform integer in `0..bound` using Lemire's rejection method.
    ///
    /// Returns [`MatchmedError::InvalidParameter`] if `bound == 0`.
    pub fn next_usize_bounded(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(MatchmedError::InvalidParameter {
                name: "bound",
                message: "upper bound must be >= 1".to_string(),
            });
        }
        let n = bound as u64;
        let threshold = n.wrapping_neg() % n;
        loop {
            let x = self.next_u64();
            let m = u128::from(x) * u128::from(n);
            let low = m as u64;
            if low >= threshold {
                return Ok((m >> 64) as usize);
            }
        }
    }

    /// Draw a standard normal variate $\mathcal{N}(0, 1)$ via the Box-Muller transform.
    #[inline]
    #[must_use]
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_unit();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        let (sin_t, cos_t) = theta.sin_cos();
        self.spare_normal = Some(radius * sin_t);
        radius * cos_t
    }

    /// Draw a standard Gumbel(0, 1) variate $-\ln(-\ln(U))$ for random-utility logit models.
    #[must_use]
    pub fn standard_gumbel(&mut self) -> f64 {
        let u = self.next_f64_open01();
        -(-u.ln()).ln()
    }

    /// Perform an unbiased in-place Fisher-Yates shuffle on `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let len = slice.len();
        if len <= 1 {
            return;
        }
        for i in (1..len).rev() {
            // `i + 1 >= 2`, so bounded sampling always succeeds.
            if let Ok(j) = self.next_usize_bounded(i + 1) {
                slice.swap(i, j);
            }
        }
    }

    /// Draw a normal variate $\mathcal{N}(\mu, \sigma^2)$ with `std_dev >= 0`.
    pub fn normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        if !mean.is_finite() || !std_dev.is_finite() || std_dev < 0.0 {
            return Err(MatchmedError::InvalidParameter {
                name: "normal_params",
                message: "mean must be finite and std_dev >= 0".to_string(),
            });
        }
        Ok(mean + std_dev * self.standard_normal())
    }

    /// Draw a correlated bivariate standard normal pair $(Z_1, Z_2)$ with correlation `rho` in `[-1, 1]`.
    pub fn bivariate_standard_normal(&mut self, rho: f64) -> Result<(f64, f64)> {
        if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
            return Err(MatchmedError::InvalidParameter {
                name: "rho",
                message: format!("correlation rho must lie in [-1, 1], got {rho}"),
            });
        }
        let z1 = self.standard_normal();
        let z2 = self.standard_normal();
        let y2 = rho * z1 + (1.0 - rho * rho).max(0.0).sqrt() * z2;
        Ok((z1, y2))
    }

    /// Draw an Exponential($\lambda$) variate with rate `rate > 0`.
    pub fn exponential(&mut self, rate: f64) -> Result<f64> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(MatchmedError::InvalidParameter {
                name: "rate",
                message: "exponential rate must be finite and > 0".to_string(),
            });
        }
        Ok(-self.next_f64_open01().ln() / rate)
    }

    /// Draw a Gamma(`shape`, `scale`) variate via Marsaglia & Tsang (2000).
    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(MatchmedError::InvalidParameter {
                name: "shape",
                message: "gamma shape must be finite and > 0".to_string(),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(MatchmedError::InvalidParameter {
                name: "scale",
                message: "gamma scale must be finite and > 0".to_string(),
            });
        }
        if shape < 1.0 {
            let g = self.gamma(shape + 1.0, 1.0)?;
            let u = self.next_f64_open01();
            return Ok(scale * g * u.powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(scale * d * v);
            }
        }
    }

    /// Draw a Beta(`alpha`, `beta`) variate from two independent Gamma draws.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.gamma(alpha, 1.0)?;
        let y = self.gamma(beta, 1.0)?;
        let sum = x + y;
        if sum <= 0.0 {
            Ok(0.5)
        } else {
            Ok((x / sum).clamp(0.0, 1.0))
        }
    }

    /// Draw a Dirichlet(`alphas`) probability vector summing to 1.
    pub fn dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(MatchmedError::InvalidParameter {
                name: "alphas",
                message: "dirichlet parameter vector must be non-empty".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0_f64;
        for &a in alphas {
            let g = self.gamma(a, 1.0)?;
            draws.push(g);
            sum += g;
        }
        if sum <= 0.0 {
            let uniform = 1.0 / (alphas.len() as f64);
            draws.fill(uniform);
        } else {
            for val in &mut draws {
                *val /= sum;
            }
        }
        Ok(draws)
    }

    /// Draw a Student-$t$ variate with `df > 0` degrees of freedom.
    pub fn student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(MatchmedError::InvalidParameter {
                name: "df",
                message: "Student-t degrees of freedom must be finite and > 0".to_string(),
            });
        }
        let z = self.standard_normal();
        let shape = 0.5 * df;
        let chi2 = self.gamma(shape, 2.0)?;
        if chi2 > 0.0 {
            Ok(z / (chi2 / df).sqrt())
        } else {
            // Avoid 0/0 or Inf when shape << 1 underflows Gamma(shape, 2) to 0.0.
            let g = self.gamma(shape + 1.0, 2.0)?;
            let u = self.next_f64_open01();
            let log_denom = 0.5 * ((g / df).ln() + u.ln() / shape);
            Ok(z * (-log_denom).exp())
        }
    }
}

/// `xoshiro256**` 256-bit pseudorandom number generator (Blackman & Vigna, 2021).
///
/// Full-period ($2^{256} - 1$) scrambled linear generator passing BigCrush and PractRand,
/// equipped with Box-Muller Normal and Marsaglia-Tsang Gamma/Beta/Dirichlet/Student-$t$ samplers.
#[derive(Debug, Clone)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Initialize from a 64-bit seed via [`SplitMix64`].
    #[must_use]
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = GOLDEN_GAMMA;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Deterministically derive an independent substream for a Monte Carlo replication index.
    #[must_use]
    pub fn from_replication(base_seed: u64, replication_index: u64) -> Self {
        let mixed = base_seed ^ replication_index.wrapping_mul(GOLDEN_GAMMA);
        let mut sm = SplitMix64::new(mixed);
        let refined = sm.next_u64() ^ replication_index.rotate_left(31);
        Self::seed_from_u64(refined)
    }

    /// Return the next 64-bit pseudorandom integer.
    #[inline]
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Return a uniform `f64` in `[0.0, 1.0)` with 53-bit significand precision.
    #[inline]
    #[must_use]
    pub fn next_f64_unit(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Return a uniform `f64` strictly inside `(0.0, 1.0)`.
    #[inline]
    #[must_use]
    pub fn next_f64_open01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (((self.next_u64() >> 11) as f64) + 0.5) * SCALE
    }

    /// Unbiased bounded integer in `0..bound` via Lemire's rejection method.
    pub fn next_usize_bounded(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(MatchmedError::InvalidParameter {
                name: "bound",
                message: "upper bound must be >= 1".to_string(),
            });
        }
        let n = bound as u64;
        let threshold = n.wrapping_neg() % n;
        loop {
            let x = self.next_u64();
            let m = u128::from(x) * u128::from(n);
            let low = m as u64;
            if low >= threshold {
                return Ok((m >> 64) as usize);
            }
        }
    }

    /// Standard normal variate $\mathcal{N}(0, 1)$ via Box-Muller transform.
    #[inline]
    #[must_use]
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_unit();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        let (sin_t, cos_t) = theta.sin_cos();
        self.spare_normal = Some(radius * sin_t);
        radius * cos_t
    }

    /// Standard Gumbel(0, 1) variate.
    #[must_use]
    pub fn standard_gumbel(&mut self) -> f64 {
        let u = self.next_f64_open01();
        -(-u.ln()).ln()
    }

    /// Perform an unbiased in-place Fisher-Yates shuffle on `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let len = slice.len();
        if len <= 1 {
            return;
        }
        for i in (1..len).rev() {
            if let Ok(j) = self.next_usize_bounded(i + 1) {
                slice.swap(i, j);
            }
        }
    }

    /// Draw a normal variate $\mathcal{N}(\mu, \sigma^2)$ with `std_dev >= 0`.
    pub fn normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        if !mean.is_finite() || !std_dev.is_finite() || std_dev < 0.0 {
            return Err(MatchmedError::InvalidParameter {
                name: "normal_params",
                message: "mean must be finite and std_dev >= 0".to_string(),
            });
        }
        Ok(mean + std_dev * self.standard_normal())
    }

    /// Draw a correlated bivariate standard normal pair $(Z_1, Z_2)$ with correlation `rho` in `[-1, 1]`.
    pub fn bivariate_standard_normal(&mut self, rho: f64) -> Result<(f64, f64)> {
        if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
            return Err(MatchmedError::InvalidParameter {
                name: "rho",
                message: format!("correlation rho must lie in [-1, 1], got {rho}"),
            });
        }
        let z1 = self.standard_normal();
        let z2 = self.standard_normal();
        let y2 = rho * z1 + (1.0 - rho * rho).max(0.0).sqrt() * z2;
        Ok((z1, y2))
    }

    /// Draw an Exponential($\lambda$) variate with rate `rate > 0`.
    pub fn exponential(&mut self, rate: f64) -> Result<f64> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(MatchmedError::InvalidParameter {
                name: "rate",
                message: "exponential rate must be finite and > 0".to_string(),
            });
        }
        Ok(-self.next_f64_open01().ln() / rate)
    }

    /// Gamma(`shape`, `scale`) variate via Marsaglia & Tsang (2000).
    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(MatchmedError::InvalidParameter {
                name: "shape",
                message: "gamma shape must be finite and > 0".to_string(),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(MatchmedError::InvalidParameter {
                name: "scale",
                message: "gamma scale must be finite and > 0".to_string(),
            });
        }
        if shape < 1.0 {
            let g = self.gamma(shape + 1.0, 1.0)?;
            let u = self.next_f64_open01();
            return Ok(scale * g * u.powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(scale * d * v);
            }
        }
    }

    /// Beta(`alpha`, `beta`) variate.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.gamma(alpha, 1.0)?;
        let y = self.gamma(beta, 1.0)?;
        let sum = x + y;
        Ok(if sum <= 0.0 {
            0.5
        } else {
            (x / sum).clamp(0.0, 1.0)
        })
    }

    /// Dirichlet(`alphas`) probability vector.
    pub fn dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(MatchmedError::InvalidParameter {
                name: "alphas",
                message: "dirichlet parameter vector must be non-empty".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0_f64;
        for &a in alphas {
            let g = self.gamma(a, 1.0)?;
            draws.push(g);
            sum += g;
        }
        if sum <= 0.0 {
            draws.fill(1.0 / (alphas.len() as f64));
        } else {
            for val in &mut draws {
                *val /= sum;
            }
        }
        Ok(draws)
    }

    /// Student-$t$ variate with `df > 0` degrees of freedom.
    pub fn student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(MatchmedError::InvalidParameter {
                name: "df",
                message: "Student-t degrees of freedom must be finite and > 0".to_string(),
            });
        }
        let z = self.standard_normal();
        let shape = 0.5 * df;
        let chi2 = self.gamma(shape, 2.0)?;
        if chi2 > 0.0 {
            Ok(z / (chi2 / df).sqrt())
        } else {
            let g = self.gamma(shape + 1.0, 2.0)?;
            let u = self.next_f64_open01();
            let log_denom = 0.5 * ((g / df).ln() + u.ln() / shape);
            Ok(z * (-log_denom).exp())
        }
    }
}

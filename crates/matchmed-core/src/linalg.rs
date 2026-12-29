//! Pure-std IEEE-754 numerical linear algebra, compensated summation,
//! online/parallel variance, and exact small-sample inference routines.

use std::sync::OnceLock;

use crate::error::{MatchmedError, Result};

/// Standard normal 97.5th percentile ($z_{0.975}$).
pub const Z_975: f64 = 1.959_963_984_540_054;

/// 4x unrolled inner-product kernel (`sum_i a[i] * b[i]`) structured for clean
/// LLVM auto-vectorization on Apple Silicon NEON and x86_64 AVX2 while reducing
/// pairwise accumulation error by 4x relative to sequential left-to-right addition.
#[inline]
pub(crate) fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;

    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0 += ca[0] * cb[0];
        acc1 += ca[1] * cb[1];
        acc2 += ca[2] * cb[2];
        acc3 += ca[3] * cb[3];
    }

    let mut tail = 0.0_f64;
    for (&xa, &xb) in a_rem.iter().zip(b_rem.iter()) {
        tail += xa * xb;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// 4x unrolled vector sum (`sum_i a[i]`) for SIMD auto-vectorization.
#[inline]
pub(crate) fn sum_unrolled4(a: &[f64]) -> f64 {
    let (chunks, rem) = a.as_chunks::<4>();
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;

    for c in chunks {
        acc0 += c[0];
        acc1 += c[1];
        acc2 += c[2];
        acc3 += c[3];
    }
    let mut tail = 0.0_f64;
    for &x in rem {
        tail += x;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// 4x unrolled sum-of-squares (`sum_i a[i]^2`) for SIMD auto-vectorization.
#[inline]
pub(crate) fn sum_sq_unrolled4(a: &[f64]) -> f64 {
    let (chunks, rem) = a.as_chunks::<4>();
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;

    for c in chunks {
        acc0 += c[0] * c[0];
        acc1 += c[1] * c[1];
        acc2 += c[2] * c[2];
        acc3 += c[3] * c[3];
    }
    let mut tail = 0.0_f64;
    for &x in rem {
        tail += x * x;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// Dimension threshold above which dense matrix routines (`matmul`, `gram_xtx`,
/// `LuFactorization`, `cholesky_decompose`, `QrFactorization`, `ols_fit`) switch
/// to L1/L2 cache-tiled Level-3 block algorithms.
pub const DENSE_BLOCK_THRESHOLD: usize = 64;

/// Cache tile dimension ($32 \times 32$ `f64` = 8 KiB per tile; 3 active tiles = 24 KiB in L1D).
const TILE_DIM: usize = 32;

/// Wide column tile dimension ($64$ `f64` = 512 B = 8 cache lines) for unit-stride SIMD streaming.
const TILE_WIDE: usize = 64;

/// 4x unrolled in-place `dst[i] -= factor * src[i]` elimination kernel.
#[inline]
pub(crate) fn axpy_neg_unrolled4(dst: &mut [f64], factor: f64, src: &[f64]) {
    let n = dst.len().min(src.len());
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<4>();
    let (s_chunks, s_rem) = src[..n].as_chunks::<4>();
    for (cd, cs) in d_chunks.iter_mut().zip(s_chunks.iter()) {
        cd[0] -= factor * cs[0];
        cd[1] -= factor * cs[1];
        cd[2] -= factor * cs[2];
        cd[3] -= factor * cs[3];
    }
    for (d_val, &s_val) in d_rem.iter_mut().zip(s_rem.iter()) {
        *d_val -= factor * s_val;
    }
}

/// 4x unrolled in-place `dst[i] += factor * src[i]` accumulation kernel.
#[inline]
pub(crate) fn axpy_pos_unrolled4(dst: &mut [f64], factor: f64, src: &[f64]) {
    let n = dst.len().min(src.len());
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<4>();
    let (s_chunks, s_rem) = src[..n].as_chunks::<4>();
    for (cd, cs) in d_chunks.iter_mut().zip(s_chunks.iter()) {
        cd[0] += factor * cs[0];
        cd[1] += factor * cs[1];
        cd[2] += factor * cs[2];
        cd[3] += factor * cs[3];
    }
    for (d_val, &s_val) in d_rem.iter_mut().zip(s_rem.iter()) {
        *d_val += factor * s_val;
    }
}

/// 4x unrolled in-place `dst[i] *= scale` scaling kernel.
#[inline]
pub(crate) fn scale_unrolled4(dst: &mut [f64], scale: f64) {
    let (chunks, rem) = dst.as_chunks_mut::<4>();
    for c in chunks {
        c[0] *= scale;
        c[1] *= scale;
        c[2] *= scale;
        c[3] *= scale;
    }
    for v in rem {
        *v *= scale;
    }
}

/// Kahan-Babuška-Neumaier compensated summation accumulator.
///
/// Preserves precision even when summands vary widely in magnitude.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct KahanAccumulator {
    sum: f64,
    compensation: f64,
}

impl KahanAccumulator {
    /// Create a zero-initialized accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    /// Add `value` using Neumaier's improved compensation step.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - t) + value;
        } else {
            self.compensation += (value - t) + self.sum;
        }
        self.sum = t;
    }

    /// Return the compensated total sum.
    #[inline]
    #[must_use]
    pub fn sum(&self) -> f64 {
        self.sum + self.compensation
    }
}

/// Online first- and second-moment accumulator using Welford's update and
/// Chan-Golub-LeVeque (1983) pairwise parallel merging.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WelfordStats {
    count: usize,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
}

impl Default for WelfordStats {
    fn default() -> Self {
        Self::new()
    }
}

impl WelfordStats {
    /// Create an empty accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Push a finite observation `x` into the accumulator.
    pub fn push(&mut self, x: f64) -> Result<()> {
        if !x.is_finite() {
            return Err(MatchmedError::InvalidParameter {
                name: "x",
                message: format!("observation must be finite, got {x}"),
            });
        }
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
        if x < self.min {
            self.min = x;
        }
        if x > self.max {
            self.max = x;
        }
        Ok(())
    }

    /// Merge another shard using Chan-Golub-LeVeque (1983) exact pairwise formulas.
    #[must_use]
    pub fn merge(&self, other: &Self) -> Self {
        if self.count == 0 {
            return *other;
        }
        if other.count == 0 {
            return *self;
        }
        let na = self.count as f64;
        let nb = other.count as f64;
        let nab = na + nb;
        let delta = other.mean - self.mean;
        let mean = self.mean + delta * (nb / nab);
        let m2 = self.m2 + other.m2 + delta * delta * (na * nb / nab);
        Self {
            count: self.count + other.count,
            mean,
            m2,
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Number of observations accumulated.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Sample mean, or `None` if empty.
    #[must_use]
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Unbiased sample variance with Bessel correction ($df = n - 1$), or `None` if $n < 2$.
    #[must_use]
    pub fn sample_variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some((self.m2 / ((self.count - 1) as f64)).max(0.0))
        }
    }

    /// Unbiased sample standard deviation, or `None` if $n < 2$.
    #[must_use]
    pub fn sample_std(&self) -> Option<f64> {
        self.sample_variance().map(f64::sqrt)
    }

    /// Standard error of the sample mean $s / \sqrt{n}$, or `None` if $n < 2$.
    #[must_use]
    pub fn std_error(&self) -> Option<f64> {
        self.sample_std().map(|s| s / (self.count as f64).sqrt())
    }

    /// Minimum observed value, or `None` if empty.
    #[must_use]
    pub fn min(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.min)
        }
    }

    /// Maximum observed value, or `None` if empty.
    #[must_use]
    pub fn max(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.max)
        }
    }

    /// Two-sided 95% Student-$t$ confidence interval around the sample mean ($df = n - 1$).
    pub fn ci95(&self) -> Result<(f64, f64)> {
        if self.count < 2 {
            return Err(MatchmedError::InvalidParameter {
                name: "count",
                message: "at least 2 observations required for Student-t CI".to_string(),
            });
        }
        let mean = self.mean;
        let se = self
            .std_error()
            .ok_or_else(|| MatchmedError::InvalidParameter {
                name: "count",
                message: "standard error unavailable".to_string(),
            })?;
        let t_crit = student_t_critical(self.count - 1, 0.05)?;
        Ok((mean - t_crit * se, mean + t_crit * se))
    }
}

/// Row-major dense matrix of IEEE-754 `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl DenseMatrix {
    /// Construct a zero-initialized `rows x cols` matrix.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows.saturating_mul(cols)],
        }
    }

    /// Construct a `rows x cols` matrix from row-major `data`, verifying exact length.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| MatchmedError::InvalidParameter {
                name: "dimensions",
                message: format!("matrix size {rows}x{cols} overflows usize"),
            })?;
        if data.len() != expected {
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("{expected} ({rows}x{cols})"),
                actual: data.len().to_string(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Read entry `(r, c)` with bounds checking.
    pub fn get(&self, r: usize, c: usize) -> Result<f64> {
        if r >= self.rows || c >= self.cols {
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("index < ({}, {})", self.rows, self.cols),
                actual: format!("({r}, {c})"),
            });
        }
        Ok(self.data[r * self.cols + c])
    }

    /// Write entry `(r, c)` with bounds checking.
    pub fn set(&mut self, r: usize, c: usize, val: f64) -> Result<()> {
        if r >= self.rows || c >= self.cols {
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("index < ({}, {})", self.rows, self.cols),
                actual: format!("({r}, {c})"),
            });
        }
        self.data[r * self.cols + c] = val;
        Ok(())
    }

    /// Contiguous row-major slice view of matrix entries.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable contiguous row-major slice view of matrix entries.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Compute dense matrix product $C = A B$ into a pre-allocated output matrix `out`
    /// (zero heap allocations).
    ///
    /// Automatically dispatches to an L1-cache-tiled, 4-row register-blocked Level-3 GEMM
    /// kernel whenever any dimension exceeds [`DENSE_BLOCK_THRESHOLD`] (`64`), while
    /// preserving the exact left-to-right IEEE-754 summation order along the inner dimension.
    pub fn matmul_into(&self, rhs: &Self, out: &mut Self) -> Result<()> {
        if self.cols != rhs.rows {
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("rhs.rows == {}", self.cols),
                actual: format!("{}x{} * {}x{}", self.rows, self.cols, rhs.rows, rhs.cols),
            });
        }
        if out.rows != self.rows || out.cols != rhs.cols {
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("out {}x{}", self.rows, rhs.cols),
                actual: format!("{}x{}", out.rows, out.cols),
            });
        }
        if self.data.iter().any(|v| !v.is_finite()) || rhs.data.iter().any(|v| !v.is_finite()) {
            return Err(MatchmedError::InvalidParameter {
                name: "matmul",
                message: "input matrix contains non-finite value".to_string(),
            });
        }
        let m = self.rows;
        let k_dim = self.cols;
        let n = rhs.cols;
        out.data.fill(0.0);
        if m == 0 || k_dim == 0 || n == 0 {
            return Ok(());
        }

        if m <= DENSE_BLOCK_THRESHOLD
            && k_dim <= DENSE_BLOCK_THRESHOLD
            && n <= DENSE_BLOCK_THRESHOLD
        {
            for i in 0..m {
                let a_row = &self.data[i * k_dim..(i + 1) * k_dim];
                let c_row = &mut out.data[i * n..(i + 1) * n];
                for (k, &aik) in a_row.iter().enumerate() {
                    axpy_pos_unrolled4(c_row, aik, &rhs.data[k * n..(k + 1) * n]);
                }
            }
            return Ok(());
        }

        // L1-cache-tiled 4-row register-blocked GEMM (i0 -> j0 -> k0 -> 4x-row micro-kernel).
        // Accumulates each C[i, j] strictly in ascending k = 0..k_dim order for exact IEEE-754 parity.
        for i0 in (0..m).step_by(TILE_DIM) {
            let i1 = (i0 + TILE_DIM).min(m);
            for j0 in (0..n).step_by(TILE_WIDE) {
                let j1 = (j0 + TILE_WIDE).min(n);
                let j_len = j1 - j0;
                for k0 in (0..k_dim).step_by(TILE_DIM) {
                    let k1 = (k0 + TILE_DIM).min(k_dim);
                    let mut i = i0;
                    while i + 4 <= i1 {
                        let (c_head, c_tail) = out.data.split_at_mut((i + 1) * n);
                        let c0 = &mut c_head[i * n + j0..i * n + j1];
                        let (c1_row, c_rest1) = c_tail.split_at_mut(n);
                        let c1 = &mut c1_row[j0..j1];
                        let (c2_row, c_rest2) = c_rest1.split_at_mut(n);
                        let c2 = &mut c2_row[j0..j1];
                        let c3 = &mut c_rest2[j0..j1];

                        let a0 = &self.data[i * k_dim + k0..i * k_dim + k1];
                        let a1 = &self.data[(i + 1) * k_dim + k0..(i + 1) * k_dim + k1];
                        let a2 = &self.data[(i + 2) * k_dim + k0..(i + 2) * k_dim + k1];
                        let a3 = &self.data[(i + 3) * k_dim + k0..(i + 3) * k_dim + k1];

                        for (kk, k) in (k0..k1).enumerate() {
                            let b_slice = &rhs.data[k * n + j0..k * n + j0 + j_len];
                            let v0 = a0[kk];
                            let v1 = a1[kk];
                            let v2 = a2[kk];
                            let v3 = a3[kk];
                            let (b_ch, b_rem) = b_slice.as_chunks::<4>();
                            let (c0_ch, c0_rem) = c0.as_chunks_mut::<4>();
                            let (c1_ch, c1_rem) = c1.as_chunks_mut::<4>();
                            let (c2_ch, c2_rem) = c2.as_chunks_mut::<4>();
                            let (c3_ch, c3_rem) = c3.as_chunks_mut::<4>();
                            for idx in 0..b_ch.len() {
                                let bc = b_ch[idx];
                                c0_ch[idx][0] += v0 * bc[0];
                                c0_ch[idx][1] += v0 * bc[1];
                                c0_ch[idx][2] += v0 * bc[2];
                                c0_ch[idx][3] += v0 * bc[3];

                                c1_ch[idx][0] += v1 * bc[0];
                                c1_ch[idx][1] += v1 * bc[1];
                                c1_ch[idx][2] += v1 * bc[2];
                                c1_ch[idx][3] += v1 * bc[3];

                                c2_ch[idx][0] += v2 * bc[0];
                                c2_ch[idx][1] += v2 * bc[1];
                                c2_ch[idx][2] += v2 * bc[2];
                                c2_ch[idx][3] += v2 * bc[3];

                                c3_ch[idx][0] += v3 * bc[0];
                                c3_ch[idx][1] += v3 * bc[1];
                                c3_ch[idx][2] += v3 * bc[2];
                                c3_ch[idx][3] += v3 * bc[3];
                            }
                            for idx in 0..b_rem.len() {
                                let bv = b_rem[idx];
                                c0_rem[idx] += v0 * bv;
                                c1_rem[idx] += v1 * bv;
                                c2_rem[idx] += v2 * bv;
                                c3_rem[idx] += v3 * bv;
                            }
                        }
                        i += 4;
                    }
                    while i < i1 {
                        let c_row = &mut out.data[i * n + j0..i * n + j1];
                        let a_row = &self.data[i * k_dim + k0..i * k_dim + k1];
                        for (kk, k) in (k0..k1).enumerate() {
                            axpy_pos_unrolled4(c_row, a_row[kk], &rhs.data[k * n + j0..k * n + j1]);
                        }
                        i += 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// Compute dense matrix product $C = A B$.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        let mut out = Self::zeros(self.rows, rhs.cols);
        self.matmul_into(rhs, &mut out)?;
        Ok(out)
    }

    /// Compute $A^\top A$ using cache-tiled transpose staging and blocked 4x unrolled inner products.
    #[must_use]
    pub fn gram_xtx(&self) -> Self {
        let p = self.cols;
        let n = self.rows;
        let mut out = Self::zeros(p, p);
        if p == 0 || n == 0 {
            return out;
        }
        let mut cols_flat = vec![0.0_f64; p * n];
        if p <= DENSE_BLOCK_THRESHOLD && n <= DENSE_BLOCK_THRESHOLD {
            for i in 0..n {
                let row = &self.data[i * p..(i + 1) * p];
                for (j, &val) in row.iter().enumerate() {
                    cols_flat[j * n + i] = val;
                }
            }
            for j in 0..p {
                let col_j = &cols_flat[j * n..(j + 1) * n];
                for k in j..p {
                    let col_k = &cols_flat[k * n..(k + 1) * n];
                    let val = dot_unrolled4(col_j, col_k);
                    out.data[j * p + k] = val;
                    out.data[k * p + j] = val;
                }
            }
            return out;
        }

        // Cache-tiled transpose (32x32 tiles avoid cache-set thrashing on large matrices).
        for i0 in (0..n).step_by(TILE_DIM) {
            let i1 = (i0 + TILE_DIM).min(n);
            for j0 in (0..p).step_by(TILE_DIM) {
                let j1 = (j0 + TILE_DIM).min(p);
                for i in i0..i1 {
                    let row = &self.data[i * p + j0..i * p + j1];
                    for (jj, &val) in row.iter().enumerate() {
                        cols_flat[(j0 + jj) * n + i] = val;
                    }
                }
            }
        }

        // 32x32 column-block tiling with 4-way register-blocked dot products keeps column
        // panels resident in L2 cache while computing bit-for-bit identical dot_unrolled4 values.
        for j0 in (0..p).step_by(TILE_DIM) {
            let j1 = (j0 + TILE_DIM).min(p);
            for k0 in (j0..p).step_by(TILE_DIM) {
                let k1 = (k0 + TILE_DIM).min(p);
                let mut j = j0;
                while j + 4 <= j1 {
                    let c0 = &cols_flat[j * n..(j + 1) * n];
                    let c1 = &cols_flat[(j + 1) * n..(j + 2) * n];
                    let c2 = &cols_flat[(j + 2) * n..(j + 3) * n];
                    let c3 = &cols_flat[(j + 3) * n..(j + 4) * n];
                    let k_full_start = k0.max(j + 3);
                    // Handle small diagonal corner (k < j + 3) when k0 == j0.
                    for jj in j..(j + 4) {
                        let cj = &cols_flat[jj * n..(jj + 1) * n];
                        let k_s = k0.max(jj);
                        let k_e = k_full_start.min(k1);
                        for k in k_s..k_e {
                            let val = dot_unrolled4(cj, &cols_flat[k * n..(k + 1) * n]);
                            out.data[jj * p + k] = val;
                            out.data[k * p + jj] = val;
                        }
                    }
                    // 4-way register-blocked inner products for k in k_full_start..k1.
                    let (c0_ch, c0_rem) = c0.as_chunks::<4>();
                    let (c1_ch, c1_rem) = c1.as_chunks::<4>();
                    let (c2_ch, c2_rem) = c2.as_chunks::<4>();
                    let (c3_ch, c3_rem) = c3.as_chunks::<4>();
                    for k in k_full_start..k1 {
                        let ck = &cols_flat[k * n..(k + 1) * n];
                        let (ck_ch, ck_rem) = ck.as_chunks::<4>();
                        let mut a0 = [0.0_f64; 4];
                        let mut a1 = [0.0_f64; 4];
                        let mut a2 = [0.0_f64; 4];
                        let mut a3 = [0.0_f64; 4];
                        for idx in 0..ck_ch.len() {
                            let b = ck_ch[idx];
                            let v0 = c0_ch[idx];
                            let v1 = c1_ch[idx];
                            let v2 = c2_ch[idx];
                            let v3 = c3_ch[idx];
                            a0[0] += v0[0] * b[0];
                            a0[1] += v0[1] * b[1];
                            a0[2] += v0[2] * b[2];
                            a0[3] += v0[3] * b[3];

                            a1[0] += v1[0] * b[0];
                            a1[1] += v1[1] * b[1];
                            a1[2] += v1[2] * b[2];
                            a1[3] += v1[3] * b[3];

                            a2[0] += v2[0] * b[0];
                            a2[1] += v2[1] * b[1];
                            a2[2] += v2[2] * b[2];
                            a2[3] += v2[3] * b[3];

                            a3[0] += v3[0] * b[0];
                            a3[1] += v3[1] * b[1];
                            a3[2] += v3[2] * b[2];
                            a3[3] += v3[3] * b[3];
                        }
                        let mut t0 = 0.0_f64;
                        let mut t1 = 0.0_f64;
                        let mut t2 = 0.0_f64;
                        let mut t3 = 0.0_f64;
                        for idx in 0..ck_rem.len() {
                            let b = ck_rem[idx];
                            t0 += c0_rem[idx] * b;
                            t1 += c1_rem[idx] * b;
                            t2 += c2_rem[idx] * b;
                            t3 += c3_rem[idx] * b;
                        }
                        let r0 = ((a0[0] + a0[1]) + (a0[2] + a0[3])) + t0;
                        let r1 = ((a1[0] + a1[1]) + (a1[2] + a1[3])) + t1;
                        let r2 = ((a2[0] + a2[1]) + (a2[2] + a2[3])) + t2;
                        let r3 = ((a3[0] + a3[1]) + (a3[2] + a3[3])) + t3;
                        out.data[j * p + k] = r0;
                        out.data[k * p + j] = r0;
                        out.data[(j + 1) * p + k] = r1;
                        out.data[k * p + (j + 1)] = r1;
                        out.data[(j + 2) * p + k] = r2;
                        out.data[k * p + (j + 2)] = r2;
                        out.data[(j + 3) * p + k] = r3;
                        out.data[k * p + (j + 3)] = r3;
                    }
                    j += 4;
                }
                while j < j1 {
                    let col_j = &cols_flat[j * n..(j + 1) * n];
                    let k_start = k0.max(j);
                    for k in k_start..k1 {
                        let col_k = &cols_flat[k * n..(k + 1) * n];
                        let val = dot_unrolled4(col_j, col_k);
                        out.data[j * p + k] = val;
                        out.data[k * p + j] = val;
                    }
                    j += 1;
                }
            }
        }
        out
    }

    /// Compute $A^\top y$ using 4-row blocked unit-stride accumulation.
    pub fn mat_t_vec(&self, y: &[f64]) -> Result<Vec<f64>> {
        if y.len() != self.rows {
            return Err(MatchmedError::DimensionMismatch {
                expected: self.rows.to_string(),
                actual: y.len().to_string(),
            });
        }
        let n = self.rows;
        let p = self.cols;
        let mut out = vec![0.0_f64; p];
        if p == 0 || n == 0 {
            return Ok(out);
        }
        let mut i = 0usize;
        while i + 4 <= n {
            let y0 = y[i];
            let y1 = y[i + 1];
            let y2 = y[i + 2];
            let y3 = y[i + 3];
            let r0 = &self.data[i * p..(i + 1) * p];
            let r1 = &self.data[(i + 1) * p..(i + 2) * p];
            let r2 = &self.data[(i + 2) * p..(i + 3) * p];
            let r3 = &self.data[(i + 3) * p..(i + 4) * p];
            for j in 0..p {
                out[j] += (r0[j] * y0 + r1[j] * y1) + (r2[j] * y2 + r3[j] * y3);
            }
            i += 4;
        }
        while i < n {
            let yi = y[i];
            let row = &self.data[i * p..(i + 1) * p];
            for j in 0..p {
                out[j] += row[j] * yi;
            }
            i += 1;
        }
        Ok(out)
    }

    /// Invert a square matrix via a single scaled-partial-pivoting LU decomposition ($O(n^3)$)
    /// and workspace-reused triangular back-solves.
    pub fn invert(&self) -> Result<Self> {
        if self.rows != self.cols || self.rows == 0 {
            return Err(MatchmedError::DimensionMismatch {
                expected: "non-empty square matrix".to_string(),
                actual: format!("{}x{}", self.rows, self.cols),
            });
        }
        let lu = LuFactorization::decompose(self)?;
        let n = self.rows;
        let mut inv = Self::zeros(n, n);
        let mut rhs = vec![0.0_f64; n];
        let mut y_ws = vec![0.0_f64; n];
        let mut x_ws = vec![0.0_f64; n];
        for col in 0..n {
            rhs.fill(0.0);
            rhs[col] = 1.0;
            lu.solve_into(&rhs, &mut y_ws, &mut x_ws)?;
            for (row, &val) in x_ws.iter().enumerate().take(n) {
                inv.data[row * n + col] = val;
            }
        }
        Ok(inv)
    }
}

/// Ordinary least squares regression result with classical, HC1, and HC3 inference.
#[derive(Debug, Clone, PartialEq)]
pub struct OlsResult {
    /// Estimated coefficient vector $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Homoskedastic OLS standard errors ($\hat{\sigma}^2 (X^\top X)^{-1}$).
    pub classical_se: Vec<f64>,
    /// HC1 finite-sample heteroskedasticity-consistent standard errors ($\frac{n}{n - p}$ scaling).
    pub hc1_se: Vec<f64>,
    /// HC3 heteroskedasticity-consistent standard errors.
    pub hc3_se: Vec<f64>,
    /// Two-sided HC3 $t$-statistics $\hat{\beta}_j / \mathrm{SE}_{\mathrm{HC3}}(\hat{\beta}_j)$.
    pub hc3_t_stats: Vec<f64>,
    /// Residual degrees of freedom $df = n - p$.
    pub df_resid: usize,
    /// Unadjusted coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Degrees-of-freedom adjusted $\bar{R}^2$.
    pub adj_r_squared: f64,
    /// Residual standard error $\hat{\sigma} = \sqrt{\mathrm{RSS} / (n - p)}$.
    pub residual_std_err: f64,
    /// Overall model $F$-statistic.
    pub f_stat: f64,
    /// Exact upper-tail $p$-value of `f_stat`.
    pub f_p_value: f64,
}

/// One-way cluster-robust OLS regression result (Cameron, Gelbach & Miller, 2011 CR1).
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterOlsResult {
    /// Base OLS point estimates and HC1/HC3 diagnostics.
    pub ols: OlsResult,
    /// Number of distinct clusters $G$.
    pub num_clusters: usize,
    /// Cluster degrees of freedom $df_{\mathrm{clust}} = G - 1$.
    pub df_cluster: usize,
    /// CR1 cluster-robust standard errors with $\frac{G}{G-1}\frac{n-1}{n-p}$ small-sample correction.
    pub cluster_se: Vec<f64>,
    /// Cluster-robust $t$-statistics $\hat{\beta}_j / \mathrm{SE}_{\mathrm{CR1}}(\hat{\beta}_j)$.
    pub cluster_t_stats: Vec<f64>,
    /// Exact two-sided Student-$t$ $p$-values with $df = G - 1$.
    pub cluster_p_values: Vec<f64>,
}

impl OlsResult {
    /// Exact two-sided HC3 $p$-values using Student-$t$ distribution with `df_resid` degrees of freedom.
    pub fn hc3_p_values(&self) -> Result<Vec<f64>> {
        let mut pvals = Vec::with_capacity(self.hc3_t_stats.len());
        for &t in &self.hc3_t_stats {
            pvals.push(student_t_two_sided_pvalue(t, self.df_resid)?);
        }
        Ok(pvals)
    }

    /// Exact two-sided classical homoskedastic $p$-values with `df_resid` degrees of freedom.
    pub fn classical_p_values(&self) -> Result<Vec<f64>> {
        let mut pvals = Vec::with_capacity(self.coefficients.len());
        for (&b, &se) in self.coefficients.iter().zip(self.classical_se.iter()) {
            let t = if se > 0.0 { b / se } else { 0.0 };
            pvals.push(student_t_two_sided_pvalue(t, self.df_resid)?);
        }
        Ok(pvals)
    }
}

/// Partial-pivoting LU decomposition $P A = L U$.
#[derive(Debug, Clone, PartialEq)]
pub struct LuFactorization {
    /// Dimension $n$.
    pub n: usize,
    /// Packed unit-lower $L$ (below diagonal) and upper $U$ (on/above diagonal).
    pub lu: DenseMatrix,
    /// Row permutation indices (`perm[i]` is the original row placed at row `i`).
    pub perm: Vec<usize>,
    /// Sign of the row permutation (`+1.0` or `-1.0`).
    pub sign: f64,
}

impl LuFactorization {
    /// Compute partial-pivoting LU decomposition of a square matrix $A$.
    pub fn decompose(a: &DenseMatrix) -> Result<Self> {
        if a.rows != a.cols || a.rows == 0 {
            return Err(MatchmedError::DimensionMismatch {
                expected: "non-empty square matrix".to_string(),
                actual: format!("{}x{}", a.rows, a.cols),
            });
        }
        let n = a.rows;
        let mut data = a.data.clone();
        let mut perm: Vec<usize> = (0..n).collect();
        let mut sign = 1.0_f64;

        let mut row_scale = vec![0.0_f64; n];
        for (i, scale) in row_scale.iter_mut().enumerate() {
            let mut max_abs = 0.0_f64;
            for j in 0..n {
                let v = data[i * n + j].abs();
                if !v.is_finite() {
                    return Err(MatchmedError::InvalidParameter {
                        name: "a",
                        message: "matrix contains non-finite value".to_string(),
                    });
                }
                if v > max_abs {
                    max_abs = v;
                }
            }
            if max_abs <= 1e-300 {
                return Err(MatchmedError::SingularMatrix {
                    pivot_index: i,
                    pivot_abs: max_abs,
                });
            }
            *scale = max_abs;
        }

        if n <= DENSE_BLOCK_THRESHOLD {
            for k in 0..n {
                let mut pivot_row = k;
                let mut best_ratio = -1.0_f64;
                for i in k..n {
                    let ratio = data[i * n + k].abs() / row_scale[i];
                    if ratio > best_ratio {
                        best_ratio = ratio;
                        pivot_row = i;
                    }
                }
                let pivot_val = data[pivot_row * n + k];
                if pivot_val.abs() <= 1e-14 * row_scale[pivot_row] {
                    return Err(MatchmedError::SingularMatrix {
                        pivot_index: k,
                        pivot_abs: pivot_val.abs(),
                    });
                }
                if pivot_row != k {
                    for j in 0..n {
                        data.swap(k * n + j, pivot_row * n + j);
                    }
                    perm.swap(k, pivot_row);
                    row_scale.swap(k, pivot_row);
                    sign = -sign;
                }
                let pivot = data[k * n + k];
                let (top, bottom) = data.split_at_mut((k + 1) * n);
                let pivot_tail = &top[k * n + (k + 1)..(k + 1) * n];
                for row_i in bottom.chunks_exact_mut(n) {
                    let factor = row_i[k] / pivot;
                    row_i[k] = factor;
                    axpy_neg_unrolled4(&mut row_i[(k + 1)..n], factor, pivot_tail);
                }
            }
        } else {
            // Blocked right-looking scaled-partial-pivoting LU (PANEL = 32) for n > 64:
            // preserves identical pivot selection and exact left-to-right IEEE-754 subtractions.
            for k0 in (0..n).step_by(TILE_DIM) {
                let k1 = (k0 + TILE_DIM).min(n);
                for k in k0..k1 {
                    let mut pivot_row = k;
                    let mut best_ratio = -1.0_f64;
                    for i in k..n {
                        let ratio = data[i * n + k].abs() / row_scale[i];
                        if ratio > best_ratio {
                            best_ratio = ratio;
                            pivot_row = i;
                        }
                    }
                    let pivot_val = data[pivot_row * n + k];
                    if pivot_val.abs() <= 1e-14 * row_scale[pivot_row] {
                        return Err(MatchmedError::SingularMatrix {
                            pivot_index: k,
                            pivot_abs: pivot_val.abs(),
                        });
                    }
                    if pivot_row != k {
                        for j in 0..n {
                            data.swap(k * n + j, pivot_row * n + j);
                        }
                        perm.swap(k, pivot_row);
                        row_scale.swap(k, pivot_row);
                        sign = -sign;
                    }
                    let pivot = data[k * n + k];
                    let (top, bottom) = data.split_at_mut((k + 1) * n);
                    let pivot_panel_tail = &top[k * n + (k + 1)..k * n + k1];
                    for row_i in bottom.chunks_exact_mut(n) {
                        let factor = row_i[k] / pivot;
                        row_i[k] = factor;
                        if k + 1 < k1 {
                            axpy_neg_unrolled4(&mut row_i[(k + 1)..k1], factor, pivot_panel_tail);
                        }
                    }
                }

                if k1 < n {
                    // Unit-lower TRSM on top-right panel U[k0..k1, k1..n].
                    for k in k0..k1 {
                        let (top, bottom) = data.split_at_mut((k + 1) * n);
                        let u_k = &top[k * n + k1..(k + 1) * n];
                        for row_i in bottom.chunks_exact_mut(n).take(k1 - (k + 1)) {
                            let factor = row_i[k];
                            axpy_neg_unrolled4(&mut row_i[k1..n], factor, u_k);
                        }
                    }

                    // Cache-tiled 4-row register-blocked Level-3 GEMM update:
                    // A[k1..n, k1..n] -= L[k1..n, k0..k1] * U[k0..k1, k1..n].
                    let (u_band, trailing) = data.split_at_mut(k1 * n);
                    let rem_rows = n - k1;
                    for i0 in (0..rem_rows).step_by(TILE_DIM) {
                        let i1 = (i0 + TILE_DIM).min(rem_rows);
                        for j0 in (k1..n).step_by(TILE_WIDE) {
                            let j1 = (j0 + TILE_WIDE).min(n);
                            let mut i_rel = i0;
                            while i_rel + 4 <= i1 {
                                let (head0, rest0) = trailing.split_at_mut((i_rel + 1) * n);
                                let row0 = &mut head0[i_rel * n..(i_rel + 1) * n];
                                let (row1, rest1) = rest0.split_at_mut(n);
                                let (row2, rest2) = rest1.split_at_mut(n);
                                let row3 = &mut rest2[..n];
                                for k in k0..k1 {
                                    let l0 = row0[k];
                                    let l1 = row1[k];
                                    let l2 = row2[k];
                                    let l3 = row3[k];
                                    let u_slice = &u_band[k * n + j0..k * n + j1];
                                    let (u_ch, u_rem) = u_slice.as_chunks::<4>();
                                    let (r0_ch, r0_rem) = row0[j0..j1].as_chunks_mut::<4>();
                                    let (r1_ch, r1_rem) = row1[j0..j1].as_chunks_mut::<4>();
                                    let (r2_ch, r2_rem) = row2[j0..j1].as_chunks_mut::<4>();
                                    let (r3_ch, r3_rem) = row3[j0..j1].as_chunks_mut::<4>();
                                    for idx in 0..u_ch.len() {
                                        let uc = u_ch[idx];
                                        r0_ch[idx][0] -= l0 * uc[0];
                                        r0_ch[idx][1] -= l0 * uc[1];
                                        r0_ch[idx][2] -= l0 * uc[2];
                                        r0_ch[idx][3] -= l0 * uc[3];

                                        r1_ch[idx][0] -= l1 * uc[0];
                                        r1_ch[idx][1] -= l1 * uc[1];
                                        r1_ch[idx][2] -= l1 * uc[2];
                                        r1_ch[idx][3] -= l1 * uc[3];

                                        r2_ch[idx][0] -= l2 * uc[0];
                                        r2_ch[idx][1] -= l2 * uc[1];
                                        r2_ch[idx][2] -= l2 * uc[2];
                                        r2_ch[idx][3] -= l2 * uc[3];

                                        r3_ch[idx][0] -= l3 * uc[0];
                                        r3_ch[idx][1] -= l3 * uc[1];
                                        r3_ch[idx][2] -= l3 * uc[2];
                                        r3_ch[idx][3] -= l3 * uc[3];
                                    }
                                    for idx in 0..u_rem.len() {
                                        let uv = u_rem[idx];
                                        r0_rem[idx] -= l0 * uv;
                                        r1_rem[idx] -= l1 * uv;
                                        r2_rem[idx] -= l2 * uv;
                                        r3_rem[idx] -= l3 * uv;
                                    }
                                }
                                i_rel += 4;
                            }
                            while i_rel < i1 {
                                let row_slice = &mut trailing[i_rel * n..(i_rel + 1) * n];
                                for k in k0..k1 {
                                    let l_ik = row_slice[k];
                                    let u_slice = &u_band[k * n + j0..k * n + j1];
                                    axpy_neg_unrolled4(&mut row_slice[j0..j1], l_ik, u_slice);
                                }
                                i_rel += 1;
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            n,
            lu: DenseMatrix {
                rows: n,
                cols: n,
                data,
            },
            perm,
            sign,
        })
    }

    /// Solve $A x = b$ into caller-supplied workspace slices `y` and `x` (zero heap allocations).
    pub fn solve_into(&self, b: &[f64], y: &mut [f64], x: &mut [f64]) -> Result<()> {
        let n = self.n;
        if b.len() != n || y.len() != n || x.len() != n {
            return Err(MatchmedError::DimensionMismatch {
                expected: n.to_string(),
                actual: format!("b={}, y={}, x={}", b.len(), y.len(), x.len()),
            });
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(MatchmedError::InvalidParameter {
                name: "b",
                message: "RHS vector contains non-finite value".to_string(),
            });
        }
        for i in 0..n {
            let l_row = &self.lu.data[i * n..i * n + i];
            let dot = dot_unrolled4(l_row, &y[..i]);
            y[i] = b[self.perm[i]] - dot;
        }
        for i in (0..n).rev() {
            let u_tail = &self.lu.data[i * n + (i + 1)..(i + 1) * n];
            let dot = dot_unrolled4(u_tail, &x[(i + 1)..n]);
            x[i] = (y[i] - dot) / self.lu.data[i * n + i];
        }
        Ok(())
    }

    /// Solve $A x = b$ using the cached LU factors.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        if b.len() != self.n {
            return Err(MatchmedError::DimensionMismatch {
                expected: self.n.to_string(),
                actual: b.len().to_string(),
            });
        }
        let n = self.n;
        let mut y = vec![0.0_f64; n];
        let mut x = vec![0.0_f64; n];
        self.solve_into(b, &mut y, &mut x)?;
        Ok(x)
    }

    /// Exact determinant $\det(A) = \mathrm{sign}(P) \prod_i U_{ii}$.
    #[must_use]
    pub fn determinant(&self) -> f64 {
        let mut det = self.sign;
        for i in 0..self.n {
            det *= self.lu.data[i * self.n + i];
        }
        det
    }
}

/// Cholesky decomposition $A = L L^\top$ for symmetric positive-definite matrices.
pub fn cholesky_decompose(a: &DenseMatrix) -> Result<DenseMatrix> {
    if a.rows != a.cols || a.rows == 0 {
        return Err(MatchmedError::DimensionMismatch {
            expected: "non-empty square matrix".to_string(),
            actual: format!("{}x{}", a.rows, a.cols),
        });
    }
    let n = a.rows;
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        let d_ii = a.data[i * n + i];
        if !d_ii.is_finite() {
            return Err(MatchmedError::InvalidParameter {
                name: "a",
                message: "matrix contains non-finite value".to_string(),
            });
        }
        if d_ii.abs() > max_diag {
            max_diag = d_ii.abs();
        }
        for j in (i + 1)..n {
            let aij = a.data[i * n + j];
            let aji = a.data[j * n + i];
            if !aij.is_finite() || !aji.is_finite() {
                return Err(MatchmedError::InvalidParameter {
                    name: "a",
                    message: "matrix contains non-finite value".to_string(),
                });
            }
            if (aij - aji).abs() > 1e-10 * (1.0 + aij.abs() + aji.abs()) {
                return Err(MatchmedError::InvalidParameter {
                    name: "a",
                    message: format!("matrix is not symmetric at ({i}, {j}): {aij} vs {aji}"),
                });
            }
        }
    }
    let diag_tol = (1e-14 * max_diag).max(1e-300);
    let mut l = DenseMatrix::zeros(n, n);
    if n <= DENSE_BLOCK_THRESHOLD {
        for i in 0..n {
            for j in 0..=i {
                let dot = dot_unrolled4(&l.data[i * n..i * n + j], &l.data[j * n..j * n + j]);
                let diff = a.data[i * n + j] - dot;
                if i == j {
                    if !diff.is_finite() || diff <= diag_tol {
                        return Err(MatchmedError::SingularMatrix {
                            pivot_index: i,
                            pivot_abs: diff.abs(),
                        });
                    }
                    l.data[i * n + j] = diff.sqrt();
                } else {
                    l.data[i * n + j] = diff / l.data[j * n + j];
                }
            }
        }
        return Ok(l);
    }

    // Blocked right-looking Cholesky (32x32 L1-cache-resident tiles) for n > 64.
    for i in 0..n {
        l.data[i * n..=i * n + i].copy_from_slice(&a.data[i * n..=i * n + i]);
    }
    for k0 in (0..n).step_by(TILE_DIM) {
        let k1 = (k0 + TILE_DIM).min(n);
        // 1. Factor diagonal block L[k0..k1, k0..k1].
        for i in k0..k1 {
            for j in k0..=i {
                let dot = dot_unrolled4(
                    &l.data[i * n + k0..i * n + j],
                    &l.data[j * n + k0..j * n + j],
                );
                let diff = l.data[i * n + j] - dot;
                if i == j {
                    if !diff.is_finite() || diff <= diag_tol {
                        return Err(MatchmedError::SingularMatrix {
                            pivot_index: i,
                            pivot_abs: diff.abs(),
                        });
                    }
                    l.data[i * n + i] = diff.sqrt();
                } else {
                    l.data[i * n + j] = diff / l.data[j * n + j];
                }
            }
        }
        if k1 < n {
            // 2. Panel triangular solve (TRSM): L[k1..n, k0..k1] * L[k0..k1, k0..k1]^T = A[k1..n, k0..k1].
            for i in k1..n {
                for j in k0..k1 {
                    let dot = dot_unrolled4(
                        &l.data[i * n + k0..i * n + j],
                        &l.data[j * n + k0..j * n + j],
                    );
                    l.data[i * n + j] = (l.data[i * n + j] - dot) / l.data[j * n + j];
                }
            }
            // 3. Cache-tiled symmetric rank-b update (SYRK) on trailing lower triangle k1..n.
            for i0 in (k1..n).step_by(TILE_DIM) {
                let i1 = (i0 + TILE_DIM).min(n);
                for j0 in (k1..=i0).step_by(TILE_DIM) {
                    let j1 = (j0 + TILE_DIM).min(i1);
                    if i0 > j0 {
                        // Off-diagonal tile: 4-row register-blocked dot products reuse L[j, k0..k1] 4x.
                        let mut i = i0;
                        while i + 4 <= i1 {
                            let r0 = &l.data[i * n + k0..i * n + k1];
                            let r1 = &l.data[(i + 1) * n + k0..(i + 1) * n + k1];
                            let r2 = &l.data[(i + 2) * n + k0..(i + 2) * n + k1];
                            let r3 = &l.data[(i + 3) * n + k0..(i + 3) * n + k1];
                            let (r0_ch, r0_rem) = r0.as_chunks::<4>();
                            let (r1_ch, r1_rem) = r1.as_chunks::<4>();
                            let (r2_ch, r2_rem) = r2.as_chunks::<4>();
                            let (r3_ch, r3_rem) = r3.as_chunks::<4>();
                            let mut d0 = [0.0_f64; TILE_DIM];
                            let mut d1 = [0.0_f64; TILE_DIM];
                            let mut d2 = [0.0_f64; TILE_DIM];
                            let mut d3 = [0.0_f64; TILE_DIM];
                            let j_len = j1 - j0;
                            for jj in 0..j_len {
                                let j = j0 + jj;
                                let rj = &l.data[j * n + k0..j * n + k1];
                                let (rj_ch, rj_rem) = rj.as_chunks::<4>();
                                let mut a0 = [0.0_f64; 4];
                                let mut a1 = [0.0_f64; 4];
                                let mut a2 = [0.0_f64; 4];
                                let mut a3 = [0.0_f64; 4];
                                for idx in 0..rj_ch.len() {
                                    let b = rj_ch[idx];
                                    let v0 = r0_ch[idx];
                                    let v1 = r1_ch[idx];
                                    let v2 = r2_ch[idx];
                                    let v3 = r3_ch[idx];
                                    a0[0] += v0[0] * b[0];
                                    a0[1] += v0[1] * b[1];
                                    a0[2] += v0[2] * b[2];
                                    a0[3] += v0[3] * b[3];

                                    a1[0] += v1[0] * b[0];
                                    a1[1] += v1[1] * b[1];
                                    a1[2] += v1[2] * b[2];
                                    a1[3] += v1[3] * b[3];

                                    a2[0] += v2[0] * b[0];
                                    a2[1] += v2[1] * b[1];
                                    a2[2] += v2[2] * b[2];
                                    a2[3] += v2[3] * b[3];

                                    a3[0] += v3[0] * b[0];
                                    a3[1] += v3[1] * b[1];
                                    a3[2] += v3[2] * b[2];
                                    a3[3] += v3[3] * b[3];
                                }
                                let mut t0 = 0.0_f64;
                                let mut t1 = 0.0_f64;
                                let mut t2 = 0.0_f64;
                                let mut t3 = 0.0_f64;
                                for idx in 0..rj_rem.len() {
                                    let b = rj_rem[idx];
                                    t0 += r0_rem[idx] * b;
                                    t1 += r1_rem[idx] * b;
                                    t2 += r2_rem[idx] * b;
                                    t3 += r3_rem[idx] * b;
                                }
                                d0[jj] = ((a0[0] + a0[1]) + (a0[2] + a0[3])) + t0;
                                d1[jj] = ((a1[0] + a1[1]) + (a1[2] + a1[3])) + t1;
                                d2[jj] = ((a2[0] + a2[1]) + (a2[2] + a2[3])) + t2;
                                d3[jj] = ((a3[0] + a3[1]) + (a3[2] + a3[3])) + t3;
                            }
                            for jj in 0..j_len {
                                let j = j0 + jj;
                                l.data[i * n + j] -= d0[jj];
                                l.data[(i + 1) * n + j] -= d1[jj];
                                l.data[(i + 2) * n + j] -= d2[jj];
                                l.data[(i + 3) * n + j] -= d3[jj];
                            }
                            i += 4;
                        }
                        while i < i1 {
                            for j in j0..j1 {
                                let dot = dot_unrolled4(
                                    &l.data[i * n + k0..i * n + k1],
                                    &l.data[j * n + k0..j * n + k1],
                                );
                                l.data[i * n + j] -= dot;
                            }
                            i += 1;
                        }
                    } else {
                        for i in i0..i1 {
                            let j_end = j1.min(i + 1);
                            for j in j0..j_end {
                                let dot = dot_unrolled4(
                                    &l.data[i * n + k0..i * n + k1],
                                    &l.data[j * n + k0..j * n + k1],
                                );
                                l.data[i * n + j] -= dot;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(l)
}

/// Solve symmetric positive-definite system $L L^\top x = b$ given Cholesky factor $L$.
pub fn cholesky_solve(l: &DenseMatrix, b: &[f64]) -> Result<Vec<f64>> {
    if l.rows != l.cols || l.rows == 0 {
        return Err(MatchmedError::DimensionMismatch {
            expected: "non-empty square Cholesky factor".to_string(),
            actual: format!("{}x{}", l.rows, l.cols),
        });
    }
    let n = l.rows;
    if b.len() != n {
        return Err(MatchmedError::DimensionMismatch {
            expected: n.to_string(),
            actual: b.len().to_string(),
        });
    }
    if b.iter().any(|v| !v.is_finite()) {
        return Err(MatchmedError::InvalidParameter {
            name: "b",
            message: "RHS vector contains non-finite value".to_string(),
        });
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let dot = dot_unrolled4(&l.data[i * n..i * n + i], &y[..i]);
        y[i] = (b[i] - dot) / l.data[i * n + i];
    }
    let mut x = y;
    for i in (0..n).rev() {
        let xi = x[i] / l.data[i * n + i];
        x[i] = xi;
        axpy_neg_unrolled4(&mut x[..i], xi, &l.data[i * n..i * n + i]);
    }
    Ok(x)
}

/// Householder QR decomposition $A = Q R$ ($m \ge n$).
#[derive(Debug, Clone, PartialEq)]
pub struct QrFactorization {
    /// Orthogonal matrix $Q \in \mathbb{R}^{m \times m}$.
    pub q: DenseMatrix,
    /// Upper-triangular matrix $R \in \mathbb{R}^{m \times n}$.
    pub r: DenseMatrix,
}

impl QrFactorization {
    /// Compute Householder QR factorization of $A \in \mathbb{R}^{m \times n}$ ($m \ge n \ge 1$).
    pub fn decompose(a: &DenseMatrix) -> Result<Self> {
        let m = a.rows;
        let n = a.cols;
        if m == 0 || n == 0 || m < n {
            return Err(MatchmedError::DimensionMismatch {
                expected: "m >= n >= 1".to_string(),
                actual: format!("{m}x{n}"),
            });
        }
        if a.data.iter().any(|v| !v.is_finite()) {
            return Err(MatchmedError::InvalidParameter {
                name: "a",
                message: "matrix contains non-finite value".to_string(),
            });
        }
        let mut r = a.clone();
        let mut q = DenseMatrix::zeros(m, m);
        for i in 0..m {
            q.data[i * m + i] = 1.0;
        }

        if m <= DENSE_BLOCK_THRESHOLD || n <= DENSE_BLOCK_THRESHOLD {
            // Pre-allocated reflector and column-dot workspaces reused across all columns k in 0..n.
            let mut v_buf = vec![0.0_f64; m];
            let mut dots_buf = vec![0.0_f64; n];

            for k in 0..n {
                let len = m - k;
                let v = &mut v_buf[..len];
                let mut max_abs = 0.0_f64;
                for i in k..m {
                    let val = r.data[i * n + k];
                    v[i - k] = val;
                    let av = val.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                if max_abs == 0.0 {
                    continue;
                }
                // Scale by max_abs before squaring to prevent overflow/underflow across IEEE-754 range.
                let inv_scale = 1.0 / max_abs;
                scale_unrolled4(v, inv_scale);
                let norm_scaled = sum_sq_unrolled4(v).sqrt();
                let alpha_scaled = if v[0] >= 0.0 {
                    -norm_scaled
                } else {
                    norm_scaled
                };
                v[0] -= alpha_scaled;
                let v_sq = sum_sq_unrolled4(v);
                if v_sq == 0.0 {
                    continue;
                }
                let beta = 2.0 / v_sq;
                let alpha = alpha_scaled * max_abs;

                if k + 1 < n {
                    let tail_cols = &mut dots_buf[(k + 1)..n];
                    tail_cols.fill(0.0);
                    for (vi, row_idx) in v.iter().copied().zip(k..m) {
                        let r_tail = &r.data[row_idx * n + (k + 1)..(row_idx + 1) * n];
                        axpy_pos_unrolled4(tail_cols, vi, r_tail);
                    }
                    scale_unrolled4(tail_cols, beta);
                    for (vi, row_idx) in v.iter().copied().zip(k..m) {
                        let r_tail = &mut r.data[row_idx * n + (k + 1)..(row_idx + 1) * n];
                        axpy_neg_unrolled4(r_tail, vi, tail_cols);
                    }
                }
                r.data[k * n + k] = alpha;
                for i in (k + 1)..m {
                    r.data[i * n + k] = 0.0;
                }

                for i in 0..m {
                    let q_tail = &mut q.data[i * m + k..(i + 1) * m];
                    let scale = beta * dot_unrolled4(q_tail, v);
                    axpy_neg_unrolled4(q_tail, scale, v);
                }
            }

            return Ok(Self { q, r });
        }

        // Compact WY Blocked Householder QR (Schreiber & Van Loan, 1989: H_0..H_{b-1} = I - V T V^T)
        // for dense matrices exceeding 64x64. Pre-allocates all panel buffers once outside the loop.
        let mut v_panel = vec![0.0_f64; TILE_DIM * m];
        let mut v_rows = vec![0.0_f64; m * TILE_DIM];
        let mut dots_buf = vec![0.0_f64; TILE_DIM];
        let mut w1_buf = vec![0.0_f64; TILE_DIM * n];
        let mut w2_buf = vec![0.0_f64; TILE_DIM * n];
        let mut y1_buf = vec![0.0_f64; m * TILE_DIM];
        let mut y2_buf = vec![0.0_f64; m * TILE_DIM];
        let mut t_mat = [0.0_f64; TILE_DIM * TILE_DIM];
        let mut tmp_w = [0.0_f64; TILE_DIM];

        for k0 in (0..n).step_by(TILE_DIM) {
            let k1 = (k0 + TILE_DIM).min(n);
            let b = k1 - k0;
            let panel_rows = m - k0;
            t_mat.fill(0.0);

            for s in 0..b {
                let k = k0 + s;
                v_panel[s * m + k0..s * m + k].fill(0.0);
                let mut max_abs = 0.0_f64;
                for i in k..m {
                    let val = r.data[i * n + k];
                    v_panel[s * m + i] = val;
                    let av = val.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                if max_abs == 0.0 {
                    v_panel[s * m + k..s * m + m].fill(0.0);
                    continue;
                }
                let beta = {
                    let v = &mut v_panel[s * m + k..s * m + m];
                    scale_unrolled4(v, 1.0 / max_abs);
                    let norm_scaled = sum_sq_unrolled4(v).sqrt();
                    let alpha_scaled = if v[0] >= 0.0 {
                        -norm_scaled
                    } else {
                        norm_scaled
                    };
                    v[0] -= alpha_scaled;
                    let v_sq = sum_sq_unrolled4(v);
                    if v_sq == 0.0 {
                        0.0
                    } else {
                        let beta_val = 2.0 / v_sq;
                        let alpha = alpha_scaled * max_abs;
                        if s + 1 < b {
                            let panel_tail = &mut dots_buf[(s + 1)..b];
                            panel_tail.fill(0.0);
                            for (vi, row_idx) in v.iter().copied().zip(k..m) {
                                let r_panel = &r.data[row_idx * n + (k + 1)..row_idx * n + k1];
                                axpy_pos_unrolled4(panel_tail, vi, r_panel);
                            }
                            scale_unrolled4(panel_tail, beta_val);
                            for (vi, row_idx) in v.iter().copied().zip(k..m) {
                                let r_panel = &mut r.data[row_idx * n + (k + 1)..row_idx * n + k1];
                                axpy_neg_unrolled4(r_panel, vi, panel_tail);
                            }
                        }
                        r.data[k * n + k] = alpha;
                        for i in (k + 1)..m {
                            r.data[i * n + k] = 0.0;
                        }
                        beta_val
                    }
                };
                if beta == 0.0 {
                    v_panel[s * m + k..s * m + m].fill(0.0);
                    continue;
                }

                // Append column s to upper-triangular Compact WY factor T:
                // T[0..s, s] = -beta * T[0..s, 0..s] * (V[:, 0..s]^T * v_s), T[s, s] = beta.
                for (p, slot) in tmp_w.iter_mut().enumerate().take(s) {
                    let dot = dot_unrolled4(
                        &v_panel[p * m + k..p * m + m],
                        &v_panel[s * m + k..s * m + m],
                    );
                    *slot = -beta * dot;
                }
                for row_t in 0..s {
                    let mut acc = 0.0_f64;
                    for (col_t, &w_val) in tmp_w.iter().enumerate().take(s).skip(row_t) {
                        acc += t_mat[row_t * TILE_DIM + col_t] * w_val;
                    }
                    t_mat[row_t * TILE_DIM + s] = acc;
                }
                t_mat[s * TILE_DIM + s] = beta;
            }

            // Stage row-major panel V[0..panel_rows, 0..b] for cache-tiled trailing R update.
            for i in 0..panel_rows {
                let dst_row = &mut v_rows[i * b..(i + 1) * b];
                for (s, slot) in dst_row.iter_mut().enumerate() {
                    *slot = v_panel[s * m + k0 + i];
                }
            }

            if k1 < n {
                // Level-3 trailing update: R[k0..m, k1..n] -= V * (T^T * (V^T * R[k0..m, k1..n])).
                let rem_cols = n - k1;
                w1_buf[..b * rem_cols].fill(0.0);
                for i0 in (0..panel_rows).step_by(TILE_DIM) {
                    let i1 = (i0 + TILE_DIM).min(panel_rows);
                    for j0 in (0..rem_cols).step_by(TILE_WIDE) {
                        let j1 = (j0 + TILE_WIDE).min(rem_cols);
                        for i in i0..i1 {
                            let s_lim = (i + 1).min(b);
                            let r_slice =
                                &r.data[(k0 + i) * n + (k1 + j0)..(k0 + i) * n + (k1 + j1)];
                            let v_r = &v_rows[i * b..i * b + s_lim];
                            for (s, &vis) in v_r.iter().enumerate() {
                                if vis != 0.0 {
                                    axpy_pos_unrolled4(
                                        &mut w1_buf[s * rem_cols + j0..s * rem_cols + j1],
                                        vis,
                                        r_slice,
                                    );
                                }
                            }
                        }
                    }
                }
                for s in 0..b {
                    let dst = &mut w2_buf[s * rem_cols..(s + 1) * rem_cols];
                    dst.fill(0.0);
                    for p in 0..=s {
                        let t_ps = t_mat[p * TILE_DIM + s];
                        if t_ps != 0.0 {
                            axpy_pos_unrolled4(
                                dst,
                                t_ps,
                                &w1_buf[p * rem_cols..(p + 1) * rem_cols],
                            );
                        }
                    }
                }
                for i0 in (0..panel_rows).step_by(TILE_DIM) {
                    let i1 = (i0 + TILE_DIM).min(panel_rows);
                    for j0 in (0..rem_cols).step_by(TILE_WIDE) {
                        let j1 = (j0 + TILE_WIDE).min(rem_cols);
                        for i in i0..i1 {
                            let s_lim = (i + 1).min(b);
                            let r_dst =
                                &mut r.data[(k0 + i) * n + (k1 + j0)..(k0 + i) * n + (k1 + j1)];
                            let v_r = &v_rows[i * b..i * b + s_lim];
                            for (s, &vis) in v_r.iter().enumerate() {
                                if vis != 0.0 {
                                    axpy_neg_unrolled4(
                                        r_dst,
                                        vis,
                                        &w2_buf[s * rem_cols + j0..s * rem_cols + j1],
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // Level-3 orthogonal update: Q[0..m, k0..m] -= ((Q[0..m, k0..m] * V) * T) * V^T.
            for i in 0..m {
                let q_row = &q.data[i * m + k0..(i + 1) * m];
                let y1_row = &mut y1_buf[i * b..(i + 1) * b];
                for (s, slot) in y1_row.iter_mut().enumerate() {
                    *slot = dot_unrolled4(&q_row[s..], &v_panel[s * m + k0 + s..s * m + m]);
                }
                let y2_row = &mut y2_buf[i * b..(i + 1) * b];
                for s in 0..b {
                    let mut acc = 0.0_f64;
                    for (p, &y1_p) in y1_row.iter().enumerate().take(s + 1) {
                        acc += y1_p * t_mat[p * TILE_DIM + s];
                    }
                    y2_row[s] = acc;
                }
            }
            for i0 in (0..m).step_by(TILE_DIM) {
                let i1 = (i0 + TILE_DIM).min(m);
                for j0 in (0..panel_rows).step_by(TILE_WIDE) {
                    let j1 = (j0 + TILE_WIDE).min(panel_rows);
                    let s_lim = b.min(j1);
                    let mut i = i0;
                    while i + 4 <= i1 {
                        let (q_head, q_rest0) = q.data.split_at_mut((i + 1) * m);
                        let q0 = &mut q_head[i * m + k0 + j0..i * m + k0 + j1];
                        let (q1_row, q_rest1) = q_rest0.split_at_mut(m);
                        let q1 = &mut q1_row[k0 + j0..k0 + j1];
                        let (q2_row, q_rest2) = q_rest1.split_at_mut(m);
                        let q2 = &mut q2_row[k0 + j0..k0 + j1];
                        let q3 = &mut q_rest2[k0 + j0..k0 + j1];

                        let y0 = &y2_buf[i * b..i * b + s_lim];
                        let y1 = &y2_buf[(i + 1) * b..(i + 1) * b + s_lim];
                        let y2 = &y2_buf[(i + 2) * b..(i + 2) * b + s_lim];
                        let y3 = &y2_buf[(i + 3) * b..(i + 3) * b + s_lim];

                        for s in 0..s_lim {
                            let c0 = y0[s];
                            let c1 = y1[s];
                            let c2 = y2[s];
                            let c3 = y3[s];
                            if c0 == 0.0 && c1 == 0.0 && c2 == 0.0 && c3 == 0.0 {
                                continue;
                            }
                            let j_start = j0.max(s);
                            let off = j_start - j0;
                            let v_slice = &v_panel[s * m + k0 + j_start..s * m + k0 + j1];
                            let (v_ch, v_rem) = v_slice.as_chunks::<4>();
                            let (q0_ch, q0_rem) = q0[off..].as_chunks_mut::<4>();
                            let (q1_ch, q1_rem) = q1[off..].as_chunks_mut::<4>();
                            let (q2_ch, q2_rem) = q2[off..].as_chunks_mut::<4>();
                            let (q3_ch, q3_rem) = q3[off..].as_chunks_mut::<4>();
                            for idx in 0..v_ch.len() {
                                let vc = v_ch[idx];
                                q0_ch[idx][0] -= c0 * vc[0];
                                q0_ch[idx][1] -= c0 * vc[1];
                                q0_ch[idx][2] -= c0 * vc[2];
                                q0_ch[idx][3] -= c0 * vc[3];

                                q1_ch[idx][0] -= c1 * vc[0];
                                q1_ch[idx][1] -= c1 * vc[1];
                                q1_ch[idx][2] -= c1 * vc[2];
                                q1_ch[idx][3] -= c1 * vc[3];

                                q2_ch[idx][0] -= c2 * vc[0];
                                q2_ch[idx][1] -= c2 * vc[1];
                                q2_ch[idx][2] -= c2 * vc[2];
                                q2_ch[idx][3] -= c2 * vc[3];

                                q3_ch[idx][0] -= c3 * vc[0];
                                q3_ch[idx][1] -= c3 * vc[1];
                                q3_ch[idx][2] -= c3 * vc[2];
                                q3_ch[idx][3] -= c3 * vc[3];
                            }
                            for idx in 0..v_rem.len() {
                                let vv = v_rem[idx];
                                q0_rem[idx] -= c0 * vv;
                                q1_rem[idx] -= c1 * vv;
                                q2_rem[idx] -= c2 * vv;
                                q3_rem[idx] -= c3 * vv;
                            }
                        }
                        i += 4;
                    }
                    while i < i1 {
                        let q_dst = &mut q.data[i * m + k0 + j0..i * m + k0 + j1];
                        let y2_row = &y2_buf[i * b..i * b + s_lim];
                        for (s, &y2_is) in y2_row.iter().enumerate() {
                            if y2_is != 0.0 {
                                let j_start = j0.max(s);
                                let off = j_start - j0;
                                axpy_neg_unrolled4(
                                    &mut q_dst[off..],
                                    y2_is,
                                    &v_panel[s * m + k0 + j_start..s * m + k0 + j1],
                                );
                            }
                        }
                        i += 1;
                    }
                }
            }
        }

        Ok(Self { q, r })
    }

    /// Solve linear least squares $\min_x \|A x - b\|_2$ via $R_{1:n,1:n} x = (Q^\top b)_{1:n}$.
    pub fn solve_least_squares(&self, b: &[f64]) -> Result<Vec<f64>> {
        let m = self.r.rows;
        let n = self.r.cols;
        if b.len() != m {
            return Err(MatchmedError::DimensionMismatch {
                expected: m.to_string(),
                actual: b.len().to_string(),
            });
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(MatchmedError::InvalidParameter {
                name: "b",
                message: "RHS vector contains non-finite value".to_string(),
            });
        }
        let mut max_diag = 0.0_f64;
        for i in 0..n {
            let d = self.r.data[i * n + i].abs();
            if d > max_diag {
                max_diag = d;
            }
        }
        let diag_tol = (1e-13 * max_diag).max(1e-300);
        let qtb = self.q.mat_t_vec(b)?;
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let diag = self.r.data[i * n + i];
            if !diag.is_finite() || diag.abs() <= diag_tol {
                return Err(MatchmedError::SingularMatrix {
                    pivot_index: i,
                    pivot_abs: diag.abs(),
                });
            }
            let mut acc = KahanAccumulator::new();
            for (j, &xj) in x.iter().enumerate().take(n).skip(i + 1) {
                acc.add(self.r.data[i * n + j] * xj);
            }
            x[i] = (qtb[i] - acc.sum()) / diag;
        }
        Ok(x)
    }
}

/// Eigen-decomposition of a real symmetric matrix $A = V \Lambda V^\top$.
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetricEigen {
    /// Eigenvalues sorted in descending order.
    pub eigenvalues: Vec<f64>,
    /// Columns are unit eigenvectors corresponding to `eigenvalues`.
    pub eigenvectors: DenseMatrix,
    /// Number of Jacobi sweeps executed.
    pub sweeps: usize,
}

/// Compute all eigenvalues and eigenvectors of a real symmetric matrix via cyclic Jacobi rotations.
pub fn jacobi_eigen_symmetric(
    a: &DenseMatrix,
    tol: f64,
    max_sweeps: usize,
) -> Result<SymmetricEigen> {
    if a.rows != a.cols || a.rows == 0 {
        return Err(MatchmedError::DimensionMismatch {
            expected: "non-empty square symmetric matrix".to_string(),
            actual: format!("{}x{}", a.rows, a.cols),
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "tol",
            message: "tolerance must be finite and > 0".to_string(),
        });
    }
    let n = a.rows;
    if a.data.iter().any(|v| !v.is_finite()) {
        return Err(MatchmedError::InvalidParameter {
            name: "a",
            message: "matrix contains non-finite value".to_string(),
        });
    }
    let mut mat = a.data.clone();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            mat[i * n + j] = avg;
            mat[j * n + i] = avg;
        }
    }
    // Store eigenvectors transposed (row p = eigenvector p) during sweeps so Givens rotations
    // stream over two contiguous unit-stride rows instead of strided columns.
    let mut vecs_t = vec![0.0_f64; n * n];
    for i in 0..n {
        vecs_t[i * n + i] = 1.0;
    }

    let mut sweeps = 0usize;
    let mut converged = false;
    for sweep in 0..max_sweeps {
        sweeps = sweep + 1;
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = mat[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol {
                    continue;
                }
                let app = mat[p * n + p];
                let aqq = mat[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let hyp = tau.hypot(1.0);
                let t = if tau >= 0.0 {
                    1.0 / (tau + hyp)
                } else {
                    -1.0 / (-tau + hyp)
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                mat[p * n + p] = app - t * apq;
                mat[q * n + q] = aqq + t * apq;
                mat[p * n + q] = 0.0;

                // Update strict upper triangle only (p < q):
                // 1) 0 <= r < p: entries (r, p) and (r, q)
                for r in 0..p {
                    let arp = mat[r * n + p];
                    let arq = mat[r * n + q];
                    mat[r * n + p] = c * arp - s * arq;
                    mat[r * n + q] = s * arp + c * arq;
                }
                // 2) p < r < q: entries (p, r) and (r, q)
                for r in (p + 1)..q {
                    let apr = mat[p * n + r];
                    let arq = mat[r * n + q];
                    mat[p * n + r] = c * apr - s * arq;
                    mat[r * n + q] = s * apr + c * arq;
                }
                // 3) q < r < n: contiguous unit-stride rows p and q!
                if q + 1 < n {
                    let (head_m, tail_m) = mat.split_at_mut(q * n);
                    let row_p_tail = &mut head_m[p * n + (q + 1)..(p + 1) * n];
                    let row_q_tail = &mut tail_m[(q + 1)..n];
                    for (mp, mq) in row_p_tail.iter_mut().zip(row_q_tail.iter_mut()) {
                        let arp = *mp;
                        let arq = *mq;
                        *mp = c * arp - s * arq;
                        *mq = s * arp + c * arq;
                    }
                }

                // Unit-stride Givens rotation on transposed eigenvector rows p and q.
                let (v_head, v_tail) = vecs_t.split_at_mut(q * n);
                let vp = &mut v_head[p * n..(p + 1) * n];
                let vq = &mut v_tail[..n];
                let (vp_ch, vp_rem) = vp.as_chunks_mut::<4>();
                let (vq_ch, vq_rem) = vq.as_chunks_mut::<4>();
                for (cp, cq) in vp_ch.iter_mut().zip(vq_ch.iter_mut()) {
                    for lane in 0..4 {
                        let rp = cp[lane];
                        let rq = cq[lane];
                        cp[lane] = c * rp - s * rq;
                        cq[lane] = s * rp + c * rq;
                    }
                }
                for (rp_slot, rq_slot) in vp_rem.iter_mut().zip(vq_rem.iter_mut()) {
                    let rp = *rp_slot;
                    let rq = *rq_slot;
                    *rp_slot = c * rp - s * rq;
                    *rq_slot = s * rp + c * rq;
                }
            }
        }
        if max_off <= tol {
            converged = true;
            break;
        }
    }

    if !converged && n > 1 {
        return Err(MatchmedError::NonConvergence {
            algorithm: "jacobi_eigen_symmetric",
            max_steps: max_sweeps,
        });
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (mat[i * n + i], i)).collect();
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut eigenvalues = Vec::with_capacity(n);
    let mut sorted_vecs = DenseMatrix::zeros(n, n);
    for (new_col, &(eval, old_row)) in pairs.iter().enumerate() {
        eigenvalues.push(eval);
        let src = &vecs_t[old_row * n..(old_row + 1) * n];
        for (row, &val) in src.iter().enumerate() {
            sorted_vecs.data[row * n + new_col] = val;
        }
    }

    Ok(SymmetricEigen {
        eigenvalues,
        eigenvectors: sorted_vecs,
        sweeps,
    })
}

/// Compressed Sparse Row (CSR) matrix for large sparse matching/incidence operators.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    rows: usize,
    cols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Construct a CSR matrix from `(row, col, val)` triplets (summing duplicates)
    /// using flat counting-sort staging (zero nested `Vec<Vec<...>>` allocations).
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self> {
        let mut counts = vec![0usize; rows];
        let mut total_nonzero = 0usize;
        for &(r, c, v) in triplets {
            if r >= rows || c >= cols {
                return Err(MatchmedError::DimensionMismatch {
                    expected: format!("index < ({rows}, {cols})"),
                    actual: format!("({r}, {c})"),
                });
            }
            if !v.is_finite() {
                return Err(MatchmedError::InvalidParameter {
                    name: "triplets",
                    message: "CSR matrix value must be finite".to_string(),
                });
            }
            if v != 0.0 {
                counts[r] += 1;
                total_nonzero += 1;
            }
        }

        let mut offsets = vec![0usize; rows + 1];
        for r in 0..rows {
            offsets[r + 1] = offsets[r] + counts[r];
        }
        let mut write_pos = offsets[..rows].to_vec();
        let mut flat_entries = vec![(0usize, 0.0_f64); total_nonzero];
        for &(r, c, v) in triplets {
            if v != 0.0 {
                let dst = write_pos[r];
                flat_entries[dst] = (c, v);
                write_pos[r] = dst + 1;
            }
        }

        let mut row_ptr = Vec::with_capacity(rows + 1);
        let mut col_idx = Vec::with_capacity(total_nonzero);
        let mut values = Vec::with_capacity(total_nonzero);
        row_ptr.push(0);
        for r in 0..rows {
            let bucket = &mut flat_entries[offsets[r]..offsets[r + 1]];
            bucket.sort_unstable_by_key(|&(c, _)| c);
            let mut idx = 0;
            while idx < bucket.len() {
                let c = bucket[idx].0;
                let mut sum = KahanAccumulator::new();
                while idx < bucket.len() && bucket[idx].0 == c {
                    sum.add(bucket[idx].1);
                    idx += 1;
                }
                let val = sum.sum();
                if val != 0.0 {
                    col_idx.push(c);
                    values.push(val);
                }
            }
            row_ptr.push(col_idx.len());
        }
        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Number of stored non-zero entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Compute sparse matrix-vector product $y = A x$ into a pre-allocated slice `y`
    /// using 4x unrolled inner reductions (zero heap allocations).
    pub fn matvec_into(&self, x: &[f64], y: &mut [f64]) -> Result<()> {
        if x.len() != self.cols {
            return Err(MatchmedError::DimensionMismatch {
                expected: self.cols.to_string(),
                actual: x.len().to_string(),
            });
        }
        if y.len() != self.rows {
            return Err(MatchmedError::DimensionMismatch {
                expected: self.rows.to_string(),
                actual: y.len().to_string(),
            });
        }
        for (r, yr) in y.iter_mut().enumerate().take(self.rows) {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            let vals = &self.values[start..end];
            let cols = &self.col_idx[start..end];

            let mut a0 = 0.0_f64;
            let mut a1 = 0.0_f64;
            let mut a2 = 0.0_f64;
            let mut a3 = 0.0_f64;
            let (v_chunks, v_rem) = vals.as_chunks::<4>();
            let (c_chunks, c_rem) = cols.as_chunks::<4>();
            for (vc, cc) in v_chunks.iter().zip(c_chunks.iter()) {
                a0 += vc[0] * x[cc[0]];
                a1 += vc[1] * x[cc[1]];
                a2 += vc[2] * x[cc[2]];
                a3 += vc[3] * x[cc[3]];
            }
            let mut tail = 0.0_f64;
            for (&vv, &cc) in v_rem.iter().zip(c_rem.iter()) {
                tail += vv * x[cc];
            }
            *yr = ((a0 + a1) + (a2 + a3)) + tail;
        }
        Ok(())
    }

    /// Compute sparse matrix-vector product $y = A x$.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut y = vec![0.0_f64; self.rows];
        self.matvec_into(x, &mut y)?;
        Ok(y)
    }

    /// Compute sparse transpose matrix-vector product $y = A^\top x$.
    pub fn mat_t_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.rows {
            return Err(MatchmedError::DimensionMismatch {
                expected: self.rows.to_string(),
                actual: x.len().to_string(),
            });
        }
        let mut accs = vec![KahanAccumulator::new(); self.cols];
        for (r, &xr) in x.iter().enumerate() {
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                accs[self.col_idx[k]].add(self.values[k] * xr);
            }
        }
        Ok(accs.into_iter().map(|a| a.sum()).collect())
    }
}

/// Solution of a linear program $\max c^\top x \text{ s.t. } A x \le b, x \ge 0$.
#[derive(Debug, Clone, PartialEq)]
pub struct SimplexResult {
    /// Optimal primal decision vector $x^* \ge 0$.
    pub x: Vec<f64>,
    /// Optimal objective value $c^\top x^*$.
    pub objective: f64,
    /// Total simplex pivot iterations executed (Phase I + Phase II).
    pub iterations: usize,
}

/// Solve $\max c^\top x$ subject to $A x \le b$, $x \ge 0$ via exact Two-Phase Simplex with Bland's rule.
///
/// Directly supports Rothblum's (1992) stability polytope LP (where stability inequalities
/// $-\sum q_h x_{d,h'} - \sum x_{d',h} \le -q_h$ have negative RHS entries handled in Phase I).
pub fn simplex_maximize(
    c: &[f64],
    a: &DenseMatrix,
    b: &[f64],
    max_iters: usize,
) -> Result<SimplexResult> {
    let m = a.rows();
    let n = a.cols();
    if n == 0 || m == 0 {
        return Err(MatchmedError::EmptyMarket {
            reason: "LP requires at least 1 variable and 1 constraint".to_string(),
        });
    }
    if c.len() != n {
        return Err(MatchmedError::DimensionMismatch {
            expected: n.to_string(),
            actual: c.len().to_string(),
        });
    }
    if b.len() != m {
        return Err(MatchmedError::DimensionMismatch {
            expected: m.to_string(),
            actual: b.len().to_string(),
        });
    }
    if c.iter().any(|v| !v.is_finite()) {
        return Err(MatchmedError::InvalidParameter {
            name: "c",
            message: "objective vector contains non-finite value".to_string(),
        });
    }
    if a.data.iter().any(|v| !v.is_finite()) {
        return Err(MatchmedError::InvalidParameter {
            name: "a",
            message: "constraint matrix contains non-finite value".to_string(),
        });
    }

    const EPS: f64 = 1e-10;
    let mut neg_rows: Vec<usize> = Vec::new();
    for (i, &bi) in b.iter().enumerate() {
        if !bi.is_finite() {
            return Err(MatchmedError::InvalidParameter {
                name: "b",
                message: "RHS contains non-finite value".to_string(),
            });
        }
        if bi < -EPS {
            neg_rows.push(i);
        }
    }

    let n_art = neg_rows.len();
    let total_vars = n + m + n_art;
    let width = total_vars + 1;
    let mut tab = vec![0.0_f64; (m + 1) * width];
    let mut basis = vec![0usize; m];

    let mut art_idx = 0usize;
    for i in 0..m {
        if b[i] < -EPS {
            for j in 0..n {
                tab[i * width + j] = -a.data[i * n + j];
            }
            tab[i * width + (n + i)] = -1.0;
            let art_col = n + m + art_idx;
            tab[i * width + art_col] = 1.0;
            tab[i * width + total_vars] = -b[i];
            basis[i] = art_col;
            art_idx += 1;
        } else {
            for j in 0..n {
                tab[i * width + j] = a.data[i * n + j];
            }
            tab[i * width + (n + i)] = 1.0;
            tab[i * width + total_vars] = b[i].max(0.0);
            basis[i] = n + i;
        }
    }

    let mut total_iters = 0usize;

    if n_art > 0 {
        for j in (n + m)..total_vars {
            tab[m * width + j] = 1.0;
        }
        for i in 0..m {
            if basis[i] >= n + m {
                let (before_obj, obj_row) = tab.split_at_mut(m * width);
                let row_i = &before_obj[i * width..(i + 1) * width];
                axpy_neg_unrolled4(obj_row, 1.0, row_i);
            }
        }
        run_simplex_pivots(
            &mut tab,
            &mut basis,
            m,
            total_vars,
            max_iters,
            &mut total_iters,
        )?;
        let phase1_obj = tab[m * width + total_vars];
        if phase1_obj.abs() > 1e-7 {
            return Err(MatchmedError::InvalidParameter {
                name: "constraints",
                message: format!("LP is infeasible (Phase I residual = {phase1_obj:.3e})"),
            });
        }
        for i in 0..m {
            if basis[i] >= n + m {
                if let Some(enter) = (0..(n + m)).find(|&col| tab[i * width + col].abs() > EPS) {
                    pivot_tableau(&mut tab, m, width, i, enter);
                    basis[i] = enter;
                }
            }
        }
    }

    let p2_vars = n + m;
    let p2_width = p2_vars + 1;
    let mut tab2 = vec![0.0_f64; (m + 1) * p2_width];
    let mut basis2 = basis;
    for i in 0..m {
        for j in 0..p2_vars {
            tab2[i * p2_width + j] = tab[i * width + j];
        }
        tab2[i * p2_width + p2_vars] = tab[i * width + total_vars];
    }
    for (j, &cj) in c.iter().enumerate() {
        tab2[m * p2_width + j] = -cj;
    }
    for i in 0..m {
        let bv = basis2[i];
        if bv < p2_vars {
            let coef = tab2[m * p2_width + bv];
            if coef.abs() > 1e-15 {
                let (before_obj, obj_row) = tab2.split_at_mut(m * p2_width);
                let row_i = &before_obj[i * p2_width..(i + 1) * p2_width];
                axpy_neg_unrolled4(obj_row, coef, row_i);
            }
        }
    }

    run_simplex_pivots(
        &mut tab2,
        &mut basis2,
        m,
        p2_vars,
        max_iters,
        &mut total_iters,
    )?;

    let mut x = vec![0.0_f64; n];
    for (i, &bv) in basis2.iter().enumerate() {
        if bv < n {
            x[bv] = tab2[i * p2_width + p2_vars].max(0.0);
        }
    }
    let mut obj_acc = KahanAccumulator::new();
    for (&cj, &xj) in c.iter().zip(x.iter()) {
        obj_acc.add(cj * xj);
    }

    Ok(SimplexResult {
        x,
        objective: obj_acc.sum(),
        iterations: total_iters,
    })
}

fn pivot_tableau(tab: &mut [f64], m: usize, width: usize, leave_row: usize, enter_col: usize) {
    let inv_pivot = 1.0 / tab[leave_row * width + enter_col];
    scale_unrolled4(
        &mut tab[leave_row * width..(leave_row + 1) * width],
        inv_pivot,
    );
    tab[leave_row * width + enter_col] = 1.0;

    let (before_leave, from_leave) = tab.split_at_mut(leave_row * width);
    let (leave_slice, after_leave) = from_leave.split_at_mut(width);

    for row in before_leave.chunks_exact_mut(width) {
        let factor = row[enter_col];
        if factor.abs() > 1e-16 {
            axpy_neg_unrolled4(row, factor, leave_slice);
            row[enter_col] = 0.0;
        }
    }
    let rem_rows = m - leave_row;
    for row in after_leave.chunks_exact_mut(width).take(rem_rows) {
        let factor = row[enter_col];
        if factor.abs() > 1e-16 {
            axpy_neg_unrolled4(row, factor, leave_slice);
            row[enter_col] = 0.0;
        }
    }
}

fn run_simplex_pivots(
    tab: &mut [f64],
    basis: &mut [usize],
    m: usize,
    num_vars: usize,
    max_iters: usize,
    total_iters: &mut usize,
) -> Result<()> {
    const EPS: f64 = 1e-10;
    let width = num_vars + 1;
    loop {
        let mut enter_col: Option<usize> = None;
        for j in 0..num_vars {
            if tab[m * width + j] < -EPS {
                enter_col = Some(j);
                break;
            }
        }
        let Some(enter) = enter_col else {
            return Ok(());
        };
        if *total_iters >= max_iters {
            return Err(MatchmedError::NonConvergence {
                algorithm: "simplex_maximize",
                max_steps: max_iters,
            });
        }
        let mut leave_row: Option<usize> = None;
        let mut best_ratio = f64::INFINITY;
        for i in 0..m {
            let a_ij = tab[i * width + enter];
            if a_ij > EPS {
                let ratio = tab[i * width + num_vars] / a_ij;
                if ratio < best_ratio - 1e-12
                    || ((ratio - best_ratio).abs() <= 1e-12
                        && leave_row.is_none_or(|lr| basis[i] < basis[lr]))
                {
                    best_ratio = ratio;
                    leave_row = Some(i);
                }
            }
        }
        let Some(leave) = leave_row else {
            return Err(MatchmedError::InvalidParameter {
                name: "objective",
                message: "LP objective is unbounded".to_string(),
            });
        };
        pivot_tableau(tab, m, width, leave, enter);
        basis[leave] = enter;
        *total_iters += 1;
    }
}

/// Numerically stable $\log \sum_i \exp(x_i)$.
pub fn log_sum_exp(xs: &[f64]) -> Result<f64> {
    if xs.is_empty() {
        return Err(MatchmedError::InvalidParameter {
            name: "xs",
            message: "log_sum_exp requires at least one element".to_string(),
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for &x in xs {
        if x.is_nan() {
            return Err(MatchmedError::InvalidParameter {
                name: "xs",
                message: "NaN encountered in log_sum_exp".to_string(),
            });
        }
        if x > max_val {
            max_val = x;
        }
    }
    if max_val.is_infinite() {
        return Ok(max_val);
    }
    let mut acc = KahanAccumulator::new();
    for &x in xs {
        acc.add((x - max_val).exp());
    }
    Ok(max_val + acc.sum().ln())
}

/// In-place Gaussian elimination with scaled partial pivoting using caller-owned buffers
/// (`mat` of size `n * n`, `rhs` of size `n`, `row_scale` of size `n`, writing solution into `x_out`).
fn solve_linear_system_in_place(
    n: usize,
    mat: &mut [f64],
    rhs: &mut [f64],
    row_scale: &mut [f64],
    x_out: &mut [f64],
) -> Result<()> {
    if rhs.iter().take(n).any(|v| !v.is_finite()) {
        return Err(MatchmedError::InvalidParameter {
            name: "b",
            message: "RHS vector contains non-finite value".to_string(),
        });
    }
    for (i, scale) in row_scale.iter_mut().enumerate().take(n) {
        let mut max_abs = 0.0_f64;
        for &val in &mat[i * n..(i + 1) * n] {
            let v = val.abs();
            if !v.is_finite() {
                return Err(MatchmedError::InvalidParameter {
                    name: "a",
                    message: "matrix contains non-finite value".to_string(),
                });
            }
            if v > max_abs {
                max_abs = v;
            }
        }
        if max_abs <= 1e-300 {
            return Err(MatchmedError::SingularMatrix {
                pivot_index: i,
                pivot_abs: max_abs,
            });
        }
        *scale = max_abs;
    }

    for k in 0..n {
        let mut pivot_row = k;
        let mut best_ratio = -1.0_f64;
        for i in k..n {
            let ratio = mat[i * n + k].abs() / row_scale[i];
            if ratio > best_ratio {
                best_ratio = ratio;
                pivot_row = i;
            }
        }
        let pivot_val = mat[pivot_row * n + k];
        if pivot_val.abs() <= 1e-14 * row_scale[pivot_row] {
            return Err(MatchmedError::SingularMatrix {
                pivot_index: k,
                pivot_abs: pivot_val.abs(),
            });
        }
        if pivot_row != k {
            for j in k..n {
                mat.swap(k * n + j, pivot_row * n + j);
            }
            rhs.swap(k, pivot_row);
            row_scale.swap(k, pivot_row);
        }

        let pivot = mat[k * n + k];
        let rhs_k = rhs[k];
        let (top, bottom) = mat.split_at_mut((k + 1) * n);
        let pivot_tail = &top[k * n + (k + 1)..(k + 1) * n];
        for (offset, row_i) in bottom.chunks_exact_mut(n).enumerate() {
            let i = k + 1 + offset;
            let factor = row_i[k] / pivot;
            row_i[k] = 0.0;
            axpy_neg_unrolled4(&mut row_i[(k + 1)..n], factor, pivot_tail);
            rhs[i] -= factor * rhs_k;
        }
    }

    for i in (0..n).rev() {
        let u_tail = &mat[i * n + (i + 1)..(i + 1) * n];
        let dot = dot_unrolled4(u_tail, &x_out[(i + 1)..n]);
        x_out[i] = (rhs[i] - dot) / mat[i * n + i];
    }
    Ok(())
}

/// Solve the linear system $A x = b$ using Gaussian elimination with scaled partial pivoting.
pub fn solve_linear_system(a: &DenseMatrix, b: &[f64]) -> Result<Vec<f64>> {
    if a.rows != a.cols || a.rows == 0 {
        return Err(MatchmedError::DimensionMismatch {
            expected: "non-empty square matrix".to_string(),
            actual: format!("{}x{}", a.rows, a.cols),
        });
    }
    let n = a.rows;
    if b.len() != n {
        return Err(MatchmedError::DimensionMismatch {
            expected: n.to_string(),
            actual: b.len().to_string(),
        });
    }

    let mut mat = a.data.clone();
    let mut rhs = b.to_vec();
    let mut row_scale = vec![0.0_f64; n];
    let mut x = vec![0.0_f64; n];
    solve_linear_system_in_place(n, &mut mat, &mut rhs, &mut row_scale, &mut x)?;
    Ok(x)
}

/// Fit ordinary least squares $y = X \beta + \varepsilon$ with exact $df = n - p$ and HC3 SEs.
pub fn ols_fit(x: &DenseMatrix, y: &[f64]) -> Result<OlsResult> {
    let (res, _, _) = ols_fit_with_inv(x, y)?;
    Ok(res)
}

fn ols_fit_with_inv(x: &DenseMatrix, y: &[f64]) -> Result<(OlsResult, DenseMatrix, Vec<f64>)> {
    let n = x.rows();
    let p = x.cols();
    if p == 0 || n <= p {
        return Err(MatchmedError::InvalidParameter {
            name: "design_matrix",
            message: format!("need n > p > 0 observations, got n={n}, p={p}"),
        });
    }
    if y.len() != n {
        return Err(MatchmedError::DimensionMismatch {
            expected: n.to_string(),
            actual: y.len().to_string(),
        });
    }
    if x.data.iter().any(|v| !v.is_finite()) {
        return Err(MatchmedError::InvalidParameter {
            name: "x",
            message: "design matrix contains non-finite value".to_string(),
        });
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(MatchmedError::InvalidParameter {
            name: "y",
            message: "response vector contains non-finite value".to_string(),
        });
    }

    // In-place thin Householder QR in column-major layout: O(n p^2) time, O(n p) memory,
    // conditioning O(kappa(X)) rather than O(kappa(X)^2) from normal equations.
    // Switches to Compact WY blocked thin QR (PANEL = 32) whenever p > 64 and n > 64.
    let mut r_cols = vec![0.0_f64; p * n];
    if p > DENSE_BLOCK_THRESHOLD && n > DENSE_BLOCK_THRESHOLD {
        for i0 in (0..n).step_by(TILE_DIM) {
            let i1 = (i0 + TILE_DIM).min(n);
            for j0 in (0..p).step_by(TILE_DIM) {
                let j1 = (j0 + TILE_DIM).min(p);
                for i in i0..i1 {
                    let row = &x.data[i * p + j0..i * p + j1];
                    for (jj, &val) in row.iter().enumerate() {
                        r_cols[(j0 + jj) * n + i] = val;
                    }
                }
            }
        }
    } else {
        for i in 0..n {
            let row = &x.data[i * p..(i + 1) * p];
            for (j, &val) in row.iter().enumerate() {
                r_cols[j * n + i] = val;
            }
        }
    }
    let mut col_norms = vec![0.0_f64; p];
    for (j, slot) in col_norms.iter_mut().enumerate().take(p) {
        let col = &r_cols[j * n..(j + 1) * n];
        let max_abs = col.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_abs == 0.0 {
            return Err(MatchmedError::SingularMatrix {
                pivot_index: j,
                pivot_abs: 0.0,
            });
        }
        let inv_s = 1.0 / max_abs;
        let scaled_sq: f64 = col.iter().map(|&v| (v * inv_s) * (v * inv_s)).sum();
        *slot = max_abs * scaled_sq.sqrt();
    }

    let mut qty = y.to_vec();

    if p <= DENSE_BLOCK_THRESHOLD || n <= DENSE_BLOCK_THRESHOLD {
        let mut v_buf = vec![0.0_f64; n];
        for k in 0..p {
            let len = n - k;
            let v = &mut v_buf[..len];
            let col_k = &r_cols[k * n + k..(k + 1) * n];
            let mut max_abs = 0.0_f64;
            for (dst, &val) in v.iter_mut().zip(col_k.iter()) {
                *dst = val;
                let av = val.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if max_abs == 0.0 {
                return Err(MatchmedError::SingularMatrix {
                    pivot_index: k,
                    pivot_abs: 0.0,
                });
            }
            scale_unrolled4(v, 1.0 / max_abs);
            let norm_scaled = sum_sq_unrolled4(v).sqrt();
            let alpha_scaled = if v[0] >= 0.0 {
                -norm_scaled
            } else {
                norm_scaled
            };
            v[0] -= alpha_scaled;
            let v_sq = sum_sq_unrolled4(v);
            let beta = if v_sq > 0.0 { 2.0 / v_sq } else { 0.0 };
            let alpha = alpha_scaled * max_abs;

            r_cols[k * n + k] = alpha;
            r_cols[k * n + k + 1..(k + 1) * n].fill(0.0);

            if beta > 0.0 {
                for j in (k + 1)..p {
                    let col_j = &mut r_cols[j * n + k..(j + 1) * n];
                    let scale = beta * dot_unrolled4(v, col_j);
                    axpy_neg_unrolled4(col_j, scale, v);
                }
                let y_tail = &mut qty[k..n];
                let scale_y = beta * dot_unrolled4(v, y_tail);
                axpy_neg_unrolled4(y_tail, scale_y, v);
            }
        }
    } else {
        // Compact WY blocked thin Householder QR on column-major r_cols (zero Q materialization).
        let mut v_panel = vec![0.0_f64; TILE_DIM * n];
        let mut t_mat = [0.0_f64; TILE_DIM * TILE_DIM];
        let mut tmp_w = [0.0_f64; TILE_DIM];
        let mut w1 = [0.0_f64; TILE_DIM];
        let mut w2 = [0.0_f64; TILE_DIM];
        let mut w2_block = [[0.0_f64; TILE_DIM]; 4];

        for k0 in (0..p).step_by(TILE_DIM) {
            let k1 = (k0 + TILE_DIM).min(p);
            let b = k1 - k0;
            t_mat.fill(0.0);

            for s in 0..b {
                let k = k0 + s;
                v_panel[s * n + k0..s * n + k].fill(0.0);
                let mut max_abs = 0.0_f64;
                {
                    let col_k = &r_cols[k * n + k..(k + 1) * n];
                    let dst_v = &mut v_panel[s * n + k..s * n + n];
                    for (dst, &val) in dst_v.iter_mut().zip(col_k.iter()) {
                        *dst = val;
                        let av = val.abs();
                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                }
                if max_abs == 0.0 {
                    return Err(MatchmedError::SingularMatrix {
                        pivot_index: k,
                        pivot_abs: 0.0,
                    });
                }
                let beta = {
                    let v = &mut v_panel[s * n + k..s * n + n];
                    scale_unrolled4(v, 1.0 / max_abs);
                    let norm_scaled = sum_sq_unrolled4(v).sqrt();
                    let alpha_scaled = if v[0] >= 0.0 {
                        -norm_scaled
                    } else {
                        norm_scaled
                    };
                    v[0] -= alpha_scaled;
                    let v_sq = sum_sq_unrolled4(v);
                    let beta_val = if v_sq > 0.0 { 2.0 / v_sq } else { 0.0 };
                    let alpha = alpha_scaled * max_abs;
                    r_cols[k * n + k] = alpha;
                    r_cols[k * n + k + 1..(k + 1) * n].fill(0.0);
                    if beta_val > 0.0 {
                        for j in (k + 1)..k1 {
                            let col_j = &mut r_cols[j * n + k..(j + 1) * n];
                            let scale = beta_val * dot_unrolled4(v, col_j);
                            axpy_neg_unrolled4(col_j, scale, v);
                        }
                    }
                    beta_val
                };
                if beta == 0.0 {
                    v_panel[s * n + k..s * n + n].fill(0.0);
                    continue;
                }
                for (q_idx, slot) in tmp_w.iter_mut().enumerate().take(s) {
                    let dot = dot_unrolled4(
                        &v_panel[q_idx * n + k..q_idx * n + n],
                        &v_panel[s * n + k..s * n + n],
                    );
                    *slot = -beta * dot;
                }
                for row_t in 0..s {
                    let mut acc = 0.0_f64;
                    for (col_t, &w_val) in tmp_w.iter().enumerate().take(s).skip(row_t) {
                        acc += t_mat[row_t * TILE_DIM + col_t] * w_val;
                    }
                    t_mat[row_t * TILE_DIM + s] = acc;
                }
                t_mat[s * TILE_DIM + s] = beta;
            }

            // Apply Q_panel^T = I - V T^T V^T to trailing columns k1..p in 4-column blocks.
            let mut j = k1;
            while j + 4 <= p {
                let (head_r, rest0) = r_cols.split_at_mut((j + 1) * n);
                let col0 = &mut head_r[j * n + k0..(j + 1) * n];
                let (col1_full, rest1) = rest0.split_at_mut(n);
                let col1 = &mut col1_full[k0..n];
                let (col2_full, rest2) = rest1.split_at_mut(n);
                let col2 = &mut col2_full[k0..n];
                let col3 = &mut rest2[k0..n];

                let mut w1_4 = [[0.0_f64; TILE_DIM]; 4];
                for s in 0..b {
                    let vs = &v_panel[s * n + k0 + s..s * n + n];
                    w1_4[0][s] = dot_unrolled4(vs, &col0[s..]);
                    w1_4[1][s] = dot_unrolled4(vs, &col1[s..]);
                    w1_4[2][s] = dot_unrolled4(vs, &col2[s..]);
                    w1_4[3][s] = dot_unrolled4(vs, &col3[s..]);
                }
                for lane in 0..4 {
                    for s in 0..b {
                        let mut acc = 0.0_f64;
                        for q_idx in 0..=s {
                            acc += t_mat[q_idx * TILE_DIM + s] * w1_4[lane][q_idx];
                        }
                        w2_block[lane][s] = acc;
                    }
                }
                for s in 0..b {
                    let c0 = w2_block[0][s];
                    let c1 = w2_block[1][s];
                    let c2 = w2_block[2][s];
                    let c3 = w2_block[3][s];
                    let vs = &v_panel[s * n + k0 + s..s * n + n];
                    let (v_ch, v_rem) = vs.as_chunks::<4>();
                    let (r0_ch, r0_rem) = col0[s..].as_chunks_mut::<4>();
                    let (r1_ch, r1_rem) = col1[s..].as_chunks_mut::<4>();
                    let (r2_ch, r2_rem) = col2[s..].as_chunks_mut::<4>();
                    let (r3_ch, r3_rem) = col3[s..].as_chunks_mut::<4>();
                    for idx in 0..v_ch.len() {
                        let vc = v_ch[idx];
                        r0_ch[idx][0] -= c0 * vc[0];
                        r0_ch[idx][1] -= c0 * vc[1];
                        r0_ch[idx][2] -= c0 * vc[2];
                        r0_ch[idx][3] -= c0 * vc[3];

                        r1_ch[idx][0] -= c1 * vc[0];
                        r1_ch[idx][1] -= c1 * vc[1];
                        r1_ch[idx][2] -= c1 * vc[2];
                        r1_ch[idx][3] -= c1 * vc[3];

                        r2_ch[idx][0] -= c2 * vc[0];
                        r2_ch[idx][1] -= c2 * vc[1];
                        r2_ch[idx][2] -= c2 * vc[2];
                        r2_ch[idx][3] -= c2 * vc[3];

                        r3_ch[idx][0] -= c3 * vc[0];
                        r3_ch[idx][1] -= c3 * vc[1];
                        r3_ch[idx][2] -= c3 * vc[2];
                        r3_ch[idx][3] -= c3 * vc[3];
                    }
                    for idx in 0..v_rem.len() {
                        let vv = v_rem[idx];
                        r0_rem[idx] -= c0 * vv;
                        r1_rem[idx] -= c1 * vv;
                        r2_rem[idx] -= c2 * vv;
                        r3_rem[idx] -= c3 * vv;
                    }
                }
                j += 4;
            }
            while j < p {
                let col_j = &mut r_cols[j * n + k0..(j + 1) * n];
                for s in 0..b {
                    w1[s] = dot_unrolled4(&v_panel[s * n + k0 + s..s * n + n], &col_j[s..]);
                }
                for s in 0..b {
                    let mut acc = 0.0_f64;
                    for (q_idx, &w1_q) in w1.iter().enumerate().take(s + 1) {
                        acc += t_mat[q_idx * TILE_DIM + s] * w1_q;
                    }
                    w2[s] = acc;
                }
                for (s, &w2_s) in w2.iter().enumerate().take(b) {
                    if w2_s != 0.0 {
                        axpy_neg_unrolled4(
                            &mut col_j[s..],
                            w2_s,
                            &v_panel[s * n + k0 + s..s * n + n],
                        );
                    }
                }
                j += 1;
            }

            // Apply Q_panel^T to qty[k0..n].
            let y_tail = &mut qty[k0..n];
            for s in 0..b {
                w1[s] = dot_unrolled4(&v_panel[s * n + k0 + s..s * n + n], &y_tail[s..]);
            }
            for s in 0..b {
                let mut acc = 0.0_f64;
                for (q_idx, &w1_q) in w1.iter().enumerate().take(s + 1) {
                    acc += t_mat[q_idx * TILE_DIM + s] * w1_q;
                }
                w2[s] = acc;
            }
            for (s, &w2_s) in w2.iter().enumerate().take(b) {
                if w2_s != 0.0 {
                    axpy_neg_unrolled4(&mut y_tail[s..], w2_s, &v_panel[s * n + k0 + s..s * n + n]);
                }
            }
        }
    }

    // Scale-invariant column rank-deficiency check on R diagonal.
    for (j, &cnorm) in col_norms.iter().enumerate().take(p) {
        let diag = r_cols[j * n + j];
        if !diag.is_finite() || diag.abs() <= 1e-12 * cnorm {
            return Err(MatchmedError::SingularMatrix {
                pivot_index: j,
                pivot_abs: diag.abs(),
            });
        }
    }

    // Back-substitute R * beta = (Q^T y)[0..p].
    let mut beta = vec![0.0_f64; p];
    for i in (0..p).rev() {
        let mut acc = KahanAccumulator::new();
        for (j, &bj) in beta.iter().enumerate().take(p).skip(i + 1) {
            acc.add(r_cols[j * n + i] * bj);
        }
        beta[i] = (qty[i] - acc.sum()) / r_cols[i * n + i];
    }

    // Invert upper-triangular R into U = R^{-1} (row-major p x p), then (X^T X)^{-1} = U U^T.
    let mut u_inv = vec![0.0_f64; p * p];
    for col in 0..p {
        u_inv[col * p + col] = 1.0 / r_cols[col * n + col];
        for r in (0..col).rev() {
            let mut acc = KahanAccumulator::new();
            for k in (r + 1)..=col {
                acc.add(r_cols[k * n + r] * u_inv[k * p + col]);
            }
            u_inv[r * p + col] = -acc.sum() / r_cols[r * n + r];
        }
    }
    let mut xtx_inv = DenseMatrix::zeros(p, p);
    for j in 0..p {
        for k in j..p {
            let val = dot_unrolled4(
                &u_inv[j * p + k..(j + 1) * p],
                &u_inv[k * p + k..(k + 1) * p],
            );
            xtx_inv.data[j * p + k] = val;
            xtx_inv.data[k * p + j] = val;
        }
    }

    let y_mean = sum_unrolled4(y) / (n as f64);

    let mut rss_acc = KahanAccumulator::new();
    let mut tss_acc = KahanAccumulator::new();
    let mut raw_y2_acc = KahanAccumulator::new();
    let mut residuals = vec![0.0_f64; n];

    for i in 0..n {
        let x_row = &x.data[i * p..(i + 1) * p];
        let ei = y[i] - dot_unrolled4(x_row, &beta);
        residuals[i] = ei;
        rss_acc.add(ei * ei);
        let dy = y[i] - y_mean;
        tss_acc.add(dy * dy);
        raw_y2_acc.add(y[i] * y[i]);
    }

    let df_resid = n - p;
    let rss = rss_acc.sum();
    let tss = tss_acc.sum();
    let raw_y2 = raw_y2_acc.sum();
    let sigma2 = rss / (df_resid as f64);

    // Detect an intercept column of ones in any column position.
    let has_intercept = (0..p).any(|j| (0..n).all(|i| (x.data[i * p + j] - 1.0).abs() <= 1e-12));

    let (r_squared, adj_r_squared) = if has_intercept {
        let r2 = if tss > 0.0 { 1.0 - rss / tss } else { 0.0 };
        let adj_r2 = if n > 1 && tss > 0.0 {
            1.0 - (1.0 - r2) * ((n - 1) as f64) / (df_resid as f64)
        } else {
            0.0
        };
        (r2, adj_r2)
    } else {
        // Uncentered R^2 and adjusted R^2 match Stata (`regress, noconstant`), R (`lm(y ~ 0 + X)`),
        // and statsmodels when no constant term is included in X.
        let r2 = if raw_y2 > 0.0 {
            1.0 - rss / raw_y2
        } else {
            0.0
        };
        let adj_r2 = if raw_y2 > 0.0 {
            1.0 - (1.0 - r2) * (n as f64) / (df_resid as f64)
        } else {
            0.0
        };
        (r2, adj_r2)
    };

    let mut classical_se = vec![0.0_f64; p];
    for (j, se_slot) in classical_se.iter_mut().enumerate().take(p) {
        *se_slot = (sigma2 * xtx_inv.data[j * p + j]).max(0.0).sqrt();
    }

    // HC1 meat: (n / (n - p)) * sum_i e_i^2 x_i x_i^T
    // HC3 meat: sum_i (e_i / (1 - h_ii))^2 * x_i x_i^T, with guaranteed non-negative
    // leverage h_ii = ||R^{-T} x_i||_2^2.
    // Transpose upper-triangular u_inv once so each leverage dot product is unit-stride SIMD.
    let mut u_inv_t = vec![0.0_f64; p * p];
    for l in 0..p {
        for j in 0..=l {
            u_inv_t[l * p + j] = u_inv[j * p + l];
        }
    }
    let hc1_scale = (n as f64) / (df_resid as f64);
    let mut meat_hc1 = DenseMatrix::zeros(p, p);
    let mut meat = DenseMatrix::zeros(p, p);
    let mut z_row = vec![0.0_f64; p];
    for (i, &res_i) in residuals.iter().enumerate().take(n) {
        let x_row = &x.data[i * p..(i + 1) * p];
        let w1 = hc1_scale * res_i * res_i;
        for (l, z_l) in z_row.iter_mut().enumerate().take(p) {
            *z_l = dot_unrolled4(&u_inv_t[l * p..l * p + l + 1], &x_row[..=l]);
        }
        let leverage = sum_sq_unrolled4(&z_row).clamp(0.0, 1.0 - 1e-12);
        let denom = 1.0 - leverage;
        let w = (res_i / denom) * (res_i / denom);
        for (j, &x_ij) in x_row.iter().enumerate().take(p) {
            let x_tail = &x_row[j..p];
            axpy_pos_unrolled4(
                &mut meat_hc1.data[j * p + j..(j + 1) * p],
                w1 * x_ij,
                x_tail,
            );
            axpy_pos_unrolled4(&mut meat.data[j * p + j..(j + 1) * p], w * x_ij, x_tail);
        }
    }
    for j in 0..p {
        for k in (j + 1)..p {
            meat_hc1.data[k * p + j] = meat_hc1.data[j * p + k];
            meat.data[k * p + j] = meat.data[j * p + k];
        }
    }

    // Sandwich diagonal: diag((X^T X)^-1 * meat * (X^T X)^-1) reusing z_row as scratch.
    let hc1_se = sandwich_diag_se_symmetric(&xtx_inv, &meat_hc1, p, &mut z_row);
    let hc3_se = sandwich_diag_se_symmetric(&xtx_inv, &meat, p, &mut z_row);
    let mut hc3_t_stats = vec![0.0; p];
    for j in 0..p {
        hc3_t_stats[j] = if hc3_se[j] > 0.0 {
            beta[j] / hc3_se[j]
        } else {
            0.0
        };
    }

    // Exact upper-tail F p-value I_{df2/(df1*F + df2)}(df2/2, df1/2) avoids 1 - f_cdf cancellation.
    let f_upper_tail = |f_val: f64, df1: f64, df2: f64| -> f64 {
        if f_val <= 0.0 {
            1.0
        } else {
            let z_up = df2 / (df1 * f_val + df2);
            regularized_incomplete_beta(0.5 * df2, 0.5 * df1, z_up).clamp(0.0, 1.0)
        }
    };

    let (f_stat, f_p_value) = if has_intercept && p > 1 && sigma2 > 0.0 {
        let df1 = (p - 1) as f64;
        let mss = (tss - rss).max(0.0);
        let f_val = (mss / df1) / sigma2;
        (f_val, f_upper_tail(f_val, df1, df_resid as f64))
    } else if !has_intercept && sigma2 > 0.0 {
        let df1 = p as f64;
        let mss = (raw_y2 - rss).max(0.0);
        let f_val = (mss / df1) / sigma2;
        (f_val, f_upper_tail(f_val, df1, df_resid as f64))
    } else {
        (0.0, 1.0)
    };

    Ok((
        OlsResult {
            coefficients: beta,
            classical_se,
            hc1_se,
            hc3_se,
            hc3_t_stats,
            df_resid,
            r_squared,
            adj_r_squared,
            residual_std_err: sigma2.max(0.0).sqrt(),
            f_stat,
            f_p_value,
        },
        xtx_inv,
        residuals,
    ))
}

/// Compute `sqrt(diag(xtx_inv * meat * xtx_inv))` for symmetric `xtx_inv` and symmetric `meat`
/// using caller-provided `row_m` scratch (zero matrix-transpose allocations).
fn sandwich_diag_se_symmetric(
    xtx_inv: &DenseMatrix,
    meat: &DenseMatrix,
    p: usize,
    row_m: &mut [f64],
) -> Vec<f64> {
    let mut se_out = vec![0.0_f64; p];
    for (j, se_slot) in se_out.iter_mut().enumerate().take(p) {
        let inv_row_j = &xtx_inv.data[j * p..(j + 1) * p];
        for (col, slot) in row_m.iter_mut().enumerate().take(p) {
            *slot = dot_unrolled4(inv_row_j, &meat.data[col * p..(col + 1) * p]);
        }
        *se_slot = dot_unrolled4(&row_m[..p], inv_row_j).max(0.0).sqrt();
    }
    se_out
}

/// Fit OLS with one-way Cameron-Gelbach-Miller (2011) CR1 cluster-robust standard errors
/// and exact $df = G - 1$ Student-$t$ inference.
pub fn ols_fit_clustered(
    x: &DenseMatrix,
    y: &[f64],
    clusters: &[usize],
) -> Result<ClusterOlsResult> {
    let n = x.rows();
    let p = x.cols();
    if clusters.len() != n {
        return Err(MatchmedError::DimensionMismatch {
            expected: n.to_string(),
            actual: clusters.len().to_string(),
        });
    }
    let (ols, xtx_inv, residuals) = ols_fit_with_inv(x, y)?;

    // Map arbitrary cluster IDs deterministically to contiguous 0..G indices.
    let mut unique_ids: Vec<usize> = clusters.to_vec();
    unique_ids.sort_unstable();
    unique_ids.dedup();
    let g = unique_ids.len();
    if g < 2 {
        return Err(MatchmedError::InvalidParameter {
            name: "clusters",
            message: format!("cluster-robust inference requires G >= 2 clusters, got {g}"),
        });
    }

    // Use O(1) direct table lookup when cluster IDs span a compact integer range, falling back
    // to binary search for arbitrary sparse IDs.
    let min_cid = unique_ids[0];
    let max_cid = unique_ids[g - 1];
    let span = max_cid.saturating_sub(min_cid);
    let mut cluster_scores = vec![0.0_f64; g * p];
    if span <= n.saturating_mul(4) {
        let mut dense_map = vec![0usize; span + 1];
        for (g_idx, &cid) in unique_ids.iter().enumerate() {
            dense_map[cid - min_cid] = g_idx;
        }
        for (i, (&ei, &cid)) in residuals.iter().zip(clusters.iter()).enumerate() {
            let x_row = &x.data[i * p..(i + 1) * p];
            let g_idx = dense_map[cid - min_cid];
            let score_row = &mut cluster_scores[g_idx * p..(g_idx + 1) * p];
            axpy_pos_unrolled4(score_row, ei, x_row);
        }
    } else {
        for (i, (&ei, &cid)) in residuals.iter().zip(clusters.iter()).enumerate() {
            let x_row = &x.data[i * p..(i + 1) * p];
            let g_idx = unique_ids.binary_search(&cid).unwrap_or(0);
            let score_row = &mut cluster_scores[g_idx * p..(g_idx + 1) * p];
            axpy_pos_unrolled4(score_row, ei, x_row);
        }
    }

    // Exact CR1 finite-sample DOF factor: (G / (G - 1)) * ((n - 1) / (n - p)).
    let cr1_scale = ((g as f64) / ((g - 1) as f64)) * (((n - 1) as f64) / (ols.df_resid as f64));
    let mut meat_cr1 = DenseMatrix::zeros(p, p);
    for g_idx in 0..g {
        let sg = &cluster_scores[g_idx * p..(g_idx + 1) * p];
        for (j, &sg_j) in sg.iter().enumerate().take(p) {
            axpy_pos_unrolled4(
                &mut meat_cr1.data[j * p + j..(j + 1) * p],
                cr1_scale * sg_j,
                &sg[j..p],
            );
        }
    }
    for j in 0..p {
        for k in (j + 1)..p {
            meat_cr1.data[k * p + j] = meat_cr1.data[j * p + k];
        }
    }

    let mut row_m = vec![0.0_f64; p];
    let cluster_se = sandwich_diag_se_symmetric(&xtx_inv, &meat_cr1, p, &mut row_m);
    let df_cluster = g - 1;
    let mut cluster_t_stats = vec![0.0; p];
    let mut cluster_p_values = vec![1.0; p];
    for j in 0..p {
        let t = if cluster_se[j] > 0.0 {
            ols.coefficients[j] / cluster_se[j]
        } else {
            0.0
        };
        cluster_t_stats[j] = t;
        cluster_p_values[j] = student_t_two_sided_pvalue(t, df_cluster)?;
    }

    Ok(ClusterOlsResult {
        ols,
        num_clusters: g,
        df_cluster,
        cluster_se,
        cluster_t_stats,
        cluster_p_values,
    })
}

/// Wilson score confidence interval for a binomial proportion `successes / trials`.
pub fn wilson_score_ci(successes: usize, trials: usize, z: f64) -> Result<(f64, f64)> {
    if trials == 0 {
        return Err(MatchmedError::InvalidParameter {
            name: "trials",
            message: "trials must be >= 1".to_string(),
        });
    }
    if successes > trials {
        return Err(MatchmedError::InvalidParameter {
            name: "successes",
            message: format!("successes ({successes}) exceeds trials ({trials})"),
        });
    }
    if !z.is_finite() || z <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "z",
            message: "critical value z must be finite and > 0".to_string(),
        });
    }
    let n = trials as f64;
    let p = (successes as f64) / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) / n) + z2 / (4.0 * n * n)).sqrt();
    Ok((
        (center - half).clamp(0.0, 1.0),
        (center + half).clamp(0.0, 1.0),
    ))
}

/// Hyndman-Fan Type 7 linear-interpolation quantile on a **sorted** non-empty slice.
pub fn quantile_type7(sorted: &[f64], p: f64) -> Result<f64> {
    if sorted.is_empty() {
        return Err(MatchmedError::InvalidParameter {
            name: "sorted",
            message: "cannot compute quantile of empty slice".to_string(),
        });
    }
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(MatchmedError::InvalidParameter {
            name: "p",
            message: format!("probability p must lie in [0, 1], got {p}"),
        });
    }
    let n = sorted.len();
    if n == 1 {
        return Ok(sorted[0]);
    }
    let h = p * ((n - 1) as f64);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    if lo == hi {
        Ok(sorted[lo])
    } else {
        let frac = h - (lo as f64);
        Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
    }
}

/// $O(n)$ Hyndman-Fan Type 7 quantile on an **unsorted** finite slice via `select_nth_unstable_by`.
///
/// Produces bit-for-bit identical results to `sort + quantile_type7` while avoiding $O(n \log n)$ sorting.
pub(crate) fn quantile_type7_unsorted(buf: &mut [f64], p: f64) -> Result<f64> {
    if buf.is_empty() {
        return Err(MatchmedError::InvalidParameter {
            name: "buf",
            message: "cannot compute quantile of empty slice".to_string(),
        });
    }
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(MatchmedError::InvalidParameter {
            name: "p",
            message: format!("probability p must lie in [0, 1], got {p}"),
        });
    }
    let n = buf.len();
    if n == 1 {
        return Ok(buf[0]);
    }
    if n <= 64 {
        buf.sort_unstable_by(f64::total_cmp);
        return quantile_type7(buf, p);
    }
    let h = p * ((n - 1) as f64);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    buf.select_nth_unstable_by(lo, f64::total_cmp);
    let v_lo = buf[lo];
    if lo == hi {
        Ok(v_lo)
    } else {
        let mut v_hi = buf[lo + 1];
        for &v in &buf[(lo + 2)..] {
            if v.total_cmp(&v_hi).is_lt() {
                v_hi = v;
            }
        }
        let frac = h - (lo as f64);
        Ok(v_lo + frac * (v_hi - v_lo))
    }
}

/// $O(n)$ simultaneous pair of Hyndman-Fan Type 7 quantiles (`p_lo <= p_hi`) on an unsorted finite slice.
pub(crate) fn quantile_type7_pair_unsorted(
    buf: &mut [f64],
    p_lo: f64,
    p_hi: f64,
) -> Result<(f64, f64)> {
    if buf.is_empty() {
        return Err(MatchmedError::InvalidParameter {
            name: "buf",
            message: "cannot compute quantile of empty slice".to_string(),
        });
    }
    if !p_lo.is_finite()
        || !p_hi.is_finite()
        || !(0.0..=1.0).contains(&p_lo)
        || !(0.0..=1.0).contains(&p_hi)
        || p_lo > p_hi
    {
        return Err(MatchmedError::InvalidParameter {
            name: "p",
            message: format!("require 0 <= p_lo <= p_hi <= 1, got ({p_lo}, {p_hi})"),
        });
    }
    let n = buf.len();
    if n == 1 {
        return Ok((buf[0], buf[0]));
    }
    if n <= 64 {
        buf.sort_unstable_by(f64::total_cmp);
        return Ok((quantile_type7(buf, p_lo)?, quantile_type7(buf, p_hi)?));
    }

    let h_hi = p_hi * ((n - 1) as f64);
    let lo_hi = h_hi.floor() as usize;
    let hi_hi = h_hi.ceil() as usize;
    buf.select_nth_unstable_by(lo_hi, f64::total_cmp);
    let v_lo_hi = buf[lo_hi];
    let q_hi = if lo_hi == hi_hi {
        v_lo_hi
    } else {
        let mut v_hi_hi = buf[lo_hi + 1];
        for &v in &buf[(lo_hi + 2)..] {
            if v.total_cmp(&v_hi_hi).is_lt() {
                v_hi_hi = v;
            }
        }
        v_lo_hi + (h_hi - (lo_hi as f64)) * (v_hi_hi - v_lo_hi)
    };

    let h_lo = p_lo * ((n - 1) as f64);
    let lo_lo = h_lo.floor() as usize;
    let hi_lo = h_lo.ceil() as usize;
    let q_lo = if lo_lo == lo_hi {
        if hi_lo == lo_lo {
            v_lo_hi
        } else {
            let mut v_hi_lo = buf[lo_hi + 1];
            for &v in &buf[(lo_hi + 2)..] {
                if v.total_cmp(&v_hi_lo).is_lt() {
                    v_hi_lo = v;
                }
            }
            v_lo_hi + (h_lo - (lo_lo as f64)) * (v_hi_lo - v_lo_hi)
        }
    } else {
        buf[..lo_hi].select_nth_unstable_by(lo_lo, f64::total_cmp);
        let v_lo_lo = buf[lo_lo];
        if hi_lo == lo_lo {
            v_lo_lo
        } else {
            let mut v_hi_lo = buf[lo_lo + 1];
            for &v in &buf[(lo_lo + 2)..=lo_hi] {
                if v.total_cmp(&v_hi_lo).is_lt() {
                    v_hi_lo = v;
                }
            }
            v_lo_lo + (h_lo - (lo_lo as f64)) * (v_hi_lo - v_lo_lo)
        }
    };

    Ok((q_lo, q_hi))
}

/// Hamilton's largest-remainder integer apportionment of `total_slots` across positive `weights`.
///
/// Guarantees every entry receives at least `min_quota` slots and the returned vector sums
/// identically to `total_slots`.
pub fn hamilton_apportion(
    weights: &[f64],
    total_slots: usize,
    min_quota: usize,
) -> Result<Vec<usize>> {
    let m = weights.len();
    if m == 0 {
        return Err(MatchmedError::EmptyMarket {
            reason: "cannot apportion slots across zero hospitals".to_string(),
        });
    }
    let base_needed = m
        .checked_mul(min_quota)
        .ok_or_else(|| MatchmedError::InvalidParameter {
            name: "min_quota",
            message: "min_quota * m overflows usize".to_string(),
        })?;
    if total_slots < base_needed {
        return Err(MatchmedError::InvalidParameter {
            name: "total_slots",
            message: format!("total_slots ({total_slots}) < m * min_quota ({base_needed})"),
        });
    }
    let mut sum_w = KahanAccumulator::new();
    for (idx, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(MatchmedError::InvalidParameter {
                name: "weights",
                message: format!("weight[{idx}] must be finite and >= 0, got {w}"),
            });
        }
        sum_w.add(w);
    }
    let total_w = sum_w.sum();
    if total_w <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "weights",
            message: "sum of weights must be > 0".to_string(),
        });
    }

    let residual_slots = total_slots - base_needed;
    let mut quotas = vec![min_quota; m];
    let mut remainders: Vec<(usize, f64)> = Vec::with_capacity(m);
    let mut allocated = base_needed;

    for (i, &w) in weights.iter().enumerate() {
        let exact = (residual_slots as f64) * (w / total_w);
        let floor_val = exact.floor() as usize;
        quotas[i] += floor_val;
        allocated += floor_val;
        remainders.push((i, exact - (floor_val as f64)));
    }

    let shortfall = total_slots.saturating_sub(allocated);
    // Deterministic descending remainder sort, breaking ties by smaller hospital index.
    remainders.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for &(idx, _) in remainders.iter().take(shortfall) {
        quotas[idx] += 1;
    }

    Ok(quotas)
}

/// Natural log-gamma function via Lanczos approximation ($g = 7$, $n = 9$, ~15-digit accuracy).
#[must_use]
pub fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if !z.is_finite() {
        return z;
    }
    if z < 0.5 {
        let pi = std::f64::consts::PI;
        let sin_pi_z = (pi * z).sin().abs();
        if sin_pi_z == 0.0 {
            f64::INFINITY
        } else {
            (pi / sin_pi_z).ln() - ln_gamma(1.0 - z)
        }
    } else {
        let zm1 = z - 1.0;
        let mut x = COEFFS[0];
        for (i, &c) in COEFFS.iter().enumerate().skip(1) {
            x += c / (zm1 + (i as f64));
        }
        let t = zm1 + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
    }
}

/// Continued fraction evaluation for regularized incomplete beta $I_x(a, b)$ (Lentz's method).
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 2_000;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function $I_x(a, b)$ for $x \in [0, 1]$, $a, b > 0$.
#[must_use]
pub fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (-x).ln_1p()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

/// Log-beta function $\ln B(a, b) = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a + b)$ for $a, b > 0$.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "beta_params",
            message: format!("beta parameters must be finite and > 0, got ({a}, {b})"),
        });
    }
    Ok(ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b))
}

/// Complete Euler beta function $B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a+b)$ for $a, b > 0$.
pub fn beta_fn(a: f64, b: f64) -> Result<f64> {
    Ok(ln_beta(a, b)?.exp())
}

/// Lower regularized incomplete gamma function $P(a, x) = \gamma(a, x) / \Gamma(a)$ for $a > 0, x \ge 0$.
pub fn regularized_incomplete_gamma_p(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "a",
            message: "gamma shape a must be finite and > 0".to_string(),
        });
    }
    if !x.is_finite() || x < 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "x",
            message: "gamma argument x must be finite and >= 0".to_string(),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x < a + 1.0 {
        Ok(gamma_series_p(a, x).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - gamma_cf_q(a, x)).clamp(0.0, 1.0))
    }
}

/// Upper regularized incomplete gamma function $Q(a, x) = 1 - P(a, x)$ for $a > 0, x \ge 0$.
pub fn regularized_incomplete_gamma_q(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "a",
            message: "gamma shape a must be finite and > 0".to_string(),
        });
    }
    if !x.is_finite() || x < 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "x",
            message: "gamma argument x must be finite and >= 0".to_string(),
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    if x < a + 1.0 {
        Ok((1.0 - gamma_series_p(a, x)).clamp(0.0, 1.0))
    } else {
        Ok(gamma_cf_q(a, x).clamp(0.0, 1.0))
    }
}

fn gamma_series_p(a: f64, x: f64) -> f64 {
    const MAX_IT: usize = 2_000;
    const EPS: f64 = 3.0e-15;
    let gln = ln_gamma(a);
    let mut ap = a;
    let mut del = 1.0 / a;
    let mut sum = del;
    for _ in 0..MAX_IT {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * EPS {
            break;
        }
    }
    sum * (-x + a * x.ln() - gln).exp()
}

fn gamma_cf_q(a: f64, x: f64) -> f64 {
    const MAX_IT: usize = 2_000;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;
    let gln = ln_gamma(a);
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=MAX_IT {
        let fi = i as f64;
        let an = -fi * (fi - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    (-x + a * x.ln() - gln).exp() * h
}

/// Standard normal cumulative distribution function $\Phi(x)$ to ~1e-15 precision across $\mathbb{R}$.
#[must_use]
pub fn normal_cdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= -38.0 {
        return 0.0;
    }
    if x >= 38.0 {
        return 1.0;
    }
    if x.abs() < 1e-8 {
        let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
        return 0.5 + x * inv_sqrt_2pi * (1.0 - (x * x) / 6.0);
    }
    let z2 = 0.5 * x * x;
    if x < 0.0 {
        let q = if z2 < 1.5 {
            1.0 - gamma_series_p(0.5, z2)
        } else {
            gamma_cf_q(0.5, z2)
        };
        (0.5 * q).clamp(0.0, 1.0)
    } else if z2 < 1.5 {
        (0.5 * (1.0 + gamma_series_p(0.5, z2))).clamp(0.0, 1.0)
    } else {
        (1.0 - 0.5 * gamma_cf_q(0.5, z2)).clamp(0.0, 1.0)
    }
}

/// Standard normal inverse CDF (probit) $\Phi^{-1}(p)$ to ~1e-15 precision via Acklam + Halley refinement.
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "p",
            message: format!("probability p must lie strictly in (0, 1), got {p}"),
        });
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    for _ in 0..2 {
        let err = normal_cdf(x) - p;
        let pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
        if pdf > 1e-300 {
            let u = err / pdf;
            x -= u / (1.0 + 0.5 * x * u);
        }
    }
    Ok(x)
}

/// Chi-square cumulative distribution function $P(\chi^2_{\mathrm{df}} \le x)$.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "df",
            message: "chi-square degrees of freedom must be finite and > 0".to_string(),
        });
    }
    if !x.is_finite() {
        return Err(MatchmedError::InvalidParameter {
            name: "x",
            message: "x must be finite".to_string(),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_incomplete_gamma_p(0.5 * df, 0.5 * x)
}

/// Exact Snedecor-Fisher $F$-distribution CDF $P(F_{\mathrm{df}_1, \mathrm{df}_2} \le x)$.
pub fn f_cdf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "df",
            message: "F degrees of freedom must be finite and > 0".to_string(),
        });
    }
    if !x.is_finite() {
        return Err(MatchmedError::InvalidParameter {
            name: "x",
            message: "x must be finite".to_string(),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let z = (df1 * x) / (df1 * x + df2);
    Ok(regularized_incomplete_beta(0.5 * df1, 0.5 * df2, z).clamp(0.0, 1.0))
}

/// Exact two-sided $p$-value $P(|T_{\mathrm{df}}| \ge |t|)$ for a Student-$t$ statistic.
pub fn student_t_two_sided_pvalue(t_stat: f64, df: usize) -> Result<f64> {
    if df == 0 {
        return Err(MatchmedError::InvalidParameter {
            name: "df",
            message: "degrees of freedom must be >= 1".to_string(),
        });
    }
    if !t_stat.is_finite() {
        return Err(MatchmedError::InvalidParameter {
            name: "t_stat",
            message: "t_stat must be finite".to_string(),
        });
    }
    let v = df as f64;
    let t2 = t_stat * t_stat;
    // Split at t^2 == v so beta argument is always <= 0.5, eliminating 1 - x cancellation near t = 0.
    let pval = if t2 < v {
        1.0 - regularized_incomplete_beta(0.5, 0.5 * v, t2 / (v + t2))
    } else {
        regularized_incomplete_beta(0.5 * v, 0.5, v / (v + t2))
    };
    Ok(pval.clamp(0.0, 1.0))
}

/// Exact Student-$t$ cumulative distribution function $P(T_{\mathrm{df}} \le t)$ for real `df > 0`.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "df",
            message: "Student-t degrees of freedom must be finite and > 0".to_string(),
        });
    }
    if t.is_nan() {
        return Err(MatchmedError::InvalidParameter {
            name: "t",
            message: "t must not be NaN".to_string(),
        });
    }
    if t == f64::NEG_INFINITY {
        return Ok(0.0);
    }
    if t == f64::INFINITY {
        return Ok(1.0);
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    let t2 = t * t;
    let cdf = if t2 < df {
        let half_inner = 0.5 * regularized_incomplete_beta(0.5, 0.5 * df, t2 / (df + t2));
        if t > 0.0 {
            0.5 + half_inner
        } else {
            0.5 - half_inner
        }
    } else {
        let tail = 0.5 * regularized_incomplete_beta(0.5 * df, 0.5, df / (df + t2));
        if t > 0.0 {
            1.0 - tail
        } else {
            tail
        }
    };
    Ok(cdf.clamp(0.0, 1.0))
}

/// Exact Student-$t$ inverse CDF (quantile function) $F_{T_{\mathrm{df}}}^{-1}(p)$ to `< 1e-13` precision.
pub fn student_t_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "df",
            message: "Student-t degrees of freedom must be finite and > 0".to_string(),
        });
    }
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "p",
            message: format!("probability p must lie strictly in (0, 1), got {p}"),
        });
    }
    if (p - 0.5).abs() == 0.0 {
        return Ok(0.0);
    }
    // Solve in the upper half for tail probability alpha_two_sided = 2 * min(p, 1 - p) in (0, 1).
    let two_alpha = 2.0 * p.min(1.0 - p);
    let sign = if p > 0.5 { 1.0 } else { -1.0 };

    // Exact analytical formulas for df = 1 (Cauchy) and df = 2.
    if (df - 1.0).abs() <= 1e-15 {
        return Ok(sign / (0.5 * std::f64::consts::PI * two_alpha).tan());
    }
    if (df - 2.0).abs() <= 1e-15 {
        let one_minus = 1.0 - two_alpha;
        return Ok(sign * one_minus * (2.0 / (two_alpha * (2.0 - two_alpha))).sqrt());
    }

    let two_tail_fn = |x: f64| -> f64 {
        let x2 = x * x;
        if x2 < df {
            1.0 - regularized_incomplete_beta(0.5, 0.5 * df, x2 / (df + x2))
        } else {
            regularized_incomplete_beta(0.5 * df, 0.5, df / (df + x2))
        }
    };

    let mut lo = 0.0_f64;
    let z0 = normal_inv_cdf(1.0 - 0.5 * two_alpha).unwrap_or(2.0).abs();
    let mut hi = z0.max(1.0);
    while two_tail_fn(hi) > two_alpha {
        lo = hi;
        hi *= 2.0;
        if hi > 1e150 {
            break;
        }
    }

    let log_norm =
        ln_gamma(0.5 * (df + 1.0)) - ln_gamma(0.5 * df) - 0.5 * (df * std::f64::consts::PI).ln();
    let mut x = 0.5 * (lo + hi);
    for _ in 0..80 {
        let cur_two_tail = two_tail_fn(x);
        let diff = cur_two_tail - two_alpha;
        if diff.abs() <= 1e-15 * two_alpha {
            break;
        }
        if diff > 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        // d(two_tail)/dx = -2 * pdf(x)
        let two_pdf = 2.0 * (log_norm - 0.5 * (df + 1.0) * (x * x / df).ln_1p()).exp();
        if two_pdf > 1e-300 {
            let cand = x + diff / two_pdf;
            if cand > lo && cand < hi {
                x = cand;
            } else {
                x = 0.5 * (lo + hi);
            }
        } else {
            x = 0.5 * (lo + hi);
        }
        if (hi - lo) <= 1e-15 * x.max(1.0) {
            break;
        }
    }
    Ok(sign * x)
}

/// Exact two-sided Student-$t$ critical value $t_{\mathrm{df}, 1 - \alpha/2}$.
pub fn student_t_critical(df: usize, two_sided_alpha: f64) -> Result<f64> {
    if df == 0 {
        return Err(MatchmedError::InvalidParameter {
            name: "df",
            message: "degrees of freedom must be >= 1".to_string(),
        });
    }
    if !two_sided_alpha.is_finite() || !(1e-12..1.0).contains(&two_sided_alpha) {
        return Err(MatchmedError::InvalidParameter {
            name: "two_sided_alpha",
            message: format!("alpha must lie in [1e-12, 1), got {two_sided_alpha}"),
        });
    }
    student_t_inv_cdf(1.0 - 0.5 * two_sided_alpha, df as f64)
}

/// Exact inverse Chi-square CDF $F_{\chi^2_{\mathrm{df}}}^{-1}(p)$ to `< 1e-13` precision.
pub fn chi2_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "df",
            message: "chi-square degrees of freedom must be finite and > 0".to_string(),
        });
    }
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "p",
            message: format!("probability p must lie strictly in (0, 1), got {p}"),
        });
    }
    let a = 0.5 * df;
    // Wilson-Hilferty starting approximation.
    let zp = normal_inv_cdf(p)?;
    let wh = 1.0 - 2.0 / (9.0 * df) + zp * (2.0 / (9.0 * df)).sqrt();
    let guess = (df * wh * wh * wh).max(1e-12);

    // Bracket [lo, hi] comparing upper tail when p > 0.5 to avoid 1 - p cancellation.
    let q_target = 1.0 - p;
    let err_fn = |x: f64| -> Result<f64> {
        if p <= 0.5 {
            Ok(regularized_incomplete_gamma_p(a, 0.5 * x)? - p)
        } else {
            Ok(q_target - regularized_incomplete_gamma_q(a, 0.5 * x)?)
        }
    };

    let mut lo = 0.0_f64;
    let mut hi = guess.max(df + 4.0);
    while err_fn(hi)? < 0.0 {
        lo = hi;
        hi *= 2.0;
        if hi > 1e150 {
            break;
        }
    }

    let gln = ln_gamma(a);
    let mut x = guess.clamp(0.5 * (lo + 1e-30), 0.5 * (lo + hi) + 0.5 * hi);
    if !(x > lo && x < hi) {
        x = 0.5 * (lo + hi);
    }
    for _ in 0..80 {
        let fval = err_fn(x)?;
        if fval.abs() <= 1e-15 * p.min(q_target) {
            break;
        }
        if fval < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let u = 0.5 * x;
        let pdf = 0.5 * (-u + (a - 1.0) * u.ln() - gln).exp();
        let cand = if pdf > 1e-300 {
            x - fval / pdf
        } else {
            0.5 * (lo + hi)
        };
        x = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
        if (hi - lo) <= 1e-14 * x.max(1e-12) {
            break;
        }
    }
    Ok(x)
}

/// Exact inverse Snedecor-Fisher $F$-distribution CDF $F_{\mathrm{df}_1, \mathrm{df}_2}^{-1}(p)$ to `< 1e-13` precision.
pub fn f_inv_cdf(p: f64, df1: f64, df2: f64) -> Result<f64> {
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "df",
            message: "F degrees of freedom must be finite and > 0".to_string(),
        });
    }
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "p",
            message: format!("probability p must lie strictly in (0, 1), got {p}"),
        });
    }
    let a = 0.5 * df1;
    let b = 0.5 * df2;
    let q_target = 1.0 - p;

    // Solve I_z(a, b) = p for z in (0, 1) via safeguarded Newton-Bisection.
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut z = a / (a + b);
    let log_beta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);

    for _ in 0..90 {
        let fval = if p <= 0.5 {
            regularized_incomplete_beta(a, b, z) - p
        } else {
            q_target - regularized_incomplete_beta(b, a, 1.0 - z)
        };
        if fval.abs() <= 1e-15 * p.min(q_target) {
            break;
        }
        if fval < 0.0 {
            lo = z;
        } else {
            hi = z;
        }
        let pdf = ((a - 1.0) * z.ln() + (b - 1.0) * (-z).ln_1p() - log_beta).exp();
        let cand = if pdf > 1e-300 {
            z - fval / pdf
        } else {
            0.5 * (lo + hi)
        };
        z = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
        if (hi - lo) <= 1e-15 * z.min(1.0 - z).max(1e-15) {
            break;
        }
    }
    Ok((df2 * z) / (df1 * (1.0 - z)))
}

/// Cached 24-point Gauss-Legendre quadrature nodes and weights on `[-1, 1]` to full 53-bit precision.
fn gauss_legendre_24() -> &'static ([f64; 24], [f64; 24]) {
    static CACHE: OnceLock<([f64; 24], [f64; 24])> = OnceLock::new();
    CACHE.get_or_init(|| {
        const N: usize = 24;
        let mut nodes = [0.0_f64; N];
        let mut weights = [0.0_f64; N];
        let half = N / 2;
        let nf = N as f64;
        for i in 0..half {
            let mut x = (std::f64::consts::PI * ((i as f64) + 0.75) / (nf + 0.5)).cos();
            let mut dp = 0.0_f64;
            for _ in 0..10 {
                let mut p0 = 1.0_f64;
                let mut p1 = x;
                for k in 2..=N {
                    let kf = k as f64;
                    let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                    p0 = p1;
                    p1 = pk;
                }
                dp = nf * (x * p1 - p0) / (x * x - 1.0);
                let dx = p1 / dp;
                x -= dx;
                if dx.abs() <= 1e-16 {
                    break;
                }
            }
            let w = 2.0 / ((1.0 - x * x) * dp * dp);
            nodes[i] = -x;
            nodes[N - 1 - i] = x;
            weights[i] = w;
            weights[N - 1 - i] = w;
        }
        (nodes, weights)
    })
}

/// Standard bivariate normal CDF $\Phi_2(x, y; \rho) = P(X \le x, Y \le y)$ to `< 1e-14` precision
/// via Genz (2004) transformed 24-point Gauss-Legendre quadrature.
pub fn bivariate_normal_cdf(x: f64, y: f64, rho: f64) -> Result<f64> {
    if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
        return Err(MatchmedError::InvalidParameter {
            name: "rho",
            message: format!("correlation rho must lie in [-1, 1], got {rho}"),
        });
    }
    if x.is_nan() || y.is_nan() {
        return Err(MatchmedError::InvalidParameter {
            name: "xy",
            message: "bivariate_normal_cdf arguments must not be NaN".to_string(),
        });
    }
    if x == f64::NEG_INFINITY || y == f64::NEG_INFINITY {
        return Ok(0.0);
    }
    if x == f64::INFINITY {
        return Ok(normal_cdf(y));
    }
    if y == f64::INFINITY {
        return Ok(normal_cdf(x));
    }
    if rho == 0.0 {
        return Ok(normal_cdf(x) * normal_cdf(y));
    }
    if (rho - 1.0).abs() == 0.0 {
        return Ok(normal_cdf(x.min(y)));
    }
    if (rho + 1.0).abs() == 0.0 {
        return Ok(if x + y <= 0.0 {
            0.0
        } else {
            (normal_cdf(x) + normal_cdf(y) - 1.0).clamp(0.0, 1.0)
        });
    }
    // Reduce strongly negative correlation rho <= -0.925 via exact reflection identity:
    // Phi_2(x, y; rho) = Phi(x) - Phi_2(x, -y; -rho).
    if rho <= -0.925 {
        let pos = bivariate_normal_cdf(x, -y, -rho)?;
        return Ok((normal_cdf(x) - pos).clamp(0.0, 1.0));
    }

    let &(gl_x, gl_w) = gauss_legendre_24();
    let inv_two_pi = 1.0 / (2.0 * std::f64::consts::PI);

    if rho.abs() < 0.925 {
        let h2_plus_k2 = x * x + y * y;
        let hk = x * y;
        let asin_r = rho.asin();
        let half_len = 0.5 * asin_r;
        let mut acc = KahanAccumulator::new();
        for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
            let theta = half_len * (xi + 1.0);
            let (sin_t, cos_t) = theta.sin_cos();
            let c2 = cos_t * cos_t;
            if c2 > 1e-30 {
                let expo = -(h2_plus_k2 - 2.0 * hk * sin_t) / (2.0 * c2);
                if expo > -740.0 {
                    acc.add(wi * expo.exp());
                }
            }
        }
        let val = normal_cdf(x) * normal_cdf(y) + half_len * inv_two_pi * acc.sum();
        Ok(val.clamp(0.0, 1.0))
    } else {
        // Genz (2004) near-collinear transformation for 0.925 <= rho < 1:
        // u = sqrt(1 - r^2) in [0, a_s], a_s = sqrt((1 - rho)(1 + rho)).
        let a_s = ((1.0 - rho) * (1.0 + rho)).sqrt();
        let b_s = (x - y).abs();
        let b2 = b_s * b_s;
        let hk = x * y;
        let half_a = 0.5 * a_s;

        if hk < -20.0 {
            // Opposite-sign large arguments: b_s^2 / (2 u^2) + hk / (1 + r) >= (x^2 + y^2)/2 > 0,
            // so integrating the exact combined exponent directly avoids exp(-hk/2) overflow.
            let mut acc = KahanAccumulator::new();
            for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
                let u = half_a * (xi + 1.0);
                if u <= 1e-16 {
                    continue;
                }
                let r_u = (1.0 - u * u).sqrt();
                let expo = -0.5 * b2 / (u * u) - hk / (1.0 + r_u);
                if expo > -740.0 {
                    acc.add(wi * expo.exp() / r_u);
                }
            }
            let corr = inv_two_pi * half_a * acc.sum();
            return Ok((normal_cdf(x.min(y)) - corr).clamp(0.0, 1.0));
        }

        let exp_hk_half = (-0.5 * hk).exp();

        // Analytical integral of exp(-b_s^2 / (2 u^2)) * exp(-hk/2) over u in [0, a_s].
        let analytic_lead = if b_s == 0.0 {
            a_s * exp_hk_half
        } else {
            let ratio = b_s / a_s;
            let term1 = a_s * (-0.5 * ratio * ratio).exp();
            let term2 = (2.0 * std::f64::consts::PI).sqrt() * b_s * normal_cdf(-ratio);
            exp_hk_half * (term1 - term2).max(0.0)
        };

        let mut rem_acc = KahanAccumulator::new();
        for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
            let u = half_a * (xi + 1.0);
            if u <= 1e-16 {
                continue;
            }
            let lead_exp = if b_s == 0.0 {
                1.0
            } else {
                let e = -0.5 * b2 / (u * u);
                if e < -740.0 {
                    continue;
                }
                e.exp()
            };
            let r_u = (1.0 - u * u).sqrt();
            let g_u = (-hk / (1.0 + r_u)).exp() / r_u;
            rem_acc.add(wi * lead_exp * (g_u - exp_hk_half));
        }
        let corr = inv_two_pi * (analytic_lead + half_a * rem_acc.sum());
        Ok((normal_cdf(x.min(y)) - corr).clamp(0.0, 1.0))
    }
}

/// Result of a BFGS smooth unconstrained minimization.
#[derive(Debug, Clone, PartialEq)]
pub struct BfgsResult {
    /// Minimizer vector $x^*$.
    pub x: Vec<f64>,
    /// Objective value $f(x^*)$.
    pub value: f64,
    /// Terminal gradient supremum norm $\|\nabla f(x^*)\|_\infty$.
    pub grad_inf_norm: f64,
    /// Number of quasi-Newton iterations executed.
    pub iterations: usize,
}

/// Compute $\|v\|_\infty$ while rejecting any non-finite (`NaN`/`Inf`) entry so
/// IEEE-754 `0.0_f64.max(NaN) == 0.0` can never falsely satisfy a stopping tolerance.
fn check_finite_inf_norm(v: &[f64], name: &'static str) -> Result<f64> {
    let mut max_abs = 0.0_f64;
    for &val in v {
        if !val.is_finite() {
            return Err(MatchmedError::InvalidParameter {
                name,
                message: format!("non-finite value `{val}` encountered"),
            });
        }
        let a = val.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    Ok(max_abs)
}

/// Minimize a twice-differentiable objective $f : \mathbb{R}^d \to \mathbb{R}$ via BFGS
/// with Armijo backtracking line search until $\|\nabla f(x)\|_\infty \le \text{grad\_tol}$.
pub fn bfgs_minimize<F>(
    x0: &[f64],
    mut eval_fg: F,
    grad_tol: f64,
    max_iters: usize,
) -> Result<BfgsResult>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    let d = x0.len();
    if d == 0 {
        return Err(MatchmedError::EmptyMarket {
            reason: "bfgs_minimize requires non-empty initial vector".to_string(),
        });
    }
    let _ = check_finite_inf_norm(x0, "x0")?;
    if !grad_tol.is_finite() || grad_tol <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "grad_tol",
            message: "grad_tol must be finite and > 0".to_string(),
        });
    }

    let mut x = x0.to_vec();
    let (mut f_val, mut g) = eval_fg(&x)?;
    if !f_val.is_finite() {
        return Err(MatchmedError::InvalidParameter {
            name: "objective",
            message: format!("initial objective is non-finite ({f_val})"),
        });
    }
    if g.len() != d {
        return Err(MatchmedError::DimensionMismatch {
            expected: d.to_string(),
            actual: g.len().to_string(),
        });
    }

    let mut h_inv = vec![0.0_f64; d * d];
    for i in 0..d {
        h_inv[i * d + i] = 1.0;
    }

    // Pre-allocate all quasi-Newton workspace buffers once outside the iteration loop.
    let mut p = vec![0.0_f64; d];
    let mut x_next = vec![0.0_f64; d];
    let mut s = vec![0.0_f64; d];
    let mut y = vec![0.0_f64; d];
    let mut hy = vec![0.0_f64; d];

    for iter in 0..max_iters {
        let gnorm = check_finite_inf_norm(&g, "gradient")?;
        if gnorm <= grad_tol {
            return Ok(BfgsResult {
                x,
                value: f_val,
                grad_inf_norm: gnorm,
                iterations: iter,
            });
        }

        // Search direction p = -H_inv * g using 4x unrolled row inner products.
        for i in 0..d {
            p[i] = -dot_unrolled4(&h_inv[i * d..(i + 1) * d], &g);
        }
        let mut dir_deriv = dot_unrolled4(&p, &g);
        let mut reset_to_sd = false;
        if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
            // Reset inverse Hessian approximation to identity if numerical drift broke descent.
            h_inv.fill(0.0);
            for i in 0..d {
                h_inv[i * d + i] = 1.0;
                p[i] = -g[i];
            }
            dir_deriv = -sum_sq_unrolled4(&g);
            reset_to_sd = true;
        }

        // Armijo backtracking line search with automatic steepest-descent fallback if BFGS direction stalls.
        let mut accepted = None;
        for attempt in 0..2 {
            let mut step = 1.0_f64;
            for _ in 0..55 {
                for i in 0..d {
                    x_next[i] = x[i] + step * p[i];
                }
                if let Ok((f_try, g_try)) = eval_fg(&x_next) {
                    if f_try.is_finite()
                        && g_try.len() == d
                        && g_try.iter().all(|v| v.is_finite())
                        && f_try <= f_val + 1e-4 * step * dir_deriv
                    {
                        accepted = Some((f_try, g_try));
                        break;
                    }
                }
                step *= 0.5;
            }
            if accepted.is_some() || reset_to_sd || attempt == 1 {
                break;
            }
            // Retry once along steepest descent after resetting H_inv to identity.
            h_inv.fill(0.0);
            for i in 0..d {
                h_inv[i * d + i] = 1.0;
                p[i] = -g[i];
            }
            dir_deriv = -sum_sq_unrolled4(&g);
            reset_to_sd = true;
        }

        let Some((f_new, g_new)) = accepted else {
            return Err(MatchmedError::NonConvergence {
                algorithm: "bfgs_minimize",
                max_steps: max_iters,
            });
        };

        for i in 0..d {
            s[i] = x_next[i] - x[i];
            y[i] = g_new[i] - g[i];
        }
        let sy = dot_unrolled4(&s, &y);
        let s_norm = sum_sq_unrolled4(&s).sqrt();
        let y_norm = sum_sq_unrolled4(&y).sqrt();

        if sy > 1e-14 * s_norm * y_norm {
            // BFGS update: H_{k+1} = (I - rho s y^T) H_k (I - rho y s^T) + rho s s^T
            let rho = 1.0 / sy;
            for i in 0..d {
                hy[i] = dot_unrolled4(&h_inv[i * d..(i + 1) * d], &y);
            }
            let yhy = dot_unrolled4(&y, &hy);
            let scale_ss = rho * (1.0 + rho * yhy);
            for i in 0..d {
                let si = s[i];
                let hyi = hy[i];
                let c_s = scale_ss * si - rho * hyi;
                let c_hy = -rho * si;
                let row = &mut h_inv[i * d..(i + 1) * d];
                axpy_pos_unrolled4(row, c_s, &s);
                axpy_pos_unrolled4(row, c_hy, &hy);
            }
        }

        x.clone_from(&x_next);
        f_val = f_new;
        g = g_new;
    }

    let gnorm = check_finite_inf_norm(&g, "gradient")?;
    if gnorm <= grad_tol {
        Ok(BfgsResult {
            x,
            value: f_val,
            grad_inf_norm: gnorm,
            iterations: max_iters,
        })
    } else {
        Err(MatchmedError::NonConvergence {
            algorithm: "bfgs_minimize",
            max_steps: max_iters,
        })
    }
}

/// Solve a nonlinear system $F(x) = 0$ ($F : \mathbb{R}^d \to \mathbb{R}^d$) via damped Newton-Raphson
/// until $\|F(x)\|_\infty \le \text{tol}$.
pub fn newton_raphson_system<F>(
    x0: &[f64],
    mut eval_fj: F,
    tol: f64,
    max_iters: usize,
) -> Result<(Vec<f64>, usize)>
where
    F: FnMut(&[f64]) -> Result<(Vec<f64>, DenseMatrix)>,
{
    let d = x0.len();
    if d == 0 {
        return Err(MatchmedError::EmptyMarket {
            reason: "newton_raphson_system requires non-empty state vector".to_string(),
        });
    }
    let _ = check_finite_inf_norm(x0, "x0")?;
    if !tol.is_finite() || tol <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "tol",
            message: "tolerance must be finite and > 0".to_string(),
        });
    }
    let mut x = x0.to_vec();
    // Pre-allocate all Newton workspace buffers once outside the iteration loop.
    let mut mat_ws = vec![0.0_f64; d * d];
    let mut rhs_ws = vec![0.0_f64; d];
    let mut row_scale_ws = vec![0.0_f64; d];
    let mut delta = vec![0.0_f64; d];
    let mut x_cand = vec![0.0_f64; d];

    for iter in 0..max_iters {
        let (fx, jac) = eval_fj(&x)?;
        if fx.len() != d || jac.rows() != d || jac.cols() != d {
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("{d} residual & {d}x{d} Jacobian"),
                actual: format!("{} & {}x{}", fx.len(), jac.rows(), jac.cols()),
            });
        }
        let max_res = check_finite_inf_norm(&fx, "residual")?;
        if max_res <= tol {
            return Ok((x, iter));
        }
        mat_ws.copy_from_slice(&jac.data);
        for i in 0..d {
            rhs_ws[i] = -fx[i];
        }
        solve_linear_system_in_place(d, &mut mat_ws, &mut rhs_ws, &mut row_scale_ws, &mut delta)?;
        let cur_norm2 = sum_sq_unrolled4(&fx);

        let mut step = 1.0_f64;
        let mut improved = false;
        for _ in 0..30 {
            for i in 0..d {
                x_cand[i] = x[i] + step * delta[i];
            }
            if let Ok((f_try, _)) = eval_fj(&x_cand) {
                if f_try.len() == d && f_try.iter().all(|v| v.is_finite()) {
                    let try_norm2 = sum_sq_unrolled4(&f_try);
                    if try_norm2.is_finite() && try_norm2 < (1.0 - 1e-4 * step) * cur_norm2 {
                        x.copy_from_slice(&x_cand);
                        improved = true;
                        break;
                    }
                }
            }
            step *= 0.5;
        }
        if !improved {
            return Err(MatchmedError::NonConvergence {
                algorithm: "newton_raphson_system",
                max_steps: max_iters,
            });
        }
    }

    let (fx, _) = eval_fj(&x)?;
    if fx.len() != d {
        return Err(MatchmedError::DimensionMismatch {
            expected: d.to_string(),
            actual: fx.len().to_string(),
        });
    }
    let max_res = check_finite_inf_norm(&fx, "residual")?;
    if max_res <= tol {
        Ok((x, max_iters))
    } else {
        Err(MatchmedError::NonConvergence {
            algorithm: "newton_raphson_system",
            max_steps: max_iters,
        })
    }
}

/// Compute extremal eigenvalues of a symmetric sparse [`CsrMatrix`] via full-reorthogonalization
/// Lanczos tridiagonalization followed by Jacobi diagonalization.
pub fn lanczos_symmetric_eigen(a: &CsrMatrix, krylov_dim: usize, tol: f64) -> Result<Vec<f64>> {
    let n = a.rows();
    if n == 0 || a.cols() != n {
        return Err(MatchmedError::DimensionMismatch {
            expected: "non-empty square symmetric CSR matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    let m = krylov_dim.clamp(1, n);
    // Flat contiguous m x n Krylov basis buffer (zero nested Vec<Vec<f64>>).
    let mut basis_flat = vec![0.0_f64; m * n];
    let mut w = vec![0.0_f64; n];

    // Deterministic non-uniform unit starting vector exciting all spectral modes.
    {
        let q0 = &mut basis_flat[0..n];
        for (i, slot) in q0.iter_mut().enumerate() {
            *slot = 1.0 + (((i * 7 + 3) % 13) as f64) * 0.1;
        }
        let inv_n0 = 1.0 / sum_sq_unrolled4(q0).sqrt();
        scale_unrolled4(q0, inv_n0);
    }

    let mut alphas: Vec<f64> = Vec::with_capacity(m);
    let mut betas: Vec<f64> = Vec::with_capacity(m);

    for j in 0..m {
        a.matvec_into(&basis_flat[j * n..(j + 1) * n], &mut w)?;
        if j > 0 {
            let b_prev = betas[j - 1];
            axpy_neg_unrolled4(&mut w, b_prev, &basis_flat[(j - 1) * n..j * n]);
        }
        let alpha = dot_unrolled4(&w, &basis_flat[j * n..(j + 1) * n]);
        alphas.push(alpha);
        axpy_neg_unrolled4(&mut w, alpha, &basis_flat[j * n..(j + 1) * n]);

        // Two-pass classical Gram-Schmidt full reorthogonalization prevents ghost eigenvalues.
        for _ in 0..2 {
            for k_idx in 0..=j {
                let qk = &basis_flat[k_idx * n..(k_idx + 1) * n];
                let h = dot_unrolled4(&w, qk);
                axpy_neg_unrolled4(&mut w, h, qk);
            }
        }

        let beta = sum_sq_unrolled4(&w).sqrt();
        if beta <= 1e-14 || j + 1 == m {
            break;
        }
        betas.push(beta);
        let inv_b = 1.0 / beta;
        let q_next = &mut basis_flat[(j + 1) * n..(j + 2) * n];
        for (dst, &wi) in q_next.iter_mut().zip(w.iter()) {
            *dst = wi * inv_b;
        }
    }

    let k = alphas.len();
    let mut tri = DenseMatrix::zeros(k, k);
    for i in 0..k {
        tri.set(i, i, alphas[i])?;
        if i < betas.len() && i + 1 < k {
            tri.set(i, i + 1, betas[i])?;
            tri.set(i + 1, i, betas[i])?;
        }
    }
    let eig = jacobi_eigen_symmetric(&tri, tol, 200)?;
    Ok(eig.eigenvalues)
}

/// Trajectory returned by [`dormand_prince_rk45`].
#[derive(Debug, Clone, PartialEq)]
pub struct Rk45Result {
    /// Accepted time points $t_0 < t_1 < \dots < t_K = t_{\text{end}}$.
    pub times: Vec<f64>,
    /// State vectors $y(t_k) \in \mathbb{R}^d$ at each accepted step.
    pub states: Vec<Vec<f64>>,
    /// Number of accepted adaptive steps.
    pub accepted_steps: usize,
    /// Number of rejected step-size trials.
    pub rejected_steps: usize,
}

/// Adaptive Dormand-Prince 5(4) Runge-Kutta ODE solver (`RK45`) for $y'(t) = f(t, y)$.
pub fn dormand_prince_rk45<F>(
    mut rhs: F,
    t0: f64,
    t_end: f64,
    y0: &[f64],
    rtol: f64,
    atol: f64,
    max_steps: usize,
) -> Result<Rk45Result>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>>,
{
    let d = y0.len();
    if d == 0 {
        return Err(MatchmedError::EmptyMarket {
            reason: "dormand_prince_rk45 requires non-empty initial state".to_string(),
        });
    }
    let _ = check_finite_inf_norm(y0, "y0")?;
    if !t0.is_finite() || !t_end.is_finite() || t_end < t0 {
        return Err(MatchmedError::InvalidParameter {
            name: "time_span",
            message: format!("require finite t0 <= t_end, got [{t0}, {t_end}]"),
        });
    }
    if !rtol.is_finite() || rtol <= 0.0 || !atol.is_finite() || atol <= 0.0 {
        return Err(MatchmedError::InvalidParameter {
            name: "tolerances",
            message: "rtol and atol must be finite and > 0".to_string(),
        });
    }

    let mut times = vec![t0];
    let mut states = vec![y0.to_vec()];
    if (t_end - t0).abs() == 0.0 {
        return Ok(Rk45Result {
            times,
            states,
            accepted_steps: 0,
            rejected_steps: 0,
        });
    }

    let validate_stage = |k: &[f64]| -> Result<()> {
        if k.len() != d {
            return Err(MatchmedError::DimensionMismatch {
                expected: d.to_string(),
                actual: k.len().to_string(),
            });
        }
        let _ = check_finite_inf_norm(k, "rhs")?;
        Ok(())
    };

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut k1 = rhs(t, &y)?;
    validate_stage(&k1)?;

    let mut h = ((t_end - t0) * 0.05).min(0.1);
    let mut accepted_steps = 0usize;
    let mut rejected_steps = 0usize;
    let mut y_tmp = vec![0.0_f64; d];
    let mut y5 = vec![0.0_f64; d];
    let mut y4 = vec![0.0_f64; d];

    for _ in 0..max_steps {
        if t >= t_end {
            break;
        }
        if t + h > t_end {
            h = t_end - t;
        }

        // Stage 2: c2 = 1/5
        for i in 0..d {
            y_tmp[i] = y[i] + h * (0.2 * k1[i]);
        }
        let k2 = rhs(t + 0.2 * h, &y_tmp)?;
        validate_stage(&k2)?;

        // Stage 3: c3 = 3/10
        for i in 0..d {
            y_tmp[i] = y[i] + h * ((3.0 / 40.0) * k1[i] + (9.0 / 40.0) * k2[i]);
        }
        let k3 = rhs(t + 0.3 * h, &y_tmp)?;
        validate_stage(&k3)?;

        // Stage 4: c4 = 4/5
        for i in 0..d {
            y_tmp[i] =
                y[i] + h * ((44.0 / 45.0) * k1[i] - (56.0 / 15.0) * k2[i] + (32.0 / 9.0) * k3[i]);
        }
        let k4 = rhs(t + 0.8 * h, &y_tmp)?;
        validate_stage(&k4)?;

        // Stage 5: c5 = 8/9
        for i in 0..d {
            y_tmp[i] = y[i]
                + h * ((19_372.0 / 6_561.0) * k1[i] - (25_360.0 / 2_187.0) * k2[i]
                    + (64_448.0 / 6_561.0) * k3[i]
                    - (212.0 / 729.0) * k4[i]);
        }
        let k5 = rhs(t + (8.0 / 9.0) * h, &y_tmp)?;
        validate_stage(&k5)?;

        // Stage 6: c6 = 1
        for i in 0..d {
            y_tmp[i] = y[i]
                + h * ((9_017.0 / 3_168.0) * k1[i] - (355.0 / 33.0) * k2[i]
                    + (46_732.0 / 5_247.0) * k3[i]
                    + (49.0 / 176.0) * k4[i]
                    - (5_103.0 / 18_656.0) * k5[i]);
        }
        let k6 = rhs(t + h, &y_tmp)?;
        validate_stage(&k6)?;

        // 5th-order solution (FSAL stage 7 input)
        for i in 0..d {
            y5[i] = y[i]
                + h * ((35.0 / 384.0) * k1[i]
                    + (500.0 / 1_113.0) * k3[i]
                    + (125.0 / 192.0) * k4[i]
                    - (2_187.0 / 6_784.0) * k5[i]
                    + (11.0 / 84.0) * k6[i]);
        }
        let k7 = rhs(t + h, &y5)?;
        validate_stage(&k7)?;

        // 4th-order embedded error comparison
        let mut err_sq = 0.0_f64;
        for i in 0..d {
            y4[i] = y[i]
                + h * ((5_179.0 / 57_600.0) * k1[i]
                    + (7_571.0 / 16_695.0) * k3[i]
                    + (393.0 / 640.0) * k4[i]
                    - (92_097.0 / 339_200.0) * k5[i]
                    + (187.0 / 2_100.0) * k6[i]
                    + (1.0 / 40.0) * k7[i]);
            let sc = atol + rtol * y[i].abs().max(y5[i].abs());
            let ratio = (y5[i] - y4[i]) / sc;
            err_sq += ratio * ratio;
        }
        let err_norm = (err_sq / (d as f64)).sqrt();

        if err_norm <= 1.0 {
            t += h;
            y.clone_from(&y5);
            k1 = k7; // FSAL reuse
            accepted_steps += 1;
            times.push(t);
            states.push(y.clone());
            let fac = if err_norm == 0.0 {
                5.0
            } else {
                (0.9 * err_norm.powf(-0.2)).clamp(0.2, 5.0)
            };
            h *= fac;
        } else {
            rejected_steps += 1;
            let fac = (0.9 * err_norm.powf(-0.2)).clamp(0.1, 0.8);
            h *= fac;
        }
    }

    if (t_end - t).abs() > 1e-14 * (1.0 + t_end.abs()) {
        return Err(MatchmedError::NonConvergence {
            algorithm: "dormand_prince_rk45",
            max_steps,
        });
    }

    Ok(Rk45Result {
        times,
        states,
        accepted_steps,
        rejected_steps,
    })
}

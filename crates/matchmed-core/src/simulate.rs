//! Parallel Monte Carlo market-thickness and strategic-truncation simulator.
//!
//! Uses `std::thread::scope` with per-thread zero-allocation [`MonteCarloWorkspace`] buffers,
//! deterministic per-replication [`Xoshiro256PlusPlus`] substreams, canonical thread-count-invariant
//! Welford aggregation, exact Student-$t$ confidence intervals, and Wilson score intervals for
//! binary manipulation rates.

use std::collections::HashSet;
use std::time::Instant;

use crate::da::{dpda_flat_into, hpda_flat_into, DaWorkspace};
use crate::error::{MatchmedError, Result};
use crate::io::format_f64_json;
use crate::linalg::{
    hamilton_apportion, ols_fit, ols_fit_clustered, quantile_type7_pair_unsorted,
    student_t_two_sided_pvalue, sum_unrolled4, wilson_score_ci, ClusterOlsResult, DenseMatrix,
    KahanAccumulator, OlsResult, WelfordStats, Z_975,
};
use crate::market::{
    CouplePrefPair, CoupleSpec, CouplesMarket, DoctorId, FlatMarketView, FlatRankRef, HospitalId,
    Market, Rank, UNACCEPTABLE,
};
use crate::rng::{Xoshiro256PlusPlus, Xoshiro256StarStar};
use crate::ttc::{school_choice_ttc_flat_into, TtcWorkspace};
use crate::verify::{count_blocking_pairs_flat, VerifyWorkspace};

/// Cell-count threshold below which per-thread Monte Carlo workspaces use L2/L3-cache-resident
/// dense rank tables with $O(\sum |L|)$ touched-entry resets; above this threshold, flat CSR
/// sorted sparse rank tables keep memory footprint tiny across all worker threads.
const WS_DENSE_RANK_LIMIT: usize = 2_000_000;

/// Parameters for generating correlated vertical-horizontal random matching markets.
#[derive(Debug, Clone, PartialEq)]
pub struct MarketGeneratorConfig {
    /// Total number of doctors $N$.
    pub num_doctors: usize,
    /// Total number of hospitals $M$.
    pub num_hospitals: usize,
    /// Aggregate hospital residency slots $Q$ (ignored when `custom_quotas` is `Some`).
    pub total_slots: usize,
    /// Number of couples $K$ ($2K \le N$; set `0` for singles-only markets).
    pub num_couples: usize,
    /// Maximum preference list length $k_d$ for each single doctor.
    pub doctor_list_len: usize,
    /// Maximum preference list length $\ell_h$ for each hospital (`0` = rank all doctors who apply or all $N$).
    pub hospital_list_len: usize,
    /// Maximum preference list length for each couple.
    pub couple_list_len: usize,
    /// Common vertical quality weight $\alpha_D \in [0, 1]$ in doctor utilities.
    pub doctor_common_weight: f64,
    /// Common vertical quality weight $\alpha_H \in [0, 1]$ in hospital utilities.
    pub hospital_common_weight: f64,
    /// Utility bonus $\gamma_{\text{coloc}}$ when both partners match in the same region.
    pub colocation_bonus: f64,
    /// Number of geographic regions across hospitals (used for couple co-location preferences).
    pub num_regions: usize,
    /// Optional explicit hospital quota vector (e.g., apportioned from real CMS facility counts).
    pub custom_quotas: Option<Vec<usize>>,
    /// Optional explicit hospital common quality index $\theta_h$ (length $M$).
    pub hospital_quality: Option<Vec<f64>>,
    /// Optional explicit hospital region IDs (length $M$).
    pub hospital_regions: Option<Vec<usize>>,
}

impl Default for MarketGeneratorConfig {
    fn default() -> Self {
        Self {
            num_doctors: 200,
            num_hospitals: 40,
            total_slots: 200,
            num_couples: 0,
            doctor_list_len: 15,
            hospital_list_len: 50,
            couple_list_len: 30,
            doctor_common_weight: 0.5,
            hospital_common_weight: 0.5,
            colocation_bonus: 1.5,
            num_regions: 10,
            custom_quotas: None,
            hospital_quality: None,
            hospital_regions: None,
        }
    }
}

impl MarketGeneratorConfig {
    /// Validate all structural and numerical bounds on the generator configuration.
    pub fn validate(&self) -> Result<()> {
        if self.num_doctors == 0 || self.num_hospitals == 0 {
            return Err(MatchmedError::EmptyMarket {
                reason: "num_doctors and num_hospitals must both be >= 1".to_string(),
            });
        }
        if 2 * self.num_couples > self.num_doctors {
            return Err(MatchmedError::InvalidParameter {
                name: "num_couples",
                message: format!(
                    "2 * num_couples ({}) exceeds num_doctors ({})",
                    2 * self.num_couples,
                    self.num_doctors
                ),
            });
        }
        if !self.doctor_common_weight.is_finite()
            || !(0.0..=1.0).contains(&self.doctor_common_weight)
        {
            return Err(MatchmedError::InvalidParameter {
                name: "doctor_common_weight",
                message: "must lie in [0.0, 1.0]".to_string(),
            });
        }
        if !self.hospital_common_weight.is_finite()
            || !(0.0..=1.0).contains(&self.hospital_common_weight)
        {
            return Err(MatchmedError::InvalidParameter {
                name: "hospital_common_weight",
                message: "must lie in [0.0, 1.0]".to_string(),
            });
        }
        if !self.colocation_bonus.is_finite() {
            return Err(MatchmedError::InvalidParameter {
                name: "colocation_bonus",
                message: "must be finite".to_string(),
            });
        }
        if let Some(ref quotas) = self.custom_quotas {
            if quotas.len() != self.num_hospitals {
                return Err(MatchmedError::DimensionMismatch {
                    expected: format!("custom_quotas length {}", self.num_hospitals),
                    actual: quotas.len().to_string(),
                });
            }
        }
        if let Some(ref qual) = self.hospital_quality {
            if qual.len() != self.num_hospitals {
                return Err(MatchmedError::DimensionMismatch {
                    expected: format!("hospital_quality length {}", self.num_hospitals),
                    actual: qual.len().to_string(),
                });
            }
        }
        if let Some(ref regs) = self.hospital_regions {
            if regs.len() != self.num_hospitals {
                return Err(MatchmedError::DimensionMismatch {
                    expected: format!("hospital_regions length {}", self.num_hospitals),
                    actual: regs.len().to_string(),
                });
            }
        }
        Ok(())
    }
}

/// Which strategic preference-truncation experiment to evaluate in Monte Carlo replications.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncationSide {
    /// Single doctor truncates preference list under Hospital-Proposing DA (Roth & Rothblum, 1999).
    DoctorUnderHpda,
    /// Hospital truncates preference list under Doctor-Proposing DA (Kojima & Pathak, 2009).
    HospitalUnderDpda,
}

/// Configuration for the parallel Monte Carlo simulator [`run_monte_carlo`].
#[derive(Debug, Clone, PartialEq)]
pub struct MonteCarloConfig {
    /// Underlying market generation parameters.
    pub market_config: MarketGeneratorConfig,
    /// Number of independent market replications $B$ (e.g., `2_000`).
    pub num_markets: usize,
    /// Master 64-bit deterministic PRNG seed.
    pub base_seed: u64,
    /// Number of worker threads (`0` = auto-detect via `std::thread::available_parallelism`).
    pub num_threads: usize,
    /// Whether to run strategic preference truncation counterfactuals per market.
    pub evaluate_truncation: bool,
    /// Which side's strategic truncation to evaluate.
    pub truncation_side: TruncationSide,
    /// Fraction $\lambda \in (0, 1)$ of the preference list retained under uninformed truncation.
    pub truncation_retain_fraction: f64,
    /// Number of sampled agents tested for unilateral truncation per market.
    pub truncation_sample_agents: usize,
    /// Whether to also solve school-choice TTC and measure efficiency vs. justified envy.
    pub run_ttc_comparison: bool,
}

impl Default for MonteCarloConfig {
    fn default() -> Self {
        Self {
            market_config: MarketGeneratorConfig::default(),
            num_markets: 2_000,
            base_seed: 2026_1228,
            num_threads: 0,
            evaluate_truncation: true,
            truncation_side: TruncationSide::DoctorUnderHpda,
            truncation_retain_fraction: 0.75,
            truncation_sample_agents: 5,
            run_ttc_comparison: true,
        }
    }
}

impl MonteCarloConfig {
    /// Validate Monte Carlo simulation configuration.
    pub fn validate(&self) -> Result<()> {
        self.market_config.validate()?;
        if self.num_markets == 0 {
            return Err(MatchmedError::InvalidParameter {
                name: "num_markets",
                message: "num_markets must be >= 1".to_string(),
            });
        }
        if !self.truncation_retain_fraction.is_finite()
            || self.truncation_retain_fraction <= 0.0
            || self.truncation_retain_fraction >= 1.0
        {
            return Err(MatchmedError::InvalidParameter {
                name: "truncation_retain_fraction",
                message: "must lie strictly in (0.0, 1.0)".to_string(),
            });
        }
        Ok(())
    }
}

/// Summary statistics for a continuous Monte Carlo metric with exact $df = n - 1$ Student-$t$ CI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricEstimate {
    /// Sample mean across $n$ replications.
    pub mean: f64,
    /// Unbiased sample standard deviation ($df = n - 1$).
    pub std_dev: f64,
    /// Standard error of the mean $s / \sqrt{n}$.
    pub std_error: f64,
    /// Lower bound of two-sided 95% Student-$t$ confidence interval.
    pub ci95_low: f64,
    /// Upper bound of two-sided 95% Student-$t$ confidence interval.
    pub ci95_high: f64,
    /// Sample minimum.
    pub min: f64,
    /// Sample median (Hyndman-Fan Type 7).
    pub p50: f64,
    /// Sample 95th percentile (Hyndman-Fan Type 7).
    pub p95: f64,
    /// Sample maximum.
    pub max: f64,
    /// Number of valid finite replications contributing to this estimate.
    pub n: usize,
}

impl MetricEstimate {
    fn from_samples(samples: &[f64]) -> Result<Self> {
        let mut finite: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
        let n = finite.len();
        if n == 0 {
            return Ok(Self {
                mean: f64::NAN,
                std_dev: f64::NAN,
                std_error: f64::NAN,
                ci95_low: f64::NAN,
                ci95_high: f64::NAN,
                min: f64::NAN,
                p50: f64::NAN,
                p95: f64::NAN,
                max: f64::NAN,
                n: 0,
            });
        }
        let mut stats = WelfordStats::new();
        for &v in &finite {
            stats.push(v)?;
        }
        let (p50, p95) = quantile_type7_pair_unsorted(&mut finite, 0.50, 0.95)?;
        let mean = stats.mean().unwrap_or(f64::NAN);
        let std_dev = stats.sample_std().unwrap_or(0.0);
        let std_error = stats.std_error().unwrap_or(0.0);
        let (ci95_low, ci95_high) = if n >= 2 { stats.ci95()? } else { (mean, mean) };
        Ok(Self {
            mean,
            std_dev,
            std_error,
            ci95_low,
            ci95_high,
            min: stats.min().unwrap_or(f64::NAN),
            p50,
            p95,
            max: stats.max().unwrap_or(f64::NAN),
            n,
        })
    }

    fn to_json_inline(self) -> String {
        format!(
            "{{\"mean\": {}, \"std_dev\": {}, \"std_error\": {}, \"ci95_low\": {}, \"ci95_high\": {}, \"p50\": {}, \"p95\": {}, \"n\": {}}}",
            format_f64_json(self.mean),
            format_f64_json(self.std_dev),
            format_f64_json(self.std_error),
            format_f64_json(self.ci95_low),
            format_f64_json(self.ci95_high),
            format_f64_json(self.p50),
            format_f64_json(self.p95),
            self.n,
        )
    }
}

/// Summary statistics for a binary rate/proportion with exact Wilson score 95% CI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProportionEstimate {
    /// Observed proportion `successes / trials`.
    pub rate: f64,
    /// Number of positive events.
    pub successes: usize,
    /// Total number of trials.
    pub trials: usize,
    /// Lower bound of Wilson score 95% CI.
    pub wilson_ci95_low: f64,
    /// Upper bound of Wilson score 95% CI.
    pub wilson_ci95_high: f64,
}

impl ProportionEstimate {
    fn from_counts(successes: usize, trials: usize) -> Result<Self> {
        if trials == 0 {
            return Ok(Self {
                rate: f64::NAN,
                successes: 0,
                trials: 0,
                wilson_ci95_low: f64::NAN,
                wilson_ci95_high: f64::NAN,
            });
        }
        let (lo, hi) = wilson_score_ci(successes, trials, Z_975)?;
        Ok(Self {
            rate: (successes as f64) / (trials as f64),
            successes,
            trials,
            wilson_ci95_low: lo,
            wilson_ci95_high: hi,
        })
    }

    fn to_json_inline(self) -> String {
        format!(
            "{{\"rate\": {}, \"successes\": {}, \"trials\": {}, \"wilson_ci95_low\": {}, \"wilson_ci95_high\": {}}}",
            format_f64_json(self.rate),
            self.successes,
            self.trials,
            format_f64_json(self.wilson_ci95_low),
            format_f64_json(self.wilson_ci95_high),
        )
    }
}

/// Per-replication simulation measurements stored before deterministic reduction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingleMarketSimOutput {
    /// Replication index `0..B`.
    pub replication_id: usize,
    /// Doctor 1-indexed mean rank under DPDA.
    pub dpda_doctor_rank: f64,
    /// Doctor 1-indexed mean rank under HPDA.
    pub hpda_doctor_rank: f64,
    /// Hospital 1-indexed mean rank under DPDA.
    pub dpda_hospital_rank: f64,
    /// Hospital 1-indexed mean rank under HPDA.
    pub hpda_hospital_rank: f64,
    /// Fraction of doctors with distinct matches under DPDA vs. HPDA.
    pub core_fraction: f64,
    /// Doctor unmatched rate.
    pub doctor_unmatched_rate: f64,
    /// Hospital slot fill rate.
    pub hospital_fill_rate: f64,
    /// Whether both DPDA and HPDA passed exact 0-blocking-pair verification.
    pub both_stable: bool,
    /// Number of sampled agents strictly benefiting from strategic truncation.
    pub truncation_gains: usize,
    /// Number of sampled agents evaluated for strategic truncation.
    pub truncation_trials: usize,
    /// Number of sampled agents made newly unmatched by uninformed truncation.
    pub truncation_unmatched_penalties: usize,
    /// Mean rank improvement (positive = better) across tested truncation counterfactuals.
    pub truncation_mean_rank_gain: f64,
    /// Optional doctor mean rank under Abdulkadiroğlu-Sönmez school-choice TTC.
    pub ttc_doctor_rank: Option<f64>,
    /// Optional exact justified-envy (blocking-pair) count under school-choice TTC.
    pub ttc_justified_envy_pairs: Option<usize>,
}

/// Aggregated report from a parallel multi-market Monte Carlo run.
#[derive(Debug, Clone, PartialEq)]
pub struct MonteCarloReport {
    /// Number of replications completed.
    pub num_markets: usize,
    /// Worker thread count actually used.
    pub threads_used: usize,
    /// Market imbalance ratio $\rho = N / Q$.
    pub imbalance_ratio: f64,
    /// Doctor mean rank under DPDA.
    pub dpda_doctor_rank: MetricEstimate,
    /// Doctor mean rank under HPDA.
    pub hpda_doctor_rank: MetricEstimate,
    /// Hospital mean rank under DPDA.
    pub dpda_hospital_rank: MetricEstimate,
    /// Hospital mean rank under HPDA.
    pub hpda_hospital_rank: MetricEstimate,
    /// Core multiplicity share across doctors.
    pub core_fraction: MetricEstimate,
    /// Unmatched doctor share.
    pub doctor_unmatched_rate: MetricEstimate,
    /// Hospital capacity fill share.
    pub hospital_fill_rate: MetricEstimate,
    /// Stability verification pass rate (must be 1.0 across all DA instances).
    pub stability_pass_rate: ProportionEstimate,
    /// Strategic truncation profitable manipulation rate (if evaluated).
    pub truncation_gain_rate: Option<ProportionEstimate>,
    /// Strategic truncation unmatch-risk rate (if evaluated).
    pub truncation_unmatch_risk_rate: Option<ProportionEstimate>,
    /// Mean rank gain from truncation across markets (if evaluated).
    pub truncation_mean_rank_gain: Option<MetricEstimate>,
    /// School-choice TTC doctor mean rank (if evaluated).
    pub ttc_doctor_rank: Option<MetricEstimate>,
    /// School-choice TTC justified-envy blocking-pair count (if evaluated).
    pub ttc_justified_envy_pairs: Option<MetricEstimate>,
    /// Exact paired difference test (analytic Student-$t$, bootstrap, and sign-flip permutation)
    /// comparing DPDA vs. HPDA doctor mean rank across replications.
    pub dpda_vs_hpda_doctor_test: PairedDifferenceTest,
    /// Optional paired difference test comparing School-Choice TTC vs. DPDA doctor mean rank.
    pub dpda_vs_ttc_doctor_test: Option<PairedDifferenceTest>,
    /// Wall-clock runtime in milliseconds.
    pub wall_clock_ms: f64,
}

impl MonteCarloReport {
    /// Serialize the full Monte Carlo simulation report as formatted RFC 8259 JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        let opt_prop = |p: Option<ProportionEstimate>| match p {
            Some(v) => v.to_json_inline(),
            None => "null".to_string(),
        };
        let opt_metric = |m: Option<MetricEstimate>| match m {
            Some(v) => v.to_json_inline(),
            None => "null".to_string(),
        };
        let opt_paired = |t: Option<PairedDifferenceTest>| match t {
            Some(v) => v.to_json_inline(),
            None => "null".to_string(),
        };
        format!(
            "{{\n  \"num_markets\": {},\n  \"threads_used\": {},\n  \"imbalance_ratio\": {},\n  \"wall_clock_ms\": {},\n  \"dpda_doctor_rank\": {},\n  \"hpda_doctor_rank\": {},\n  \"dpda_hospital_rank\": {},\n  \"hpda_hospital_rank\": {},\n  \"core_fraction\": {},\n  \"doctor_unmatched_rate\": {},\n  \"hospital_fill_rate\": {},\n  \"stability_pass_rate\": {},\n  \"truncation_gain_rate\": {},\n  \"truncation_unmatch_risk_rate\": {},\n  \"truncation_mean_rank_gain\": {},\n  \"ttc_doctor_rank\": {},\n  \"ttc_justified_envy_pairs\": {},\n  \"dpda_vs_hpda_doctor_test\": {},\n  \"dpda_vs_ttc_doctor_test\": {}\n}}",
            self.num_markets,
            self.threads_used,
            format_f64_json(self.imbalance_ratio),
            format_f64_json(self.wall_clock_ms),
            self.dpda_doctor_rank.to_json_inline(),
            self.hpda_doctor_rank.to_json_inline(),
            self.dpda_hospital_rank.to_json_inline(),
            self.hpda_hospital_rank.to_json_inline(),
            self.core_fraction.to_json_inline(),
            self.doctor_unmatched_rate.to_json_inline(),
            self.hospital_fill_rate.to_json_inline(),
            self.stability_pass_rate.to_json_inline(),
            opt_prop(self.truncation_gain_rate),
            opt_prop(self.truncation_unmatch_risk_rate),
            opt_metric(self.truncation_mean_rank_gain),
            opt_metric(self.ttc_doctor_rank),
            opt_metric(self.ttc_justified_envy_pairs),
            self.dpda_vs_hpda_doctor_test.to_json_inline(),
            opt_paired(self.dpda_vs_ttc_doctor_test),
        )
    }
}

/// Resolve hospital quotas from `config` (custom quotas or balanced apportionment).
fn resolve_quotas(config: &MarketGeneratorConfig) -> Result<Vec<usize>> {
    if let Some(ref q) = config.custom_quotas {
        return Ok(q.clone());
    }
    let m = config.num_hospitals;
    let min_q = usize::from(config.total_slots >= m);
    let weights = vec![1.0_f64; m];
    hamilton_apportion(&weights, config.total_slots, min_q)
}

/// Append top `k` ranked candidate IDs into `out` using caller-owned scratch buffers
/// (`pool_buf` and `scored_buf`), performing zero heap allocations after warm-up.
#[allow(clippy::too_many_arguments)]
fn sample_ranked_into(
    candidates: &[usize],
    k: usize,
    common: &[f64],
    alpha: f64,
    rng: &mut Xoshiro256PlusPlus,
    pool_buf: &mut Vec<usize>,
    scored_buf: &mut Vec<(f64, usize)>,
    out: &mut Vec<usize>,
) {
    let take_k = k.min(candidates.len());
    if take_k == 0 {
        return;
    }
    if alpha == 0.0 {
        pool_buf.clear();
        pool_buf.extend_from_slice(candidates);
        let len = pool_buf.len();
        for i in 0..take_k {
            if let Ok(offset) = rng.next_usize_bounded(len - i) {
                pool_buf.swap(i, i + offset);
            }
        }
        out.extend_from_slice(&pool_buf[..take_k]);
        return;
    }

    let beta = (1.0 - alpha * alpha).max(0.0).sqrt();
    scored_buf.clear();
    if scored_buf.capacity() < candidates.len() {
        scored_buf.reserve(candidates.len() - scored_buf.capacity());
    }
    for &id in candidates {
        let u = alpha * common[id] + beta * rng.standard_normal();
        scored_buf.push((u, id));
    }

    let cmp_desc =
        |x: &(f64, usize), y: &(f64, usize)| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1));

    if take_k < scored_buf.len() {
        scored_buf.select_nth_unstable_by(take_k - 1, cmp_desc);
        scored_buf.truncate(take_k);
    }
    // `cmp_desc` breaks ties strictly by unique ID, so unstable sort is bit-identical and zero-alloc.
    scored_buf.sort_unstable_by(cmp_desc);
    for &(_, id) in scored_buf.iter() {
        out.push(id);
    }
}

/// Draw top `k` indices from `candidates` scored by `a * common[id] + b * N(0, 1)`.
fn sample_ranked_list(
    candidates: &[usize],
    k: usize,
    common: &[f64],
    alpha: f64,
    rng: &mut Xoshiro256PlusPlus,
    pool_buf: &mut Vec<usize>,
    scored_buf: &mut Vec<(f64, usize)>,
) -> Vec<usize> {
    let take_k = k.min(candidates.len());
    let mut out = Vec::with_capacity(take_k);
    sample_ranked_into(
        candidates, k, common, alpha, rng, pool_buf, scored_buf, &mut out,
    );
    out
}

/// Generate a random singles matching market from `config` using `rng`.
pub fn generate_random_market(
    config: &MarketGeneratorConfig,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<Market> {
    config.validate()?;
    let n = config.num_doctors;
    let m = config.num_hospitals;
    let quotas = resolve_quotas(config)?;

    let theta: Vec<f64> = match &config.hospital_quality {
        Some(q) => q.clone(),
        None => (0..m).map(|_| rng.standard_normal()).collect(),
    };
    let phi: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();

    let all_hospitals: Vec<HospitalId> = (0..m).collect();
    let k_d = if config.doctor_list_len == 0 {
        m
    } else {
        config.doctor_list_len.min(m)
    };

    let mut doctor_prefs: Vec<Vec<HospitalId>> = Vec::with_capacity(n);
    let mut app_counts = vec![0usize; m];
    let mut pool_buf: Vec<usize> = Vec::with_capacity(m.max(n));
    let mut scored_buf: Vec<(f64, usize)> = Vec::with_capacity(m.max(n));

    for _ in 0..n {
        let list = sample_ranked_list(
            &all_hospitals,
            k_d,
            &theta,
            config.doctor_common_weight,
            rng,
            &mut pool_buf,
            &mut scored_buf,
        );
        for &h in &list {
            app_counts[h] += 1;
        }
        doctor_prefs.push(list);
    }

    // Flat CSR applicant staging (zero M separate Vec<DoctorId> reallocations).
    let mut app_offsets = Vec::with_capacity(m + 1);
    app_offsets.push(0);
    let mut total_apps = 0usize;
    for &c in &app_counts {
        total_apps += c;
        app_offsets.push(total_apps);
    }
    let mut app_write = app_offsets[..m].to_vec();
    let mut app_flat = vec![0usize; total_apps];
    for (d, list) in doctor_prefs.iter().enumerate() {
        for &h in list {
            let dst = app_write[h];
            app_flat[dst] = d;
            app_write[h] = dst + 1;
        }
    }

    let all_doctors: Vec<DoctorId> = (0..n).collect();
    let full_hospital_priorities =
        config.hospital_list_len == 0 && n.saturating_mul(m) <= 2_000_000;
    let l_h = if config.hospital_list_len == 0 {
        n
    } else {
        config.hospital_list_len.min(n)
    };

    let mut hospital_prefs: Vec<Vec<DoctorId>> = Vec::with_capacity(m);
    for h in 0..m {
        let pool: &[DoctorId] = if full_hospital_priorities || k_d == m {
            &all_doctors
        } else {
            &app_flat[app_offsets[h]..app_offsets[h + 1]]
        };
        let list = sample_ranked_list(
            pool,
            l_h,
            &phi,
            config.hospital_common_weight,
            rng,
            &mut pool_buf,
            &mut scored_buf,
        );
        hospital_prefs.push(list);
    }

    Market::new(quotas, doctor_prefs, hospital_prefs)
}

/// Generate a random couples residency market from `config` using `rng`.
pub fn generate_random_couples_market(
    config: &MarketGeneratorConfig,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<CouplesMarket> {
    config.validate()?;
    let n = config.num_doctors;
    let m = config.num_hospitals;
    let k_couples = config.num_couples;
    let num_singles = n - 2 * k_couples;
    let quotas = resolve_quotas(config)?;

    let theta: Vec<f64> = match &config.hospital_quality {
        Some(q) => q.clone(),
        None => (0..m).map(|_| rng.standard_normal()).collect(),
    };
    let phi: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();

    let regions: Vec<usize> = match &config.hospital_regions {
        Some(r) => r.clone(),
        None => {
            let nr = config.num_regions.max(1);
            (0..m).map(|h| h % nr).collect()
        }
    };

    let all_hospitals: Vec<HospitalId> = (0..m).collect();
    let k_d = if config.doctor_list_len == 0 {
        m
    } else {
        config.doctor_list_len.min(m)
    };

    let singles: Vec<DoctorId> = (0..num_singles).collect();
    let mut single_prefs: Vec<Vec<HospitalId>> = Vec::with_capacity(num_singles);
    let mut applicants: Vec<Vec<DoctorId>> = vec![Vec::new(); m];
    let mut pool_buf: Vec<usize> = Vec::with_capacity(m.max(n));
    let mut scored_buf: Vec<(f64, usize)> = Vec::with_capacity(m.max(n));

    for &d in &singles {
        let list = sample_ranked_list(
            &all_hospitals,
            k_d,
            &theta,
            config.doctor_common_weight,
            rng,
            &mut pool_buf,
            &mut scored_buf,
        );
        for &h in &list {
            applicants[h].push(d);
        }
        single_prefs.push(list);
    }

    let couple_list_len = config.couple_list_len.max(1);
    let m_c = (((couple_list_len as f64).sqrt().ceil() as usize) + 3)
        .max(6)
        .min(m);
    let a_d = config.doctor_common_weight;
    let b_d = (1.0 - a_d * a_d).max(0.0).sqrt();

    let mut couples: Vec<CoupleSpec> = Vec::with_capacity(k_couples);
    let mut pair_scores: Vec<(f64, CouplePrefPair)> = Vec::with_capacity(m_c * m_c + 2 * m_c);
    let mut top1_buf: Vec<(f64, usize)> = Vec::with_capacity(m);
    let mut top2_buf: Vec<(f64, usize)> = Vec::with_capacity(m);
    let mut seen_pairs: HashSet<CouplePrefPair> = HashSet::with_capacity(couple_list_len);
    let mut d1_stamp = vec![0u32; m];
    let mut d2_stamp = vec![0u32; m];
    let mut stamp_epoch: u32 = 0;

    for c_id in 0..k_couples {
        let d1 = num_singles + 2 * c_id;
        let d2 = d1 + 1;

        sample_top_with_scores_into(&all_hospitals, m_c, &theta, a_d, b_d, rng, &mut top1_buf);
        sample_top_with_scores_into(&all_hospitals, m_c, &theta, a_d, b_d, rng, &mut top2_buf);

        pair_scores.clear();
        for &(u1, h1) in &top1_buf {
            for &(u2, h2) in &top2_buf {
                if h1 == h2 && quotas[h1] < 2 {
                    continue;
                }
                let coloc = if regions[h1] == regions[h2] {
                    config.colocation_bonus
                } else {
                    0.0
                };
                pair_scores.push((
                    u1 + u2 + coloc,
                    CouplePrefPair {
                        first: Some(h1),
                        second: Some(h2),
                    },
                ));
            }
        }
        for &(u1, h1) in top1_buf.iter().take(3) {
            pair_scores.push((
                u1 - 3.0,
                CouplePrefPair {
                    first: Some(h1),
                    second: None,
                },
            ));
        }
        for &(u2, h2) in top2_buf.iter().take(3) {
            pair_scores.push((
                u2 - 3.0,
                CouplePrefPair {
                    first: None,
                    second: Some(h2),
                },
            ));
        }

        pair_scores.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.first.cmp(&b.1.first))
                .then_with(|| a.1.second.cmp(&b.1.second))
        });

        stamp_epoch = stamp_epoch.wrapping_add(1);
        if stamp_epoch == 0 {
            d1_stamp.fill(0);
            d2_stamp.fill(0);
            stamp_epoch = 1;
        }

        let mut prefs: Vec<CouplePrefPair> = Vec::with_capacity(couple_list_len);
        seen_pairs.clear();

        for &(_, pair) in &pair_scores {
            if prefs.len() >= couple_list_len {
                break;
            }
            if seen_pairs.insert(pair) {
                if let Some(h1) = pair.first {
                    if d1_stamp[h1] != stamp_epoch {
                        d1_stamp[h1] = stamp_epoch;
                        applicants[h1].push(d1);
                    }
                }
                if let Some(h2) = pair.second {
                    if d2_stamp[h2] != stamp_epoch {
                        d2_stamp[h2] = stamp_epoch;
                        applicants[h2].push(d2);
                    }
                }
                prefs.push(pair);
            }
        }

        couples.push(CoupleSpec {
            id: c_id,
            first_doctor: d1,
            second_doctor: d2,
            prefs,
        });
    }

    let all_doctors: Vec<DoctorId> = (0..n).collect();
    let full_hospital_priorities =
        config.hospital_list_len == 0 && n.saturating_mul(m) <= 2_000_000;
    let l_h = if config.hospital_list_len == 0 {
        n
    } else {
        config.hospital_list_len.min(n)
    };

    let mut hospital_prefs: Vec<Vec<DoctorId>> = Vec::with_capacity(m);
    for app_list in applicants.iter().take(m) {
        let pool: &[DoctorId] = if full_hospital_priorities {
            &all_doctors
        } else {
            app_list
        };
        let list = sample_ranked_list(
            pool,
            l_h,
            &phi,
            config.hospital_common_weight,
            rng,
            &mut pool_buf,
            &mut scored_buf,
        );
        hospital_prefs.push(list);
    }

    CouplesMarket::new(n, quotas, singles, single_prefs, couples, hospital_prefs)
}

fn sample_top_with_scores_into(
    candidates: &[usize],
    k: usize,
    common: &[f64],
    alpha: f64,
    beta: f64,
    rng: &mut Xoshiro256PlusPlus,
    scored: &mut Vec<(f64, usize)>,
) {
    let take_k = k.min(candidates.len());
    scored.clear();
    if scored.capacity() < candidates.len() {
        scored.reserve(candidates.len() - scored.capacity());
    }
    for &h in candidates {
        scored.push((alpha * common[h] + beta * rng.standard_normal(), h));
    }
    let cmp_desc =
        |x: &(f64, usize), y: &(f64, usize)| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1));
    if take_k > 0 && take_k < scored.len() {
        scored.select_nth_unstable_by(take_k - 1, cmp_desc);
        scored.truncate(take_k);
    }
    scored.sort_unstable_by(cmp_desc);
}

/// Per-thread flat contiguous workspace reused across all Monte Carlo replications on that thread.
///
/// Eliminates all inner-loop `Vec<Vec<...>>`, `Market`, `Matching`, and `BinaryHeap` allocations.
struct MonteCarloWorkspace {
    n: usize,
    m: usize,
    use_dense_ranks: bool,
    all_hospitals: Vec<HospitalId>,
    all_doctors: Vec<DoctorId>,
    theta: Vec<f64>,
    phi: Vec<f64>,
    pool_buf: Vec<usize>,
    scored_buf: Vec<(f64, usize)>,
    doc_offsets: Vec<usize>,
    doc_flat: Vec<HospitalId>,
    app_counts: Vec<usize>,
    app_offsets: Vec<usize>,
    app_write: Vec<usize>,
    app_flat: Vec<DoctorId>,
    hosp_offsets: Vec<usize>,
    hosp_flat: Vec<DoctorId>,
    doc_ranks_dense: Vec<Rank>,
    hosp_ranks_dense: Vec<Rank>,
    doc_rank_offsets: Vec<usize>,
    doc_rank_entries: Vec<(usize, Rank)>,
    hosp_rank_offsets: Vec<usize>,
    hosp_rank_entries: Vec<(usize, Rank)>,
    da_ws: DaWorkspace,
    ttc_ws: TtcWorkspace,
    verify_ws: VerifyWorkspace,
    dpda_match: Vec<Option<HospitalId>>,
    hpda_match: Vec<Option<HospitalId>>,
    cand_buf: Vec<usize>,
    hosp_fill_dpda: Vec<usize>,
    hosp_rank_sum_dpda: Vec<f64>,
}

impl MonteCarloWorkspace {
    fn new(n: usize, m: usize) -> Self {
        let dense_cells = n.saturating_mul(m);
        let use_dense_ranks = dense_cells <= WS_DENSE_RANK_LIMIT;
        Self {
            n,
            m,
            use_dense_ranks,
            all_hospitals: (0..m).collect(),
            all_doctors: (0..n).collect(),
            theta: vec![0.0_f64; m],
            phi: vec![0.0_f64; n],
            pool_buf: Vec::with_capacity(m.max(n)),
            scored_buf: Vec::with_capacity(m.max(n)),
            doc_offsets: Vec::with_capacity(n + 1),
            doc_flat: Vec::new(),
            app_counts: vec![0usize; m],
            app_offsets: Vec::with_capacity(m + 1),
            app_write: vec![0usize; m],
            app_flat: Vec::new(),
            hosp_offsets: Vec::with_capacity(m + 1),
            hosp_flat: Vec::new(),
            doc_ranks_dense: if use_dense_ranks {
                vec![UNACCEPTABLE; dense_cells]
            } else {
                Vec::new()
            },
            hosp_ranks_dense: if use_dense_ranks {
                vec![UNACCEPTABLE; dense_cells]
            } else {
                Vec::new()
            },
            doc_rank_offsets: Vec::with_capacity(if use_dense_ranks { 0 } else { n + 1 }),
            doc_rank_entries: Vec::new(),
            hosp_rank_offsets: Vec::with_capacity(if use_dense_ranks { 0 } else { m + 1 }),
            hosp_rank_entries: Vec::new(),
            da_ws: DaWorkspace::new(),
            ttc_ws: TtcWorkspace::new(),
            verify_ws: VerifyWorkspace::new(),
            dpda_match: vec![None; n],
            hpda_match: vec![None; n],
            cand_buf: Vec::with_capacity(n.max(m)),
            hosp_fill_dpda: vec![0usize; m],
            hosp_rank_sum_dpda: vec![0.0_f64; m],
        }
    }

    /// Clear only the previously touched entries in dense rank matrices in $O(\sum |L|)$ time.
    fn clear_previous_dense_ranks(&mut self) {
        if !self.use_dense_ranks {
            return;
        }
        let m = self.m;
        let n = self.n;
        if self.doc_offsets.len() == n + 1 {
            for d in 0..n {
                let row = d * m;
                let s = self.doc_offsets[d];
                let e = self.doc_offsets[d + 1];
                for &h in &self.doc_flat[s..e] {
                    self.doc_ranks_dense[row + h] = UNACCEPTABLE;
                }
            }
        }
        if self.hosp_offsets.len() == m + 1 {
            for h in 0..m {
                let row = h * n;
                let s = self.hosp_offsets[h];
                let e = self.hosp_offsets[h + 1];
                for &d in &self.hosp_flat[s..e] {
                    self.hosp_ranks_dense[row + d] = UNACCEPTABLE;
                }
            }
        }
    }

    fn populate_market(&mut self, mc_cfg: &MarketGeneratorConfig, rng: &mut Xoshiro256PlusPlus) {
        let n = self.n;
        let m = self.m;
        self.clear_previous_dense_ranks();

        if let Some(ref q) = mc_cfg.hospital_quality {
            self.theta.copy_from_slice(q);
        } else {
            for slot in &mut self.theta {
                *slot = rng.standard_normal();
            }
        }
        for slot in &mut self.phi {
            *slot = rng.standard_normal();
        }

        let k_d = if mc_cfg.doctor_list_len == 0 {
            m
        } else {
            mc_cfg.doctor_list_len.min(m)
        };

        self.doc_offsets.clear();
        self.doc_flat.clear();
        self.doc_offsets.push(0);
        self.app_counts.fill(0);

        for _ in 0..n {
            let start = self.doc_flat.len();
            sample_ranked_into(
                &self.all_hospitals,
                k_d,
                &self.theta,
                mc_cfg.doctor_common_weight,
                rng,
                &mut self.pool_buf,
                &mut self.scored_buf,
                &mut self.doc_flat,
            );
            for &h in &self.doc_flat[start..] {
                self.app_counts[h] += 1;
            }
            self.doc_offsets.push(self.doc_flat.len());
        }

        // Flat CSR applicant staging via counting sort.
        self.app_offsets.clear();
        self.app_offsets.push(0);
        let mut total_apps = 0usize;
        for &c in &self.app_counts {
            total_apps += c;
            self.app_offsets.push(total_apps);
        }
        self.app_write.copy_from_slice(&self.app_offsets[..m]);
        self.app_flat.resize(total_apps, 0);
        for d in 0..n {
            let s = self.doc_offsets[d];
            let e = self.doc_offsets[d + 1];
            for &h in &self.doc_flat[s..e] {
                let dst = self.app_write[h];
                self.app_flat[dst] = d;
                self.app_write[h] = dst + 1;
            }
        }

        let full_hospital_priorities =
            mc_cfg.hospital_list_len == 0 && n.saturating_mul(m) <= 2_000_000;
        let l_h = if mc_cfg.hospital_list_len == 0 {
            n
        } else {
            mc_cfg.hospital_list_len.min(n)
        };

        self.hosp_offsets.clear();
        self.hosp_flat.clear();
        self.hosp_offsets.push(0);
        for h in 0..m {
            let pool: &[DoctorId] = if full_hospital_priorities || k_d == m {
                &self.all_doctors
            } else {
                &self.app_flat[self.app_offsets[h]..self.app_offsets[h + 1]]
            };
            sample_ranked_into(
                pool,
                l_h,
                &self.phi,
                mc_cfg.hospital_common_weight,
                rng,
                &mut self.pool_buf,
                &mut self.scored_buf,
                &mut self.hosp_flat,
            );
            self.hosp_offsets.push(self.hosp_flat.len());
        }

        // Build rank indices in flat storage.
        if self.use_dense_ranks {
            for d in 0..n {
                let row = d * m;
                let s = self.doc_offsets[d];
                let e = self.doc_offsets[d + 1];
                for (r, &h) in self.doc_flat[s..e].iter().enumerate() {
                    self.doc_ranks_dense[row + h] = r as Rank;
                }
            }
            for h in 0..m {
                let row = h * n;
                let s = self.hosp_offsets[h];
                let e = self.hosp_offsets[h + 1];
                for (r, &d) in self.hosp_flat[s..e].iter().enumerate() {
                    self.hosp_ranks_dense[row + d] = r as Rank;
                }
            }
        } else {
            self.doc_rank_offsets.clear();
            self.doc_rank_entries.clear();
            self.doc_rank_offsets.push(0);
            for d in 0..n {
                let s = self.doc_offsets[d];
                let e = self.doc_offsets[d + 1];
                let ent_start = self.doc_rank_entries.len();
                for (r, &h) in self.doc_flat[s..e].iter().enumerate() {
                    self.doc_rank_entries.push((h, r as Rank));
                }
                self.doc_rank_entries[ent_start..].sort_unstable_by_key(|&(t, _)| t);
                self.doc_rank_offsets.push(self.doc_rank_entries.len());
            }

            self.hosp_rank_offsets.clear();
            self.hosp_rank_entries.clear();
            self.hosp_rank_offsets.push(0);
            for h in 0..m {
                let s = self.hosp_offsets[h];
                let e = self.hosp_offsets[h + 1];
                let ent_start = self.hosp_rank_entries.len();
                for (r, &d) in self.hosp_flat[s..e].iter().enumerate() {
                    self.hosp_rank_entries.push((d, r as Rank));
                }
                self.hosp_rank_entries[ent_start..].sort_unstable_by_key(|&(t, _)| t);
                self.hosp_rank_offsets.push(self.hosp_rank_entries.len());
            }
        }
    }

    fn run_replication(
        &mut self,
        rep_id: usize,
        config: &MonteCarloConfig,
        quotas: &[usize],
        total_capacity: usize,
    ) -> SingleMarketSimOutput {
        let mut rng = Xoshiro256PlusPlus::from_replication(config.base_seed, rep_id as u64);
        self.populate_market(&config.market_config, &mut rng);

        let n = self.n;
        let m = self.m;
        let doc_ranks = if self.use_dense_ranks {
            FlatRankRef::Dense {
                num_owners: n,
                num_targets: m,
                ranks: &self.doc_ranks_dense,
            }
        } else {
            FlatRankRef::Sparse {
                offsets: &self.doc_rank_offsets,
                entries: &self.doc_rank_entries,
            }
        };
        let hosp_ranks = if self.use_dense_ranks {
            FlatRankRef::Dense {
                num_owners: m,
                num_targets: n,
                ranks: &self.hosp_ranks_dense,
            }
        } else {
            FlatRankRef::Sparse {
                offsets: &self.hosp_rank_offsets,
                entries: &self.hosp_rank_entries,
            }
        };
        let view = FlatMarketView {
            num_doctors: n,
            num_hospitals: m,
            quotas,
            doc_offsets: &self.doc_offsets,
            doc_flat: &self.doc_flat,
            hosp_offsets: &self.hosp_offsets,
            hosp_flat: &self.hosp_flat,
            doc_ranks,
            hosp_ranks,
        };

        // 1. DPDA solve & exact stability check (zero heap allocations).
        let _ = dpda_flat_into(view, &mut self.da_ws, false, None);
        self.dpda_match.copy_from_slice(&self.da_ws.doctor_match);
        let dpda_stable =
            count_blocking_pairs_flat(view, &self.dpda_match, &mut self.verify_ws, true) == Some(0);

        // 2. HPDA solve & exact stability check (zero heap allocations).
        let _ = hpda_flat_into(view, &mut self.da_ws, false, None);
        self.hpda_match.copy_from_slice(&self.da_ws.doctor_match);
        let hpda_stable =
            count_blocking_pairs_flat(view, &self.hpda_match, &mut self.verify_ws, true) == Some(0);

        // Compute DPDA / HPDA welfare metrics and core multiplicity in a single pass.
        let mut dpda_doc_sum = KahanAccumulator::new();
        let mut dpda_doc_cnt = 0usize;
        let mut dpda_hosp_sum = KahanAccumulator::new();
        let mut dpda_hosp_cnt = 0usize;

        let mut hpda_doc_sum = KahanAccumulator::new();
        let mut hpda_doc_cnt = 0usize;
        let mut hpda_hosp_sum = KahanAccumulator::new();
        let mut hpda_hosp_cnt = 0usize;

        let mut matched_dpda = 0usize;
        let mut multi_stable = 0usize;

        let track_hosp_trunc = config.evaluate_truncation
            && config.truncation_sample_agents > 0
            && config.truncation_side == TruncationSide::HospitalUnderDpda;
        if track_hosp_trunc {
            self.hosp_fill_dpda.fill(0);
            self.hosp_rank_sum_dpda.fill(0.0);
        }

        for d in 0..n {
            let md = self.dpda_match[d];
            let mh = self.hpda_match[d];
            if md != mh {
                multi_stable += 1;
            }
            if let Some(h) = md {
                matched_dpda += 1;
                let dr = view.doctor_rank(d, h);
                if dr != UNACCEPTABLE {
                    dpda_doc_sum.add((dr as f64) + 1.0);
                    dpda_doc_cnt += 1;
                }
                let hr = view.hospital_rank(h, d);
                if hr != UNACCEPTABLE {
                    let r1 = (hr as f64) + 1.0;
                    dpda_hosp_sum.add(r1);
                    dpda_hosp_cnt += 1;
                    if track_hosp_trunc {
                        self.hosp_fill_dpda[h] += 1;
                        self.hosp_rank_sum_dpda[h] += r1;
                    }
                }
            }
            if let Some(h) = mh {
                let dr = view.doctor_rank(d, h);
                if dr != UNACCEPTABLE {
                    hpda_doc_sum.add((dr as f64) + 1.0);
                    hpda_doc_cnt += 1;
                }
                let hr = view.hospital_rank(h, d);
                if hr != UNACCEPTABLE {
                    hpda_hosp_sum.add((hr as f64) + 1.0);
                    hpda_hosp_cnt += 1;
                }
            }
        }

        let dpda_doctor_rank = if dpda_doc_cnt > 0 {
            dpda_doc_sum.sum() / (dpda_doc_cnt as f64)
        } else {
            f64::NAN
        };
        let hpda_doctor_rank = if hpda_doc_cnt > 0 {
            hpda_doc_sum.sum() / (hpda_doc_cnt as f64)
        } else {
            f64::NAN
        };
        let dpda_hospital_rank = if dpda_hosp_cnt > 0 {
            dpda_hosp_sum.sum() / (dpda_hosp_cnt as f64)
        } else {
            f64::NAN
        };
        let hpda_hospital_rank = if hpda_hosp_cnt > 0 {
            hpda_hosp_sum.sum() / (hpda_hosp_cnt as f64)
        } else {
            f64::NAN
        };
        let core_fraction = if n > 0 {
            (multi_stable as f64) / (n as f64)
        } else {
            0.0
        };
        let doctor_unmatched_rate = if n > 0 {
            ((n - matched_dpda) as f64) / (n as f64)
        } else {
            0.0
        };
        let hospital_fill_rate = if total_capacity > 0 {
            (matched_dpda as f64) / (total_capacity as f64)
        } else {
            0.0
        };

        // 3. Strategic preference truncation counterfactuals (zero heap allocations).
        let mut truncation_gains = 0usize;
        let mut truncation_trials = 0usize;
        let mut truncation_unmatched_penalties = 0usize;
        let mut rank_gain_acc = KahanAccumulator::new();
        let mut rank_gain_count = 0usize;

        if config.evaluate_truncation && config.truncation_sample_agents > 0 {
            match config.truncation_side {
                TruncationSide::DoctorUnderHpda => {
                    self.cand_buf.clear();
                    for d in 0..n {
                        // Per MATH_SPEC Section 6.3, sample doctors matched under truthful HPDA
                        // so unmatch risk is exact P(mu_H^(tau)(d) = empty | mu_H(d) != empty).
                        if view.doc_prefs(d).len() >= 2 && self.hpda_match[d].is_some() {
                            self.cand_buf.push(d);
                        }
                    }
                    rng.shuffle(&mut self.cand_buf);
                    self.cand_buf.truncate(config.truncation_sample_agents);

                    for idx in 0..self.cand_buf.len() {
                        let d = self.cand_buf[idx];
                        let orig_len = view.doc_prefs(d).len();
                        let tau = ((orig_len as f64) * config.truncation_retain_fraction)
                            .floor()
                            .max(1.0) as usize;
                        let tau = tau.min(orig_len - 1);

                        let _ = hpda_flat_into(view, &mut self.da_ws, false, Some((d, tau)));
                        truncation_trials += 1;

                        let orig_h = self.hpda_match[d];
                        let new_h = self.da_ws.doctor_match[d];
                        let orig_rank = orig_h.map_or(UNACCEPTABLE, |h| view.doctor_rank(d, h));
                        let new_rank = new_h.map_or(UNACCEPTABLE, |h| view.doctor_rank(d, h));

                        if new_rank < orig_rank {
                            truncation_gains += 1;
                        }
                        if orig_h.is_some() && new_h.is_none() {
                            truncation_unmatched_penalties += 1;
                        }
                        if orig_rank != UNACCEPTABLE && new_rank != UNACCEPTABLE {
                            rank_gain_acc.add((orig_rank as f64) - (new_rank as f64));
                            rank_gain_count += 1;
                        }
                    }
                }
                TruncationSide::HospitalUnderDpda => {
                    self.cand_buf.clear();
                    for h in 0..m {
                        if view.hosp_prefs(h).len() >= 2 && self.hosp_fill_dpda[h] > 0 {
                            self.cand_buf.push(h);
                        }
                    }
                    rng.shuffle(&mut self.cand_buf);
                    self.cand_buf.truncate(config.truncation_sample_agents);

                    for idx in 0..self.cand_buf.len() {
                        let h = self.cand_buf[idx];
                        let orig_len = view.hosp_prefs(h).len();
                        let tau = ((orig_len as f64) * config.truncation_retain_fraction)
                            .floor()
                            .max(1.0) as usize;
                        let tau = tau.min(orig_len - 1);

                        let _ = dpda_flat_into(view, &mut self.da_ws, false, Some((h, tau)));
                        truncation_trials += 1;

                        let orig_cnt = self.hosp_fill_dpda[h];
                        let orig_mean = self.hosp_rank_sum_dpda[h] / (orig_cnt as f64);

                        let mut new_cnt = 0usize;
                        let mut new_sum = KahanAccumulator::new();
                        for (d, &opt_h) in self.da_ws.doctor_match.iter().enumerate() {
                            if opt_h == Some(h) {
                                new_cnt += 1;
                                let r = view.hospital_rank(h, d);
                                if r != UNACCEPTABLE {
                                    new_sum.add((r as f64) + 1.0);
                                }
                            }
                        }

                        if new_cnt < orig_cnt {
                            truncation_unmatched_penalties += 1;
                        } else if new_cnt > 0 {
                            let new_mean = new_sum.sum() / (new_cnt as f64);
                            if new_mean.is_finite() && orig_mean.is_finite() {
                                rank_gain_acc.add(orig_mean - new_mean);
                                rank_gain_count += 1;
                                if new_mean < orig_mean - 1e-12 {
                                    truncation_gains += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        let truncation_mean_rank_gain = if rank_gain_count > 0 {
            rank_gain_acc.sum() / (rank_gain_count as f64)
        } else {
            f64::NAN
        };

        // 4. Optional school-choice TTC & justified-envy comparison (zero heap allocations).
        let (ttc_doctor_rank, ttc_justified_envy_pairs) = if config.run_ttc_comparison {
            let _ = school_choice_ttc_flat_into(view, &mut self.ttc_ws, false);
            let mut ttc_sum = KahanAccumulator::new();
            let mut ttc_cnt = 0usize;
            for (d, &opt_h) in self.ttc_ws.doctor_match.iter().enumerate() {
                if let Some(h) = opt_h {
                    let dr = view.doctor_rank(d, h);
                    if dr != UNACCEPTABLE {
                        ttc_sum.add((dr as f64) + 1.0);
                        ttc_cnt += 1;
                    }
                }
            }
            let mean_r = if ttc_cnt > 0 {
                ttc_sum.sum() / (ttc_cnt as f64)
            } else {
                f64::NAN
            };
            let envy = count_blocking_pairs_flat(
                view,
                &self.ttc_ws.doctor_match,
                &mut self.verify_ws,
                false,
            )
            .unwrap_or(0);
            (Some(mean_r), Some(envy))
        } else {
            (None, None)
        };

        SingleMarketSimOutput {
            replication_id: rep_id,
            dpda_doctor_rank,
            hpda_doctor_rank,
            dpda_hospital_rank,
            hpda_hospital_rank,
            core_fraction,
            doctor_unmatched_rate,
            hospital_fill_rate,
            both_stable: dpda_stable && hpda_stable,
            truncation_gains,
            truncation_trials,
            truncation_unmatched_penalties,
            truncation_mean_rank_gain,
            ttc_doctor_rank,
            ttc_justified_envy_pairs,
        }
    }
}

/// Execute parallel Monte Carlo market-thickness and strategic-truncation simulations
/// using `std::thread::scope`, per-thread zero-allocation workspaces, and deterministic
/// per-replication RNG substreams.
///
/// Results are reduced in canonical replication-index order so every numeric metric
/// is bit-for-bit invariant to the thread count `config.num_threads`.
pub fn run_monte_carlo(config: &MonteCarloConfig) -> Result<MonteCarloReport> {
    let (report, _) = run_monte_carlo_with_outputs(config)?;
    Ok(report)
}

fn run_monte_carlo_with_outputs(
    config: &MonteCarloConfig,
) -> Result<(MonteCarloReport, Vec<SingleMarketSimOutput>)> {
    config.validate()?;
    let start = Instant::now();

    let total_markets = config.num_markets;
    let detected = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let threads_used = if config.num_threads == 0 {
        detected.min(total_markets).max(1)
    } else {
        config.num_threads.min(total_markets).max(1)
    };

    let quotas = resolve_quotas(&config.market_config)?;
    let total_capacity: usize = quotas.iter().sum();
    let imbalance_ratio = if total_capacity > 0 {
        (config.market_config.num_doctors as f64) / (total_capacity as f64)
    } else {
        f64::INFINITY
    };

    let n_doc = config.market_config.num_doctors;
    let m_hosp = config.market_config.num_hospitals;
    let chunk_size = total_markets.div_ceil(threads_used);
    let mut all_outputs: Vec<SingleMarketSimOutput> = Vec::with_capacity(total_markets);

    if threads_used == 1 {
        let mut ws = MonteCarloWorkspace::new(n_doc, m_hosp);
        for rep_id in 0..total_markets {
            all_outputs.push(ws.run_replication(rep_id, config, &quotas, total_capacity));
        }
    } else {
        let quotas_ref: &[usize] = &quotas;
        let shard_results: Vec<Result<Vec<SingleMarketSimOutput>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads_used);
            for t in 0..threads_used {
                let lo = t * chunk_size;
                let hi = (lo + chunk_size).min(total_markets);
                if lo >= hi {
                    continue;
                }
                handles.push(scope.spawn(move || -> Result<Vec<SingleMarketSimOutput>> {
                    let mut ws = MonteCarloWorkspace::new(n_doc, m_hosp);
                    let mut local = Vec::with_capacity(hi - lo);
                    for rep_id in lo..hi {
                        local.push(ws.run_replication(rep_id, config, quotas_ref, total_capacity));
                    }
                    Ok(local)
                }));
            }

            let mut collected = Vec::with_capacity(handles.len());
            for handle in handles {
                match handle.join() {
                    Ok(res) => collected.push(res),
                    Err(_) => collected.push(Err(MatchmedError::IoError(
                        "Monte Carlo worker thread panicked".to_string(),
                    ))),
                }
            }
            collected
        });

        for shard in shard_results {
            all_outputs.extend(shard?);
        }
    }

    // Canonical index sort guarantees exact bit-for-bit thread-count invariance.
    all_outputs.sort_unstable_by_key(|o| o.replication_id);

    let dpda_doc: Vec<f64> = all_outputs.iter().map(|o| o.dpda_doctor_rank).collect();
    let hpda_doc: Vec<f64> = all_outputs.iter().map(|o| o.hpda_doctor_rank).collect();
    let dpda_hosp: Vec<f64> = all_outputs.iter().map(|o| o.dpda_hospital_rank).collect();
    let hpda_hosp: Vec<f64> = all_outputs.iter().map(|o| o.hpda_hospital_rank).collect();
    let core_frac: Vec<f64> = all_outputs.iter().map(|o| o.core_fraction).collect();
    let unmatch: Vec<f64> = all_outputs
        .iter()
        .map(|o| o.doctor_unmatched_rate)
        .collect();
    let fill: Vec<f64> = all_outputs.iter().map(|o| o.hospital_fill_rate).collect();

    let stable_count = all_outputs.iter().filter(|o| o.both_stable).count();
    let stability_pass_rate = ProportionEstimate::from_counts(stable_count, all_outputs.len())?;

    let (truncation_gain_rate, truncation_unmatch_risk_rate, truncation_mean_rank_gain) =
        if config.evaluate_truncation {
            let total_trials: usize = all_outputs.iter().map(|o| o.truncation_trials).sum();
            let total_gains: usize = all_outputs.iter().map(|o| o.truncation_gains).sum();
            let total_penalties: usize = all_outputs
                .iter()
                .map(|o| o.truncation_unmatched_penalties)
                .sum();
            let rank_gains: Vec<f64> = all_outputs
                .iter()
                .map(|o| o.truncation_mean_rank_gain)
                .collect();
            (
                Some(ProportionEstimate::from_counts(total_gains, total_trials)?),
                Some(ProportionEstimate::from_counts(
                    total_penalties,
                    total_trials,
                )?),
                Some(MetricEstimate::from_samples(&rank_gains)?),
            )
        } else {
            (None, None, None)
        };

    let (ttc_doctor_rank, ttc_justified_envy_pairs) = if config.run_ttc_comparison {
        let ranks: Vec<f64> = all_outputs
            .iter()
            .filter_map(|o| o.ttc_doctor_rank)
            .collect();
        let envies: Vec<f64> = all_outputs
            .iter()
            .filter_map(|o| o.ttc_justified_envy_pairs.map(|v| v as f64))
            .collect();
        (
            Some(MetricEstimate::from_samples(&ranks)?),
            Some(MetricEstimate::from_samples(&envies)?),
        )
    } else {
        (None, None)
    };

    let dpda_vs_hpda_doctor_test = paired_difference_test(
        &hpda_doc,
        &dpda_doc,
        500,
        2_000,
        config.base_seed ^ 0xD9DA_49DA_2026_0001,
    )?;

    let dpda_vs_ttc_doctor_test = if config.run_ttc_comparison {
        let mut dpda_paired = Vec::with_capacity(all_outputs.len());
        let mut ttc_paired = Vec::with_capacity(all_outputs.len());
        for o in &all_outputs {
            if let Some(tr) = o.ttc_doctor_rank {
                if o.dpda_doctor_rank.is_finite() && tr.is_finite() {
                    dpda_paired.push(o.dpda_doctor_rank);
                    ttc_paired.push(tr);
                }
            }
        }
        Some(paired_difference_test(
            &dpda_paired,
            &ttc_paired,
            500,
            2_000,
            config.base_seed ^ 0xD9DA_77C0_2026_0002,
        )?)
    } else {
        None
    };

    let wall_clock_ms = start.elapsed().as_secs_f64() * 1_000.0;

    let report = MonteCarloReport {
        num_markets: all_outputs.len(),
        threads_used,
        imbalance_ratio,
        dpda_doctor_rank: MetricEstimate::from_samples(&dpda_doc)?,
        hpda_doctor_rank: MetricEstimate::from_samples(&hpda_doc)?,
        dpda_hospital_rank: MetricEstimate::from_samples(&dpda_hosp)?,
        hpda_hospital_rank: MetricEstimate::from_samples(&hpda_hosp)?,
        core_fraction: MetricEstimate::from_samples(&core_frac)?,
        doctor_unmatched_rate: MetricEstimate::from_samples(&unmatch)?,
        hospital_fill_rate: MetricEstimate::from_samples(&fill)?,
        stability_pass_rate,
        truncation_gain_rate,
        truncation_unmatch_risk_rate,
        truncation_mean_rank_gain,
        ttc_doctor_rank,
        ttc_justified_envy_pairs,
        dpda_vs_hpda_doctor_test,
        dpda_vs_ttc_doctor_test,
        wall_clock_ms,
    };

    Ok((report, all_outputs))
}

/// Nonparametric bootstrap point estimate, standard error, and 95% percentile CI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapEstimate {
    /// Original sample mean $\bar{x}$.
    pub point_estimate: f64,
    /// Bootstrap standard error across `num_resamples` resampled means.
    pub bootstrap_se: f64,
    /// 2.5th percentile of bootstrap sample means.
    pub ci95_low: f64,
    /// 97.5th percentile of bootstrap sample means.
    pub ci95_high: f64,
    /// Number of bootstrap resamples drawn.
    pub num_resamples: usize,
}

/// Compute a deterministic nonparametric bootstrap SE and 95% percentile CI for the sample mean
/// using [`Xoshiro256StarStar`] with 4x-unrolled inner accumulation and automatic `std::thread::scope`
/// parallelism for large resample counts (`>= 4_096`).
pub fn bootstrap_mean_ci(
    samples: &[f64],
    num_resamples: usize,
    seed: u64,
) -> Result<BootstrapEstimate> {
    let finite: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n == 0 {
        return Ok(BootstrapEstimate {
            point_estimate: f64::NAN,
            bootstrap_se: f64::NAN,
            ci95_low: f64::NAN,
            ci95_high: f64::NAN,
            num_resamples: 0,
        });
    }
    if num_resamples < 2 {
        return Err(MatchmedError::InvalidParameter {
            name: "num_resamples",
            message: "bootstrap requires num_resamples >= 2".to_string(),
        });
    }

    let point_estimate = sum_unrolled4(&finite) / (n as f64);
    if n == 1 {
        return Ok(BootstrapEstimate {
            point_estimate,
            bootstrap_se: 0.0,
            ci95_low: point_estimate,
            ci95_high: point_estimate,
            num_resamples,
        });
    }

    let inv_n = 1.0 / (n as f64);
    let draw_single = |rng: &mut Xoshiro256StarStar| -> Result<f64> {
        let mut a0 = 0.0_f64;
        let mut a1 = 0.0_f64;
        let mut a2 = 0.0_f64;
        let mut a3 = 0.0_f64;
        let mut i = 0usize;
        while i + 4 <= n {
            a0 += finite[rng.next_usize_bounded(n)?];
            a1 += finite[rng.next_usize_bounded(n)?];
            a2 += finite[rng.next_usize_bounded(n)?];
            a3 += finite[rng.next_usize_bounded(n)?];
            i += 4;
        }
        let mut tail = 0.0_f64;
        while i < n {
            tail += finite[rng.next_usize_bounded(n)?];
            i += 1;
        }
        Ok((((a0 + a1) + (a2 + a3)) + tail) * inv_n)
    };

    let mut boot_means = Vec::with_capacity(num_resamples);
    let mut boot_stats = WelfordStats::new();

    const PAR_BLOCK: usize = 256;
    let num_blocks = num_resamples.div_ceil(PAR_BLOCK);
    let threads = if num_resamples >= 4_096 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(num_blocks)
            .max(1)
    } else {
        1
    };

    if threads == 1 {
        // Always use deterministic per-block substream seeding so outputs are
        // bit-for-bit identical across 1-core and multi-core machines.
        for blk in 0..num_blocks {
            let start = blk * PAR_BLOCK;
            let count = (num_resamples - start).min(PAR_BLOCK);
            let mut rng = Xoshiro256StarStar::from_replication(seed, blk as u64);
            for _ in 0..count {
                let bm = draw_single(&mut rng)?;
                boot_stats.push(bm)?;
                boot_means.push(bm);
            }
        }
    } else {
        // Single flat Vec<f64> per worker thread (zero per-block heap allocations).
        type BootShard = Result<(usize, Vec<f64>)>;
        let finite_ref: &[f64] = &finite;
        let blocks_per_thread = num_blocks.div_ceil(threads);
        let shard_res: Vec<BootShard> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for t in 0..threads {
                let b_lo = t * blocks_per_thread;
                let b_hi = (b_lo + blocks_per_thread).min(num_blocks);
                if b_lo >= b_hi {
                    continue;
                }
                let start_idx = b_lo * PAR_BLOCK;
                let end_idx = (b_hi * PAR_BLOCK).min(num_resamples);
                handles.push(scope.spawn(move || -> Result<(usize, Vec<f64>)> {
                    let mut local = Vec::with_capacity(end_idx - start_idx);
                    for blk in b_lo..b_hi {
                        let start = blk * PAR_BLOCK;
                        let count = (num_resamples - start).min(PAR_BLOCK);
                        let mut rng = Xoshiro256StarStar::from_replication(seed, blk as u64);
                        for _ in 0..count {
                            let mut a0 = 0.0_f64;
                            let mut a1 = 0.0_f64;
                            let mut a2 = 0.0_f64;
                            let mut a3 = 0.0_f64;
                            let mut i = 0usize;
                            while i + 4 <= n {
                                a0 += finite_ref[rng.next_usize_bounded(n)?];
                                a1 += finite_ref[rng.next_usize_bounded(n)?];
                                a2 += finite_ref[rng.next_usize_bounded(n)?];
                                a3 += finite_ref[rng.next_usize_bounded(n)?];
                                i += 4;
                            }
                            let mut tail = 0.0_f64;
                            while i < n {
                                tail += finite_ref[rng.next_usize_bounded(n)?];
                                i += 1;
                            }
                            local.push((((a0 + a1) + (a2 + a3)) + tail) * inv_n);
                        }
                    }
                    Ok((b_lo, local))
                }));
            }
            let mut collected = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(r) => collected.push(r),
                    Err(_) => collected.push(Err(MatchmedError::IoError(
                        "bootstrap worker thread panicked".to_string(),
                    ))),
                }
            }
            collected
        });

        let mut ordered_shards: Vec<(usize, Vec<f64>)> = Vec::with_capacity(threads);
        for shard in shard_res {
            ordered_shards.push(shard?);
        }
        ordered_shards.sort_unstable_by_key(|&(b_lo, _)| b_lo);
        for (_, vals) in ordered_shards {
            for bm in vals {
                boot_stats.push(bm)?;
                boot_means.push(bm);
            }
        }
    }

    let (ci95_low, ci95_high) = quantile_type7_pair_unsorted(&mut boot_means, 0.025, 0.975)?;
    Ok(BootstrapEstimate {
        point_estimate,
        bootstrap_se: boot_stats.sample_std().unwrap_or(0.0),
        ci95_low,
        ci95_high,
        num_resamples,
    })
}

/// Exact paired difference test combining analytic Student-$t$ ($df = n - 1$),
/// nonparametric bootstrap SE/CI, and two-sided sign-flip permutation $p$-value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairedDifferenceTest {
    /// Sample mean of paired differences $\bar{d} = \frac{1}{n}\sum_i (x_i - y_i)$.
    pub mean_diff: f64,
    /// Analytic paired standard error $s_d / \sqrt{n}$.
    pub std_error: f64,
    /// Paired $t$-statistic $\bar{d} / \mathrm{SE}(\bar{d})$.
    pub t_stat: f64,
    /// Exact degrees of freedom $df = n - 1$.
    pub df: usize,
    /// Exact two-sided Student-$t$ $p$-value.
    pub analytic_p_value: f64,
    /// Exact (for $n \le 14$) or Monte Carlo sign-flip permutation two-sided $p$-value.
    pub permutation_p_value: f64,
    /// Nonparametric bootstrap standard error of $\bar{d}$.
    pub bootstrap_se: f64,
    /// Lower 95% bootstrap percentile CI for $\bar{d}$.
    pub bootstrap_ci95_low: f64,
    /// Upper 95% bootstrap percentile CI for $\bar{d}$.
    pub bootstrap_ci95_high: f64,
    /// Number of valid paired replications $n$.
    pub n: usize,
}

impl PairedDifferenceTest {
    fn to_json_inline(self) -> String {
        format!(
            "{{\"mean_diff\": {}, \"std_error\": {}, \"t_stat\": {}, \"df\": {}, \"analytic_p_value\": {}, \"permutation_p_value\": {}, \"bootstrap_se\": {}, \"n\": {}}}",
            format_f64_json(self.mean_diff),
            format_f64_json(self.std_error),
            format_f64_json(self.t_stat),
            self.df,
            format_f64_json(self.analytic_p_value),
            format_f64_json(self.permutation_p_value),
            format_f64_json(self.bootstrap_se),
            self.n,
        )
    }
}

/// Test $H_0: \mathbb{E}[X - Y] = 0$ on paired samples `(x, y)` with analytic Student-$t$,
/// bootstrap SE/CI, and exact / Monte Carlo sign-flip permutation inference.
pub fn paired_difference_test(
    x: &[f64],
    y: &[f64],
    num_bootstrap: usize,
    num_permutations: usize,
    seed: u64,
) -> Result<PairedDifferenceTest> {
    if x.len() != y.len() {
        return Err(MatchmedError::DimensionMismatch {
            expected: x.len().to_string(),
            actual: y.len().to_string(),
        });
    }
    let diffs: Vec<f64> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| xi - yi)
        .filter(|d| d.is_finite())
        .collect();
    let n = diffs.len();
    if n < 2 {
        let m = diffs.first().copied().unwrap_or(f64::NAN);
        return Ok(PairedDifferenceTest {
            mean_diff: m,
            std_error: 0.0,
            t_stat: 0.0,
            df: 0,
            analytic_p_value: 1.0,
            permutation_p_value: 1.0,
            bootstrap_se: 0.0,
            bootstrap_ci95_low: m,
            bootstrap_ci95_high: m,
            n,
        });
    }

    let mut stats = WelfordStats::new();
    for &d in &diffs {
        stats.push(d)?;
    }
    let mean_diff = stats.mean().unwrap_or(0.0);
    let std_error = stats.std_error().unwrap_or(0.0);
    let df = n - 1;
    let (t_stat, analytic_p_value) = if std_error > 0.0 {
        let t = mean_diff / std_error;
        (t, student_t_two_sided_pvalue(t, df)?)
    } else if mean_diff.abs() == 0.0 {
        (0.0, 1.0)
    } else {
        (mean_diff.signum() * f64::INFINITY, 0.0)
    };

    let boot = bootstrap_mean_ci(&diffs, num_bootstrap.max(2), seed ^ 0xB007_574A)?;

    // Exact 2^n enumeration for n <= 14; Phipson-Smyth (1 + k)/(1 + R) sign-flip Monte Carlo otherwise.
    let raw_obs_sum = (mean_diff * (n as f64)).abs();
    let obs_abs_sum = if raw_obs_sum > 0.0 {
        raw_obs_sum * (1.0 - 1e-12)
    } else {
        0.0
    };
    let permutation_p_value = if n <= 14 {
        let total_masks = 1usize << n;
        let mut extreme = 0usize;
        for mask in 0..total_masks {
            let mut s = 0.0_f64;
            for (i, &di) in diffs.iter().enumerate() {
                if ((mask >> i) & 1) == 0 {
                    s += di;
                } else {
                    s -= di;
                }
            }
            if s.abs() >= obs_abs_sum {
                extreme += 1;
            }
        }
        (extreme as f64) / (total_masks as f64)
    } else {
        let r_perms = num_permutations.max(100);
        let mut rng = Xoshiro256StarStar::seed_from_u64(seed ^ 0x9E37_5164);
        let mut extreme = 0usize;
        for _ in 0..r_perms {
            let mut a0 = 0.0_f64;
            let mut a1 = 0.0_f64;
            let mut a2 = 0.0_f64;
            let mut a3 = 0.0_f64;
            let mut idx = 0usize;
            while idx < n {
                let mut bits = rng.next_u64();
                let chunk = (n - idx).min(64);
                let end = idx + chunk;
                while idx + 4 <= end {
                    a0 += if (bits & 1) == 0 {
                        diffs[idx]
                    } else {
                        -diffs[idx]
                    };
                    a1 += if (bits & 2) == 0 {
                        diffs[idx + 1]
                    } else {
                        -diffs[idx + 1]
                    };
                    a2 += if (bits & 4) == 0 {
                        diffs[idx + 2]
                    } else {
                        -diffs[idx + 2]
                    };
                    a3 += if (bits & 8) == 0 {
                        diffs[idx + 3]
                    } else {
                        -diffs[idx + 3]
                    };
                    bits >>= 4;
                    idx += 4;
                }
                while idx < end {
                    a0 += if (bits & 1) == 0 {
                        diffs[idx]
                    } else {
                        -diffs[idx]
                    };
                    bits >>= 1;
                    idx += 1;
                }
            }
            if ((a0 + a1) + (a2 + a3)).abs() >= obs_abs_sum {
                extreme += 1;
            }
        }
        ((1 + extreme) as f64) / ((1 + r_perms) as f64)
    };

    Ok(PairedDifferenceTest {
        mean_diff,
        std_error,
        t_stat,
        df,
        analytic_p_value,
        permutation_p_value: permutation_p_value.clamp(0.0, 1.0),
        bootstrap_se: boot.bootstrap_se,
        bootstrap_ci95_low: boot.ci95_low,
        bootstrap_ci95_high: boot.ci95_high,
        n,
    })
}

/// Two-sample difference-in-means inference combining Welch unequal-variance $t$-test
/// (exact Welch-Satterthwaite degrees of freedom), bootstrap SE, and Fisher-Pitman permutation test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoSampleDifferenceTest {
    /// Difference in sample means $\bar{x}_A - \bar{x}_B$.
    pub diff_means: f64,
    /// Welch unequal-variance standard error $\sqrt{s_A^2/n_A + s_B^2/n_B}$.
    pub welch_se: f64,
    /// Welch $t$-statistic.
    pub welch_t_stat: f64,
    /// Welch-Satterthwaite effective degrees of freedom (floored to $\ge 1$ for exact $t$ lookup).
    pub welch_df: f64,
    /// Two-sided Welch Student-$t$ $p$-value.
    pub welch_p_value: f64,
    /// Two-sided Fisher-Pitman random permutation $p$-value.
    pub permutation_p_value: f64,
    /// Nonparametric bootstrap SE of $\bar{x}_A - \bar{x}_B$.
    pub bootstrap_se: f64,
}

/// Compare two independent market regimes `(sample_a, sample_b)` using Welch's $t$-test,
/// nonparametric bootstrap SE, and a two-sample Fisher-Pitman permutation test.
pub fn two_sample_permutation_test(
    sample_a: &[f64],
    sample_b: &[f64],
    num_permutations: usize,
    seed: u64,
) -> Result<TwoSampleDifferenceTest> {
    let a: Vec<f64> = sample_a.iter().copied().filter(|v| v.is_finite()).collect();
    let b: Vec<f64> = sample_b.iter().copied().filter(|v| v.is_finite()).collect();
    if a.len() < 2 || b.len() < 2 {
        return Err(MatchmedError::InvalidParameter {
            name: "samples",
            message: "two_sample_permutation_test requires >= 2 finite observations per group"
                .to_string(),
        });
    }
    let na = a.len();
    let nb = b.len();

    let mut sa = WelfordStats::new();
    for &x in &a {
        sa.push(x)?;
    }
    let mut sb = WelfordStats::new();
    for &y in &b {
        sb.push(y)?;
    }
    let mean_a = sa.mean().unwrap_or(0.0);
    let mean_b = sb.mean().unwrap_or(0.0);
    let diff_means = mean_a - mean_b;

    let va = sa.sample_variance().unwrap_or(0.0) / (na as f64);
    let vb = sb.sample_variance().unwrap_or(0.0) / (nb as f64);
    let welch_se = (va + vb).sqrt();
    let denom_df = (va * va) / ((na - 1) as f64) + (vb * vb) / ((nb - 1) as f64);
    let welch_df = if denom_df > 0.0 {
        ((va + vb) * (va + vb) / denom_df).max(1.0)
    } else {
        (na + nb - 2) as f64
    };
    let (welch_t_stat, welch_p_value) = if welch_se > 0.0 {
        let t = diff_means / welch_se;
        let cdf = crate::linalg::student_t_cdf(-t.abs(), welch_df)?;
        (t, (2.0 * cdf).clamp(0.0, 1.0))
    } else if diff_means.abs() == 0.0 {
        (0.0, 1.0)
    } else {
        (diff_means.signum() * f64::INFINITY, 0.0)
    };

    // Bootstrap SE of (mean_a - mean_b).
    let mut boot_rng = Xoshiro256StarStar::seed_from_u64(seed ^ 0xB007_25A4);
    let mut boot_stats = WelfordStats::new();
    let inv_na = 1.0 / (na as f64);
    let inv_nb = 1.0 / (nb as f64);
    for _ in 0..500 {
        let mut sum_a = 0.0;
        for _ in 0..na {
            sum_a += a[boot_rng.next_usize_bounded(na)?];
        }
        let mut sum_b = 0.0;
        for _ in 0..nb {
            sum_b += b[boot_rng.next_usize_bounded(nb)?];
        }
        boot_stats.push(sum_a * inv_na - sum_b * inv_nb)?;
    }

    // Fisher-Pitman two-sample permutation test via partial Fisher-Yates shuffle on pooled vector.
    let mut pooled = Vec::with_capacity(na + nb);
    pooled.extend_from_slice(&a);
    pooled.extend_from_slice(&b);
    let total_sum = sum_unrolled4(&pooled);
    let r_perms = num_permutations.max(100);
    let mut perm_rng = Xoshiro256StarStar::seed_from_u64(seed ^ 0xF154_E891);
    let raw_obs = diff_means.abs();
    let obs_abs = if raw_obs > 0.0 {
        raw_obs * (1.0 - 1e-12)
    } else {
        0.0
    };
    let mut extreme = 0usize;
    let n_tot = na + nb;
    for _ in 0..r_perms {
        for i in 0..na {
            let j = i + perm_rng.next_usize_bounded(n_tot - i)?;
            pooled.swap(i, j);
        }
        let sum_a = sum_unrolled4(&pooled[..na]);
        let sum_b = total_sum - sum_a;
        let d = sum_a * inv_na - sum_b * inv_nb;
        if d.abs() >= obs_abs {
            extreme += 1;
        }
    }
    let permutation_p_value = ((1 + extreme) as f64) / ((1 + r_perms) as f64);

    Ok(TwoSampleDifferenceTest {
        diff_means,
        welch_se,
        welch_t_stat,
        welch_df,
        welch_p_value,
        permutation_p_value: permutation_p_value.clamp(0.0, 1.0),
        bootstrap_se: boot_stats.sample_std().unwrap_or(0.0),
    })
}

/// Multi-regime market-thickness & core-collapse econometric meta-regression output
/// (`docs/MATH_SPEC.md`, Section 6.4).
#[derive(Debug, Clone, PartialEq)]
pub struct ThicknessMetaRegressionReport {
    /// Per-regime aggregated Monte Carlo reports.
    pub regime_reports: Vec<MonteCarloReport>,
    /// OLS + HC1/HC3 regression of `core_fraction` on `[1, ln(N), rho, alpha_D]`.
    pub core_fraction_ols: OlsResult,
    /// Cameron-Gelbach-Miller CR1 cluster-robust inference for `core_fraction` (clustered by regime).
    pub core_fraction_clustered: ClusterOlsResult,
    /// OLS + HC1/HC3 regression of `dpda_doctor_rank` on `[1, ln(N), rho, alpha_D]`.
    pub doctor_rank_ols: OlsResult,
    /// Cameron-Gelbach-Miller CR1 cluster-robust inference for `dpda_doctor_rank` (clustered by regime).
    pub doctor_rank_clustered: ClusterOlsResult,
}

/// Run a multi-regime market-thickness Monte Carlo experiment and fit exact OLS, HC1/HC3,
/// and CR1 cluster-robust meta-regressions of `core_fraction` and `dpda_doctor_rank` on
/// `[1, ln(N), rho, alpha_D]` (`docs/MATH_SPEC.md`, Section 6.4).
pub fn run_thickness_meta_regression(
    regimes: &[MonteCarloConfig],
) -> Result<ThicknessMetaRegressionReport> {
    if regimes.len() < 5 {
        return Err(MatchmedError::InvalidParameter {
            name: "regimes",
            message: "thickness meta-regression requires >= 5 distinct market regimes for 4 regressors and cluster DOF".to_string(),
        });
    }

    let mut regime_reports = Vec::with_capacity(regimes.len());
    let mut x_rows: Vec<f64> = Vec::new();
    let mut y_core: Vec<f64> = Vec::new();
    let mut y_rank: Vec<f64> = Vec::new();
    let mut clusters: Vec<usize> = Vec::new();

    for (g_idx, cfg) in regimes.iter().enumerate() {
        cfg.validate()?;
        let quotas = resolve_quotas(&cfg.market_config)?;
        let q_tot: usize = quotas.iter().sum();
        if q_tot == 0 {
            return Err(MatchmedError::InvalidParameter {
                name: "total_slots",
                message: "regime total capacity must be >= 1".to_string(),
            });
        }
        let ln_n = (cfg.market_config.num_doctors as f64).ln();
        let rho = (cfg.market_config.num_doctors as f64) / (q_tot as f64);
        let alpha_d = cfg.market_config.doctor_common_weight;

        let (rep, outputs) = run_monte_carlo_with_outputs(cfg)?;
        for out in &outputs {
            if out.core_fraction.is_finite() && out.dpda_doctor_rank.is_finite() {
                x_rows.extend_from_slice(&[1.0, ln_n, rho, alpha_d]);
                y_core.push(out.core_fraction);
                y_rank.push(out.dpda_doctor_rank);
                clusters.push(g_idx);
            }
        }
        regime_reports.push(rep);
    }

    let n_obs = y_core.len();
    let x_mat = DenseMatrix::from_row_major(n_obs, 4, x_rows)?;
    let core_fraction_ols = ols_fit(&x_mat, &y_core)?;
    let core_fraction_clustered = ols_fit_clustered(&x_mat, &y_core, &clusters)?;
    let doctor_rank_ols = ols_fit(&x_mat, &y_rank)?;
    let doctor_rank_clustered = ols_fit_clustered(&x_mat, &y_rank, &clusters)?;

    Ok(ThicknessMetaRegressionReport {
        regime_reports,
        core_fraction_ols,
        core_fraction_clustered,
        doctor_rank_ols,
        doctor_rank_clustered,
    })
}

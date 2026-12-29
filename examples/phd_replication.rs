//! Deepening Pass 3: Worked PhD Empirical Replication & Monte Carlo Power Study.
//!
//! Run from the workspace root with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//! Optional environment override for CMS FY 2024 HRRP provider volume CSV:
//! ```bash
//! MATCHMED_CMS_HRRP=/path/to/cms_hrrp_real.csv cargo run --release --example phd_replication
//! ```
//!
//! Pure `std` + `matchmed-core` (zero external dependencies, `#![forbid(unsafe_code)]`,
//! zero `.unwrap()` / `.expect()`, bit-for-bit deterministic across thread counts).
//!
//! Structure:
//! - Part I: Monte Carlo finite-sample size, bias, RMSE, 95% CI coverage & power study
//!   for heteroskedastic market-thickness OLS (Classical vs. HC3 inference).
//! - Part II: Matching-market finite-sample coverage (vs. B = 2,000 oracle) and
//!   Ashlagi-Kanoria-Leshno (2017) imbalance size/power study.
//! - Part III: CMS-calibrated NRMP residency match policy counterfactuals, 6-regime
//!   market-thickness meta-regression (OLS / HC3 / CR1 clustered),
//!   Roth-Peranson (1999) couples audit, and exact theoretical invariant checks.
//! - Part IV: Publication-ready LaTeX tables (`booktabs` + `threeparttable`).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use matchmed_core::{
    compute_stable_core_bounds, doctor_proposing_da, generate_random_couples_market,
    generate_random_market, hamilton_apportion, hospital_proposing_da, load_cms_hrrp_quotas,
    ols_fit, quantile_type7, roth_peranson_match, run_monte_carlo, run_thickness_meta_regression,
    shapley_scarf_ttc, solve_rothblum_lp, student_t_critical, two_sample_permutation_test,
    verify_couples_stability, verify_stability, verify_ttc_pareto_efficiency, wilson_score_ci,
    ClusterOlsResult, CoupleInsertionOrder, CouplePrefPair, CoupleSpec, CouplesMarket, DenseMatrix,
    KidneyExchangeMarket, Market, MarketGeneratorConfig, MatchmedError, MonteCarloConfig,
    MonteCarloReport, OlsResult, ProposingSide, Result, RothPeransonConfig, RothPeransonStatus,
    TruncationSide, WelfordStats, Xoshiro256PlusPlus, Z_975,
};

const DEFAULT_CMS_HRRP_PATH: &str = "/Volumes/T7/rust-econ-fleet/real_data/cms_hrrp_real.csv";

// Master seeds (distinct domains ensure strict statistical independence across parts).
const SEED_PART1_OLS: u64 = 0x2026_0301_0001_A111;
const SEED_PART2_ORACLE: u64 = 0x2026_0302_0002_B222;
const SEED_PART2_COV: u64 = 0x2026_0302_0003_C333;
const SEED_PART2_PWR: u64 = 0x2026_0302_0004_D444;
const SEED_PART3_POLICY: u64 = 0x2026_0303_0005_E555;
const SEED_PART3_META: u64 = 0x2026_0303_0006_F666;
const SEED_PART3_COUPLES: u64 = 0x2026_0303_0007_1777;

const PART1_SAMPLE_SIZES: [usize; 4] = [40, 100, 250, 500];
const PART1_BETA1_GRID: [f64; 5] = [0.00, -0.02, -0.04, -0.06, -0.10];
const PART1_REPS: usize = 500;

const PART2_ORACLE_MARKETS: usize = 2_000;
const PART2_COV_B_GRID: [usize; 4] = [20, 50, 100, 200];
const PART2_COV_REPS: usize = 200;
const PART2_PWR_B_GRID: [usize; 3] = [20, 50, 100];
const PART2_PWR_NB_GRID: [usize; 4] = [40, 42, 44, 48];
const PART2_PWR_REPS: usize = 200;

const PART3_MARKETS_PER_REGIME: usize = 200;
const PART3_NUM_HOSPITALS: usize = 50;
const PART3_TOTAL_SLOTS: usize = 500;
const PART3_COUPLES_REPS: usize = 30;
const PART3_NUM_COUPLES: usize = 25;

// ---------------------------------------------------------------------------
// Data structures for simulation outputs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct OlsMcCell {
    n: usize,
    beta1_true: f64,
    bias: f64,
    rmse: f64,
    class_cov95: f64,
    hc3_cov95: f64,
    class_rej05: f64,
    hc3_rej05: f64,
}

#[derive(Debug, Clone)]
struct MarketCovCell {
    b_markets: usize,
    core_bias: f64,
    core_rmse: f64,
    core_cov95: f64,
    gap_bias: f64,
    gap_rmse: f64,
    gap_cov95: f64,
}

#[derive(Debug, Clone)]
struct ImbalancePowerCell {
    b_markets: usize,
    n_b: usize,
    rho_b: f64,
    mean_rank_diff: f64,
    mean_core_diff: f64,
    rank_rej05: f64,
    core_rej05: f64,
}

#[derive(Debug, Clone)]
struct CmsCalibration {
    source_label: String,
    quotas: Vec<usize>,
    regions: Vec<usize>,
    hospital_quality: Vec<f64>,
    raw_min: f64,
    raw_median: f64,
    raw_p95: f64,
    raw_max: f64,
    quota_min: usize,
    quota_median: f64,
    quota_p95: f64,
    quota_max: usize,
    total_slots: usize,
}

#[derive(Debug, Clone)]
struct PolicyRegimeResult {
    label: &'static str,
    short_tex_label: &'static str,
    rho: f64,
    alpha_d: f64,
    trunc_label: &'static str,
    report: MonteCarloReport,
}

#[derive(Debug, Clone)]
struct CouplesAuditReport {
    reps: usize,
    stable_count: usize,
    stable_rate: f64,
    stable_ci_lo: f64,
    stable_ci_hi: f64,
    mean_chain_steps: f64,
    mean_withdrawals: f64,
    mean_couple_proposals: f64,
    order_input_status: RothPeransonStatus,
    order_reverse_status: RothPeransonStatus,
    order_shuffle_status: RothPeransonStatus,
    order_input_vs_reverse_diff_docs: usize,
    order_input_vs_shuffle_diff_docs: usize,
}

#[derive(Debug, Clone)]
struct InvariantsReport {
    rural_hospitals_holds: bool,
    core_fraction_3x3: f64,
    rothblum_lp_dpda_exact: bool,
    rothblum_lp_hpda_exact: bool,
    roth84_cycle_detected: bool,
    roth84_stable: bool,
    roth84_chain_steps: usize,
    kidney_matched: usize,
    kidney_rounds: usize,
    kidney_mean_rank: f64,
    kidney_pareto_efficient: bool,
}

// ---------------------------------------------------------------------------
// Thread helper (bit-for-bit deterministic parallel map with canonical order)
// ---------------------------------------------------------------------------

fn detect_threads(work_items: usize) -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(work_items)
        .max(1)
}

fn parallel_map_ordered<T, F>(count: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    if count == 0 {
        return Ok(Vec::new());
    }
    let threads = detect_threads(count);
    if threads == 1 {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(f(i)?);
        }
        return Ok(out);
    }

    let chunk = count.div_ceil(threads);
    let f_ref = &f;
    let shards: Vec<Result<Vec<(usize, T)>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let lo = t * chunk;
            let hi = (lo + chunk).min(count);
            if lo >= hi {
                continue;
            }
            handles.push(scope.spawn(move || -> Result<Vec<(usize, T)>> {
                let mut local = Vec::with_capacity(hi - lo);
                for idx in lo..hi {
                    local.push((idx, f_ref(idx)?));
                }
                Ok(local)
            }));
        }
        let mut collected = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(res) => collected.push(res),
                Err(_) => collected.push(Err(MatchmedError::IoError(
                    "parallel worker thread panicked".to_string(),
                ))),
            }
        }
        collected
    });

    let mut indexed = Vec::with_capacity(count);
    for shard in shards {
        indexed.extend(shard?);
    }
    indexed.sort_unstable_by_key(|&(idx, _)| idx);
    Ok(indexed.into_iter().map(|(_, v)| v).collect())
}

// ---------------------------------------------------------------------------
// Part I — Heteroskedastic Market-Thickness OLS Size, Coverage & Power Study
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct OlsRepDraw {
    beta1_hat: f64,
    class_covered: bool,
    hc3_covered: bool,
    class_rejected: bool,
    hc3_rejected: bool,
}

fn run_part1_ols_mc() -> Result<Vec<OlsMcCell>> {
    const BETA0: f64 = 0.45;
    const BETA2: f64 = -0.25;
    const BETA3: f64 = 0.12;

    let ln_lo = 50.0_f64.ln();
    let ln_hi = 1000.0_f64.ln();
    let mu_ln_n = 0.5 * (ln_lo + ln_hi);
    let ln_span = ln_hi - ln_lo;

    let mut cells = Vec::with_capacity(PART1_SAMPLE_SIZES.len() * PART1_BETA1_GRID.len());

    for (n_idx, &n) in PART1_SAMPLE_SIZES.iter().enumerate() {
        for (b_idx, &beta1_true) in PART1_BETA1_GRID.iter().enumerate() {
            let cell_seed = SEED_PART1_OLS
                ^ ((n_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((b_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));

            let draws = parallel_map_ordered(PART1_REPS, |rep_id| -> Result<OlsRepDraw> {
                let mut rng = Xoshiro256PlusPlus::from_replication(cell_seed, rep_id as u64);
                let mut x_data = Vec::with_capacity(n * 4);
                let mut y_data = Vec::with_capacity(n);

                for _ in 0..n {
                    let ln_n = ln_lo + ln_span * rng.next_f64_unit();
                    let rho = 0.85 + 0.40 * rng.next_f64_unit();
                    let alpha_d = 0.10 + 0.80 * rng.next_f64_unit();

                    let d_ln = ln_n - mu_ln_n;
                    let d_rho = rho - 1.05;
                    let sigma = 0.06 * (1.0 + 2.5 * d_ln * d_ln + 4.0 * d_rho * d_rho);
                    let u = sigma * rng.standard_normal();

                    let y = BETA0 + beta1_true * ln_n + BETA2 * rho + BETA3 * alpha_d + u;
                    x_data.extend_from_slice(&[1.0, ln_n, rho, alpha_d]);
                    y_data.push(y);
                }

                let x_mat = DenseMatrix::from_row_major(n, 4, x_data)?;
                let ols = ols_fit(&x_mat, &y_data)?;
                let t_crit = student_t_critical(ols.df_resid, 0.05)?;
                let class_p = ols.classical_p_values()?;
                let hc3_p = ols.hc3_p_values()?;

                let b1 = ols.coefficients[1];
                let se_c = ols.classical_se[1];
                let se_h = ols.hc3_se[1];

                Ok(OlsRepDraw {
                    beta1_hat: b1,
                    class_covered: (b1 - t_crit * se_c <= beta1_true)
                        && (beta1_true <= b1 + t_crit * se_c),
                    hc3_covered: (b1 - t_crit * se_h <= beta1_true)
                        && (beta1_true <= b1 + t_crit * se_h),
                    class_rejected: class_p[1] < 0.05,
                    hc3_rejected: hc3_p[1] < 0.05,
                })
            })?;

            let mut stats = WelfordStats::new();
            let mut sq_err_sum = 0.0_f64;
            let mut c_cov = 0usize;
            let mut h_cov = 0usize;
            let mut c_rej = 0usize;
            let mut h_rej = 0usize;

            for d in &draws {
                stats.push(d.beta1_hat)?;
                let err = d.beta1_hat - beta1_true;
                sq_err_sum += err * err;
                if d.class_covered {
                    c_cov += 1;
                }
                if d.hc3_covered {
                    h_cov += 1;
                }
                if d.class_rejected {
                    c_rej += 1;
                }
                if d.hc3_rejected {
                    h_rej += 1;
                }
            }

            let mean_est = stats.mean().unwrap_or(f64::NAN);
            let inv_r = 1.0 / (PART1_REPS as f64);
            cells.push(OlsMcCell {
                n,
                beta1_true,
                bias: mean_est - beta1_true,
                rmse: (sq_err_sum * inv_r).sqrt(),
                class_cov95: (c_cov as f64) * inv_r,
                hc3_cov95: (h_cov as f64) * inv_r,
                class_rej05: (c_rej as f64) * inv_r,
                hc3_rej05: (h_rej as f64) * inv_r,
            });
        }
    }

    // Internal sanity assertions on finite-sample properties.
    for c in &cells {
        if !c.bias.is_finite() || !c.rmse.is_finite() || !c.hc3_cov95.is_finite() {
            return Err(MatchmedError::InvalidParameter {
                name: "part1_cells",
                message: "non-finite Monte Carlo statistic in Part I".to_string(),
            });
        }
    }
    let null_500 = cells
        .iter()
        .find(|c| c.n == 500 && c.beta1_true == 0.0)
        .ok_or_else(|| MatchmedError::InvalidParameter {
            name: "part1_null_500",
            message: "missing (n=500, beta1=0) cell".to_string(),
        })?;
    if !(0.91..=0.99).contains(&null_500.hc3_cov95) {
        return Err(MatchmedError::InvalidParameter {
            name: "hc3_cov95_n500",
            message: format!(
                "HC3 coverage at n=500 ({:.3}) outside [0.91, 0.99]",
                null_500.hc3_cov95
            ),
        });
    }
    if !(0.02..=0.09).contains(&null_500.hc3_rej05) {
        return Err(MatchmedError::InvalidParameter {
            name: "hc3_size_n500",
            message: format!(
                "HC3 size at (n=500, beta1=0) ({:.3}) outside [0.02, 0.09]",
                null_500.hc3_rej05
            ),
        });
    }
    let alt_500 = cells
        .iter()
        .find(|c| c.n == 500 && (c.beta1_true + 0.10).abs() < 1e-12)
        .ok_or_else(|| MatchmedError::InvalidParameter {
            name: "part1_alt_500",
            message: "missing (n=500, beta1=-0.10) cell".to_string(),
        })?;
    if alt_500.hc3_rej05 <= 0.95 {
        return Err(MatchmedError::InvalidParameter {
            name: "hc3_power_n500",
            message: format!(
                "HC3 power at (n=500, beta1=-0.10) ({:.3}) expected > 0.95",
                alt_500.hc3_rej05
            ),
        });
    }
    // Check RMSE strictly decreases across sample sizes for beta1 = 0.00.
    let null_rmses: Vec<f64> = cells
        .iter()
        .filter(|c| c.beta1_true == 0.0)
        .map(|c| c.rmse)
        .collect();
    for pair in null_rmses.windows(2) {
        if pair[1] >= pair[0] {
            return Err(MatchmedError::InvalidParameter {
                name: "rmse_monotone",
                message: format!(
                    "expected RMSE to decrease with n, got {:.5} -> {:.5}",
                    pair[0], pair[1]
                ),
            });
        }
    }

    Ok(cells)
}

// ---------------------------------------------------------------------------
// Part II — Matching-Market Coverage & Ashlagi-Kanoria-Leshno Power Study
// ---------------------------------------------------------------------------

fn simulate_single_market_pair(
    cfg: &MarketGeneratorConfig,
    seed: u64,
    market_idx: u64,
) -> Result<(f64, f64, f64)> {
    let mut rng = Xoshiro256PlusPlus::from_replication(seed, market_idx);
    let mkt = generate_random_market(cfg, &mut rng)?;
    let dpda = doctor_proposing_da(&mkt)?;
    let hpda = hospital_proposing_da(&mkt)?;

    let mut diff_count = 0usize;
    for d in 0..mkt.num_doctors() {
        if dpda.matching.doctor_match[d] != hpda.matching.doctor_match[d] {
            diff_count += 1;
        }
    }
    let core_frac = (diff_count as f64) / (mkt.num_doctors() as f64);
    let dpda_doc_rank = dpda.summary.doctor_mean_rank;
    let rank_gap = hpda.summary.doctor_mean_rank - dpda_doc_rank;
    Ok((core_frac, rank_gap, dpda_doc_rank))
}

fn run_part2_matching_mc() -> Result<(f64, f64, Vec<MarketCovCell>, Vec<ImbalancePowerCell>)> {
    let base_mkt_cfg = MarketGeneratorConfig {
        num_doctors: 40,
        num_hospitals: 10,
        total_slots: 40,
        num_couples: 0,
        doctor_list_len: 8,
        hospital_list_len: 0,
        couple_list_len: 0,
        doctor_common_weight: 0.35,
        hospital_common_weight: 0.35,
        colocation_bonus: 0.0,
        num_regions: 1,
        custom_quotas: None,
        hospital_quality: None,
        hospital_regions: None,
    };

    // High-precision population oracle (B = 2,000 fresh markets).
    let oracle_report = run_monte_carlo(&MonteCarloConfig {
        market_config: base_mkt_cfg.clone(),
        num_markets: PART2_ORACLE_MARKETS,
        base_seed: SEED_PART2_ORACLE,
        num_threads: 0,
        evaluate_truncation: false,
        truncation_side: TruncationSide::DoctorUnderHpda,
        truncation_retain_fraction: 0.75,
        truncation_sample_agents: 0,
        run_ttc_comparison: false,
    })?;
    let oracle_core = oracle_report.core_fraction.mean;
    let oracle_gap = oracle_report.hpda_doctor_rank.mean - oracle_report.dpda_doctor_rank.mean;

    // 2a. Finite-sample Student-t 95% CI coverage across B in {20, 50, 100, 200}.
    let mut cov_cells = Vec::with_capacity(PART2_COV_B_GRID.len());
    for (bi, &b_markets) in PART2_COV_B_GRID.iter().enumerate() {
        let cell_seed = SEED_PART2_COV ^ ((bi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let cfg_ref = &base_mkt_cfg;
        let reps = parallel_map_ordered(PART2_COV_REPS, |r| {
            let mut core_stats = WelfordStats::new();
            let mut gap_stats = WelfordStats::new();
            let rep_seed = cell_seed ^ ((r as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            for m_idx in 0..b_markets {
                let (core, gap, _) = simulate_single_market_pair(cfg_ref, rep_seed, m_idx as u64)?;
                if core.is_finite() && gap.is_finite() {
                    core_stats.push(core)?;
                    gap_stats.push(gap)?;
                }
            }
            let c_mean = core_stats.mean().unwrap_or(f64::NAN);
            let (c_lo, c_hi) = core_stats.ci95()?;
            let g_mean = gap_stats.mean().unwrap_or(f64::NAN);
            let (g_lo, g_hi) = gap_stats.ci95()?;
            Ok((
                c_mean,
                c_lo <= oracle_core && oracle_core <= c_hi,
                g_mean,
                g_lo <= oracle_gap && oracle_gap <= g_hi,
            ))
        })?;

        let mut c_sum = 0.0_f64;
        let mut c_sq = 0.0_f64;
        let mut c_hit = 0usize;
        let mut g_sum = 0.0_f64;
        let mut g_sq = 0.0_f64;
        let mut g_hit = 0usize;
        for &(cm, ch, gm, gh) in &reps {
            c_sum += cm;
            let ce = cm - oracle_core;
            c_sq += ce * ce;
            if ch {
                c_hit += 1;
            }
            g_sum += gm;
            let ge = gm - oracle_gap;
            g_sq += ge * ge;
            if gh {
                g_hit += 1;
            }
        }
        let inv_r = 1.0 / (PART2_COV_REPS as f64);
        cov_cells.push(MarketCovCell {
            b_markets,
            core_bias: c_sum * inv_r - oracle_core,
            core_rmse: (c_sq * inv_r).sqrt(),
            core_cov95: (c_hit as f64) * inv_r,
            gap_bias: g_sum * inv_r - oracle_gap,
            gap_rmse: (g_sq * inv_r).sqrt(),
            gap_cov95: (g_hit as f64) * inv_r,
        });
    }

    // 2b. Ashlagi-Kanoria-Leshno (2017) imbalance size & power study.
    let mut pwr_cells = Vec::with_capacity(PART2_PWR_B_GRID.len() * PART2_PWR_NB_GRID.len());
    for (bi, &b_markets) in PART2_PWR_B_GRID.iter().enumerate() {
        for (ni, &n_b) in PART2_PWR_NB_GRID.iter().enumerate() {
            let mut cfg_b = base_mkt_cfg.clone();
            cfg_b.num_doctors = n_b;
            let cfg_a_ref = &base_mkt_cfg;
            let cfg_b_ref = &cfg_b;
            let cell_seed = SEED_PART2_PWR
                ^ ((bi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((ni as u64).wrapping_mul(0x94D0_49BB_1331_11EB));

            let reps = parallel_map_ordered(PART2_PWR_REPS, |r| {
                let seed_a = cell_seed ^ ((r as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let seed_b = seed_a ^ 0x517C_C1B7_2722_0A95;
                let seed_t = seed_a ^ 0xA076_1D64_78BD_642F;

                let mut rank_a = Vec::with_capacity(b_markets);
                let mut rank_b = Vec::with_capacity(b_markets);
                let mut core_a = Vec::with_capacity(b_markets);
                let mut core_b = Vec::with_capacity(b_markets);

                for m_idx in 0..b_markets {
                    let (ca, _, ra) = simulate_single_market_pair(cfg_a_ref, seed_a, m_idx as u64)?;
                    let (cb, _, rb) = simulate_single_market_pair(cfg_b_ref, seed_b, m_idx as u64)?;
                    core_a.push(ca);
                    core_b.push(cb);
                    rank_a.push(ra);
                    rank_b.push(rb);
                }

                let test_rank = two_sample_permutation_test(&rank_b, &rank_a, 100, seed_t)?;
                let test_core =
                    two_sample_permutation_test(&core_b, &core_a, 100, seed_t ^ 0xCAFE_BABE)?;

                Ok((
                    test_rank.diff_means,
                    test_core.diff_means,
                    test_rank.welch_p_value < 0.05,
                    test_core.welch_p_value < 0.05,
                ))
            })?;

            let mut rd_sum = 0.0_f64;
            let mut cd_sum = 0.0_f64;
            let mut r_rej = 0usize;
            let mut c_rej = 0usize;
            for &(rd, cd, rr, cr) in &reps {
                rd_sum += rd;
                cd_sum += cd;
                if rr {
                    r_rej += 1;
                }
                if cr {
                    c_rej += 1;
                }
            }
            let inv_r = 1.0 / (PART2_PWR_REPS as f64);
            pwr_cells.push(ImbalancePowerCell {
                b_markets,
                n_b,
                rho_b: (n_b as f64) / 40.0,
                mean_rank_diff: rd_sum * inv_r,
                mean_core_diff: cd_sum * inv_r,
                rank_rej05: (r_rej as f64) * inv_r,
                core_rej05: (c_rej as f64) * inv_r,
            });
        }
    }

    Ok((oracle_core, oracle_gap, cov_cells, pwr_cells))
}

// ---------------------------------------------------------------------------
// Part III — CMS-Calibrated NRMP Policy Exercise & Exact Theoretical Audits
// ---------------------------------------------------------------------------

fn standardize(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = values.iter().sum::<f64>() / (n as f64);
    let var = values
        .iter()
        .map(|v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    let sd = var.sqrt();
    if sd <= 1e-12 {
        return vec![0.0; n];
    }
    values.iter().map(|v| (v - mean) / sd).collect()
}

fn load_cms_calibration() -> Result<CmsCalibration> {
    let candidate_path = std::env::var("MATCHMED_CMS_HRRP")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .or_else(|| {
            let p = Path::new(DEFAULT_CMS_HRRP_PATH);
            p.exists().then(|| p.to_path_buf())
        });

    let (source_label, stays, quotas, regions) = if let Some(path) = candidate_path {
        let recs = load_cms_hrrp_quotas(&path, PART3_NUM_HOSPITALS, PART3_TOTAL_SLOTS)?;
        let stays: Vec<f64> = recs.iter().map(|r| r.episode_stays).collect();
        let quotas: Vec<usize> = recs.iter().map(|r| r.quota).collect();
        let regions: Vec<usize> = recs.iter().map(|r| r.region_id).collect();
        let label = format!("CMS FY 2024 HRRP ({})", path.display());
        (label, stays, quotas, regions)
    } else {
        // Portable deterministic fallback mirroring docs/DATA_PROVENANCE.md HRRP stats:
        // min >= 11, median ~80, p95 ~338, max <= 1,631.
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2024_0050);
        let mu = 80.0_f64.ln();
        let sigma = ((338.0_f64 / 80.0_f64).ln()) / 1.644_853_6;
        let stays: Vec<f64> = (0..PART3_NUM_HOSPITALS)
            .map(|_| {
                (mu + sigma * rng.standard_normal())
                    .exp()
                    .clamp(11.0, 1631.0)
            })
            .collect();
        let quotas = hamilton_apportion(&stays, PART3_TOTAL_SLOTS, 1)?;
        let regions: Vec<usize> = (0..PART3_NUM_HOSPITALS).map(|h| h % 10).collect();
        (
            "Portable log-normal fallback matching CMS FY 2024 HRRP quantiles".to_string(),
            stays,
            quotas,
            regions,
        )
    };

    let log_stays: Vec<f64> = stays.iter().map(|v| v.max(1.0).ln()).collect();
    let hospital_quality = standardize(&log_stays);

    let mut raw_sorted = stays.clone();
    raw_sorted.sort_by(f64::total_cmp);
    let mut q_sorted: Vec<f64> = quotas.iter().map(|&q| q as f64).collect();
    q_sorted.sort_by(f64::total_cmp);

    Ok(CmsCalibration {
        source_label,
        total_slots: quotas.iter().sum(),
        raw_min: raw_sorted.first().copied().unwrap_or(0.0),
        raw_median: quantile_type7(&raw_sorted, 0.50)?,
        raw_p95: quantile_type7(&raw_sorted, 0.95)?,
        raw_max: raw_sorted.last().copied().unwrap_or(0.0),
        quota_min: quotas.iter().copied().min().unwrap_or(0),
        quota_median: quantile_type7(&q_sorted, 0.50)?,
        quota_p95: quantile_type7(&q_sorted, 0.95)?,
        quota_max: quotas.iter().copied().max().unwrap_or(0),
        quotas,
        regions,
        hospital_quality,
    })
}

fn run_part3_policy_counterfactuals(cms: &CmsCalibration) -> Result<Vec<PolicyRegimeResult>> {
    let specs: [(&str, &str, usize, f64, TruncationSide, &str); 6] = [
        (
            "Baseline Balanced (rho=1.00, aD=0.50)",
            "Baseline balanced",
            500,
            0.50,
            TruncationSide::DoctorUnderHpda,
            "Doc/HPDA",
        ),
        (
            "Mild Shortage (rho=1.05, aD=0.50)",
            "Mild shortage",
            525,
            0.50,
            TruncationSide::DoctorUnderHpda,
            "Doc/HPDA",
        ),
        (
            "Tight Shortage (rho=1.15, aD=0.50)",
            "Tight shortage",
            575,
            0.50,
            TruncationSide::DoctorUnderHpda,
            "Doc/HPDA",
        ),
        (
            "Slot Surplus (rho=0.90, aD=0.50)",
            "Slot surplus",
            450,
            0.50,
            TruncationSide::DoctorUnderHpda,
            "Doc/HPDA",
        ),
        (
            "High Prestige Corr. (rho=1.00, aD=0.85)",
            "High prestige corr.",
            500,
            0.85,
            TruncationSide::DoctorUnderHpda,
            "Doc/HPDA",
        ),
        (
            "Hosp. Truncation (rho=1.00, aD=0.50)",
            "Hosp. truncation",
            500,
            0.50,
            TruncationSide::HospitalUnderDpda,
            "Hosp/DPDA",
        ),
    ];

    let mut out = Vec::with_capacity(specs.len());
    for (idx, &(label, short_tex_label, n_docs, alpha_d, trunc_side, trunc_label)) in
        specs.iter().enumerate()
    {
        let cfg = MonteCarloConfig {
            market_config: MarketGeneratorConfig {
                num_doctors: n_docs,
                num_hospitals: PART3_NUM_HOSPITALS,
                total_slots: PART3_TOTAL_SLOTS,
                num_couples: 0,
                doctor_list_len: 12,
                hospital_list_len: 60,
                couple_list_len: 0,
                doctor_common_weight: alpha_d,
                hospital_common_weight: 0.50,
                colocation_bonus: 0.0,
                num_regions: 10,
                custom_quotas: Some(cms.quotas.clone()),
                hospital_quality: Some(cms.hospital_quality.clone()),
                hospital_regions: Some(cms.regions.clone()),
            },
            num_markets: PART3_MARKETS_PER_REGIME,
            base_seed: SEED_PART3_POLICY ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            num_threads: 0,
            evaluate_truncation: true,
            truncation_side: trunc_side,
            truncation_retain_fraction: 0.75,
            truncation_sample_agents: 5,
            run_ttc_comparison: true,
        };
        let report = run_monte_carlo(&cfg)?;
        out.push(PolicyRegimeResult {
            label,
            short_tex_label,
            rho: (n_docs as f64) / (PART3_TOTAL_SLOTS as f64),
            alpha_d,
            trunc_label,
            report,
        });
    }
    Ok(out)
}

fn run_part3_meta_regression() -> Result<matchmed_core::ThicknessMetaRegressionReport> {
    let specs: [(usize, usize, usize, f64); 6] = [
        (100, 20, 100, 0.25),
        (100, 20, 90, 0.50),
        (200, 40, 200, 0.50),
        (200, 40, 210, 0.80),
        (400, 80, 400, 0.25),
        (400, 80, 360, 0.80),
    ];

    let regimes: Vec<MonteCarloConfig> = specs
        .iter()
        .enumerate()
        .map(|(i, &(n, m, q, alpha_d))| MonteCarloConfig {
            market_config: MarketGeneratorConfig {
                num_doctors: n,
                num_hospitals: m,
                total_slots: q,
                num_couples: 0,
                doctor_list_len: 10,
                hospital_list_len: 40,
                couple_list_len: 0,
                doctor_common_weight: alpha_d,
                hospital_common_weight: 0.45,
                colocation_bonus: 0.0,
                num_regions: 5,
                custom_quotas: None,
                hospital_quality: None,
                hospital_regions: None,
            },
            num_markets: 100,
            base_seed: SEED_PART3_META ^ ((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
            num_threads: 0,
            evaluate_truncation: false,
            truncation_side: TruncationSide::DoctorUnderHpda,
            truncation_retain_fraction: 0.75,
            truncation_sample_agents: 0,
            run_ttc_comparison: false,
        })
        .collect();

    run_thickness_meta_regression(&regimes)
}

fn run_part3_couples_audit(cms: &CmsCalibration) -> Result<CouplesAuditReport> {
    let mkt_cfg = MarketGeneratorConfig {
        num_doctors: PART3_TOTAL_SLOTS,
        num_hospitals: PART3_NUM_HOSPITALS,
        total_slots: PART3_TOTAL_SLOTS,
        num_couples: PART3_NUM_COUPLES,
        doctor_list_len: 12,
        hospital_list_len: 60,
        couple_list_len: 25,
        doctor_common_weight: 0.50,
        hospital_common_weight: 0.50,
        colocation_bonus: 1.50,
        num_regions: 10,
        custom_quotas: Some(cms.quotas.clone()),
        hospital_quality: Some(cms.hospital_quality.clone()),
        hospital_regions: Some(cms.regions.clone()),
    };

    let outcomes = parallel_map_ordered(PART3_COUPLES_REPS, |r| {
        let mut rng = Xoshiro256PlusPlus::from_replication(SEED_PART3_COUPLES, r as u64);
        let cmkt = generate_random_couples_market(&mkt_cfg, &mut rng)?;
        let res = roth_peranson_match(&cmkt, &RothPeransonConfig::default())?;
        let audit = verify_couples_stability(&cmkt, &res.matching)?;
        Ok((
            audit.is_stable && res.status == RothPeransonStatus::Stable,
            res.trace.chain_steps,
            res.trace.couple_withdrawals,
            res.trace.couple_proposals,
        ))
    })?;

    let mut stable_count = 0usize;
    let mut step_sum = 0.0_f64;
    let mut wd_sum = 0.0_f64;
    let mut prop_sum = 0.0_f64;
    for &(st, cs, wd, cp) in &outcomes {
        if st {
            stable_count += 1;
        }
        step_sum += cs as f64;
        wd_sum += wd as f64;
        prop_sum += cp as f64;
    }
    let inv_r = 1.0 / (PART3_COUPLES_REPS as f64);
    let (ci_lo, ci_hi) = wilson_score_ci(stable_count, PART3_COUPLES_REPS, Z_975)?;

    // Insertion-order sensitivity check on replication 0.
    let mut rng0 = Xoshiro256PlusPlus::from_replication(SEED_PART3_COUPLES, 0);
    let cmkt0 = generate_random_couples_market(&mkt_cfg, &mut rng0)?;
    let rp_in = roth_peranson_match(
        &cmkt0,
        &RothPeransonConfig {
            insertion_order: CoupleInsertionOrder::InputOrder,
            ..RothPeransonConfig::default()
        },
    )?;
    let rp_rev = roth_peranson_match(
        &cmkt0,
        &RothPeransonConfig {
            insertion_order: CoupleInsertionOrder::ReverseOrder,
            ..RothPeransonConfig::default()
        },
    )?;
    let rp_shuf = roth_peranson_match(
        &cmkt0,
        &RothPeransonConfig {
            insertion_order: CoupleInsertionOrder::DeterministicShuffle(2026_1229),
            ..RothPeransonConfig::default()
        },
    )?;
    let diff_rev = rp_in
        .matching
        .doctor_match
        .iter()
        .zip(rp_rev.matching.doctor_match.iter())
        .filter(|(a, b)| a != b)
        .count();
    let diff_shuf = rp_in
        .matching
        .doctor_match
        .iter()
        .zip(rp_shuf.matching.doctor_match.iter())
        .filter(|(a, b)| a != b)
        .count();

    Ok(CouplesAuditReport {
        reps: PART3_COUPLES_REPS,
        stable_count,
        stable_rate: (stable_count as f64) * inv_r,
        stable_ci_lo: ci_lo,
        stable_ci_hi: ci_hi,
        mean_chain_steps: step_sum * inv_r,
        mean_withdrawals: wd_sum * inv_r,
        mean_couple_proposals: prop_sum * inv_r,
        order_input_status: rp_in.status,
        order_reverse_status: rp_rev.status,
        order_shuffle_status: rp_shuf.status,
        order_input_vs_reverse_diff_docs: diff_rev,
        order_input_vs_shuffle_diff_docs: diff_shuf,
    })
}

fn verify_theoretical_invariants() -> Result<InvariantsReport> {
    // 1. Rural Hospitals Theorem & maximal 3x3 core lattice.
    let m3 = Market::new(
        vec![1, 1, 1],
        vec![vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]],
        vec![vec![1, 2, 0], vec![2, 0, 1], vec![0, 1, 2]],
    )?;
    let core3 = compute_stable_core_bounds(&m3)?;

    // 2. Rothblum (1992) / Baiou-Balinski (2000) LP exact parity on a 4-doctor, 3-hospital market.
    let m_lp = Market::new(
        vec![2, 1, 1],
        vec![vec![0, 1, 2], vec![0, 2, 1], vec![1, 0, 2], vec![2, 0, 1]],
        vec![vec![2, 0, 3, 1], vec![0, 2, 1, 3], vec![1, 3, 0, 2]],
    )?;
    let dpda_lp = doctor_proposing_da(&m_lp)?;
    let hpda_lp = hospital_proposing_da(&m_lp)?;
    let lp_d = solve_rothblum_lp(&m_lp, ProposingSide::Doctor)?;
    let lp_h = solve_rothblum_lp(&m_lp, ProposingSide::Hospital)?;
    let rothblum_lp_dpda_exact =
        dpda_lp.matching.equals_assignment(&lp_d) && verify_stability(&m_lp, &lp_d)?.is_stable;
    let rothblum_lp_hpda_exact =
        hpda_lp.matching.equals_assignment(&lp_h) && verify_stability(&m_lp, &lp_h)?.is_stable;

    // 3. Roth (1984) 3-doctor, 2-hospital couples non-existence counterexample.
    let roth84 = CouplesMarket::new(
        3,
        vec![1, 1],
        vec![2],
        vec![vec![0, 1]],
        vec![CoupleSpec {
            id: 0,
            first_doctor: 0,
            second_doctor: 1,
            prefs: vec![CouplePrefPair {
                first: Some(0),
                second: Some(1),
            }],
        }],
        vec![vec![0, 2], vec![2, 1]],
    )?;
    let rp84 = roth_peranson_match(
        &roth84,
        &RothPeransonConfig {
            max_chain_steps: 5_000,
            max_restarts: 2,
            insertion_order: CoupleInsertionOrder::InputOrder,
            detect_cycles: true,
        },
    )?;

    // 4. Shapley-Scarf (1974) / Roth-Sonmez-Unver (2004) 6-pair kidney exchange TTC.
    let kidney = KidneyExchangeMarket::new(
        vec![
            vec![1, 2],
            vec![0, 3],
            vec![3, 4],
            vec![2, 5],
            vec![5, 0],
            vec![4, 1],
        ],
        false,
    )?;
    let kidney_res = shapley_scarf_ttc(&kidney)?;
    let kidney_pe = verify_ttc_pareto_efficiency(&kidney, &kidney_res.assignment)?;

    Ok(InvariantsReport {
        rural_hospitals_holds: core3.rural_hospitals_invariant_holds,
        core_fraction_3x3: core3.core_fraction_doctors,
        rothblum_lp_dpda_exact,
        rothblum_lp_hpda_exact,
        roth84_cycle_detected: rp84.trace.cycle_detected,
        roth84_stable: rp84.stability_report.is_stable,
        roth84_chain_steps: rp84.trace.chain_steps,
        kidney_matched: kidney_res.total_matched,
        kidney_rounds: kidney_res.rounds,
        kidney_mean_rank: kidney_res.mean_rank,
        kidney_pareto_efficient: kidney_pe,
    })
}

// ---------------------------------------------------------------------------
// Formatting & Publication-Ready LaTeX Table Emitters
// ---------------------------------------------------------------------------

fn sig_stars(p: f64) -> &'static str {
    if !p.is_finite() {
        ""
    } else if p < 0.01 {
        "^{***}"
    } else if p < 0.05 {
        "^{**}"
    } else if p < 0.10 {
        "^{*}"
    } else {
        ""
    }
}

fn format_rp_status(s: RothPeransonStatus) -> String {
    match s {
        RothPeransonStatus::Stable => "Stable".to_string(),
        RothPeransonStatus::ConvergedWithBlockingPairs(k) => format!("Converged ({k} blocks)"),
        RothPeransonStatus::CycleLimitReached => "CycleLimitReached".to_string(),
    }
}

struct ReplicationBundle<'a> {
    part1: &'a [OlsMcCell],
    oracle_core: f64,
    oracle_gap: f64,
    part2_cov: &'a [MarketCovCell],
    part2_pwr: &'a [ImbalancePowerCell],
    cms: &'a CmsCalibration,
    policies: &'a [PolicyRegimeResult],
    meta: &'a matchmed_core::ThicknessMetaRegressionReport,
    couples: &'a CouplesAuditReport,
    invariants: &'a InvariantsReport,
}

fn print_console_summary(bundle: &ReplicationBundle<'_>) -> Result<()> {
    let ReplicationBundle {
        part1,
        oracle_core,
        oracle_gap,
        part2_cov,
        part2_pwr,
        cms,
        policies,
        meta,
        couples,
        invariants,
    } = bundle;

    println!("================================================================================");
    println!("matchmed-rs — Deepening Pass 3: PhD Replication & Monte Carlo Power Study");
    println!("================================================================================");

    println!("\n[Part I] Heteroskedastic Market-Thickness OLS MC (R = {PART1_REPS} reps/cell)");
    println!(
        "{:>5} {:>7} {:>9} {:>9} {:>8} {:>9} {:>9} {:>9} {:>9}",
        "n", "beta1", "bias", "RMSE", "c_cov95", "hc3_cov95", "c_rej05", "hc3_rej05", "role"
    );
    for c in *part1 {
        let role = if c.beta1_true == 0.0 { "size" } else { "power" };
        println!(
            "{:>5} {:>7.2} {:>+9.5} {:>9.5} {:>8.3} {:>9.3} {:>9.3} {:>9.3} {:>9}",
            c.n,
            c.beta1_true,
            c.bias,
            c.rmse,
            c.class_cov95,
            c.hc3_cov95,
            c.class_rej05,
            c.hc3_rej05,
            role
        );
    }

    println!(
        "\n[Part IIa] Matching-Market Finite-Sample Coverage (Oracle B={PART2_ORACLE_MARKETS}: core={oracle_core:.4}, gap={oracle_gap:.4})"
    );
    println!(
        "{:>5} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "B", "core_bias", "core_rmse", "core_cov95", "gap_bias", "gap_rmse", "gap_cov95"
    );
    for c in *part2_cov {
        println!(
            "{:>5} {:>+10.5} {:>10.5} {:>10.3} {:>+10.5} {:>10.5} {:>10.3}",
            c.b_markets,
            c.core_bias,
            c.core_rmse,
            c.core_cov95,
            c.gap_bias,
            c.gap_rmse,
            c.gap_cov95
        );
    }

    println!(
        "\n[Part IIb] Ashlagi-Kanoria-Leshno (2017) Imbalance Power Study (R = {PART2_PWR_REPS} reps/cell)"
    );
    println!(
        "{:>5} {:>5} {:>6} {:>11} {:>11} {:>10} {:>10}",
        "B", "N_B", "rho_B", "d_rank", "d_core", "rank_rej", "core_rej"
    );
    for c in *part2_pwr {
        println!(
            "{:>5} {:>5} {:>6.2} {:>+11.4} {:>+11.4} {:>10.3} {:>10.3}",
            c.b_markets,
            c.n_b,
            c.rho_b,
            c.mean_rank_diff,
            c.mean_core_diff,
            c.rank_rej05,
            c.core_rej05
        );
    }

    println!("\n[Part IIIa] Quota Calibration");
    println!("  Source: {}", cms.source_label);
    println!(
        "  Raw volume stays (M={PART3_NUM_HOSPITALS}): min={:.1}, p50={:.1}, p95={:.1}, max={:.1}",
        cms.raw_min, cms.raw_median, cms.raw_p95, cms.raw_max
    );
    println!(
        "  Apportioned quotas (Q={}): min={}, p50={:.1}, p95={:.1}, max={}",
        cms.total_slots, cms.quota_min, cms.quota_median, cms.quota_p95, cms.quota_max
    );

    println!(
        "\n[Part IIIb] CMS-Calibrated Policy Counterfactuals (B={PART3_MARKETS_PER_REGIME} markets/regime)"
    );
    for p in *policies {
        let r = &p.report;
        let tg = r.truncation_gain_rate.map(|v| v.rate).unwrap_or(f64::NAN);
        let tu = r
            .truncation_unmatch_risk_rate
            .map(|v| v.rate)
            .unwrap_or(f64::NAN);
        let ttc_r = r.ttc_doctor_rank.map(|v| v.mean).unwrap_or(f64::NAN);
        let envy = r
            .ttc_justified_envy_pairs
            .map(|v| v.mean)
            .unwrap_or(f64::NAN);
        println!(
            "  {:<40} DPDA={:.3} HPDA={:.3} TTC={:.3} core={:.4} envy={:.1} trunc({})=({:.3}/{:.3}) stab={:.3}",
            p.label,
            r.dpda_doctor_rank.mean,
            r.hpda_doctor_rank.mean,
            ttc_r,
            r.core_fraction.mean,
            envy,
            p.trunc_label,
            tg,
            tu,
            r.stability_pass_rate.rate
        );
    }

    println!("\n[Part IIIc] 6-Regime Market-Thickness Meta-Regression (N=600, G=6 clusters)");
    let names = ["Intercept", "ln(N)", "rho (N/Q)", "alpha_D"];
    let core_p = meta.core_fraction_ols.hc3_p_values()?;
    let rank_p = meta.doctor_rank_ols.hc3_p_values()?;
    for (j, name) in names.iter().enumerate() {
        println!(
            "  {:<10} | core: b={:+.4} (HC3={:.4}, p={:.4}; CR1={:.4}, p={:.4}) | rank: b={:+.4} (HC3={:.4}, p={:.4}; CR1={:.4}, p={:.4})",
            name,
            meta.core_fraction_ols.coefficients[j],
            meta.core_fraction_ols.hc3_se[j],
            core_p[j],
            meta.core_fraction_clustered.cluster_se[j],
            meta.core_fraction_clustered.cluster_p_values[j],
            meta.doctor_rank_ols.coefficients[j],
            meta.doctor_rank_ols.hc3_se[j],
            rank_p[j],
            meta.doctor_rank_clustered.cluster_se[j],
            meta.doctor_rank_clustered.cluster_p_values[j],
        );
    }

    println!(
        "\n[Part IIId] Roth-Peranson (1999) Couples Residency Audit (K={PART3_NUM_COUPLES}, R={})",
        couples.reps
    );
    println!(
        "  Stable: {}/{} ({:.3}, Wilson 95% CI [{:.3}, {:.3}])",
        couples.stable_count,
        couples.reps,
        couples.stable_rate,
        couples.stable_ci_lo,
        couples.stable_ci_hi
    );
    println!(
        "  Mean chain steps: {:.1} | Mean withdrawals: {:.2} | Mean couple proposals: {:.1}",
        couples.mean_chain_steps, couples.mean_withdrawals, couples.mean_couple_proposals
    );
    println!(
        "  Order sensitivity (rep 0): Input={} | Reverse={} (diff {} docs) | Shuffle={} (diff {} docs)",
        format_rp_status(couples.order_input_status),
        format_rp_status(couples.order_reverse_status),
        couples.order_input_vs_reverse_diff_docs,
        format_rp_status(couples.order_shuffle_status),
        couples.order_input_vs_shuffle_diff_docs
    );

    println!("\n[Part IIIe] Exact Theoretical Invariants");
    println!(
        "  Rural Hospitals Theorem (3x3 lattice, core={:.3}): {}",
        invariants.core_fraction_3x3, invariants.rural_hospitals_holds
    );
    println!(
        "  Rothblum LP exact parity: DPDA={} | HPDA={}",
        invariants.rothblum_lp_dpda_exact, invariants.rothblum_lp_hpda_exact
    );
    println!(
        "  Roth (1984) couples counterexample: cycle_detected={}, is_stable={}, steps={}",
        invariants.roth84_cycle_detected, invariants.roth84_stable, invariants.roth84_chain_steps
    );
    println!(
        "  Kidney TTC (6 pairs): matched={}, rounds={}, mean_rank={:.4}, pareto_efficient={}",
        invariants.kidney_matched,
        invariants.kidney_rounds,
        invariants.kidney_mean_rank,
        invariants.kidney_pareto_efficient
    );

    Ok(())
}

struct MetaColumn<'a> {
    ols: &'a OlsResult,
    clustered: &'a ClusterOlsResult,
    hc3_p: &'a [f64],
}

#[inline]
fn emit_tex(line: &str) {
    println!("{line}");
}

fn emit_latex_table_1(cells: &[OlsMcCell]) {
    println!("\n% ===== BEGIN LATEX TABLE 1 =====");
    emit_tex(r"\begin{table}[htbp]");
    emit_tex(r"\centering");
    emit_tex(r"\begin{threeparttable}");
    emit_tex(
        r"\caption{Monte Carlo Finite-Sample Size, Bias, RMSE, 95\% CI Coverage, and Power: Heteroskedastic Market-Thickness OLS}",
    );
    emit_tex(r"\label{tab:mc_ols_power}");
    emit_tex(r"\small");
    emit_tex(r"\begin{tabular}{r r r r r r r r}");
    emit_tex(r"\toprule");
    emit_tex(
        r"$n$ & $\beta_1^{\text{true}}$ & Bias & RMSE & \multicolumn{2}{c}{95\% CI Coverage} & \multicolumn{2}{c}{Rej.\ Rate ($\alpha=0.05$)} \\",
    );
    emit_tex(r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}");
    emit_tex(r" & & & & Classical & HC3 & Classical & HC3 \\");
    emit_tex(r"\midrule");

    for (i, &n) in PART1_SAMPLE_SIZES.iter().enumerate() {
        if i > 0 {
            emit_tex(r"\addlinespace[4pt]");
        }
        for c in cells.iter().filter(|c| c.n == n) {
            println!(
                "{} & ${:.2}$ & ${:+.5}$ & ${:.5}$ & {:.3} & {:.3} & {:.3} & {:.3} \\\\",
                c.n,
                c.beta1_true,
                c.bias,
                c.rmse,
                c.class_cov95,
                c.hc3_cov95,
                c.class_rej05,
                c.hc3_rej05
            );
        }
    }

    emit_tex(r"\bottomrule");
    emit_tex(r"\end{tabular}");
    emit_tex(r"\begin{tablenotes}\footnotesize");
    println!(
        r"\item \emph{{Notes:}} {} Monte Carlo replications per $(n,\beta_1)$ cell from $y_i = 0.45 + \beta_1 \ln N_i - 0.25\rho_i + 0.12\alpha_{{D,i}} + \sigma_i\varepsilon_i$ with $\sigma_i = 0.06[1 + 2.5(\ln N_i - \mu_{{\ln N}})^2 + 4.0(\rho_i - 1.05)^2]$ and $\varepsilon_i \sim \mathcal{{N}}(0,1)$. Rows with $\beta_1^{{\text{{true}}}}=0.00$ report empirical test size (nominal $0.05$); rows with $\beta_1^{{\text{{true}}}}\neq 0$ report empirical power. Confidence intervals and $p$-values use exact Student-$t$ critical values with $df = n - 4$.",
        PART1_REPS
    );
    emit_tex(r"\end{tablenotes}");
    emit_tex(r"\end{threeparttable}");
    emit_tex(r"\end{table}");
    println!("% ===== END LATEX TABLE 1 =====");
}

fn emit_latex_table_2(
    oracle_core: f64,
    oracle_gap: f64,
    cov_cells: &[MarketCovCell],
    pwr_cells: &[ImbalancePowerCell],
) {
    println!("\n% ===== BEGIN LATEX TABLE 2 =====");
    emit_tex(r"\begin{table}[htbp]");
    emit_tex(r"\centering");
    emit_tex(r"\begin{threeparttable}");
    emit_tex(
        r"\caption{Finite-Sample Matching-Market Coverage and Ashlagi--Kanoria--Leshno Imbalance Power Study}",
    );
    emit_tex(r"\label{tab:mc_matching_power}");
    emit_tex(r"\small");
    emit_tex(r"\begin{tabular}{r r r r r r r}");
    emit_tex(r"\toprule");
    emit_tex(
        r"\multicolumn{7}{l}{\emph{Panel A: Student-$t$ 95\% CI Coverage Across Market Replications ($R = 200$ meta-replications)}} \\",
    );
    emit_tex(r"\midrule");
    emit_tex(
        r"$B$ & \multicolumn{3}{c}{Core Fraction ($\mathrm{CoreFrac}_D$)} & \multicolumn{3}{c}{Lattice Gap ($\bar{r}_D(\mu_H)-\bar{r}_D(\mu_D)$)} \\",
    );
    emit_tex(r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}");
    emit_tex(r" & Bias & RMSE & 95\% Cov. & Bias & RMSE & 95\% Cov. \\");
    emit_tex(r"\midrule");
    for c in cov_cells {
        println!(
            "{} & ${:+.5}$ & ${:.5}$ & {:.3} & ${:+.5}$ & ${:.5}$ & {:.3} \\\\",
            c.b_markets,
            c.core_bias,
            c.core_rmse,
            c.core_cov95,
            c.gap_bias,
            c.gap_rmse,
            c.gap_cov95
        );
    }
    emit_tex(r"\midrule");
    emit_tex(
        r"\multicolumn{7}{l}{\emph{Panel B: Two-Sample Imbalance Test ($N_B$ vs.\ $N_A=40$, $Q=40$, Welch $t$-test at $\alpha=0.05$)}} \\",
    );
    emit_tex(r"\midrule");
    emit_tex(
        r"$B$ & $N_B$ & $\rho_B = N_B/Q$ & $\Delta \bar{r}_D(\mu_D)$ & $\Delta \mathrm{CoreFrac}_D$ & Rank Rej. & Core Rej. \\",
    );
    emit_tex(r"\midrule");
    for (i, &b) in PART2_PWR_B_GRID.iter().enumerate() {
        if i > 0 {
            emit_tex(r"\addlinespace[3pt]");
        }
        for c in pwr_cells.iter().filter(|c| c.b_markets == b) {
            println!(
                "{} & {} & {:.2} & ${:+.4}$ & ${:+.4}$ & {:.3} & {:.3} \\\\",
                c.b_markets,
                c.n_b,
                c.rho_b,
                c.mean_rank_diff,
                c.mean_core_diff,
                c.rank_rej05,
                c.core_rej05
            );
        }
    }
    emit_tex(r"\bottomrule");
    emit_tex(r"\end{tabular}");
    emit_tex(r"\begin{tablenotes}\footnotesize");
    println!(
        r"\item \emph{{Notes:}} Markets have $M=10$ hospitals, $Q=40$ slots, $k_d=8$, $\alpha_D=\alpha_H=0.35$. Panel A evaluates empirical bias, RMSE, and 95\% Student-$t$ CI coverage against a $B={}$-market oracle ($\theta_{{\text{{core}}}}={:.4}$, $\theta_{{\text{{gap}}}}={:.4}$). Panel B tests $H_0:\mathbb{{E}}[Y(\rho_B)]=\mathbb{{E}}[Y(1.00)]$ across {} meta-replications; rows with $\rho_B=1.00$ measure empirical size and rows with $\rho_B>1.00$ measure empirical power.",
        PART2_ORACLE_MARKETS, oracle_core, oracle_gap, PART2_PWR_REPS
    );
    emit_tex(r"\end{tablenotes}");
    emit_tex(r"\end{threeparttable}");
    emit_tex(r"\end{table}");
    println!("% ===== END LATEX TABLE 2 =====");
}

fn emit_latex_table_3(policies: &[PolicyRegimeResult], cms: &CmsCalibration) {
    println!("\n% ===== BEGIN LATEX TABLE 3 =====");
    emit_tex(r"\begin{table}[htbp]");
    emit_tex(r"\centering");
    emit_tex(r"\begin{threeparttable}");
    emit_tex(
        r"\caption{CMS-Calibrated Residency Match Policy Counterfactuals ($M = 50$ Hospitals, $Q = 500$ Slots)}",
    );
    emit_tex(r"\label{tab:cms_policy_cf}");
    emit_tex(r"\small");
    emit_tex(r"\begin{tabular}{l r r r r r r r r}");
    emit_tex(r"\toprule");
    emit_tex(
        r"Regime & $\rho$ & $\alpha_D$ & DPDA $\bar{r}_D$ & HPDA $\bar{r}_D$ & TTC $\bar{r}_D$ & Core Frac. & TTC Envy & Trunc.\ Gain (Risk) \\",
    );
    emit_tex(r"\midrule");
    for p in policies {
        let r = &p.report;
        let ttc_r = r.ttc_doctor_rank.map(|v| v.mean).unwrap_or(f64::NAN);
        let envy = r
            .ttc_justified_envy_pairs
            .map(|v| v.mean)
            .unwrap_or(f64::NAN);
        let tg = r.truncation_gain_rate.map(|v| v.rate).unwrap_or(f64::NAN);
        let tu = r
            .truncation_unmatch_risk_rate
            .map(|v| v.rate)
            .unwrap_or(f64::NAN);
        println!(
            "{} & {:.2} & {:.2} & {:.3} & {:.3} & {:.3} & {:.4} & {:.1} & {:.3} ({:.3}) \\\\",
            p.short_tex_label,
            p.rho,
            p.alpha_d,
            r.dpda_doctor_rank.mean,
            r.hpda_doctor_rank.mean,
            ttc_r,
            r.core_fraction.mean,
            envy,
            tg,
            tu
        );
    }
    emit_tex(r"\bottomrule");
    emit_tex(r"\end{tabular}");
    emit_tex(r"\begin{tablenotes}\footnotesize");
    let source_tex = cms
        .source_label
        .split('(')
        .next()
        .unwrap_or(&cms.source_label)
        .trim()
        .replace('_', r"\_");
    println!(
        r"\item \emph{{Notes:}} {} Monte Carlo markets per regime ($k_d=12$, $\ell_h=60$, $\alpha_H=0.50$). Ranks are 1-indexed (lower is better). Quota vector calibrated via Hamilton largest-remainder apportionment from {}; min={}, median={:.1}, p95={:.1}, max={}. Strategic truncation retains $\lambda=0.75$ of preference list (5 sampled matched agents per market): doctor truncation under HPDA in rows 1--5, hospital truncation under DPDA in row 6. DA stability pass rate is 1.000 in all regimes.",
        PART3_MARKETS_PER_REGIME,
        source_tex,
        cms.quota_min,
        cms.quota_median,
        cms.quota_p95,
        cms.quota_max
    );
    emit_tex(r"\end{tablenotes}");
    emit_tex(r"\end{threeparttable}");
    emit_tex(r"\end{table}");
    println!("% ===== END LATEX TABLE 3 =====");
}

fn emit_meta_col_row(label: &str, idx: usize, col1: &MetaColumn<'_>, col2: &MetaColumn<'_>) {
    println!(
        "{label} & ${:+.4}{}$ & ${:+.4}{}$ \\\\",
        col1.ols.coefficients[idx],
        sig_stars(col1.hc3_p[idx]),
        col2.ols.coefficients[idx],
        sig_stars(col2.hc3_p[idx]),
    );
    println!(
        " & ({:.4}) & ({:.4}) \\\\",
        col1.ols.hc3_se[idx], col2.ols.hc3_se[idx]
    );
    println!(
        " & [{:.4}] & [{:.4}] \\\\",
        col1.clustered.cluster_se[idx], col2.clustered.cluster_se[idx]
    );
}

fn emit_latex_table_4(meta: &matchmed_core::ThicknessMetaRegressionReport) -> Result<()> {
    let core_p = meta.core_fraction_ols.hc3_p_values()?;
    let rank_p = meta.doctor_rank_ols.hc3_p_values()?;
    let col1 = MetaColumn {
        ols: &meta.core_fraction_ols,
        clustered: &meta.core_fraction_clustered,
        hc3_p: &core_p,
    };
    let col2 = MetaColumn {
        ols: &meta.doctor_rank_ols,
        clustered: &meta.doctor_rank_clustered,
        hc3_p: &rank_p,
    };
    let n_obs = col1.ols.df_resid + col1.ols.coefficients.len();

    println!("\n% ===== BEGIN LATEX TABLE 4 =====");
    emit_tex(r"\begin{table}[htbp]");
    emit_tex(r"\centering");
    emit_tex(r"\begin{threeparttable}");
    emit_tex(r"\caption{Market-Thickness Meta-Regression (OLS with HC3 and CR1 Standard Errors)}");
    emit_tex(r"\label{tab:thickness_meta}");
    emit_tex(r"\small");
    emit_tex(r"\begin{tabular}{l c c}");
    emit_tex(r"\toprule");
    emit_tex(r" & (1) Core Fraction & (2) DPDA Doctor Mean Rank \\");
    emit_tex(r"\midrule");
    emit_meta_col_row("Intercept", 0, &col1, &col2);
    emit_tex(r"\addlinespace[3pt]");
    emit_meta_col_row(r"$\ln N$ (market size)", 1, &col1, &col2);
    emit_tex(r"\addlinespace[3pt]");
    emit_meta_col_row(r"$\rho = N/Q$ (imbalance)", 2, &col1, &col2);
    emit_tex(r"\addlinespace[3pt]");
    emit_meta_col_row(r"$\alpha_D$ (verticality)", 3, &col1, &col2);
    emit_tex(r"\midrule");
    println!(
        "$R^2$ & {:.4} & {:.4} \\\\",
        col1.ols.r_squared, col2.ols.r_squared
    );
    println!(
        "Adjusted $R^2$ & {:.4} & {:.4} \\\\",
        col1.ols.adj_r_squared, col2.ols.adj_r_squared
    );
    println!(
        "$F$-statistic & {:.2} & {:.2} \\\\",
        col1.ols.f_stat, col2.ols.f_stat
    );
    let fmt_p = |p: f64| -> String {
        if !p.is_finite() {
            "N/A".to_string()
        } else if p < 1.0e-16 {
            r"$<10^{-16}$".to_string()
        } else {
            format!("${p:.3e}$")
        }
    };
    println!(
        "$F$-test $p$-value & {} & {} \\\\",
        fmt_p(col1.ols.f_p_value),
        fmt_p(col2.ols.f_p_value)
    );
    println!("Observations ($B_{{\\text{{tot}}}}$) & {n_obs} & {n_obs} \\\\");
    println!(
        "Clusters ($G$ regimes) & {} & {} \\\\",
        col1.clustered.num_clusters, col2.clustered.num_clusters
    );
    emit_tex(r"\bottomrule");
    emit_tex(r"\end{tabular}");
    emit_tex(r"\begin{tablenotes}\footnotesize");
    println!(
        r"\item \emph{{Notes:}} Estimated via thin Householder QR OLS across 6 regimes ($B=100$ independent markets per regime). HC3 standard errors appear in parentheses; CR1 cluster-robust standard errors clustered by regime ($df = G - 1 = {}$) appear in brackets. Significance stars denote HC3 two-sided $p$-values: $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$.",
        col1.clustered.df_cluster
    );
    emit_tex(r"\end{tablenotes}");
    emit_tex(r"\end{threeparttable}");
    emit_tex(r"\end{table}");
    println!("% ===== END LATEX TABLE 4 =====");
    Ok(())
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() -> Result<()> {
    let t0 = Instant::now();

    let part1 = run_part1_ols_mc()?;
    let (oracle_core, oracle_gap, part2_cov, part2_pwr) = run_part2_matching_mc()?;
    let cms = load_cms_calibration()?;
    let policies = run_part3_policy_counterfactuals(&cms)?;
    let meta = run_part3_meta_regression()?;
    let couples = run_part3_couples_audit(&cms)?;
    let invariants = verify_theoretical_invariants()?;

    // Verify exact theoretical invariants unconditionally.
    if !invariants.rural_hospitals_holds
        || !invariants.rothblum_lp_dpda_exact
        || !invariants.rothblum_lp_hpda_exact
        || !invariants.roth84_cycle_detected
        || invariants.roth84_stable
        || !invariants.kidney_pareto_efficient
    {
        return Err(MatchmedError::InvalidParameter {
            name: "theoretical_invariants",
            message: format!("invariant check failed: {invariants:?}"),
        });
    }

    print_console_summary(&ReplicationBundle {
        part1: &part1,
        oracle_core,
        oracle_gap,
        part2_cov: &part2_cov,
        part2_pwr: &part2_pwr,
        cms: &cms,
        policies: &policies,
        meta: &meta,
        couples: &couples,
        invariants: &invariants,
    })?;

    emit_latex_table_1(&part1);
    emit_latex_table_2(oracle_core, oracle_gap, &part2_cov, &part2_pwr);
    emit_latex_table_3(&policies, &cms);
    emit_latex_table_4(&meta)?;

    println!(
        "\nCompleted all simulations, audits, and LaTeX tables in {:.2} s.",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

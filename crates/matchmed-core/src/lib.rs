//! `matchmed-core` — Pure-std two-sided market matching library.
//!
//! Implements:
//! - Gale-Shapley (1962) doctor-proposing and hospital-proposing Deferred Acceptance (DA)
//!   with arbitrary hospital capacities ([`da`]);
//! - Roth & Peranson (1999) NRMP Couples Matching Algorithm with unstable-chain resolution
//!   and cycle detection ([`couples`]);
//! - Shapley-Scarf (1974) paired kidney exchange and Abdulkadiroğlu-Sönmez (2003) multi-unit
//!   priority school choice Top Trading Cycles ([`ttc`]);
//! - Exact $O(N \cdot M)$ blocking-pair and couple-coalition stability verification ([`verify`]);
//! - Parallel Monte Carlo market-thickness and strategic-truncation simulation ([`simulate`]);
//! - Zero-dependency IEEE-754 numerical linear algebra, compensated summation, parallel Welford
//!   variance, exact Student-$t$ / Wilson inference, deterministic PRNG, and CMS CSV/JSON I/O
//!   ([`linalg`], [`rng`], [`io`]).
//!
//! # Safety and Error Guarantees
//!
//! - Zero external crate dependencies (`std` only).
//! - `#![forbid(unsafe_code)]`.
//! - No `unwrap()` or `expect()` calls anywhere in library code; all fallible operations
//!   return [`Result`]`<T>` with [`MatchmedError`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod couples;
pub mod da;
pub mod error;
pub mod io;
pub mod linalg;
pub mod market;
pub mod rng;
pub mod simulate;
pub mod ttc;
pub mod verify;

pub use couples::{
    roth_peranson_match, CoupleInsertionOrder, RothPeransonConfig, RothPeransonResult,
    RothPeransonStatus, RothPeransonTrace,
};
pub use da::{
    compute_stable_core_bounds, doctor_proposing_da, hospital_proposing_da, solve_da,
    solve_rothblum_lp, CoreComparison, DaConfig, DaResult, DaTrace, ProposingSide,
};
pub use error::{MatchmedError, Result};
pub use io::{
    escape_json_str, format_f64_json, load_cms_hrrp_quotas, load_cms_tic_rates,
    load_hospital_quotas_auto, CsvStreamReader, CsvTable, EmpiricalHospitalRecord,
    EmpiricalTicRateRecord, JsonValue,
};
pub use linalg::{
    beta_fn, bfgs_minimize, bivariate_normal_cdf, chi2_cdf, chi2_inv_cdf, cholesky_decompose,
    cholesky_solve, dormand_prince_rk45, f_cdf, f_inv_cdf, hamilton_apportion,
    jacobi_eigen_symmetric, lanczos_symmetric_eigen, ln_beta, ln_gamma, log_sum_exp,
    newton_raphson_system, normal_cdf, normal_inv_cdf, ols_fit, ols_fit_clustered, quantile_type7,
    regularized_incomplete_beta, regularized_incomplete_gamma_p, regularized_incomplete_gamma_q,
    simplex_maximize, solve_linear_system, student_t_cdf, student_t_critical, student_t_inv_cdf,
    student_t_two_sided_pvalue, wilson_score_ci, BfgsResult, ClusterOlsResult, CsrMatrix,
    DenseMatrix, KahanAccumulator, LuFactorization, OlsResult, QrFactorization, Rk45Result,
    SimplexResult, SymmetricEigen, WelfordStats, DENSE_BLOCK_THRESHOLD, Z_975,
};
pub use market::{
    CoupleId, CouplePrefPair, CoupleSpec, CouplesMarket, DoctorId, HospitalId, Market, Matching,
    MatchingSummary, Rank, RankTable, DENSE_MATRIX_CELL_LIMIT, UNACCEPTABLE,
};
pub use rng::{SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
pub use simulate::{
    bootstrap_mean_ci, generate_random_couples_market, generate_random_market,
    paired_difference_test, run_monte_carlo, run_thickness_meta_regression,
    two_sample_permutation_test, BootstrapEstimate, MarketGeneratorConfig, MetricEstimate,
    MonteCarloConfig, MonteCarloReport, PairedDifferenceTest, ProportionEstimate,
    SingleMarketSimOutput, ThicknessMetaRegressionReport, TruncationSide, TwoSampleDifferenceTest,
};
pub use ttc::{
    school_choice_ttc, shapley_scarf_ttc, KidneyExchangeMarket, KidneyTtcResult,
    SchoolChoiceTtcResult, TtcCycle,
};
pub use verify::{
    verify_couples_stability, verify_school_choice_pareto_efficiency, verify_stability,
    verify_ttc_pareto_efficiency, BlockingPair, CoupleBlockingCoalition, IrViolation,
    StabilityReport,
};

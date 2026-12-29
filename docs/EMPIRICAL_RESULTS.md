# Empirical Public-Data Replication & Provenance — `matchmed-rs`

This report documents live, reproducible empirical executions of the compiled pure-Rust `matchmed-cli` binary (zero external crate dependencies, `#![forbid(unsafe_code)]`) on real U.S. federal healthcare datasets from the Centers for Medicare & Medicaid Services (CMS). Every count, quantile, matching rank, core-multiplicity estimate, stability audit, regression coefficient, and runtime below was generated directly by `examples/real_data_analysis.py` without fabricated or hardcoded values.

- **Execution Timestamp (UTC):** `2026-12-29T17:11:26Z`
- **Engine:** `matchmed-cli` v`0.1.0` (dependencies: `0`, binary: `matchmed-cli`)
- **Host Environment:** `Darwin 27.3.0 (arm64)`, Python `3.15.3` (stdlib only)
- **Master Deterministic Seed:** `20261229`
- **Reproduction Command:** `python3 examples/real_data_analysis.py`

## 1. Exact Public-Data Provenance & Corpus Selection

Inspection of `$REAL_DATA_DIR` identified two CMS provider/reimbursement datasets directly relevant to healthcare matching markets (`cms_hrrp_real.csv` and `cms_nppes_real.csv`):

| Field | Primary Dataset (`cms_hrrp_real.csv`) | Complementary Dataset (`cms_nppes_real.csv`) |
|---|---|---|
| **Federal Agency** | Centers for Medicare & Medicaid Services (CMS), U.S. HHS | Centers for Medicare & Medicaid Services (CMS), U.S. HHS |
| **Source Program** | Post-Acute Care & Hospice Utilization and Payment PUF (SNF slice) | Transparency in Coverage (TiC) Machine-Readable Files (`nppes_consolidation_tic`) |
| **Dataset Vintage** | FY `2024` (`year_type = FY`, `srvc_ctgry = SNF`) | `2026-12-01` (`mrf_vintage_date`) |
| **Verified Data Rows** | `13,837` (`13,784` `PROVIDER`, `52` `STATE`, `1` `NATION`) | `15,000` (`3,926` institutional, `11,074` professional) |
| **File Size (Bytes)** | `2,080,213` (kept outside git in `$REAL_DATA_DIR`) | `5,056,280` (kept outside git in `$REAL_DATA_DIR`) |
| **SHA-256 (first 16 hex)** | `7f5a905abbe8998c` | `16d865a0f809d933` |
| **Geographic / Payer Scope** | `52` U.S. jurisdictions (50 states + DC + PR) | UnitedHealthcare (`13,197`), BCBS of Michigan (`1,803`) |
| **Role in Replication** | Primary empirical hospital capacity (`tot_epsd_stay_cnt`), state geography (`state`), reimbursement intensity (`tot_mdcr_pymt_amt / tot_epsd_stay_cnt`), acuity (`bene_avg_risk_scre`), and rurality (`bene_rrl_pct`) | Commercial negotiated-rate dispersion audit (`negotiated_rate`); verified constant `n_provider_refs = 1` across all 15,000 rows, confirming `cms_hrrp_real.csv` as the empirically non-degenerate capacity distribution |

### 1.1 National CMS FY 2024 Provider-Level Distribution (`cms_hrrp_real.csv`)

The CMS `NATION` aggregate row records **1,171,990** distinct Medicare beneficiaries, **1,586,658** episode stays, **44,861,806** service days, and **$25,451,696,743** in total Medicare payments. Across all **13,784** verified `PROVIDER` facilities:

| Observed CMS Variable | Non-Missing `N` | Min | P25 | Median | Mean | P75 | P95 | Max | Gini |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Episode stays (`tot_epsd_stay_cnt`) | 13,784 | 11.0 | 42.0 | 80.0 | 116.97 | 148.0 | 338.0 | 1,631.0 | 0.4635 |
| Distinct beneficiaries (`bene_dstnct_cnt`) | 13,784 | 11.0 | 34.0 | 64.0 | 95.37 | 121.0 | 280.8 | 1,364.0 | 0.4686 |
| Total Medicare payment (`tot_mdcr_pymt_amt`, USD) | 13,784 | $41,031 | $557,035 | $1,072,042 | $1,840,514 | $2,170,714 | $5,968,639 | $44,463,762 | 0.5268 |
| Medicare payment per stay (USD) | 13,784 | $2,903.43 | $11,340.68 | $13,462.54 | $14,704.17 | $16,321.37 | $25,997.58 | $59,338.91 | 0.1830 |
| Beneficiary HCC risk score (`bene_avg_risk_scre`) | 13,784 | 0.98 | 2.32 | 2.67 | 2.801 | 3.13 | 4.13 | 10.28 | 0.1348 |
| Dual-eligible share (`bene_dual_pct`, %) | 9,573 | 0.0% | 25.0% | 39.0% | 40.31% | 54.0% | 75.0% | 100.0% | 0.2836 |

Non-missing `bene_rrl_pct` is reported for `6,466` facilities (`1,314` with positive rural share; `433` with `>= 50%` rural beneficiaries; `5,152` strictly urban with `0%` rural share).

Top 5 highest-volume CMS facilities entering the national quota calibration:

| CMS Provider ID | Facility Name | State | Episode Stays | Medicare Payment (USD) | Payment / Stay (USD) | Avg Risk Score |
|---|---|---|---:|---:|---:|---:|
| `335232` | Upper East Side Rehabilitation And Nursing Center | NY | 1,631 | $44,463,762 | $27,261.66 | 2.37 |
| `335702` | Northwell Health Stern Family Center For Rehab | NY | 1,482 | $30,056,018 | $20,280.71 | 2.23 |
| `335050` | Mary Manning Walsh Nursing Home Co Inc | NY | 1,429 | $28,349,435 | $19,838.65 | 2.51 |
| `335696` | Gurwin Jewish Nursing And Rehabilitation Center | NY | 1,375 | $29,792,061 | $21,666.95 | 3.00 |
| `335470` | Boro Park Center For Rehabilitation And Healthcare | NY | 1,317 | $35,907,318 | $27,264.48 | 2.85 |

### 1.2 Commercial Negotiated Rate Dispersion (`cms_nppes_real.csv`, Vintage `2026-12-01`)

Across all `15,000` records in `cms_nppes_real.csv`, `n_provider_refs` takes the single constant value `['1']` (counts: `{'1': 15000}`). Commercial negotiated prices exhibit massive right-tail dispersion (overall Gini = `0.7641`), with institutional facility reimbursement (`n = 3,926`, median `$1,307.00`, mean `$6,980.61`, P95 `$31,251.69`, max `$74,845.31`) far exceeding professional fees (`n = 11,074`, median `$479.37`, mean `$917.05`, P95 `$3,810.44`).

| Billing Code | Description | Rows | Median Rate (USD) | Mean Rate (USD) | P95 Rate (USD) | Max Rate (USD) |
|---|---|---:|---:|---:|---:|---:|
| `72148` | MRI scan of lower spinal canal without contrast | 1,807 | $314.07 | $343.98 | $703.08 | $1,146.09 |
| `70553` | MRI scan of brain before and after contrast | 1,806 | $535.82 | $574.36 | $1,256.51 | $2,141.41 |
| `74177` | CT scan of abdomen and pelvis with contrast | 1,746 | $494.45 | $513.17 | $1,002.29 | $1,815.38 |
| `77067` | Screening mammography | 1,635 | $208.68 | $216.79 | $421.33 | $760.57 |
| `93306` | Ultrasound of heart with color-depicted blood flow, rate, direction and valve function | 870 | $319.25 | $357.90 | $776.30 | $2,088.05 |
| `45378` | Diagnostic exam of large bowel using a flexible endoscope | 816 | $711.94 | $799.19 | $1,673.46 | $4,148.99 |

## 2. National NRMP-Scale Empirical Match & Parity Audit (`matchmed-cli`)

Direct execution of `matchmed-cli estimate` on `$REAL_DATA_DIR/cms_hrrp_real.csv` (apportioning `Q = 20,000` residency slots via Hamilton's largest-remainder method across the top `M = 1,000` real CMS facilities, with `N = 20,000` applicants, `K = 500` couples, and `B = 200` parallel Monte Carlo preference replications) and `matchmed-cli parity` (`N = 500`, `M = 50`, `K = 25`):

| Metric / Theoretical Diagnostic | National Empirical Match (`20,000 x 1,000`) | Parity Suite (`500 x 50`) |
|---|---:|---:|
| Source CSV rows ingested | `13,837` | `13,837` |
| Doctors (`N`) / Hospitals (`M`) / Slots (`Q`) | `20,000` / `1,000` / `20,000` | `500` / `50` / `500` |
| DPDA matched doctors (fill rate) | `18,048` (`90.24%`) | `485` (`97.00%`) |
| DPDA doctor mean rank (1-indexed) | `5.3960` | `3.7237` |
| HPDA doctor mean rank (1-indexed) | `5.3960` | `3.8433` |
| DPDA hospital mean rank (1-indexed) | `33.3287` | `22.2433` |
| HPDA hospital mean rank (1-indexed) | `33.3287` | `21.6928` |
| Core multiplicity fraction (`P[mu_D(d) != mu_H(d)]`) | `0.000000` | `0.034000` |
| Roth (1986) Rural Hospitals invariant | `True` | `True` |
| DPDA / HPDA blocking pairs | `0` / `0` | `0` / `0` |
| School-Choice TTC doctor mean rank | `4.1683` | `2.8729` |
| School-Choice TTC Pareto efficient / justified envy | `True` / `14,769` | `True` / `270` |
| Roth–Peranson couples status (`K = 500` / `K = 25`) | `stable` (`0` blocks, `1,656` chain steps) | `stable` (`0` blocks) |
| Roth–Peranson couples doctor mean rank | `5.3281` | `4.4425` |
| Rothblum (1992) LP exact DPDA & HPDA parity | — | `True` / `True` |
| Roth (1984) couples cycle detection / Kidney TTC PE | — | `True` / `True` (`6` matched) |
| Parallel MC (`B = 200`, `18` threads) DPDA vs. HPDA rank (`t`-stat) | `3.6211` vs. `3.6370` (`t = 10.86`) | — |
| Parallel MC core fraction mean (SE) / stability pass | `0.00539` (`0.00048`) / `100.0%` | — |
| End-to-end Rust wall-clock latency | **`366.49 ms`** (MC: `11.21 ms`) | **`27.12 ms`** |

Thickness meta-regression embedded in `matchmed-cli parity` (Core $R^2 = 0.6295$): core-size slope vector `[-0.8726, 1.2202, -2.6730, -1.7006]` (HC3 SE `[1.6152, 0.7263, 0.7436, 0.7365]`, CR1 SE `[2.8873, 1.2806, 1.3048, 1.2416]`); rank-gap slope vector `[16.6344, -10.5360, 19.2922, 11.9419]` (HC3 SE `[5.5123, 2.4112, 2.3753, 2.4117]`).

## 3. Market-Imbalance Counterfactual Grid (Top 500 Real CMS Facilities, `Q = 5,000`)

The top `500` real CMS facilities span `37` U.S. jurisdictions; Hamilton apportionment yields `Q = 5,000` slots (min `7`, median `9.0`, P95 `15.0`, max `28`, Gini `0.1300`). Varying the applicant-to-slot ratio $\rho = N / Q$ reproduces Ashlagi, Kanoria & Leshno's (2017, JPE) sharp competition shift directly on real CMS capacity dispersion:

| Regime | `N` | `Q` | Fill Rate | DPDA Doc Rank | HPDA Doc Rank | Core Frac | TTC Doc Rank | TTC Envy Pairs | Couples Status (Chain Steps) | Rust Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Slot Surplus (rho = 0.90) | 4,500 | 5,000 | 87.32% | 4.4798 | 4.4911 | 0.002444 | 3.4283 | 5,055 | `stable` (492) | 48.81 |
| Balanced Market (rho = 1.00) | 5,000 | 5,000 | 92.18% | 5.0273 | 5.0273 | 0.000000 | 3.4555 | 6,953 | `stable` (404) | 54.29 |
| Mild Shortage (rho = 1.05) | 5,250 | 5,000 | 94.36% | 5.2624 | 5.2624 | 0.000000 | 3.5131 | 7,895 | `stable` (440) | 56.11 |
| Tight Shortage (rho = 1.15) | 5,750 | 5,000 | 96.40% | 5.5643 | 5.5680 | 0.000696 | 3.5130 | 10,191 | `stable` (325) | 57.41 |

Every single regime clears with `0` DPDA blocking pairs, `0` HPDA blocking pairs, `rural_hospitals_invariant_holds = true`, `ttc_pareto_efficient = true`, and `0` Roth–Peranson couples blocking pairs. Moving from slot surplus ($\rho = 0.90$) to tight shortage ($\rho = 1.15$) shifts market power dramatically toward hospitals: hospital fill rate jumps from `87.32%` to `96.40%`, while doctor mean rank worsens from `4.480` to `5.564`.

## 4. Cross-State Empirical Healthcare Markets (Top 6 U.S. States in `cms_hrrp_real.csv`)

Each row below runs `matchmed-cli estimate` on that state's complete real CMS FY 2024 facility cohort (`Q = 5 * M` Hamilton-apportioned slots, `N = Q`, `K = max(10, Q // 40)` couples, `B = 200` parallel MC markets):

| State | Real CMS Facilities (`M`) | Median Stays | Size Gini | Mean Risk | Median Pymt/Stay | Slots (`Q`) | Fill Rate | DPDA Doc Rank | TTC Doc Rank | Couples Status | Rust Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **TX** | 1,132 | 56.0 | 0.4153 | 3.024 | $14,356 | 5,660 | 88.67% | 5.5575 | 3.9363 | `stable` (0 blk) | 106.80 |
| **CA** | 1,058 | 139.0 | 0.3659 | 3.075 | $24,518 | 5,290 | 87.22% | 5.6968 | 4.1230 | `stable` (0 blk) | 94.34 |
| **OH** | 836 | 58.0 | 0.3969 | 2.881 | $11,981 | 4,180 | 89.98% | 5.4544 | 3.8790 | `stable` (0 blk) | 62.72 |
| **FL** | 686 | 171.5 | 0.3654 | 3.245 | $13,201 | 3,430 | 89.71% | 5.2587 | 3.5715 | `stable` (0 blk) | 47.27 |
| **PA** | 652 | 83.0 | 0.4223 | 2.738 | $11,229 | 3,260 | 88.40% | 5.6253 | 3.8231 | `stable` (0 blk) | 42.74 |
| **IL** | 633 | 73.0 | 0.4781 | 2.913 | $14,905 | 3,165 | 87.87% | 5.5325 | 3.9347 | `stable` (0 blk) | 56.07 |

## 5. Empirical Rural Hospitals Theorem & CMS-Attributed Explicit Market

From the `330` predominantly rural CMS facilities (`bene_rrl_pct >= 50%`) and `3,333` strictly urban facilities (`bene_rrl_pct == 0%`) with observed dual-eligible shares, we take the top 100 of each group (`M = 200` real facilities, `Q = 1,000` Hamilton-apportioned slots) and construct explicit applicant preference lists grounded in standardized real CMS attributes: $0.50 \, z(\log \text{Medicare Pymt/Stay}) + 0.30 \, z(\log \text{Stays}) + 0.20 \, z(\text{Risk Score})$ plus applicant idiosyncratic tastes ($\alpha_D = 0.60$). Observed empirical baseline differences between the two real CMS cohorts: rural median stays = `124.0` vs. urban `514.5`; rural median Medicare payment/stay = `$13,909.78` vs. urban `$19,774.30`; rural mean HCC risk = `2.550` vs. urban `2.929`; rural mean dual-eligible share = `41.9%` vs. urban `36.2%`.

| Regime | `N` / `Q` | DPDA Doc Rank | HPDA Doc Rank | Core Frac | Rural Fill | Urban Fill | Under-Filled (`R` / `U`) | Exact Same Set (`mu_D == mu_H`) | TTC Rank (Envy Pairs) | Rust Time (ms) |
|---|---|---|---|---:|---:|---:|---|---|---|---:|
| Mild Slot Surplus (rho = 0.95) | 950 / 1,000 | 7.7244 | 7.7244 | 0.0000 | 64.03% | 84.20% | 80 (50R / 30U) | **80 / 80** (100.0%) | 6.9215 (673) | 1.34 |
| Balanced (rho = 1.00) | 1,000 / 1,000 | 8.3038 | 8.3038 | 0.0000 | 67.59% | 90.36% | 73 (52R / 21U) | **73 / 73** (100.0%) | 7.1687 (723) | 1.37 |
| Mild Shortage (rho = 1.05) | 1,050 / 1,000 | 8.5598 | 8.5754 | 0.0019 | 69.17% | 88.49% | 69 (44R / 25U) | **69 / 69** (100.0%) | 7.2737 (739) | 1.87 |

Fill rates by real CMS Medicare payment-per-stay quartile (cutoffs: Q1 `<= $12,692`, Q2 `<= $15,179`, Q3 `<= $20,504`, Q4 `> $20,504`):

| Regime | Q1 (Lowest Pymt/Stay) | Q2 | Q3 | Q4 (Highest Pymt/Stay) | DPDA / HPDA Blocks | TTC Pareto Efficient |
|---|---:|---:|---:|---:|---|---|
| Mild Slot Surplus (rho = 0.95) | 42.58% | 65.02% | 91.74% | 100.00% | `0` / `0` | `True` |
| Balanced (rho = 1.00) | 55.02% | 77.83% | 94.04% | 99.46% | `0` / `0` | `True` |
| Mild Shortage (rho = 1.05) | 51.67% | 73.89% | 95.41% | 100.00% | `0` / `0` | `True` |

**Key Empirical Findings:**
1. **Exact Roth (1986) Rural Hospitals Theorem verification on real CMS facilities:** Across all three regimes, **100%** of under-filled CMS facilities receive the exact same set of assigned doctors under both Doctor-Proposing DA ($\mu_D$) and Hospital-Proposing DA ($\mu_H$), proving empirically that switching the proposing side cannot rescue under-subscribed rural or lower-reimbursement facilities.
2. **Sharp reimbursement & urbanicity sorting gradient:** Because urban facilities in CMS FY 2024 data exhibit substantially higher Medicare payment per stay (`$19,774` vs. `$13,910` median) and higher case volume, higher-reimbursement quartiles (Q3–Q4) achieve markedly higher fill rates than lower-reimbursement quartiles (Q1–Q2) under realistic slot balance.
3. **Abdulkadiroğlu–Sönmez (2003) efficiency vs. stability trade-off:** School-Choice TTC strictly improves average applicant rank relative to DPDA in every single CMS market (national, imbalance grid, state slices, and rural/urban explicit markets) with verified Pareto efficiency (`true`), at the cost of substantial justified-envy blocking pairs.
4. **Pure-Rust throughput on real public data:** The full 20,000-doctor × 1,000-facility national CMS match + 500-couple Roth–Peranson solver + 200-market parallel Monte Carlo study completes in **`366.49 ms`** end-to-end with zero external dependencies.

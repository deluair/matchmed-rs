# Data Provenance — `matchmed-rs`

This document records the exact empirical public datasets verified in `$REAL_DATA_DIR` (`/Volumes/T7/rust-econ-fleet/real_data/`) and how `matchmed-core` consumes them for NRMP-scale hospital quota parameterization and healthcare matching benchmarks. All row counts, column headers, and summary distributions below were directly verified from the files on disk on 2026-12-28.

## 1. CMS Provider Utilization & Capacity Distribution (`cms_hrrp_real.csv`)

- **Local Path:** `$REAL_DATA_DIR/cms_hrrp_real.csv` (2,080,213 bytes)
- **Agency / Source:** Centers for Medicare & Medicaid Services (CMS), FY 2024 Post-Acute Care and Hospice Utilization & Payment Public Use File (SNF provider-level slice).
- **Verified Row Count:** 13,837 data rows (13,838 lines including header):
  - `PROVIDER`: 13,784 facility records across 52 U.S. states/territories
  - `STATE`: 52 state aggregates
  - `NATION`: 1 national aggregate
- **Columns:** `data_year`, `year_type`, `smry_ctgry`, `srvc_ctgry`, `prvdr_id`, `prvdr_name`, `prvdr_city`, `state`, `prvdr_zip`, `bene_dstnct_cnt`, `tot_epsd_stay_cnt`, `tot_srvc_days`, `tot_chrg_amt`, `tot_alowd_amt`, `tot_mdcr_pymt_amt`, `tot_mdcr_stdzd_pymt_amt`, `bene_dual_pct`, `bene_rrl_pct`, `bene_avg_age`, `bene_avg_risk_scre`.
- **Verified Empirical Volume Distribution (`tot_epsd_stay_cnt` across 13,784 `PROVIDER` rows):**
  - Min: `11.0`
  - Median: `80.0`
  - 95th percentile: `338.0`
  - Max: `1,631.0`
- **Role in `matchmed-rs`:** Provides the empirical right-skewed facility capacity distribution (`tot_epsd_stay_cnt`), regional grouping (`state`), and patient acuity/quality proxy (`bene_avg_risk_scre`) used to calibrate realistic hospital residency quotas ($M = 1{,}000$ hospitals apportioned via Hamilton's largest-remainder method to exact total residency slots $Q$, matching NRMP-scale capacity dispersion).

## 2. CMS Transparency in Coverage & NPPES Rate Slice (`cms_nppes_real.csv`)

- **Local Path:** `$REAL_DATA_DIR/cms_nppes_real.csv` (5,056,280 bytes)
- **Agency / Source:** CMS Transparency in Coverage (TiC) Machine-Readable Files (MRF) extracted from `nppes_consolidation_tic`, vintage `2026-12-01`.
- **Verified Row Count:** 15,000 data rows (15,001 lines including header):
  - Payers: `UnitedHealthcare` (13,197 rows), `Blue Cross Blue Shield of Michigan` (1,803 rows)
  - Billing classes: `professional` (11,074 rows), `institutional` (3,926 rows)
  - Top CPT codes: `72148` (1,807), `70553` (1,806), `74177` (1,746), `77067` (1,635), `93306` (870)
- **Columns:** `payer`, `network_plan`, `mrf_vintage_date`, `billing_code_type`, `billing_code`, `mrf_name`, `billing_class`, `negotiated_type`, `negotiated_rate`, `has_modifier`, `modifiers`, `service_codes`, `n_provider_refs`, `mrf_url`.
- **Verified Distribution Notes:**
  - `negotiated_rate`: Min `$0.04`, Median `$591.35`, 95th percentile `$14,911.76`, Max `$74,845.31`.
  - `n_provider_refs`: Constant `1` across all 15,000 rows in this slice (so hospital slot capacity dispersion is drawn from `cms_hrrp_real.csv` above rather than `n_provider_refs`, while `cms_nppes_real.csv` supplies empirical institutional/professional negotiated reimbursement dispersion for payoff calibration).

## 3. Repository Storage Policy

- Large raw CSV files (`> 2 MB`) remain outside git in `$REAL_DATA_DIR` or gitignored under `benchmarks/data/*.csv`.
- Any compact benchmark fixture committed to git must stay well below 500 KB and document its exact deterministic extraction command in this file.

# Adversarial Numerical, Econometric & Fairness Audit Report — `matchmed-rs`

**Audit Date:** 2026-12-29  
**Scope:** Complete line-by-line review of `docs/MATH_SPEC.md`, `docs/DATA_PROVENANCE.md`, `crates/matchmed-core/Cargo.toml`, `crates/matchmed-core/src/*.rs`, `crates/matchmed-cli/Cargo.toml`, `crates/matchmed-cli/src/main.rs`, `benchmarks/generate_data.py`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, and `benchmarks/compare_parity.py`.

---

## 1. Zero-Dependency, Safety & Local-CI Audit

| Gate | Scope Checked | Result |
|---|---|---|
| Pure base Rust (`matchmed-core`) | `crates/matchmed-core/Cargo.toml` | **PASS** — `[dependencies]` empty (0 external crates); `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`. |
| Pure base Rust (`matchmed-cli`) | `crates/matchmed-cli/Cargo.toml` | **PASS** — depends solely on `matchmed-core`; `#![forbid(unsafe_code)]`. |
| Zero `unwrap`/`expect`/`panic`/`unsafe` | `crates/matchmed-core/src/`, `crates/matchmed-cli/src/` | **PASS** — 0 matches across all source files; all fallible paths return `Result<T, MatchmedError>`. |
| Local-only CI | `.github/workflows/`, `scripts/verify.sh` | **PASS** — 0 `.github/workflows/` files; `scripts/verify.sh` passes fmt, `clippy --all-targets -- -D warnings`, and release test suite. |
| Real empirical data provenance | `$REAL_DATA_DIR/cms_hrrp_real.csv`, `cms_nppes_real.csv` | **FIXED & PASS** — corrected median `negotiated_rate` in `docs/DATA_PROVENANCE.md` from `$591.37` to verified primary-source `$591.35` (all other HRRP/NPPES counts and quantiles verified exact). |

---

## 2. Defects Discovered and Fixed

### 2.1 Numerical Stability & Silent-`NaN` Elimination

1. **JSON 10-decimal truncation (`crates/matchmed-core/src/io.rs` — `format_f64_json`)**
   - *Defect:* Formatting all `f64` values with `{val:.10}` discarded 6–7 digits of IEEE-754 precision, caused `4.38e-11` cross-engine drift on `parity.csv`/`scale.csv`, and silently rounded any small $p$-value ($< 5 \times 10^{-11}$) to `0.0000000000`.
   - *Fix:* Emitted lossless 53-bit shortest-roundtrip representation for normal magnitudes (`[1e-4, 1e15)`), `{val:.16e}` outside that range, `"0"` for `-0.0`, and `"null"` for non-finite values. Reduced Rust vs. Python/Stata `max_abs_diff` from `4.38e-11` to **`0.0`**.

2. **False convergence on `NaN` in BFGS, Newton-Raphson & Jacobi (`crates/matchmed-core/src/linalg.rs`)**
   - *Defect:* `bfgs_minimize` and `newton_raphson_system` computed $\|\nabla f\|_\infty$ and $\|F(x)\|_\infty$ via `.fold(0.0_f64, f64::max)`. Under IEEE-754 `maxNum`, `0.0_f64.max(f64::NAN) == 0.0`, causing `NaN` gradients/residuals to satisfy `<= tol` and return `Ok(...)` immediately. `jacobi_eigen_symmetric` had the analogous bug (`NaN > max_off` is `false`, so `max_off == 0.0 <= tol` returned `Ok` in 1 sweep).
   - *Fix:* Added `check_finite_inf_norm` rejecting non-finite states/gradients/residuals; validated matrix finiteness up front in `jacobi_eigen_symmetric`, `QrFactorization::decompose`, `cholesky_decompose`, `simplex_maximize` (`c`, `a`), `solve_linear_system_in_place` (`b`), `LuFactorization::solve_into` (`b`), `cholesky_solve` (`b`), and all 7 RK45 stages in `dormand_prince_rk45`. Replaced `(1.0 + tau * tau).sqrt()` in `jacobi_eigen_symmetric` with `tau.hypot(1.0)` to prevent overflow at tiny off-diagonal entries, added steepest-descent reset fallback in `bfgs_minimize`, and removed silent `100x` tolerance relaxation on line-search stall.

3. **OLS Conditioning, No-Intercept $R^2/\bar{R}^2$, Intercept Detection & $F$-Test Tail Cancellation (`crates/matchmed-core/src/linalg.rs` — `ols_fit_with_inv`)**
   - *Defect:* (a) Normal equations $(X^\top X)\hat{\beta} = X^\top y$ squared the design condition number ($\kappa(X)^2$); (b) intercept detection only checked column 0; (c) no-intercept regressions used centered $R^2$ / $\bar{R}^2$ while computing an uncentered $F$-statistic; (d) `1.0 - f_cdf(...)` catastrophically cancelled to `0.0` for $p < 10^{-16}$.
   - *Fix:* Replaced normal equations with column-major in-place thin Householder QR ($O(np^2)$ time, $O(np)$ memory, never materializing $n \times n$ $Q$) with max-abs norm scaling, scale-invariant rank check $|R_{jj}| \le 10^{-12}\|X_{:,j}\|_2$, exact symmetric $(X^\top X)^{-1} = R^{-1}R^{-\top}$, guaranteed non-negative leverage $h_{ii} = \|R^{-\top}x_i\|_2^2$, intercept detection in any column, exact uncentered $R^2 = 1 - \mathrm{RSS}/\sum y_i^2$ and $\bar{R}^2 = 1 - \frac{n}{n-p}(1 - R^2)$ when no constant is present (matching Stata `regress, noconstant` and R `lm(y ~ 0 + X)`), and direct upper-tail $F$ $p$-value $I_{\mathrm{df}_2 / (\mathrm{df}_1 F + \mathrm{df}_2)}(\mathrm{df}_2/2, \mathrm{df}_1/2)$.

4. **Scale-Invariant Householder QR, Cholesky Symmetry & Special-Function Guards (`crates/matchmed-core/src/linalg.rs`, `rng.rs`)**
   - *Defect:* `QrFactorization::decompose` could overflow/underflow `sum_sq_unrolled4(v)` at extreme exponents; `cholesky_decompose` skipped symmetry checks and used an unscaled `1e-15` pivot floor; `betacf`/`gamma_series_p`/`gamma_cf_q` capped iterations at 500; `ln_gamma` returned `NaN` for negative non-integers; `rng.rs::student_t` could divide by zero if `gamma(df/2, 2)` underflowed at tiny `df`.
   - *Fix:* Added max-abs reflector scaling in `QrFactorization`, symmetry verification + relative diagonal threshold in `cholesky_decompose`, increased series/CF cap to `2,000`, stabilized `ln_gamma` reflection via `.sin().abs()`, and added log-space fallback in `student_t`.

### 2.2 Econometric, Game-Theoretic & Algorithmic Correctness

5. **Strategic Truncation Conditional Sampling (`crates/matchmed-core/src/simulate.rs`)**
   - *Defect:* `TruncationSide::DoctorUnderHpda` sampled unmatched doctors alongside matched doctors (diluting both gain probability and conditional unmatch risk $\mathbb{P}(\mu_H^{(\tau)}(d) = \varnothing \mid \mu_H(d) \neq \varnothing)$), and `truncation_mean_rank_gain` divided matched rank improvements by total trials including newly unmatched outcomes.
   - *Fix:* Restricted `DoctorUnderHpda` sampling to matched doctors (`self.hpda_match[d].is_some()`, matching `HospitalUnderDpda` and `docs/MATH_SPEC.md` Section 6.3) and divided `truncation_mean_rank_gain` by matched-after trial count (`rank_gain_count`).

6. **Bootstrap Core-Count Invariance & Relative Permutation Tie Tolerance (`crates/matchmed-core/src/simulate.rs`)**
   - *Defect:* `bootstrap_mean_ci` used sequential seeding on 1-core hosts vs. block seeding on multi-core hosts for `num_resamples >= 4,096`; `paired_difference_test` and `two_sample_permutation_test` subtracted an absolute `1e-12` tie slack that collapsed $p$-values to `1.0` for differences $< 10^{-12}$.
   - *Fix:* Unified deterministic per-block substream seeding across 1-core and multi-core paths and switched permutation tie slack to relative `obs * (1.0 - 1e-12)`.

7. **Shapley-Scarf IR Verification & Roth-Peranson Termination Guard (`verify.rs`, `couples.rs`)**
   - *Defect:* `verify_ttc_pareto_efficiency` did not reject an allocation in `allow_self_endowment = true` mode assigning agent $i$ an item ranked strictly below own endowment $i$; `roth_peranson_match` Step 2b did not increment `chain_steps` during vacancy rechecks.
   - *Fix:* Enforced $\mu(i) \succeq_i i$ in `verify_ttc_pareto_efficiency` when `allow_self_endowment == true`, and incremented `chain_steps` on each Step 2b recheck in `couples.rs`.

8. **Explicit CSV Duplicate-Agent Guard & Spec Citations (`main.rs`, `docs/MATH_SPEC.md`)**
   - *Defect:* `load_csv_market` silently overwrote duplicate `agent_id` rows on the same side; `docs/MATH_SPEC.md` omitted Baïou & Balinski (2000) for many-to-one stability polytope integrality and wrote $\lceil \lambda |L_d| \rceil$ instead of the implemented floor rule.
   - *Fix:* Added duplicate-row `ParseError` guard in `main.rs` and aligned `docs/MATH_SPEC.md` Section 1.5, Section 6.3, Section 6.4, and References.

---

## 3. Benchmark Fairness & Cross-Engine Parity Verification

### 3.1 Fairness Fixes Applied
- **`benchmarks/bench_python.py`**: Fixed hardcoded `runs=1` on `parity.csv` to `runs=args.runs` so Rust and Python execute the exact same 1 cold + 3 warm runs on both `parity.csv` and `scale.csv`; added exact over-capacity $\mathrm{Ch}_h$ fallback to `verify_stability_python` matching Rust and Stata.
- **`crates/matchmed-cli/src/main.rs`**: Added `dpda_proposals`, `hpda_matched_doctors`, `hpda_proposals`, and `ttc_rounds` to explicit-market `estimate`/`bench` JSON outputs so every scale metric is verified identically across engines.
- **`benchmarks/compare_parity.py`**: Tightened float parity tolerance from `1e-9` to `1e-12`, added `scale.csv` proposal/round/matched checks, and added automated cross-oracle verification against `benchmarks/stata_results.json` (and `benchmarks/r_results.json` when present).
- **Workload equivalence note:** All engines solve the exact same explicit markets (`benchmarks/data/parity.csv`: $N = 500, M = 50, Q = 500$; `benchmarks/data/scale.csv`: $N = 20{,}000, M = 1{,}000, Q = 20{,}000$) using identical algorithms (DPDA, HPDA, $O(N \cdot M)$ stability verification, Rural Hospitals check, $O(N + M + \sum |L|)$ single-pass stack School-Choice TTC, seat-trade digraph 3-color DFS Pareto efficiency check, and TTC justified-envy count). Rust performs strictly *more* work per timed run (CSV duplicate-preference validation, full TTC cycle recording/sorting, rank sorting for median/p95 in `MatchingSummary`, and full `Vec<BlockingPair>` witness allocation), ensuring zero unfair shortcuts in Rust's favor.

### 3.2 Final Live Verification Results

- **`bash scripts/verify.sh`**: **PASS** — 53/53 tests pass in `--release` (8 CLI + 11 core verification + 34 integration & Reviewer 2 adversarial regression tests), `cargo fmt --check` clean, `cargo clippy --workspace --all-targets -- -D warnings` clean.
- **`benchmarks/compare_parity.py` (Rust vs. Python/NumPy vs. StataNow 19.5 SE)**: **PASS** — **99 / 99 checks passed, 0 failed, `max_abs_diff = 0.0`** (tolerance `1e-12`):
  - `parity.csv` ($500 \times 50$, $Q = 500$): exact bit-for-bit match on all 3 500-element assignment vectors (`dpda_doctor_match`, `hpda_doctor_match`, `ttc_doctor_match`), `dpda_proposals = 1,275`, `hpda_proposals = 3,637`, `dpda_blocking_pairs = 0`, `hpda_blocking_pairs = 0`, `core_fraction = 0.322`, `ttc_rounds = 89`, `ttc_justified_envy_pairs = 317`, `ttc_pareto_efficient = true`, `rural_hospitals_invariant_holds = true`.
  - `scale.csv` ($20{,}000 \times 1{,}000$, $Q = 20{,}000$): `dpda_matched_doctors = 19,993`, `dpda_proposals = 56,718`, `hpda_proposals = 152,512`, `dpda_blocking_pairs = 0`, `hpda_blocking_pairs = 0`, `dpda_doctor_mean_rank = 2.8298904616615816`, `hpda_doctor_mean_rank = 2.8383434201970688`, `core_fraction = 0.0035`, `ttc_doctor_mean_rank = 1.8210228707022769`, `ttc_rounds = 865`, `ttc_justified_envy_pairs = 19,071`, `ttc_pareto_efficient = true`.
  - Canonical 6-agent kidney TTC fixture: `total_matched = 6`, `rounds = 3`, `mean_rank = 1.3333333333333333`; Rothblum LP exact DPDA/HPDA parity = `true`; Roth (1984) cycle detected = `true`.
  - **Measured Median Runtimes (`scale.csv`, 20,000 doctors $\times$ 1,000 hospitals):**
    - Rust (`matchmed-cli --release`): **27.84 ms** (cold `37.57 ms`, peak RSS `185.2 MiB`)
    - Python/NumPy (`bench_python.py`): **200.14 ms** (cold `227.44 ms`, peak RSS `219.4 MiB`) — **7.19x** Rust speedup
    - StataNow 19.5 SE (`stata_results.json`): **505.00 ms** — **18.14x** Rust speedup
    - R (`bench_r.R`): static code & logic verified; `Rscript` not installed on this local host (**NOT RUN** live).

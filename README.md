# `matchmed-rs`

**Two-Sided Market Matching: Deferred Acceptance, Roth–Peranson Couples Residency Match & Top Trading Cycles in Pure Base Rust**

Pure Rust `std` implementation of Gale–Shapley (1962) Deferred Acceptance, Roth & Peranson (1999) NRMP Couples Matching with unstable-chain resolution, Shapley–Scarf (1974) / Abdulkadiroğlu & Sönmez (2003) Top Trading Cycles, exact $O(N \cdot M)$ blocking-pair verification, and parallel Monte Carlo market-thickness and strategic-truncation simulation.

- **Zero external dependencies:** `crates/matchmed-core/Cargo.toml` has an empty `[dependencies]` table (`std` only); `crates/matchmed-cli` depends solely on `matchmed-core` (no `clap`, `serde`, `rand`, or `rayon`).
- **Safety & error handling:** `#![forbid(unsafe_code)]`, zero `.unwrap()` or `.expect()` calls in library or CLI source; all fallible operations return `Result<T, MatchmedError>`.
- **Local-only CI:** zero `.github/workflows/` files; all gates run locally via [`scripts/verify.sh`](scripts/verify.sh).
- **License:** [MIT](LICENSE) · **Domain:** Health Economics & Market Design · **Version:** `0.1.0`

---

## 1. Overview

Empirical market design at national residency scale creates a sharp computational bottleneck. Evaluating a single 20,000-doctor, 1,000-hospital match requires parsing ~800,000 preference edges, maintaining binary max-heaps or flat inverted indices over arbitrary hospital quotas, verifying exact stability against every mutually acceptable pair (and every couple coalition), and comparing Pareto-efficient priority trading against stable outcomes. Quantifying core collapse ($\mu_D$ vs. $\mu_H$), strategic truncation incentives, or thickness meta-regressions multiplies that work by 500–2,000 Monte Carlo draws.

`matchmed-rs` solves this bottleneck in a single zero-dependency Rust workspace (`matchmed-core` + `matchmed-cli`):

- **Zero dependency rot for replication archives:** no transitive crate graph to break across decade-long journal replication horizons. Every solver, parser, PRNG, linear-algebra routine (thin Householder QR, simplex LP, Cholesky, exact incomplete beta/gamma tails), and JSON emitter is implemented directly on Rust `std`.
- **Cross-architecture IEEE-754 determinism:** verified bit-for-bit identical matching assignments and exact `0.0` float deviation across ARM64 macOS (`ms5`, `m5`, `m4`, `mm4`) and x86_64 Linux (`b1`).
- **Native multi-core parallelism without interpreter overhead:** `std::thread::scope` executes Monte Carlo replications in parallel using per-replication `Xoshiro256PlusPlus` substreams seeded from `(base_seed, b)` and canonical index-order reduction, guaranteeing bit-for-bit thread-count invariance.

---

## 2. Live Measured Benchmarks

All timings and estimates below are taken directly from [`benchmarks/results.json`](benchmarks/results.json), measured live on **`2026-12-29T05:19:30Z`**.

**Workload (`benchmarks/data/scale.csv`):** 20,000 doctors, 1,000 hospitals, 20,000 total residency slots apportioned via Hamilton's largest-remainder method from CMS FY 2024 provider episode stays (`tot_epsd_stay_cnt` in `cms_hrrp_real.csv`; see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)), 21,000 CSV rows, 400,000 doctor edges, and 400,000 hospital edges. Each timed run executes the full end-to-end pipeline: CSV parse → DPDA → HPDA → exact $O(N \cdot M)$ stability verification → Rural Hospitals check → School-Choice TTC → Pareto-efficiency seat-trade DFS → TTC justified-envy count. All engines run 1 cold pass followed by 3 warm passes (reporting the median warm pass).

### Table 1 — Same-Host Paired Speedups & Cross-Architecture Timings (`scale.csv`)

| Host (OS / Arch / Cores) | Engine | Cold (ms) | Median Warm (ms) | Min–Max Warm (ms) | Rust Speedup (Same Host) | `max_abs_diff` vs. Rust `ms5` |
|---|---|---:|---:|---:|---:|---:|
| `ms5` (Apple M5 Max, 18 cores, macOS) | **Rust `matchmed-cli --release`** | 64.53 | **26.35** | 26.30–26.81 | 1.00× | 0.0 (reference) |
| `ms5` (Apple M5 Max, 18 cores, macOS) | Python 3.12.14 / NumPy 2.6.0 | 199.70 | 205.02 | 192.39–205.58 | **7.78×** | 0.0 |
| `m5` (Apple M5, 10 cores, macOS) | **Rust `matchmed-cli --release`** | 64.64 | **28.53** | 27.81–29.68 | 1.00× | 0.0 |
| `m5` (Apple M5, 10 cores, macOS) | R 4.6.2 (vectorized CSR base R) | — | 246.00 | 246.00–275.00 | **8.62×** | $1.279 \times 10^{-13}$ |
| `mm4` (Apple M4 Mac Mini, 10 cores, macOS) | **Rust `matchmed-cli --release`** | 66.59 | **35.57** | 35.50–35.78 | 1.00× | 0.0 |
| `mm4` (Apple M4 Mac Mini, 10 cores, macOS) | StataNow 19.5 SE (compiled Mata) | — | 503.00 | 495.00–532.00 | **14.14×** (10.63× compute-only) | 0.0 |
| `m4` (Apple M4, 10 cores, macOS) | **Rust `matchmed-cli --release`** | 43.53 | **34.02** | 34.02–34.31 | 1.00× | 0.0 |
| `m4` (Apple M4, 10 cores, macOS) | Python 3.12.13 / NumPy 2.6.0 | 239.15 | 226.12 | 221.18–227.70 | **6.65×** | 0.0 |
| `b1` (Ryzen 7 6800H, 16 threads, Ubuntu 24.04 x86_64) | **Rust `matchmed-cli --release`** | 181.01 | **204.00** | 198.33–210.67 | — (parity only) | 0.0 |

*Notes:*
- Speedups are strictly paired on the exact same physical host. No Python/R/Stata oracle was executed on `b1`; `b1` serves as the ARM64 vs. x86_64 cross-architecture parity check (`0.0` deviation on every scalar and exact match on every integer).
- StataNow 19.5 SE reports `503.00 ms` median end-to-end and `378.00 ms` median compute-only (excluding `import delimited`); Rust is **14.14×** faster end-to-end and **10.63×** faster than compute-only.
- Peak RSS measured for Python/NumPy: `219.48 MiB` on `ms5` and `219.11 MiB` on `m4`.
- On the small `parity.csv` instance (500 doctors $\times$ 50 hospitals), Python/NumPy on `ms5` already finishes in `3.95 ms` median warm (`4.27 ms` cold), R 4.6.2 on `m5` finishes in `102.00 ms`, and StataNow 19.5 SE on `mm4` finishes in `215.00 ms` (`9.00 ms` compute-only, `206.00 ms` `import delimited`).
- Exact full-precision warm medians in `benchmarks/results.json`: `rust_ms5 = 26.35275`, `python_ms5 = 205.02170897088945`, `rust_m5 = 28.533333000000002`, `r_m5 = 246.0000000000001`, `rust_mm4 = 35.572582999999995`, `stata_mm4 = 503.0` (`378.0` compute-only), `rust_m4 = 34.019542`, `python_m4 = 226.12095798831433`, `rust_b1 = 203.999879`.

### Table 2 — Stage Breakdown on `scale.csv` (Oracle Reference Runs)

| Stage | Python/NumPy `ms5` (last run, ms) | R 4.6.2 `m5` (last run, ms) | StataNow 19.5 SE `mm4` (per-stage median, ms) |
|---|---:|---:|---:|
| File import (`import delimited`) | — | — | 51.00 |
| Parse & rank matrix construction | 96.97 | 98.00 | 157.00 |
| DPDA (doctor-proposing DA) | 25.37 | 26.00 | 55.00 |
| HPDA (hospital-proposing DA) | 31.47 | 41.00 | 56.00 |
| DA stability verification | 15.91 | 17.00 | 38.00 |
| School-Choice TTC | 22.74 | 54.00 | 39.00 |
| TTC Pareto-efficiency DFS | 7.97 | 8.00 | 16.00 |
| TTC justified-envy check | 4.59 | 2.00 | 14.00 |
| **Algorithmic compute (excl. import & parse)** | **108.06** | **148.00** | **218.00** (per-stage medians) |
| **Compute-only (incl. parse, excl. `import delimited`)** | 205.02 | 246.00 | **378.00** |
| **End-to-end total (median warm)** | **205.02** | **246.00** | **503.00** |

Rust's entire end-to-end runtime (`26.35 ms` on `ms5`, `28.53 ms` on `m5`, `35.57 ms` on `mm4`)—including file I/O, CSV validation, duplicate-preference rejection, dense rank indexing, all solvers, and full verification—is **4.1×–6.1× faster than the algorithmic compute stages alone** of Python (`108.06 ms`), R (`148.00 ms`), and StataNow (`218.00 ms` sum of per-stage medians; `378.00 ms` measured compute-only including `parse_ms`).

### Table 3 — Verified Market-Design Estimates (`benchmarks/results.json`)

Every engine reproduces the identical market-design outputs below (within $1.279 \times 10^{-13}$ for R 4.6.2 and `0.0` for all other engines):

| Metric | `parity.csv` (500 × 50) | `scale.csv` (20,000 × 1,000) |
|---|---:|---:|
| `num_doctors` / `num_hospitals` / `total_capacity` | 500 / 50 / 500 | 20,000 / 1,000 / 20,000 |
| `dpda_matched_doctors` / `hpda_matched_doctors` | 500 / 500 | 19,993 / 19,993 |
| `dpda_doctor_mean_rank` (1-indexed) | 2.55 | 2.8298904616615816 |
| `dpda_hospital_mean_rank` (1-indexed) | 58.844 | 86.61831641074376 |
| `dpda_proposals` | 1,275 | 56,718 |
| `hpda_doctor_mean_rank` (1-indexed) | 3.68 | 2.8383434201970688 |
| `hpda_hospital_mean_rank` (1-indexed) | 40.52 | 86.31506027109488 |
| `hpda_proposals` | 3,637 | 152,512 |
| `core_fraction` ($\mathbb{P}[\mu_D(d) \neq \mu_H(d)]$) | 0.322 | 0.0035 |
| `rural_hospitals_invariant_holds` | `true` | `true` |
| `dpda_blocking_pairs` / `hpda_blocking_pairs` | 0 / 0 | 0 / 0 |
| `ttc_doctor_mean_rank` (1-indexed) | 1.6485943775100402 | 1.8210228707022769 |
| `ttc_rounds` | 89 | 865 |
| `ttc_pareto_efficient` | `true` | `true` |
| `ttc_justified_envy_pairs` | 317 | 19,071 |

These outputs illustrate two canonical market-design predictions directly on the benchmark markets: core multiplicity collapses from `32.2%` of doctors at $N = 500$ to `0.35%` at $N = 20{,}000$, and School-Choice TTC substantially improves average doctor rank (`2.83` → `1.82` at scale) at the cost of `19,071` justified-envy blocking pairs.

---

## 3. Mathematical Formulation & Implemented Estimators

Complete derivations, proofs, and edge-case specifications are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 3.1 Many-to-One Matching Market & Stability Polytope

A finite many-to-one market is $\mathcal{M} = (D, H, \succ_D, \succ_H, q)$, with doctors $D = \{0,\dots,N-1\}$, hospitals $H = \{0,\dots,M-1\}$, quotas $q \in \mathbb{Z}_{\ge 0}^M$ ($Q = \sum_h q_h$), and strict rank functions $R_d(h), R_h(d) \in \mathbb{Z}_{\ge 0} \cup \{\infty\}$ (lower rank is strictly preferred; $\infty$ denotes unacceptable, encoded as `UNACCEPTABLE = u32::MAX`). Hospitals hold responsive preferences with unique choice operator:

$$\mathrm{Ch}_h(X) = \underset{\substack{S \subseteq X,\; |S| \le q_h \\ \forall d \in S:\, R_h(d) < \infty}}{\arg\min} \sum_{d \in S} 2^{R_h(d)}.$$

A feasible, individually rational matching $\mu$ is **stable** ($\mu \in \mathcal{S}(\mathcal{M})$) if and only if no pair $(d, h) \in D \times H$ satisfies:

$$R_d(h) < R_d(\mu(d)) \;\land\; q_h > 0 \;\land\; R_h(d) < \infty \;\land\; \Big(|\mu(h)| < q_h \;\lor\; R_h(d) < \max_{d' \in \mu(h)} R_h(d')\Big).$$

By Rothblum (1992) and Baïou & Balinski (2000), extreme points of the stability polytope $\mathcal{P}_{\mathrm{stab}}(\mathcal{M})$ are integral and correspond bijectively to stable matchings:

$$\sum_{h \in L_d} x_{d,h} \le 1, \qquad \sum_{d \in L_h} x_{d,h} \le q_h, \qquad q_h \sum_{h' : R_d(h') \le R_d(h)} x_{d,h'} + \sum_{d' : R_h(d') < R_h(d)} x_{d',h} \ge q_h \quad \forall (d, h) \in E_{\mathrm{acc}},\; q_h > 0.$$

`solve_rothblum_lp` implements this LP explicitly (zero-dependency two-phase simplex) to cross-check DPDA and HPDA on unit-cloned markets.

### 3.2 Gale–Shapley (1962, AMM) Deferred Acceptance

- **Doctor-Proposing DA (`doctor_proposing_da`):** maintains a binary max-heap per hospital keyed by worst held rank $R_h(d)$ so proposals run in $O(\sum_d |L_d| \log(\max_h q_h + 1))$ time. Returns the unique **doctor-optimal** stable matching $\mu_D$ (dominant-strategy truthful for doctors; Dubins & Freedman, 1981; Roth, 1982).
- **Hospital-Proposing DA (`hospital_proposing_da`):** requires no heap on the unit-capacity doctor side and runs in $O(\sum_h |L_h|)$ worst-case time. Returns the unique **hospital-optimal** (doctor-pessimal) stable matching $\mu_H$.
- **Core Lattice & Rural Hospitals Theorem (`compute_stable_core_bounds`):** computes both lattice extrema ($\mu_D \succeq_D \mu \succeq_D \mu_H$), measures doctor core multiplicity $\mathrm{CoreFrac}_D = \frac{1}{N}\sum_d \mathbb{I}[\mu_D(d) \neq \mu_H(d)]$, and verifies Roth's (1986) Rural Hospitals Theorem (identical hospital fill counts, identical unmatched doctor set, and identical doctor sets at under-filled hospitals).

### 3.3 Roth & Peranson (1999, AER) Couples Matching Algorithm

Applicants partition into single doctors $S$ and couples $C = \{(d_c^{(1)}, d_c^{(2)})\}_{c=0}^{K-1}$ holding strict preferences over ordered position pairs $(h_1, h_2) \in ((H \cup \{\varnothing\}) \times (H \cup \{\varnothing\})) \setminus \{(\varnothing, \varnothing)\}$. Using the post-departure cohort $\tilde{\mu}_c(h) = \mu(h) \setminus \{d_1, d_2\}$, a couple $c$ and pair $(h_1, h_2) \succ_c (\mu(d_1), \mu(d_2))$ block $\mu$ iff:
- **Case A ($h_1 \neq h_2$, both in $H$):** $d_1 \in \mathrm{Ch}_{h_1}(\tilde{\mu}_c(h_1) \cup \{d_1\}) \land d_2 \in \mathrm{Ch}_{h_2}(\tilde{\mu}_c(h_2) \cup \{d_2\})$.
- **Case B ($h_1 = h_2 = h \in H$):** $\{d_1, d_2\} \subseteq \mathrm{Ch}_h(\tilde{\mu}_c(h) \cup \{d_1, d_2\})$ (requires $q_h \ge 2$).
- **Case C (one partner unmatched):** the matched partner belongs to $\mathrm{Ch}_h(\tilde{\mu}_c(h) \cup \{d\})$.

`roth_peranson_match` runs Phase 1 base singles DPDA followed by Phase 2 sequential couple insertion, full couple withdrawal upon partner displacement, flat CSR inverted-index vacancy-chain resolution, incremental 64-bit Zobrist state-hash cycle detection, and deterministic order-permutation restarts. `verify_couples_stability` caches each hospital's **three worst-ranked matched doctors** to test Cases A, B, and C exactly in $O(1)$ per preference-list entry. Because stable matchings with couples may fail to exist (Roth, 1984), `RothPeransonStatus` explicitly distinguishes `Stable`, `ConvergedWithBlockingPairs(usize)`, and `CycleLimitReached`.

### 3.4 Top Trading Cycles (Shapley–Scarf 1974; Abdulkadiroğlu & Sönmez 2003, AER)

- **Paired Kidney Exchange / Housing (`shapley_scarf_ttc`):** exact $O(N + \sum_i |L_i|)$ pointer-graph cycle extraction. Supports both `allow_self_endowment = true` (Shapley–Scarf core allocation with individual-rationality floor $\mu(i) \succeq_i i$) and `allow_self_endowment = false` (incompatible living-donor kidney exchange).
- **Multi-Unit Priority School Choice (`school_choice_ttc`):** Abdulkadiroğlu & Sönmez (2003) bipartite pointer-graph TTC with incomplete-list dead-end pruning in amortized $O(N + M + \sum_d |L_d| + \sum_h |L_h|)$ time. Paired with `verify_school_choice_pareto_efficiency` (exact 3-color DFS acyclicity check on the seat-trade digraph) and `verify_stability` to report exact justified-envy counts.

### 3.5 Parallel Monte Carlo Thickness & Strategic-Truncation Simulator

`run_monte_carlo` calibrates hospital quotas via Hamilton's largest-remainder apportionment from empirical facility counts (`cms_hrrp_real.csv`), draws correlated vertical–horizontal random utilities ($U_{d,h} = \alpha_D \theta_h + \sqrt{1 - \alpha_D^2}\,\varepsilon_{d,h}$), and partitions replications across OS threads with `std::thread::scope`:

- **Thread-count-invariant RNG:** replication $b$ initializes `Xoshiro256PlusPlus` via `SplitMix64(base_seed ^ b.wrapping_mul(0x9E3779B97F4A7C15))` and merges results in canonical index order.
- **Statistical precision:** Chan–Golub–LeVeque (1983) parallel Welford variance ($df = B - 1$), Kahan–Babuška–Neumaier compensated summation, exact Student-$t$ and Wilson score 95% confidence intervals, Hyndman–Fan Type 7 quantiles, and conditional strategic-truncation testing (evaluating matched doctors under HPDA and matched hospitals under DPDA).
- **Thickness meta-regression (`run_thickness_meta_regression`):** in-place thin Householder QR OLS ($O(Bp^2)$ time, conditioning $O(\kappa(X))$) with exact HC3 and CR1 cluster-robust standard errors and cancellation-free upper-tail $F$ $p$-values.

### Algorithmic Complexity Summary

| Algorithm | Worst-Case Time | Auxiliary Space | Exact Guarantee |
|---|---|---|---|
| Doctor-Proposing DA (`dpda`) | $O(\sum_d \|L_d\| \log(\max_h q_h + 1))$ | $O(N + M + Q + \text{rank index})$ | Unique $\mu_D$; 0 blocking pairs |
| Hospital-Proposing DA (`hpda`) | $O(\sum_h \|L_h\|) \le O(NM)$ | $O(N + M + \text{rank index})$ | Unique $\mu_H$; 0 blocking pairs |
| Roth–Peranson (1999) Couples | $O(\text{Phase 1} + T_{\text{chain}})$ (capped) | $O(N + M + K + \text{state hashes})$ | Cycle detection + exact stability audit |
| Shapley–Scarf / Kidney TTC | $O(N + \sum_i \|L_i\|)$ | $O(N)$ | Unique core (housing), Pareto efficient, strategy-proof |
| School-Choice TTC (A&S 2003) | $O(N + M + \sum_d \|L_d\| + \sum_h \|L_h\|)$ | $O(N + M)$ | Pareto efficient & strategy-proof for students |
| Single Stability Verifier | $O(\sum_d \|L_d\|) \le O(NM)$ | $O(M)$ | Complete enumeration of blocking pairs |
| Couples Stability Verifier | $O(\sum_s \|L_s\| + \sum_c \|L_c\|)$ | $O(M)$ (worst-3 ranks per $h$) | Complete enumeration of single & couple blocks |
| Parallel Monte Carlo ($B$ runs, $W$ threads) | $O((B / W) \cdot T_{\text{market}})$ | $O(W \cdot S_{\text{market}} + B)$ | Bit-for-bit thread-count invariance |

### References

- **Gale, D., & Shapley, L. S. (1962).** College Admissions and the Stability of Marriage. *The American Mathematical Monthly*, 69(1), 9–15.
- **Roth, A. E., & Peranson, E. (1999).** The Redesign of the Matching Market for American Physicians: Some Engineering Aspects of Economic Design. *American Economic Review*, 89(4), 748–780.
- **Abdulkadiroğlu, A., & Sönmez, T. (2003).** School Choice: A Mechanism Design Approach. *American Economic Review*, 93(3), 729–747.
- Abraham, D. J., Blum, A., & Sandholm, T. (2007). Clearing Algorithms for Barter Exchange Markets: Enabling Nationwide Kidney Exchanges. *ACM EC '07*, 295–304.
- Ashlagi, I., Kanoria, Y., & Leshno, J. D. (2017). Unbalanced Random Matching Markets: The Stark Effect of Competition. *Journal of Political Economy*, 125(1), 69–98.
- Baïou, M., & Balinski, M. (2000). The Stable Admissions Polytope. *Mathematical Programming*, 87(3), 427–439.
- Chan, T. F., Golub, G. H., & LeVeque, R. J. (1983). Algorithms for Computing the Sample Variance. *The American Statistician*, 37(3), 242–247.
- Dubins, L. E., & Freedman, D. A. (1981). Machiavelli and the Gale–Shapley Algorithm. *The American Mathematical Monthly*, 88(7), 485–494.
- Kojima, F., & Pathak, P. A. (2009). Incentives and Stability in Large Two-Sided Matching Markets. *American Economic Review*, 99(3), 608–627.
- Kojima, F., Pathak, P. A., & Roth, A. E. (2013). Matching with Couples: Stability and Incentives in Large Markets. *Quarterly Journal of Economics*, 128(4), 1585–1632.
- Roth, A. E. (1984). The Evolution of the Labor Market for Medical Interns and Residents. *Journal of Political Economy*, 92(6), 991–1016.
- Roth, A. E. (1986). On the Allocation of Residents to Rural Hospitals. *Econometrica*, 54(2), 425–427.
- Roth, A. E., Sönmez, T., & Ünver, M. U. (2004). Kidney Exchange. *Quarterly Journal of Economics*, 119(2), 457–488.
- Rothblum, U. G. (1992). Characterization of Stable Matchings as Extreme Points of a Polytope. *Mathematical Programming*, 54(1–3), 57–67.
- Shapley, L., & Scarf, H. (1974). On Cores and Indivisibility. *Journal of Mathematical Economics*, 1(1), 23–37.

---

## 4. Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

Produces `target/release/matchmed-cli` compiled with `opt-level = 3`, `lto = "fat"`, and `codegen-units = 1`, requiring only the Rust toolchain (`std`).

### CLI Commands

```bash
# Self-contained demo: DA core lattice, A&S TTC, Roth-Peranson couples, kidney TTC, 500-market MC
./target/release/matchmed-cli demo

# Explicit preference-list market estimation (side,agent_id,quota,prefs CSV)
./target/release/matchmed-cli estimate --input benchmarks/data/scale.csv --output out.json

# Empirical quota calibration mode (e.g., CMS FY 2024 cms_hrrp_real.csv) + Roth-Peranson + MC
./target/release/matchmed-cli estimate \
  --input /path/to/cms_hrrp_real.csv \
  --doctors 20000 --hospitals 1000 --couples 500 --mc-markets 500 --threads 8 \
  --output nrmp_estimate.json

# Full parity suite (DA, Rothblum LP cross-check, couples, Roth 1984 cycle, kidney TTC, OLS/HC3/CR1)
./target/release/matchmed-cli parity --input benchmarks/data/parity.csv --output parity.json

# Cold + warm end-to-end timing benchmark
./target/release/matchmed-cli bench --input benchmarks/data/scale.csv --runs 3 --output bench.json

# Parallel Monte Carlo market-thickness & strategic-truncation study
./target/release/matchmed-cli simulate --mc-markets 2000 --threads 8 --seed 42 --output mc.json
```

### Rust Library API Example

```rust
use matchmed_core::{
    compute_stable_core_bounds, roth_peranson_match, run_monte_carlo, school_choice_ttc,
    verify_school_choice_pareto_efficiency, verify_stability, CouplePrefPair, CoupleSpec,
    CouplesMarket, Market, MonteCarloConfig, Result, RothPeransonConfig,
};

fn main() -> Result<()> {
    // 1. Gale-Shapley DA Core Lattice + exact O(N*M) stability audit + School-Choice TTC
    let market = Market::new(
        vec![2, 1],                               // hospital quotas
        vec![vec![0, 1], vec![0, 1], vec![1, 0]], // doctor preferences
        vec![vec![0, 1, 2], vec![2, 0, 1]],       // hospital preferences
    )?;
    let core = compute_stable_core_bounds(&market)?;
    let stability = verify_stability(&market, &core.doctor_optimal.matching)?;
    assert_eq!(stability.total_blocking_count(), 0);
    assert!(core.rural_hospitals_invariant_holds);

    let ttc = school_choice_ttc(&market)?;
    assert!(verify_school_choice_pareto_efficiency(&market, &ttc.matching)?);

    // 2. Roth & Peranson (1999) Couples Matching
    let couples_market = CouplesMarket::new(
        3,
        vec![1, 1],
        vec![2],
        vec![vec![0, 1]],
        vec![CoupleSpec {
            id: 0,
            first_doctor: 0,
            second_doctor: 1,
            prefs: vec![
                CouplePrefPair { first: Some(0), second: Some(1) },
                CouplePrefPair { first: Some(1), second: Some(0) },
            ],
        }],
        vec![vec![0, 2, 1], vec![1, 2, 0]],
    )?;
    let rp = roth_peranson_match(&couples_market, &RothPeransonConfig::default())?;
    assert!(rp.stability_report.is_stable);

    // 3. Parallel Monte Carlo (thread-count invariant, deterministic substreams)
    let mc = run_monte_carlo(&MonteCarloConfig {
        num_markets: 500,
        num_threads: 0, // auto-detect available cores
        ..MonteCarloConfig::default()
    })?;
    println!("DPDA mean rank: {:.4} (SE {:.4})", mc.dpda_doctor_rank.mean, mc.dpda_doctor_rank.std_error);
    Ok(())
}
```

### Python, R & Stata Wrappers (Zero Extra Crates)

After compiling once with `cargo build --release`, researchers can call `matchmed-cli` directly from Python, R, or Stata with zero FFI/PyO3/Rcpp/SSC build dependencies. Every wrapper auto-discovers `matchmed-cli` via explicit path argument, `MATCHMED_CLI` / `CARGO_TARGET_DIR`, `target/release/matchmed-cli`, or `PATH`, and marshals CSV/JSON automatically.

| Language | Wrapper | Serialization / Parsing | Return Type |
|---|---|---|---|
| **Python** | [`wrappers/python/matchmed_py.py`](wrappers/python/matchmed_py.py) | stdlib `csv` + `json` + `numpy` | Dataclasses with `np.ndarray` (`int64` match vectors, `-1` = unmatched; `float64` OLS/timing arrays) |
| **R** | [`wrappers/r/matchmed.R`](wrappers/r/matchmed.R) | `data.table::fwrite` (base fallback) + `jsonlite`/base-R JSON | S3 `matchmed_result` list with tidy `$summary` & `$assignments` `data.frame`s (`NA_integer_` = unmatched) |
| **Stata** | [`wrappers/stata/matchmed.ado`](wrappers/stata/matchmed.ado) | `export delimited` + `shell` + pure-Mata JSON parser | Stores all scalars/macros in both `e()` and `r()`, plus optional `generate()` doctor-match variables |

**Python (`numpy` only; run doctests with `python3 wrappers/python/matchmed_py.py --doctest`):**

```python
from wrappers.python.matchmed_py import solve_market, estimate_csv, run_simulate

res = solve_market(
    doctor_prefs=[[0, 1, 2], [1, 2, 0], [2, 0, 1]],
    hospital_prefs=[[1, 2, 0], [2, 0, 1], [0, 1, 2]],
    hospital_quotas=[1, 1, 1],
)
print(res.dpda_doctor_match, res.hpda_doctor_match, res.core_fraction)
# [0 1 2] [2 0 1] 1.0  (np.int64 arrays; 0 blocking pairs)
```

**R (`data.table::fwrite`; self-check with `Rscript wrappers/r/matchmed.R`):**

```r
source("wrappers/r/matchmed.R")
res <- matchmed_estimate(
  doctor_prefs    = list(c(0L, 1L, 2L), c(1L, 2L, 0L), c(2L, 0L, 1L)),
  hospital_prefs  = list(c(1L, 2L, 0L), c(2L, 0L, 1L), c(0L, 1L, 2L)),
  hospital_quotas = c(1L, 1L, 1L)
)
res$summary       # 1-row tidy data.frame of DPDA/HPDA/TTC & stability metrics
res$assignments   # per-doctor tidy data.frame (dpda_hospital, hpda_hospital, ttc_hospital)
```

**Stata (zero SSC packages; pure built-in Stata + Mata):**

```stata
adopath ++ "wrappers/stata"

* Run on an explicit preference CSV or empirical hospital-quota CSV:
matchmed using "benchmarks/data/parity.csv"
display e(dpda_doctor_mean_rank) " | core = " r(core_fraction)

* Or run on an in-memory Stata dataset (side, agent_id, quota, prefs) and store assignments:
matchmed, generate(dpda_h hpda_h ttc_h) replace
```

---

## 5. Numerical Parity & Verification

### Cross-Engine Parity Summary (`benchmarks/results.json`)

| Oracle vs. Rust `ms5` | `parity.csv` Vectors (500 × 50) | `parity.csv` `max_abs_diff` | `scale.csv` `max_abs_diff` | Kidney TTC Fixture (6 agents) |
|---|---:|---:|---:|---|
| Rust (`m5`, `mm4`, `m4`, `b1` x86_64) | — (`scale.csv` exact) | 0.0 | **0.0** | `matched=6, rounds=3, mean_rank=1.3333333333333333` |
| Python 3.12 / NumPy 2.6.0 (`ms5`, `m4`) | 0 / 500 mismatches (DPDA, HPDA, TTC) | **0.0** | **0.0** | exact match |
| StataNow 19.5 SE (`mm4`, compiled Mata) | 0 / 500 mismatches (DPDA, HPDA, TTC) | **0.0** | **0.0** | exact match |
| R 4.6.2 (`m5`, vectorized CSR) | 0 / 500 mismatches (DPDA, HPDA, TTC) | $7.105 \times 10^{-15}$ | $1.279 \times 10^{-13}$ | exact match |

Additional exact internal checks recorded in `benchmarks/results.json` (`engines.rust_parity`):
- `rothblum_lp_dpda_exact_parity = true` and `rothblum_lp_hpda_exact_parity = true` (two-phase simplex LP matches DPDA/HPDA bit-for-bit).
- `roth_1984_cycle_detected = true` (canonical 3-doctor, 2-hospital non-existence counterexample).
- `kidney_ttc_pareto_efficient = true` (`total_matched = 6`, `rounds = 3`, `mean_rank = 1.3333333333333333`).
- Thickness meta-regression (`rust_parity`): `thickness_core_r_squared = 0.6295358385383931` with exact OLS, HC3, and CR1 cluster-robust standard errors.

### Running Local CI & Parity Checks

```bash
# Run all 4 local CI gates:
#   1. Zero .github/workflows/ files
#   2. Zero .unwrap() / .expect() calls in crate sources
#   3. cargo fmt --all -- --check
#   4. cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --release
bash scripts/verify.sh

# Regenerate live Rust vs. Python/NumPy (and StataNow/R when JSON artifacts exist) parity report
python3 benchmarks/compare_parity.py
```

The audit trail covering JSON roundtrip precision fixes, NaN-safe convergence checks, Householder QR OLS conditioning, strategic truncation sampling, and benchmark fairness verification is documented in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

### Repository Layout

| Path | Description |
|---|---|
| `crates/matchmed-core/` | Zero-dependency matching library (`da`, `couples`, `ttc`, `verify`, `simulate`, `linalg`, `rng`, `io`, `market`, `error`) |
| `crates/matchmed-cli/` | Zero-dependency CLI (`estimate`, `parity`, `bench`, `demo`, `simulate`, `da`, `couples`, `ttc`, `info`) |
| `wrappers/` | Zero-extra-crate foreign-language wrappers for Python (`python/matchmed_py.py`), R (`r/matchmed.R`), and Stata (`stata/matchmed.ado`) |
| `benchmarks/` | Live benchmark harness (`generate_data.py`, `bench_python.py`, `bench_r.R`, `bench_stata.do`, `compare_parity.py`) and measured JSON outputs (`results.json`) |
| `docs/MATH_SPEC.md` | Full mathematical derivations, complexity bounds, and references |
| `docs/DATA_PROVENANCE.md` | Exact empirical CMS FY 2024 HRRP and TiC/NPPES source documentation |
| `docs/AUDIT_REPORT.md` | Adversarial numerical, econometric, and benchmark-fairness audit report |
| `scripts/verify.sh` | Local-only CI verification script |

---

## 6. Honest Limitations & Engineering Notes

- **Where Rust wins most vs. where margins narrow:** The largest speedups occur on pointer-chasing proposal/heap/graph loops, strict CSV parsing with validation, and parallel Monte Carlo simulation (`std::thread::scope`). On tiny single-market runs such as `parity.csv` (500 doctors), Python/NumPy (`3.95 ms` on `ms5`) is already interactive, so absolute time savings matter mainly at NRMP scale or inside simulation loops.
- **Single-core vs. multi-core scaling:** Individual DA and TTC solves are inherently sequential and execute on a single core. Multi-core parallelism (`std::thread::scope`) applies to independent Monte Carlo replications (`run_monte_carlo`, `simulate`, and empirical-quota `estimate`), which remain bit-for-bit identical across thread counts.
- **Memory footprint & cross-architecture gap:** For $N \cdot M \le 50{,}000{,}000$ (`DENSE_MATRIX_CELL_LIMIT`), `RankTable` allocates dense `u32` rank matrices (`~160 MB` combined for $20{,}000 \times 1{,}000$) for $O(1)$ rank lookup, automatically switching to sorted CSR binary search above that threshold. Dense memory-bandwidth allocation and single-core IPC account for the measured gap between Apple Silicon hosts (`26.35–35.57 ms`) and the x86_64 Ryzen 7 6800H host `b1` (`204.00 ms`).
- **Benchmark fairness:** Each timed Rust run performs strictly *more* work than the Python, R, and StataNow oracle scripts—including duplicate-preference rejection during CSV loading, full TTC cycle recording/sorting, rank sorting for median/p95 summaries, and full `Vec<BlockingPair>` witness allocation.
- **Theoretical & domain boundaries:**
  - *Couples non-existence:* A stable matching need not exist when couples have complementary preferences (Roth, 1984); `roth_peranson_match` detects cycles via Zobrist hashing and bounded restarts rather than claiming guaranteed convergence.
  - *Kidney exchange cycle caps:* `shapley_scarf_ttc` solves unrestricted-length cycle trading in linear time. Clinical maximum-cardinality kidney exchange under a hard cycle-length cap $K_{\max} \ge 3$ is NP-hard (Abraham, Blum & Sandholm, 2007) and is outside the scope of unrestricted TTC.
  - *Hospital incentives:* Under responsive multi-seat quotas ($q_h \ge 2$), HPDA is not strategy-proof for hospitals; only DPDA is strategy-proof for individual doctors.
  - *Empirical data availability:* Large raw CSVs (`> 2 MB`, including `cms_hrrp_real.csv`, `cms_nppes_real.csv`, and `benchmarks/data/scale.csv`) are kept out of git; see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) for verified hashes and distributions.

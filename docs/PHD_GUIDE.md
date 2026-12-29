# PhD Econometrics & Market-Design Guide — `matchmed-rs`

A rigorous, self-contained reference for empirical economists, health economists, and market-design researchers using `matchmed-rs` (`matchmed-core` + `matchmed-cli`) in dissertation chapters, structural counterfactuals, and journal replication archives.

Every equation, struct field, function signature, sentinel value, and numerical result in this guide is verified directly against `crates/matchmed-core/src/`, `wrappers/`, [`docs/MATH_SPEC.md`](MATH_SPEC.md), [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md), and live output from [`examples/phd_replication.rs`](../examples/phd_replication.rs).

---

## 1. Overview & Research Use Cases

Empirical market design relies on solving exact combinatorial clearing algorithms inside statistical estimation and counterfactual loops. `matchmed-rs` provides a pure-`std` Rust engine (zero external crate dependencies, `#![forbid(unsafe_code)]`, zero `.unwrap()` / `.expect()`) covering five core empirical workflows:

1. **Medical residency & entry-level labor markets:** Gale–Shapley (1962) Doctor-Proposing DA (`doctor_proposing_da`) and Hospital-Proposing DA (`hospital_proposing_da`) with arbitrary hospital quotas, Tarski lattice bounds (`compute_stable_core_bounds`), and Roth's (1986) Rural Hospitals Theorem verification.
2. **NRMP couples residency match:** Roth & Peranson (1999) sequential insertion with full couple withdrawal, CSR vacancy-chain resolution, incremental Zobrist cycle detection, and order-permutation restarts (`roth_peranson_match`), audited by an exact worst-3-rank coalition verifier (`verify_couples_stability`).
3. **School choice & paired kidney exchange:** Abdulkadiroğlu & Sönmez (2003) multi-unit priority Top Trading Cycles (`school_choice_ttc`) with seat-trade digraph acyclicity checks (`verify_school_choice_pareto_efficiency`), plus Shapley–Scarf (1974) / Roth, Sönmez & Ünver (2004) kidney exchange TTC (`shapley_scarf_ttc`).
4. **Structural counterfactuals & parallel Monte Carlo:** Thread-count-invariant simulation (`run_monte_carlo`) over correlated vertical–horizontal random utilities, CMS FY 2024 provider-volume quota calibration (`load_cms_hrrp_quotas`, `hamilton_apportion`), and strategic preference-truncation audits (Roth & Rothblum, 1999; Kojima & Pathak, 2009).
5. **Econometric inference & zero-rot replication archives:** Built-in thin Householder QR OLS with classical, HC1, and HC3 SEs (`ols_fit`), CR1 cluster-robust SEs (`ols_fit_clustered`), exact Student-$t$ and Wilson score CIs (`WelfordStats`, `wilson_score_ci`), nonparametric bootstrap (`bootstrap_mean_ci`), exact sign-flip and Fisher–Pitman permutation tests (`paired_difference_test`, `two_sample_permutation_test`), and zero-extra-crate wrappers for Python, R, and Stata.

---

## 2. Exact Mathematical Equations & Implemented Estimands

### 2.1 Many-to-One Matching Market & Stability Polytope

A finite many-to-one market is $\mathcal{M} = (D, H, \succ_D, \succ_H, q)$, with doctors $D = \{0,\dots,N-1\}$, hospitals $H = \{0,\dots,M-1\}$, integer quotas $q \in \mathbb{Z}_{\ge 0}^M$ ($Q = \sum_{h=0}^{M-1} q_h$), and strict ordered preference lists $L_d \subseteq H$ and $L_h \subseteq D$. Lower integer rank denotes strictly higher preference:

$$R_d(h) = \begin{cases} r & \text{if } h = L_d[r], \\ \infty & \text{if } h \notin L_d, \end{cases}
\qquad
R_h(d) = \begin{cases} r & \text{if } d = L_h[r], \\ \infty & \text{if } d \notin L_h, \end{cases}$$

where $\infty$ is encoded as `UNACCEPTABLE = u32::MAX`. Under responsive preferences (Roth, 1985), hospital $h$'s unique choice operator over candidate subset $X \subseteq D$ is

$$\mathrm{Ch}_h(X) = \underset{\substack{S \subseteq X,\; |S| \le q_h \\ \forall d \in S:\, R_h(d) < \infty}}{\arg\min} \sum_{d \in S} 2^{R_h(d)}.$$

A feasible, individually rational matching $\mu$ is **stable** ($\mu \in \mathcal{S}(\mathcal{M})$) iff no pair $(d, h) \in D \times H$ satisfies

$$R_d(h) < R_d(\mu(d)) \;\land\; q_h > 0 \;\land\; R_h(d) < \infty \;\land\; \Big(|\mu(h)| < q_h \;\lor\; R_h(d) < \max_{d' \in \mu(h)} R_h(d')\Big).$$

By Rothblum (1992) and Baïou & Balinski (2000), extreme points of the stability polytope $\mathcal{P}_{\mathrm{stab}}(\mathcal{M})$ are integral and correspond bijectively to $\mathcal{S}(\mathcal{M})$:

$$\sum_{h \in L_d} x_{d,h} \le 1, \qquad \sum_{d \in L_h} x_{d,h} \le q_h, \qquad q_h \sum_{h' : R_d(h') \le R_d(h)} x_{d,h'} + \sum_{d' : R_h(d') < R_h(d)} x_{d',h} \ge q_h \quad \forall (d,h)\in E_{\mathrm{acc}},\; q_h > 0.$$

`solve_rothblum_lp(&market, side)` solves this LP explicitly via zero-dependency two-phase simplex (expanding each hospital $h$ into $q_h$ unit-capacity clones) as an independent mathematical cross-check against DA.

### 2.2 Deferred Acceptance, Core Lattice & Rural Hospitals Theorem

Under doctor-consensus ordering $\mu \succeq_D \mu' \iff \forall d \in D,\; \mu(d) \succeq_d \mu'(d)$, $\mathcal{S}(\mathcal{M})$ forms a complete distributive lattice with supremum $\mu_D$ (`doctor_proposing_da`) and infimum $\mu_H$ (`hospital_proposing_da`), reversing order for hospitals ($\mu_H \succeq_H \mu \succeq_H \mu_D$). `compute_stable_core_bounds` measures doctor core multiplicity and verifies Roth's (1986) Rural Hospitals Theorem:

$$\mathrm{CoreFrac}_D = \frac{1}{N} \sum_{d \in D} \mathbb{I}\!\left[\mu_D(d) \neq \mu_H(d)\right], \qquad \bar{r}_D(\mu) = \frac{1}{|D_{\mathrm{matched}}|} \sum_{d:\,\mu(d)\neq\varnothing} \big(1 + R_d(\mu(d))\big).$$

Rural Hospitals invariants checked exactly across $\mu_D$ and $\mu_H$:
1. $|\mu_D(h)| = |\mu_H(h)|$ for every $h \in H$;
2. $|\mu_D(h)| < q_h \implies \mu_D(h) = \mu_H(h)$ (identical doctor set at every unfilled hospital);
3. $\{d \in D : \mu_D(d) = \varnothing\} = \{d \in D : \mu_H(d) = \varnothing\}$.

### 2.3 Roth & Peranson (1999) Couples Stability & Exact Verifier

Applicants partition into single doctors $S$ and couples $C = \{(d_c^{(1)}, d_c^{(2)})\}_{c=0}^{K-1}$ ranking ordered pairs $(h_1, h_2) \in ((H \cup \{\varnothing\}) \times (H \cup \{\varnothing\})) \setminus \{(\varnothing, \varnothing)\}$. Define the post-departure cohort $\tilde{\mu}_c(h) = \mu(h) \setminus \{d_1, d_2\}$. A couple $c$ and pair $(h_1, h_2) \succ_c (\mu(d_1), \mu(d_2))$ block $\mu$ iff:

- **Case A ($h_1, h_2 \in H,\; h_1 \neq h_2$):** $d_1 \in \mathrm{Ch}_{h_1}(\tilde{\mu}_c(h_1) \cup \{d_1\}) \;\land\; d_2 \in \mathrm{Ch}_{h_2}(\tilde{\mu}_c(h_2) \cup \{d_2\})$.
- **Case B ($h_1 = h_2 = h \in H$):** $\{d_1, d_2\} \subseteq \mathrm{Ch}_h(\tilde{\mu}_c(h) \cup \{d_1, d_2\})$ (requires $q_h \ge 2$).
- **Case C (one partner unmatched):** the placed partner belongs to $\mathrm{Ch}_h(\tilde{\mu}_c(h) \cup \{d\})$.

`verify_couples_stability` caches each hospital's **three worst-ranked matched doctors** $(w_h^{(1)}, w_h^{(2)}, w_h^{(3)})$ to evaluate Cases A, B, and C exactly in $O(1)$ per preference-list entry (proof in [`docs/MATH_SPEC.md`](MATH_SPEC.md#53-exact-o1-per-entry-couple-blocking-coalition-theorem)).

### 2.4 Top Trading Cycles & the Efficiency–Stability Frontier

- **Shapley–Scarf / Kidney Exchange (`shapley_scarf_ttc`):** Linear-time $O(N + \sum_i |L_i|)$ cycle extraction. With `allow_self_endowment = true`, computes the unique strict-core housing allocation ($\mu(i) \succeq_i i$). With `allow_self_endowment = false`, solves unrestricted-length incompatible living-donor kidney exchange (note: hard cycle-length caps $K_{\max} \ge 3$ are NP-hard; Abraham, Blum & Sandholm, 2007).
- **School-Choice TTC (`school_choice_ttc`):** Abdulkadiroğlu & Sönmez (2003) bipartite pointer-graph TTC with incomplete-list dead-end pruning. Pareto-efficient and strategy-proof for students, but trades away stability: running `verify_stability(&market, &ttc.matching)` reports the exact count of **justified-envy blocking pairs**.

### 2.5 Random Utility DGP, Quota Calibration & Econometric Inference

**Correlated vertical–horizontal utilities (`generate_random_market`):**

$$U_{d,h} = \alpha_D \theta_h + \sqrt{1 - \alpha_D^2}\,\varepsilon_{d,h}, \qquad V_{h,d} = \alpha_H \phi_d + \sqrt{1 - \alpha_H^2}\,\eta_{h,d}, \qquad \theta_h, \phi_d, \varepsilon_{d,h}, \eta_{h,d} \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, 1).$$

For couples (`generate_random_couples_market`), pair utility adds a geographic co-location bonus:

$$W_c(h_1, h_2) = U_{d_1, h_1} + U_{d_2, h_2} + \gamma_{\mathrm{coloc}}\,\mathbb{I}\!\left[\mathrm{region}(h_1) = \mathrm{region}(h_2)\right].$$

**Hamilton largest-remainder apportionment (`hamilton_apportion`):** Given empirical volume weights $v_h > 0$ (e.g., `tot_epsd_stay_cnt` in `cms_hrrp_real.csv`), target slots $Q$, and floor $q_{\min}$:

$$q_h^{\mathrm{raw}} = q_{\min} + (Q - M q_{\min})\frac{v_h}{\sum_{j=0}^{M-1} v_j}, \qquad \sum_{h=0}^{M-1} q_h = Q.$$

**Strategic truncation estimands (`run_monte_carlo`):**
- *Doctor under HPDA* (Roth & Rothblum, 1999): conditioned on $\mu_H(d) \neq \varnothing$, retain $\tau = \min(|L_d| - 1, \max(1, \lfloor \lambda |L_d| \rfloor))$ entries and record gain probability $\mathbb{P}(\mu_H^{(\tau)}(d) \succ_d \mu_H(d) \mid \mu_H(d) \neq \varnothing)$ and unmatch risk $\mathbb{P}(\mu_H^{(\tau)}(d) = \varnothing \mid \mu_H(d) \neq \varnothing)$.
- *Hospital under DPDA* (Kojima & Pathak, 2009): conditioned on $|\mu_D(h)| > 0$, evaluate whether dropping tail applicants strictly improves mean admitted rank without reducing fill count.

**Econometric estimators (`linalg.rs`, `simulate.rs`):**
- **Parallel Welford variance & Student-$t$ CI:** Chan–Golub–LeVeque (1983) pairwise merge with $s^2 = M_2/(B-1)$ and $\bar{x} \pm t_{B-1,\,0.975}\,s/\sqrt{B}$.
- **Wilson score 95% proportion CI (`wilson_score_ci`):** Exact non-degenerate interval even at boundary rates $\hat{p} \in \{0, 1\}$.
- **Thin Householder QR OLS (`ols_fit`, `ols_fit_clustered`):** Factors $X = Q_1 R$ (conditioning $O(\kappa(X))$ rather than $O(\kappa(X)^2)$ from normal equations), reports classical, HC1, and HC3 SEs:

$$\widehat{\mathrm{Var}}_{\mathrm{HC3}}(\hat{\beta}) = (X^\top X)^{-1} \left(\sum_{i=1}^n \frac{e_i^2}{(1 - h_{ii})^2}\,x_i x_i^\top\right) (X^\top X)^{-1}, \qquad h_{ii} = \|R^{-\top} x_i\|_2^2,$$

plus Cameron, Gelbach & Miller (2011) CR1 cluster-robust covariance with small-sample factor $\frac{G}{G-1}\frac{n-1}{n-p}$ and Student-$t$ inference at $df = G - 1$. The overall $F$-test $p$-value evaluates the direct upper-tail regularized incomplete beta $I_{\mathrm{df}_2/(\mathrm{df}_1 F + \mathrm{df}_2)}(\mathrm{df}_2/2, \mathrm{df}_1/2)$ to prevent $1 - F_{\mathrm{cdf}}$ cancellation.
- **Hypothesis tests:** `paired_difference_test` (analytic paired $t$ + bootstrap SE/CI + exact $2^n$ sign-flip for $n \le 14$ or Phipson–Smyth Monte Carlo sign-flip for $n > 14$) and `two_sample_permutation_test` (Welch–Satterthwaite $t$ + bootstrap SE + Fisher–Pitman permutation $p$-value).

---

## 3. Identification Assumptions & Econometric Design

When using `matchmed-rs` to analyze observational rank-order lists (ROLs) or conduct structural policy counterfactuals, every causal claim rests on explicit economic and statistical assumptions:

| # | Assumption | Economic / Statistical Meaning | Violation Consequence | Empirical Check / Mitigation |
|---|---|---|---|---|
| 1 | **Strict responsive preferences** | Hospitals evaluate candidates additively/responsively without cohort complementarities or peer effects (Roth, 1985). | Standard DA may fail to find a stable match; lattice bounds break. | If complementarities arise from couples, use `CouplesMarket` + `roth_peranson_match`. |
| 2 | **Truthful ROL reporting** | Submitted lists $L_d, L_h$ equal true ordinal rankings truncated only at true outside option $\varnothing$. | Structural welfare and blocking-pair counts are biased when agents strategically skip or reorder choices (Fack, Grenet & He, 2019; Agarwal & Somaini, 2018). | Truthfulness is weakly dominant for single doctors under **DPDA** (Dubins & Freedman, 1981; Roth, 1982) and students under **TTC**. It is **not** guaranteed under Boston/immediate-acceptance, short-list caps, couples, or HPDA for multi-seat hospitals. |
| 3 | **Exogenous, non-strategic quotas** | Hospital capacities $q_h$ are fixed institutional constraints rather than strategic choice variables. | Programs could withhold slots to manipulate admitted quality under HPDA or multi-seat DPDA (Roth, 1985). | Measure manipulation exposure using `TruncationSide::HospitalUnderDpda`; test Kojima & Pathak (2009) vanishing-manipulation conditions as $M$ grows. |
| 4 | **Interview-set censoring vs. true unacceptability** | Missing hospital $h \notin L_d$ represents either $\varnothing \succ_d h$ or an uninterviewed pair. | Unmatched rates and blocking pairs are misstated if administrative caps censor $L_d$. | Compare counterfactuals across varying `doctor_list_len` ($k_d$) and distinguish observed ROLs from full-support latent utilities. |
| 5 | **Couples existence & order invariance** | A stable matching exists in $\mathcal{M}_C$ and Phase 2 terminal assignments do not depend critically on insertion order $\pi$. | Empty core (Roth, 1984) yields `CycleLimitReached` or non-zero blocking coalitions; order sensitivity shifts individual placements. | Audit `RothPeransonStatus`, `cycle_detected`, and `restarts_used`; rerun with `InputOrder`, `ReverseOrder`, and `DeterministicShuffle(seed)` (as demonstrated in `examples/phd_replication.rs` Part IIId). |
| 6 | **Heteroskedasticity & cluster independence in meta-regressions** | Replications/markets within a regime may share unobserved variance or correlation; error variance may depend on leverage ($\ln N, \rho$). | Classical SEs severely undercover 95% CIs (see Table 1: `0.822–0.880` vs. nominal `0.950`) and inflate Type I error (`0.132–0.178`). | Always report **HC3** for independent heteroskedastic draws and **CR1** ($df = G - 1$) when observations cluster into $G$ distinct policy regimes. With small $G$ (e.g., $G = 6$), note low degrees of freedom in CR1 $t$-tests. |

---

## 4. Common Pitfalls & How `matchmed-rs` Prevents Them

1. **0-based internal IDs/ranks vs. 1-based welfare summaries and unmatched sentinels.**
   - *Pitfall:* Mixing R/Stata 1-based IDs with 0-based CSV IDs, or treating `-1` as a valid hospital index.
   - *Prevention:* Internally, `DoctorId`, `HospitalId`, and `Rank` are strictly 0-based; `MatchingSummary` and `MetricEstimate` report **1-indexed** ranks (so a top-choice match equals `1.0`). Unmatched agents are `None` in Rust, `UNACCEPTABLE = u32::MAX` for unranked pairs, `-1` in Python `int64` arrays, `NA_integer_` in R, and `.` in Stata. In R, pass `one_based = TRUE` to `matchmed_market_df` / `matchmed_estimate` when starting from 1-indexed vectors.

2. **Conflating TTC Pareto efficiency with DA stability.**
   - *Pitfall:* Reporting that `school_choice_ttc` "improves welfare with no downsides."
   - *Prevention:* On `benchmarks/data/scale.csv` ($20{,}000 \times 1{,}000$), TTC lowers doctor mean rank from `2.830` (DPDA) to `1.821` but introduces **`19,071` justified-envy blocking pairs**. Always pair `school_choice_ttc` with `verify_stability` and `verify_school_choice_pareto_efficiency`.

3. **Assuming HPDA is strategy-proof for hospitals with multi-seat quotas ($q_h \ge 2$).**
   - *Pitfall:* Treating hospital-proposing DA as truthful on both sides of the market.
   - *Prevention:* Only DPDA is strategy-proof for individual single doctors. Always audit hospital truncation incentives with `TruncationSide::HospitalUnderDpda` (Part IIIb Table 3 reports non-zero profitable hospital truncation rates even in balanced CMS-calibrated markets, accompanied by large unmatch/unfilled risk `0.505` under uninformed $\lambda = 0.75$ truncation).

4. **Ignoring couples non-existence cycles or `RothPeransonStatus`.**
   - *Pitfall:* Silently accepting the final vector returned by a heuristic couples loop as "stable."
   - *Prevention:* `roth_peranson_match` returns an explicit `RothPeransonStatus` enum (`Stable`, `ConvergedWithBlockingPairs(usize)`, or `CycleLimitReached`) alongside `stability_report`. On the canonical Roth (1984) counterexample, `matchmed-rs` flags `cycle_detected = true` and `is_stable = false` in just `12` steps.

5. **Conditioning errors in strategic truncation denominators.**
   - *Pitfall:* Including doctors already unmatched under truthful HPDA inside the truncation gain/unmatch-risk denominator, artificially diluting unmatch risk $\mathbb{P}(\mu_H^{(\tau)}(d) = \varnothing \mid \mu_H(d) \neq \varnothing)$.
   - *Prevention:* `simulate.rs` conditions strictly on `hpda_match[d].is_some()` (for `DoctorUnderHpda`) and `hosp_fill_dpda[h] > 0` (for `HospitalUnderDpda`), and averages rank gains only over trials matched both before and after truncation.

6. **Using classical SEs or Wald proportion CIs at boundaries ($\hat{p} \in \{0, 1\}$).**
   - *Pitfall:* Reporting `0.000 ± 0.000` for stability pass rate `1000/1000` or zero profitable manipulations, or trusting classical OLS SEs when residual variance scales with market size $\ln N$ or imbalance $\rho$.
   - *Prevention:* Use `wilson_score_ci` (`ProportionEstimate`) for all binary rates and `hc3_se` / `cluster_se` for all regressions.

7. **Thread-dependent PRNG drift in parallel Monte Carlo.**
   - *Pitfall:* Sharing a mutable RNG across worker threads or reducing floats in thread-completion order, destroying bit-for-bit replication across 4-core laptops vs. 18-core workstations.
   - *Prevention:* Seed every replication via `Xoshiro256PlusPlus::from_replication(base_seed, rep_id)` and sort results by canonical `replication_id` before aggregation (see `parallel_map_ordered` in `examples/phd_replication.rs`).

8. **Dense vs. sparse rank-table memory blowout.**
   - *Pitfall:* Allocating dense $N \times M$ matrices when $N = 100{,}000, M = 5{,}000$ ($5 \times 10^8$ cells $\approx 4$ GB).
   - *Prevention:* `RankTable` automatically switches from $O(1)$ dense lookup to sorted CSR binary search when $N \cdot M > 50{,}000{,}000$ (`DENSE_MATRIX_CELL_LIMIT`), and per-thread Monte Carlo workspaces use a tighter `2,000,000`-cell threshold (`WS_DENSE_RANK_LIMIT`).

---

## 5. Diagnostic Interpretation Playbook

| Diagnostic Field | Module / Struct | Healthy / Expected Value | Red Flag & Action |
|---|---|---|---|
| `dpda_blocking_pairs`, `hpda_blocking_pairs` | `StabilityReport` | Strictly `0` for all valid DA runs | Any value `> 0` indicates an invalid matching, violated quota, or corrupted input rank matrix. |
| `rural_hospitals_invariant_holds` | `CoreComparison` | Strictly `true` | `false` means $\mu_D$ and $\mu_H$ were not both computed on the same valid responsive market. |
| `core_fraction` ($\mathrm{CoreFrac}_D$) | `CoreComparison`, `MonteCarloReport` | High in small balanced markets (`0.322` at $500 \times 50$); collapses quickly as $N$ grows (`0.0035` at $20{,}000 \times 1{,}000$) or when $\rho \neq 1$ or $\alpha_D$ rises | Near-zero core implies $\mu_D \approx \mu_H$ (little scope for doctor-vs-hospital proposing-side choice); large core means mechanism choice materially redistributes welfare. |
| `ttc_pareto_efficient` | `verify_school_choice_pareto_efficiency` | Strictly `true` | `false` implies a directed trading cycle remains in the seat-trade digraph. |
| `ttc_justified_envy_pairs` | `StabilityReport` on TTC | `>= 0` (typically large: `111.1` at $500 \times 50$, `19,071` at $20{,}000 \times 1{,}000$) | Quantifies the exact political/fairness cost of choosing efficiency (TTC) over stability (DA). |
| `status` | `RothPeransonResult` | `RothPeransonStatus::Stable` | `ConvergedWithBlockingPairs(k)` or `CycleLimitReached` signals potential empty core (Roth, 1984) or insufficient `max_chain_steps` / `max_restarts`. Inspect `cycle_detected` and test alternate `CoupleInsertionOrder`. |
| `order_input_vs_reverse_diff_docs` | Couples audit | `0` (order-invariant) or small | Large differences show multiplicity/order sensitivity; report stability and welfare bounds across multiple random couple orderings. |
| `truncation_gain_rate` vs. `truncation_unmatch_risk_rate` | `MonteCarloReport` | Under DPDA for doctors: gain rate $= 0$; under HPDA: bounded by `core_fraction` | High gain rate paired with low unmatch risk warns that uninformed truncation is practically tempting. |
| `hc3_se` vs. `classical_se` | `OlsResult` | Ratio near `1.0` under homoskedasticity | Ratio `> 1.15` (as in Table 1 / Table 4) signals leverage-correlated heteroskedasticity; never report classical SEs. |
| `cluster_se` (`df = G - 1`) | `ClusterOlsResult` | Compare against `hc3_se` | Large gap (`cluster_se >> hc3_se`, as in Table 4 col. 1: `0.0590` vs. `0.0176` on the intercept) signals within-regime correlation; use CR1 inference and check whether $G$ is large enough. |
| `f_p_value` | `OlsResult` | Exact upper-tail beta; printed as `$<10^{-16}$` in Table 4 when below $10^{-16}$ | Avoid naive `1 - F_cdf` in external scripts, which loses all digits near `0`. |

---

## 6. Migrating Existing Stata, R, and Python Replication Code

### 6.1 Canonical CSV Schema & Sentinel Mapping

All CLI commands and wrappers exchange explicit markets using a single 4-column CSV schema (`side,agent_id,quota,prefs`), where `prefs` is a semicolon- or space-delimited ordered list of 0-based target IDs:

```csv
side,agent_id,quota,prefs
doctor,0,1,0;1;2
doctor,1,1,1;2;0
doctor,2,1,2;0;1
hospital,0,1,1;2;0
hospital,1,1,2;0;1
hospital,2,1,0;1;2
```

*(Note: `quota` is ignored for `doctor` rows and sets $q_h$ for `hospital` rows. For empirical hospital-volume calibration mode, pass a CMS HRRP CSV directly with `--doctors`, `--hospitals`, `--couples`, and `--mc-markets`.)*

| Concept | Rust (`matchmed-core`) | Python (`matchmed_py.py`) | R (`matchmed.R`) | Stata (`matchmed.ado`) |
|---|---|---|---|---|
| Agent / rank indexing | 0-based (`MatchingSummary` ranks are 1-based) | 0-based (`summary` ranks are 1-based) | 0-based default; set `one_based = TRUE` to convert | 0-based (`e()` ranks are 1-based) |
| Unmatched doctor | `None` | `-1` (`np.int64`) | `NA_integer_` | `.` (system missing) |
| Unacceptable pair | `UNACCEPTABLE` (`u32::MAX`) | omitted from list | omitted from list | omitted from list |
| Output location | Typed structs + `.to_json()` | Frozen dataclasses + `np.ndarray` | S3 `matchmed_result` (`$summary`, `$assignments`) | `e()` and `r()` scalars + `generate()` vars |

### 6.2 Stata Migration (Compiled Mata / `regress, vce(robust)` → `matchmed.ado`)

**Before (legacy Stata + custom Mata loop — ~503 ms warm on `scale.csv`):**
```stata
import delimited "benchmarks/data/scale.csv", clear
mata: dpda_solve(doc_prefs, hosp_prefs, quotas)
* ... manual blocking-pair loop & stability checks ...
```

**After (zero SSC packages, pure built-in Stata + Mata bridge — ~35.6 ms Rust core on `mm4`):**
```stata
adopath ++ "wrappers/stata"

* 1. Explicit market CSV (stores all scalars in both e() and r())
matchmed using "benchmarks/data/scale.csv"
display "DPDA rank = " %6.4f e(dpda_doctor_mean_rank) " | core = " %6.4f r(core_fraction)

* 2. In-memory Stata dataset (side, agent_id, quota, prefs) with assignment columns
matchmed, generate(dpda_h hpda_h ttc_h) replace

* 3. Parallel Monte Carlo thickness & truncation study
matchmed simulate, mcmarkets(500) threads(8) seed(42)
```

### 6.3 R Migration (`matchingR` / `sandwich::vcovHC` → `matchmed.R`)

**Before (R vectorized CSR — ~246 ms warm on `scale.csv` on `m5`):**
```r
library(matchingR)
res <- galeShapley.collegeAdmissions(studentUtils, collegeUtils, slots = quotas)
```

**After (zero extra crates, `data.table::fwrite` + built-in JSON parser — ~28.5 ms Rust core on `m5`):**
```r
source("wrappers/r/matchmed.R")

res <- matchmed_estimate(
  doctor_prefs    = list(c(1L, 2L, 3L), c(2L, 3L, 1L), c(3L, 1L, 2L)),
  hospital_prefs  = list(c(2L, 3L, 1L), c(3L, 1L, 2L), c(1L, 2L, 3L)),
  hospital_quotas = c(1L, 1L, 1L),
  one_based       = TRUE   # converts R 1-based IDs to 0-based CSV IDs automatically
)
res$summary       # 1-row tidy data.frame (DPDA/HPDA/TTC ranks, core, blocking pairs)
res$assignments   # per-doctor assignments (NA_integer_ = unmatched)
```

### 6.4 Python Migration (NumPy / `matching` / `statsmodels` → `matchmed_py.py` or `matchmed-core`)

**Before (Python/NumPy — ~205 ms warm on `scale.csv` on `ms5`):**
```python
dpda_match = python_dpda(doctor_prefs, hospital_prefs, hospital_quotas)
```

**After (stdlib + `numpy` wrapper — ~26.4 ms Rust core on `ms5`):**
```python
from wrappers.python.matchmed_py import solve_market, estimate_csv, run_simulate

res = solve_market(
    doctor_prefs=[[0, 1, 2], [1, 2, 0], [2, 0, 1]],
    hospital_prefs=[[1, 2, 0], [2, 0, 1], [0, 1, 2]],
    hospital_quotas=[1, 1, 1],
)
assert res.dpda_blocking_pairs == 0 and res.hpda_blocking_pairs == 0
print(res.dpda_doctor_match, res.hpda_doctor_match, res.core_fraction)

# Full parity audit or parallel Monte Carlo
sim = run_simulate(mc_markets=500, threads=8, seed=42)
```

For maximum throughput inside nested structural estimators (e.g., SMM/MLE calling DA thousands of times per evaluation), move the outer loop directly into Rust using `matchmed-core` (see `examples/phd_replication.rs`).

### 6.5 Migration Parity Checklist

After migrating any replication script, verify exact equivalence before replacing legacy outputs:
1. Run `cargo build --release` and confirm `./target/release/matchmed-cli parity --input benchmarks/data/parity.csv --output /tmp/parity.json`.
2. Run `python3 benchmarks/compare_parity.py` and confirm `max_abs_diff <= 1e-12` (verified `0.0` against Python/NumPy and StataNow 19.5 SE, and `1.279e-13` against R 4.6.2 on `scale.csv`).
3. Confirm `dpda_blocking_pairs == 0`, `hpda_blocking_pairs == 0`, `rural_hospitals_invariant_holds == true`, and `ttc_pareto_efficient == true`.
4. Confirm bit-for-bit thread-count invariance by running `matchmed-cli simulate --mc-markets 200 --threads 1` vs. `--threads 8` with the same `--seed`.

---

## 7. Worked PhD Replication Walkthrough (`examples/phd_replication.rs`)

### 7.1 Running the Script

```bash
# Default run (auto-detects CMS FY 2024 HRRP CSV if present; otherwise uses documented log-normal fallback)
cargo run --release --example phd_replication

# Explicit CMS provider-volume path override
MATCHMED_CMS_HRRP=/path/to/cms_hrrp_real.csv cargo run --release --example phd_replication
```

Total wall-clock runtime on Apple Silicon (`--release`): **0.69 seconds** for all four simulation parts, theoretical invariant audits, console diagnostics, and four publication-ready LaTeX tables (`booktabs` + `threeparttable`).

### 7.2 Summary of Live Verified Results

All values below are exact outputs captured from running `cargo run --release --example phd_replication` against `/Volumes/T7/rust-econ-fleet/real_data/cms_hrrp_real.csv`:

1. **Table 1 — Heteroskedastic Market-Thickness OLS MC ($R = 500$ reps/cell):**
   - Classical OLS SEs suffer severe finite-sample undercoverage under leverage-correlated heteroskedasticity (`0.822–0.880` across all $n \in \{40, 100, 250, 500\}$) and reject a true null ($\beta_1 = 0$) at **`0.132–0.178`** (~3× nominal $\alpha = 0.05$).
   - HC3 SEs restore near-nominal 95% coverage (`0.934–0.962`) and empirical size (`0.040–0.064`; exact **`0.050`** at $n = 500$).
   - RMSE falls monotonically with $n$ at $\beta_1 = 0$: `0.05325` ($n=40$) → `0.03273` ($n=100$) → `0.01944` ($n=250$) → `0.01446` ($n=500$).
   - HC3 power at $n = 500$ climbs smoothly from `0.282` ($\beta_1 = -0.02$) to `0.782` ($-0.04$), `0.976` ($-0.06$), and `1.000` ($-0.10$).

2. **Table 2 — Matching-Market Coverage & Ashlagi–Kanoria–Leshno (2017) Imbalance Power:**
   - Against the $B = 2{,}000$ oracle ($\theta_{\mathrm{core}} = 0.1245$, $\theta_{\mathrm{gap}} = 0.2833$), Student-$t$ 95% CI coverage tracks nominal `0.95` across $B \in \{20, 50, 100, 200\}$ (`0.925–0.960` for core fraction; `0.935–0.955` for lattice gap).
   - Testing imbalance $\rho_B > 1.00$ vs. balanced $\rho_A = 1.00$ yields empirical size near `0.05` (`0.035–0.065`) at $\rho_B = 1.00$, while even a 5% shortage ($N_B = 42, Q = 40$) shifts mean doctor rank by `+0.48` to `+0.49` positions with Welch power `0.980` at $B = 20$ and `1.000` at $B \ge 50$.

3. **Table 3 — CMS-Calibrated NRMP Residency Policy Counterfactuals ($M = 50, Q = 500$, $B = 200$/regime):**
   - Top 50 CMS FY 2024 HRRP facilities (`tot_epsd_stay_cnt`: min `739.0`, p50 `858.0`, p95 `1404.7`, max `1631.0`) apportion via Hamilton largest-remainder to quotas in `[8, 17]` (median `9.5`, sum `500`).
   - DA stability pass rate is **`1.000`** across every regime. Moving from slot surplus ($\rho = 0.90$) to tight shortage ($\rho = 1.15$) worsens DPDA doctor mean rank from `3.314` to `4.705`, raises TTC justified envy from `62.4` to `236.0`, and raises uninformed doctor truncation unmatch risk from `0.013` to `0.098` (with negligible gain rate `0.000–0.002`). High verticality ($\alpha_D = 0.85$) collapses core multiplicity to `0.0004` and pushes DPDA mean rank to `7.647`.

4. **Table 4 — 6-Regime Market-Thickness Meta-Regression ($B_{\mathrm{tot}} = 600$, $G = 6$ clusters):**
   - Core fraction shrinks significantly with market size ($\hat{\beta}_{\ln N} = -0.0163$, HC3 SE `0.0020`, CR1 SE `0.0056`) and verticality ($\hat{\beta}_{\alpha_D} = -0.0313$, HC3 SE `0.0038`, CR1 SE `0.0102`), with $R^2 = 0.2005$, $F = 49.82$ ($p = 9.708 \times 10^{-29}$).
   - DPDA doctor mean rank rises sharply with market size (`+0.2632`), imbalance (`+1.9822`), and verticality (`+5.3379`), with $R^2 = 0.9384$, $F = 3025.04$ ($p < 10^{-16}$).

5. **Roth & Peranson Couples Audit & Theoretical Invariants:**
   - Couples residency ($K = 25$ couples, $R = 30$ markets): **`28/30` stable** (`0.933`, Wilson 95% CI `[0.787, 0.982]`), mean chain steps `82.7`, mean couple withdrawals `2.33`; replication 0 stabilizes identically across `InputOrder`, `ReverseOrder`, and `DeterministicShuffle`.
   - Exact checks: Rural Hospitals Theorem (`true`, 3×3 core = `1.000`), Rothblum LP exact DPDA/HPDA parity (`true`/`true`), Roth (1984) counterexample (`cycle_detected = true`, `is_stable = false`, `12` steps), and 6-pair kidney TTC (`matched = 6`, `rounds = 1`, `mean_rank = 1.0000`, `pareto_efficient = true`).

### 7.3 Adapting the Script for a Dissertation Chapter

- **Swap in your own empirical quota/quality file:** Replace `load_cms_calibration()` with a `CsvTable::from_file` reader mapping your agency's program IDs, seat caps, regions, and quality proxies.
- **Scale simulation precision:** Raise `PART1_REPS`, `PART2_COV_REPS`, `PART3_MARKETS_PER_REGIME`, and `PART3_COUPLES_REPS`; `parallel_map_ordered` and `run_monte_carlo` automatically scale across all available cores while preserving bit-for-bit reproducibility.
- **Export LaTeX directly to your paper:** Redirect stdout markers (`% ===== BEGIN LATEX TABLE k =====` … `% ===== END LATEX TABLE k =====`) into `tables/tab_k.tex` and `\input{tables/tab_k.tex}` inside a manuscript using `\usepackage{booktabs,threeparttable}`.

---

## 8. Key References

- Abdulkadiroğlu, A., & Sönmez, T. (2003). School Choice: A Mechanism Design Approach. *American Economic Review*, 93(3), 729–747.
- Abraham, D. J., Blum, A., & Sandholm, T. (2007). Clearing Algorithms for Barter Exchange Markets. *ACM EC '07*, 295–304.
- Agarwal, N., & Somaini, P. (2018). Demand Analysis Using Strategic Reports: An Application to a School Choice Mechanism. *Econometrica*, 86(2), 391–444.
- Ashlagi, I., Kanoria, Y., & Leshno, J. D. (2017). Unbalanced Random Matching Markets: The Stark Effect of Competition. *Journal of Political Economy*, 125(1), 69–98.
- Baïou, M., & Balinski, M. (2000). The Stable Admissions Polytope. *Mathematical Programming*, 87(3), 427–439.
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust Inference With Multiway Clustering. *Journal of Business & Economic Statistics*, 29(2), 238–249.
- Chan, T. F., Golub, G. H., & LeVeque, R. J. (1983). Algorithms for Computing the Sample Variance. *The American Statistician*, 37(3), 242–247.
- Dubins, L. E., & Freedman, D. A. (1981). Machiavelli and the Gale–Shapley Algorithm. *The American Mathematical Monthly*, 88(7), 485–494.
- Fack, G., Grenet, J., & He, Y. (2019). Beyond Truth-Telling: Preference Estimation with Centralized School Choice and College Admissions. *American Economic Review*, 109(4), 1486–1529.
- Gale, D., & Shapley, L. S. (1962). College Admissions and the Stability of Marriage. *The American Mathematical Monthly*, 69(1), 9–15.
- Kojima, F., & Pathak, P. A. (2009). Incentives and Stability in Large Two-Sided Matching Markets. *American Economic Review*, 99(3), 608–627.
- Kojima, F., Pathak, P. A., & Roth, A. E. (2013). Matching with Couples: Stability and Incentives in Large Markets. *Quarterly Journal of Economics*, 128(4), 1585–1632.
- Roth, A. E. (1982). The Economics of Matching: Stability and Incentives. *Mathematics of Operations Research*, 7(4), 617–628.
- Roth, A. E. (1984). The Evolution of the Labor Market for Medical Interns and Residents. *Journal of Political Economy*, 92(6), 991–1016.
- Roth, A. E. (1985). The College Admissions Problem is Not Equivalent to the Marriage Problem. *Journal of Economic Theory*, 36(2), 277–288.
- Roth, A. E. (1986). On the Allocation of Residents to Rural Hospitals. *Econometrica*, 54(2), 425–427.
- Roth, A. E., & Peranson, E. (1999). The Redesign of the Matching Market for American Physicians. *American Economic Review*, 89(4), 748–780.
- Roth, A. E., & Rothblum, U. G. (1999). Truncation Strategies in Matching Markets. *Econometrica*, 67(1), 21–43.
- Roth, A. E., Sönmez, T., & Ünver, M. U. (2004). Kidney Exchange. *Quarterly Journal of Economics*, 119(2), 457–488.
- Rothblum, U. G. (1992). Characterization of Stable Matchings as Extreme Points of a Polytope. *Mathematical Programming*, 54(1–3), 57–67.
- Shapley, L., & Scarf, H. (1974). On Cores and Indivisibility. *Journal of Mathematical Economics*, 1(1), 23–37.

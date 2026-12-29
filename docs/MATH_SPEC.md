# Mathematical Specification — `matchmed-rs`

Two-sided market matching algorithms, stability verification, and parallel Monte Carlo econometric simulation implemented in pure Rust `std` (`crates/matchmed-core`).

---

## 1. Two-Sided Matching Markets, Lattice Structure, and Polytope Characterization

### 1.1 Primitives and Dimensions

A finite two-sided many-to-one matching market is a 5-tuple

$$\mathcal{M} = (D, H, \succ_D, \succ_H, q),$$

where:
- $D = \{0, 1, \dots, N-1\}$ is the finite set of **doctors** (applicants/students/patients), with cardinality $|D| = N \ge 0$.
- $H = \{0, 1, \dots, M-1\}$ is the finite set of **hospitals** (residency programs/schools), with cardinality $|H| = M \ge 0$.
- $q = (q_0, q_1, \dots, q_{M-1})^\top \in \mathbb{Z}_{\ge 0}^M$ is the vector of **hospital capacities (quotas)**, with aggregate capacity $Q = \sum_{h=0}^{M-1} q_h$.
- Each doctor $d \in D$ holds a strict, complete, transitive preference relation $\succ_d$ over $H \cup \{\varnothing\}$, encoded as an ordered list of acceptable hospitals

  $$L_d = \big(h_{d,0}, h_{d,1}, \dots, h_{d,k_d - 1}\big), \qquad 0 \le k_d \le M,$$

  with distinct elements $h_{d,r} \in H$ ordered from most preferred ($r = 0$) to least preferred acceptable ($r = k_d - 1$). Every $h \notin L_d$ is strictly unacceptable ($\varnothing \succ_d h$).
- Each hospital $h \in H$ holds a strict preference ordering $\succ_h$ over individual doctors $D \cup \{\varnothing\}$, encoded as an ordered list of distinct acceptable doctors

  $$L_h = \big(d_{h,0}, d_{h,1}, \dots, d_{h,\ell_h - 1}\big), \qquad 0 \le \ell_h \le N.$$

Define the set of **mutually acceptable pairs**

$$E_{\mathrm{acc}} = \big\{(d, h) \in D \times H : h \in L_d \;\land\; d \in L_h\big\}.$$

### 1.2 Rank Matrices and Storage Modes

Define integer rank functions $R_D : D \times H \to \mathbb{Z}_{\ge 0} \cup \{\infty\}$ and $R_H : H \times D \to \mathbb{Z}_{\ge 0} \cup \{\infty\}$ by

$$R_d(h) = \begin{cases} r & \text{if } h = L_d[r], \\ \infty & \text{if } h \notin L_d, \end{cases}
\qquad
R_h(d) = \begin{cases} r & \text{if } d = L_h[r], \\ \infty & \text{if } d \notin L_h, \end{cases}$$

where lower numerical rank denotes strictly higher preference: $h \succ_d h' \iff R_d(h) < R_d(h')$, and $h \succ_d \varnothing \iff R_d(h) < \infty$. In implementation, $\infty$ is represented by the sentinel `UNACCEPTABLE = u32::MAX`.

Two rank-index storage representations are supported with identical semantics:
1. **Dense Rank Matrix** ($N \cdot M \le 5 \times 10^7$): row-major `Vec<u32>` of length $N \cdot M$ for $R_D$ and $M \cdot N$ for $R_H$, yielding $O(1)$ lookup (e.g., for $N = 20{,}000, M = 1{,}000$, each matrix occupies $80\text{ MB}$).
2. **Sparse Sorted Rank Table** ($N \cdot M > 5 \times 10^7$): per-agent sorted `(target_id, rank)` CSR slices, yielding $O\big(\sum_d |L_d| + \sum_h |L_h|\big)$ memory and $O(\log |L|)$ binary-search lookup.

### 1.3 Responsive Hospital Preferences and Choice Operator

Hospital preferences $\succ_h$ over subsets $S \subseteq D$ are **responsive** to individual preferences over $D \cup \{\varnothing\}$ (Roth, 1985):
1. $|S| > q_h \implies \varnothing \succ_h S$;
2. For all $S \subseteq D$ with $|S| < q_h$ and $d \in D \setminus S$, $S \cup \{d\} \succ_h S \iff d \succ_h \varnothing$;
3. For all $S \subseteq D$ with $|S| \le q_h$, $d \in S$, $d' \in D \setminus S$, $(S \setminus \{d\}) \cup \{d'\} \succ_h S \iff d' \succ_h d$.

The induced **responsive choice correspondence** $\mathrm{Ch}_h : 2^D \to 2^D$ selects the $\min\big(q_h, |\{d \in X : R_h(d) < \infty\}|\big)$ lowest-rank (most-preferred) acceptable doctors in $X$:

$$\mathrm{Ch}_h(X) = \underset{\substack{S \subseteq X,\; |S| \le q_h \\ \forall d \in S:\, R_h(d) < \infty}}{\arg\min} \sum_{d \in S} 2^{R_h(d)},$$

which is uniquely determined because $\succ_h$ is strict and satisfies gross substitutes (Kelso & Crawford, 1982; Roth & Sotomayor, 1990).

### 1.4 Matchings, Individual Rationality, and Stability

A **many-to-one matching** $\mu$ is a mapping $\mu : D \cup H \to 2^{D \cup H}$ satisfying:
1. $\forall d \in D$: $\mu(d) \in H \cup \{\varnothing\}$ (equivalently $|\mu(d)| \le 1$);
2. $\forall h \in H$: $\mu(h) \subseteq D$ and $|\mu(h)| \le q_h$;
3. $\forall (d, h) \in D \times H$: $\mu(d) = h \iff d \in \mu(h)$.

**Individual Rationality (IR):**
- Doctor IR: $\forall d \in D$, $\mu(d) = \varnothing$ or $R_d(\mu(d)) < \infty$.
- Hospital IR: $\forall h \in H$, $|\mu(h)| \le q_h$ and $\forall d \in \mu(h)$, $R_h(d) < \infty$.

**Blocking Pair:** A pair $(d, h) \in D \times H$ **blocks** $\mu$ if and only if:

$$R_d(h) < R_d(\mu(d)) \quad \land \quad q_h > 0 \quad \land \quad R_h(d) < \infty \quad \land \quad \Big(|\mu(h)| < q_h \;\lor\; R_h(d) < \max_{d' \in \mu(h)} R_h(d')\Big),$$

where $R_d(\varnothing) \equiv \infty$. A matching $\mu$ is **stable** ($\mu \in \mathcal{S}(\mathcal{M})$) if and only if it is individually rational and admits zero blocking pairs.

### 1.5 Tarski Fixed-Point Lattice and Rothblum Linear Program

The set of stable matchings $\mathcal{S}(\mathcal{M})$ is non-empty and forms a complete distributive lattice under the doctor-consensus partial order $\mu \succeq_D \mu' \iff \forall d \in D,\; \mu(d) \succeq_d \mu'(d)$ (Knuth, 1976; Roth & Sotomayor, 1990). Its supremum is the **doctor-optimal** stable matching $\mu_D$ and its infimum is the **hospital-optimal** stable matching $\mu_H$, which reverses order for hospitals ($\mu_H \succeq_H \mu \succeq_H \mu_D$).

Equivalently, by Rothblum (1992, Theorem 1), define the **stability polytope** $\mathcal{P}_{\mathrm{stab}}(\mathcal{M}) \subset \mathbb{R}^{N \times M}$ over fractional assignments $x = (x_{d,h})_{d \in D, h \in H}$:

$$\begin{aligned}
\sum_{h \in L_d} x_{d,h} &\le 1 && \forall d \in D, \\
\sum_{d \in L_h} x_{d,h} &\le q_h && \forall h \in H, \\
q_h \sum_{h' : R_d(h') \le R_d(h)} x_{d,h'} + \sum_{d' : R_h(d') < R_h(d)} x_{d',h} &\ge q_h && \forall (d, h) \in E_{\mathrm{acc}} \text{ with } q_h > 0, \\
x_{d,h} &\ge 0 && \forall (d, h) \in E_{\mathrm{acc}}, \\
x_{d,h} &= 0 && \forall (d, h) \notin E_{\mathrm{acc}}.
\end{aligned}$$

Every extreme point of $\mathcal{P}_{\mathrm{stab}}(\mathcal{M})$ is integral ($x_{d,h} \in \{0, 1\}$) and corresponds bijectively to a stable matching $\mu \in \mathcal{S}(\mathcal{M})$ (Rothblum, 1992 for one-to-one markets; Baïou & Balinski, 2000, Theorem 5 for many-to-one responsive admissions; `solve_rothblum_lp` equivalently expands each hospital $h$ into $q_h$ unit-capacity clones per Roth & Sotomayor, 1990, Theorem 5.13). Maximizing the linear objective $\sum_{(d,h)} w_{d,h} x_{d,h}$ over $\mathcal{P}_{\mathrm{stab}}$ with strictly decreasing doctor weights yields $\mu_D$, while maximizing hospital weights yields $\mu_H$.

---

## 2. Gale-Shapley (1962) Deferred Acceptance (DA) with Arbitrary Quotas

### 2.1 Doctor-Proposing Deferred Acceptance (DPDA)

**State Variables:**
- Proposal cursor $p_d \in \{0, \dots, |L_d|\}$ for each $d \in D$, initialized to $p_d = 0$.
- Tentative match assignment $\mu(d) \in H \cup \{\varnothing\}$, initialized to $\varnothing$.
- Queue (FIFO or deterministic index stack) of unmatched doctors with remaining proposals: $F = \{d \in D : |L_d| > 0\}$. Note that by the **Order Independence Theorem** (Dubins & Freedman, 1981; Roth & Sotomayor, 1990), the terminal matching $\mu_D$ is strictly invariant to the order in which free doctors are popped from $F$.
- For each hospital $h \in H$ with $q_h > 0$, a binary **max-heap** $\mathcal{H}_h$ storing pairs $(R_h(d), d)$ of tentatively held doctors, ordered so the root holds the **worst-ranked** (largest $R_h(d)$) tentative doctor in $\mu(h)$, with $|\mathcal{H}_h| \le q_h$.

**Transition Step:** While $F \neq \emptyset$, pop doctor $d$ from $F$:
1. If $p_d \ge |L_d|$, $d$ remains permanently unmatched; continue.
2. Let $h = L_d[p_d]$ and increment $p_d \leftarrow p_d + 1$.
3. Evaluate acceptability and capacity:
   - If $q_h = 0$ or $R_h(d) = \infty$: reject $d$; if $p_d < |L_d|$, push $d$ back onto $F$.
   - Else if $|\mathcal{H}_h| < q_h$: push $(R_h(d), d)$ into $\mathcal{H}_h$ and set $\mu(d) = h$.
   - Else ($|\mathcal{H}_h| = q_h > 0$): peek root $(r_{\max}, d_{\max})$ of $\mathcal{H}_h$.
     - If $R_h(d) < r_{\max}$: pop $(r_{\max}, d_{\max})$ from $\mathcal{H}_h$, set $\mu(d_{\max}) = \varnothing$, push $(R_h(d), d)$ into $\mathcal{H}_h$, set $\mu(d) = h$; if $p_{d_{\max}} < |L_{d_{\max}}|$, push $d_{\max}$ onto $F$.
     - Else ($R_h(d) > r_{\max}$): reject $d$; if $p_d < |L_d|$, push $d$ back onto $F$.

**Termination & Invariants:**
- Monotonicity: each doctor's cursor $p_d$ strictly increases on every proposal, so total proposals $P \le \sum_{d \in D} |L_d| \le NM$.
- Each hospital's tentative threshold $r_{\max}$ is weakly decreasing once $|\mathcal{H}_h| = q_h$.
- **Theorem (Gale & Shapley, 1962; Roth, 1985):** DPDA terminates in finite steps with the unique **doctor-optimal** stable matching $\mu_D \in \mathcal{S}(\mathcal{M})$: $\forall \mu \in \mathcal{S}(\mathcal{M}),\; \forall d \in D,\; \mu_D(d) \succeq_d \mu(d)$.
- **Strategy-Proofness (Dubins & Freedman, 1981; Roth, 1982):** Truthful reporting of $L_d$ is a weakly dominant strategy for every single doctor $d \in D$.
- **Rural Hospitals Theorem (Roth, 1986):** For all $\mu, \mu' \in \mathcal{S}(\mathcal{M})$ and all $h \in H$:
  1. $|\mu(h)| = |\mu'(h)|$;
  2. If $|\mu(h)| < q_h$, then $\mu(h) = \mu'(h)$ (exact identical set of assigned doctors);
  3. The set of unmatched doctors $\{d \in D : \mu(d) = \varnothing\}$ is invariant across all $\mu \in \mathcal{S}(\mathcal{M})$.

**Complexity:**
- Time: $O\Big(\sum_{d \in D} |L_d| \log(\max_h q_h + 1)\Big)$ with $O(1)$ rank lookup; reduces to $O\big(\sum_d |L_d|\big)$ when all $q_h \le 1$.
- Space: $O\big(N + M + Q + \text{rank index}\big)$.

### 2.2 Hospital-Proposing Deferred Acceptance (HPDA)

**State Variables:**
- Proposal cursor $p_h \in \{0, \dots, |L_h|\}$ and current fill count $f_h = |\mu(h)| \le q_h$ for each $h \in H$.
- Tentative assignment $\mu(d) \in H \cup \{\varnothing\}$ with cached rank $r_d = R_d(\mu(d))$ for each $d \in D$.
- Active queue $A = \{h \in H : q_h > 0 \land |L_h| > 0\}$ of under-filled hospitals with remaining candidates.

**Transition Step:** While $A \neq \emptyset$, pop hospital $h$ from $A$:
1. While $f_h < q_h$ and $p_h < |L_h|$:
   - Let $d = L_h[p_h]$ and increment $p_h \leftarrow p_h + 1$.
   - Look up $r = R_d(h)$. If $r = \infty$, $d$ rejects $h$; continue.
   - If $\mu(d) = \varnothing$: assign $\mu(d) = h$, $r_d = r$, $f_h \leftarrow f_h + 1$.
   - Else if $r < r_d$: let $h_{\mathrm{old}} = \mu(d)$; assign $\mu(d) = h$, $r_d = r$, $f_h \leftarrow f_h + 1$, decrement $f_{h_{\mathrm{old}}} \leftarrow f_{h_{\mathrm{old}}} - 1$; if $p_{h_{\mathrm{old}}} < |L_{h_{\mathrm{old}}}|$ and $h_{\mathrm{old}} \notin A$, push $h_{\mathrm{old}}$ onto $A$.
   - Else ($r > r_d$): $d$ rejects $h$.

**Properties & Complexity:**
- Produces the unique **hospital-optimal** (and **doctor-pessimal**) stable matching $\mu_H \in \mathcal{S}(\mathcal{M})$ under responsive preferences.
- **No heap required** on the doctor side (every doctor has capacity 1): exact worst-case time $O\big(\sum_{h \in H} |L_h|\big) \le O(NM)$ with $O(1)$ rank lookup.
- **Incentive Warning (Roth, 1985):** Unlike DPDA for doctors, HPDA is **not** strategy-proof for hospitals whenever $\max_h q_h \ge 2$; hospitals may profitably misreport preferences or quotas.

### 2.3 Validation and Edge Cases for DA

| Edge Case | Required Behavior |
|---|---|
| $N = 0$ or $M = 0$ | Valid empty matching: 0 matched pairs, 0 blocking pairs, `is_stable = true`. |
| $q_h = 0$ | Hospital $h$ accepts no proposals, receives $\mu(h) = \emptyset$, and cannot participate in any blocking pair. |
| Empty $L_d$ or $L_h$ | Agent never proposes / accepts; remains unmatched with 0 IR violations. |
| Asymmetric acceptability ($h \in L_d, d \notin L_h$) | Proposal rejected immediately without error; pair cannot block. |
| Duplicate entry in $L_d$ or $L_h$ | Rejected at market validation with `MatchmedError::DuplicatePreference`. |
| Out-of-bounds ID ($h \ge M$ or $d \ge N$) | Rejected at market validation with `MatchmedError::InvalidAgentId`. |

---

## 3. Roth & Peranson (1999) NRMP Couples Matching Algorithm

### 3.1 Couples Market Model

Partition the applicant set $D$ into disjoint subsets of **single doctors** $S$ and **couples** $C = \{0, 1, \dots, K-1\}$:

$$D = S \;\sqcup\; \bigsqcup_{c \in C} \big\{d_c^{(1)}, d_c^{(2)}\big\}, \qquad d_c^{(1)} \neq d_c^{(2)}, \qquad N = |S| + 2K.$$

- Each single doctor $s \in S$ has a strict preference list $L_s$ over $H$.
- Each couple $c = (d_c^{(1)}, d_c^{(2)}) \in C$ has a strict preference list $L_c$ over distinct ordered position pairs

  $$(h_1, h_2) \in \big((H \cup \{\varnothing\}) \times (H \cup \{\varnothing\})\big) \setminus \{(\varnothing, \varnothing)\},$$

  where:
  - $(h_1, h_2)$ with $h_1 \neq h_2$ assigns $d_c^{(1)}$ to $h_1$ and $d_c^{(2)}$ to $h_2$;
  - $(h, h)$ assigns both partners to the same hospital $h$ (feasible only if $q_h \ge 2$);
  - $(h_1, \varnothing)$ or $(\varnothing, h_2)$ assigns one partner to a hospital and leaves the other unmatched.
- Each hospital $h \in H$ holds strict responsive preferences $\succ_h$ over individual doctors $D$ (both single doctors and individual members of couples).

### 3.2 Exact Stability Conditions with Couples

A matching $\mu$ is **individually rational** for $\mathcal{M}_C$ if:
1. Every $s \in S$ satisfies $\mu(s) \in L_s \cup \{\varnothing\}$;
2. Every $c = (d_1, d_2) \in C$ satisfies $(\mu(d_1), \mu(d_2)) \in L_c \cup \{(\varnothing, \varnothing)\}$;
3. Every $h \in H$ satisfies $|\mu(h)| \le q_h$ and $\forall d \in \mu(h),\; R_h(d) < \infty$.

A matching $\mu$ is **stable** if it is individually rational and admits neither a single blocking pair nor a couple blocking coalition (Roth, 1984; Klaus & Klijn, 2005):

1. **Single blocking pair** $(s, h)$ for $s \in S, h \in H$: identical to Section 1.4.
2. **Couple blocking coalition** $(c, (h_1, h_2))$ for $c = (d_1, d_2) \in C$ and $(h_1, h_2) \in L_c$:
   - Strict improvement for the couple: $R_c(h_1, h_2) < R_c(\mu(d_1), \mu(d_2))$.
   - Define the **post-departure cohort** of any hospital $h \in H$ when couple $c$ vacates its current assignment(s):
     $$\tilde{\mu}_c(h) = \mu(h) \setminus \{d_1, d_2\}.$$
   - Feasibility at target hospital(s) decomposes exhaustively into three mutually exclusive cases:
     - **Case A (Distinct hospitals, $h_1 \in H,\; h_2 \in H,\; h_1 \neq h_2$):**
       $$d_1 \in \mathrm{Ch}_{h_1}\!\big(\tilde{\mu}_c(h_1) \cup \{d_1\}\big) \quad \land \quad d_2 \in \mathrm{Ch}_{h_2}\!\big(\tilde{\mu}_c(h_2) \cup \{d_2\}\big).$$
     - **Case B (Same hospital, $h_1 = h_2 = h \in H$):**
       $$\{d_1, d_2\} \subseteq \mathrm{Ch}_h\!\big(\tilde{\mu}_c(h) \cup \{d_1, d_2\}\big)$$
       (requiring $q_h \ge 2$, $R_h(d_1) < \infty$, $R_h(d_2) < \infty$).
     - **Case C (Single-partner placement, $h_1 \in H, h_2 = \varnothing$ or $h_1 = \varnothing, h_2 \in H$):**
       $$d_1 \in \mathrm{Ch}_{h_1}\!\big(\tilde{\mu}_c(h_1) \cup \{d_1\}\big) \quad \text{(respectively } d_2 \in \mathrm{Ch}_{h_2}\!\big(\tilde{\mu}_c(h_2) \cup \{d_2\}\big)\text{)}.$$

Defining via $\tilde{\mu}_c(h)$ handles self-displacement cleanly when one partner remains at the same hospital ($h_1 = \mu(d_1)$ while $h_2 \neq \mu(d_2)$) or when partners swap hospitals ($h_1 = \mu(d_2), h_2 = \mu(d_1)$).

### 3.3 Non-Existence of Stable Matchings (Roth, 1984)

When couples have complementary preferences over hospital pairs, $\mathcal{S}(\mathcal{M}_C)$ can be **empty** (Roth, 1984, Theorem 1). The canonical minimal counterexample has 1 couple $c = (d_1, d_2)$, 1 single $s$, and 2 hospitals $h_1, h_2$ ($q_{h_1} = q_{h_2} = 1$):
- $L_c = \big((h_1, h_2)\big)$ (wants co-location only);
- $L_s = (h_1, h_2)$;
- $L_{h_1} = (d_1, s)$, $L_{h_2} = (s, d_2)$.

Checking all feasible IR matchings:
- $\mu_1$: $c \to (h_1, h_2), s \to \varnothing$ is blocked by $(s, h_2)$ since $s \succ_{h_2} d_2$;
- $\mu_2$: $s \to h_2, c \to (\varnothing, \varnothing)$ is blocked by $(s, h_1)$ since $h_1 \succ_s h_2$ and $h_1$ is vacant;
- $\mu_3$: $s \to h_1, c \to (\varnothing, \varnothing)$ is blocked by $(c, (h_1, h_2))$ since $d_1 \succ_{h_1} s$ and $h_2$ is vacant.

Because $\mathcal{S}(\mathcal{M}_C)$ may be empty (or sequential proposal paths may cycle even when a stable matching exists), a production NRMP algorithm requires explicit **unstable-chain resolution** and **cycle detection**.

### 3.4 Roth-Peranson (1999) Sequential Algorithm with Unstable-Chain Resolution

The algorithm extends Roth & Peranson (1999, Section II & Appendix A) in two phases plus cycle-guarded restarts:

#### Phase 1: Base Singles Match
Run exact Doctor-Proposing DA on the single-doctor submarket $(S, H, \succ_S, \succ_H|_S, q)$ to obtain tentative stable matching $\mu^{(0)}$ on $S$ and proposal cursors $p_s$ for all $s \in S$. All active applicants $A \leftarrow S$.

#### Phase 2: Sequential Couple Insertion and Unstable-Chain Resolution
Iterate through couples $c \in C$ in the configured insertion order $\pi$ (input order, reverse order, or deterministic permutation):
1. Add $c$ to active set $A \leftarrow A \cup \{c\}$, initialize cursor $p_c = 0$, and push `Applicant::Couple(c)` onto the active proposal stack $\Sigma$.
2. **Proposal & Displacement Loop** (while $\Sigma$ is non-empty or the vacancy set $V \subseteq H$ is non-empty):
   - **Step 2a (Process stack $\Sigma$):** Pop applicant $a$ from $\Sigma$.
     - If $a = \text{Single}(s)$ and currently unmatched: advance $p_s$ until $h = L_s[p_s]$ tentatively holds $s$ (or $p_s = |L_s|$). If $h$ was at capacity $q_h$, evict the worst-ranked doctor $d_{\mathrm{out}} \in \mu(h)$:
       - If $d_{\mathrm{out}} \in S$: set $\mu(d_{\mathrm{out}}) = \varnothing$ and push `Single(d_out)` onto $\Sigma$.
       - If $d_{\mathrm{out}}$ belongs to matched couple $c' = (d_1', d_2')$ currently matched to $(h_1', h_2')$: **withdraw the entire couple $c'$**. Remove $d_{\mathrm{out}}$ from its hospital AND remove the other partner $d_{\mathrm{other}}'$ from its hospital $h_{\mathrm{other}}'$. Record $h_{\mathrm{other}}'$ in the **vacancy set** $V$ (since removing $d_{\mathrm{other}}'$ lowers the admission threshold at $h_{\mathrm{other}}'$, potentially creating new blocking opportunities for previously rejected active applicants!). Push `Couple(c')` onto $\Sigma$.
     - If $a = \text{Couple}(c)$ with $c = (d_1, d_2)$ and currently unmatched: advance $p_c$ over $(h_1, h_2) = L_c[p_c]$ until joint feasibility holds under Cases A, B, or C (Section 3.2) or $p_c = |L_c|$:
       - Verify simultaneous acceptance at $h_1$ and $h_2$ (handling $h_1 = h_2$ by testing both $d_1, d_2$ against the top-$q_h$ threshold simultaneously before mutating state).
       - Commit tentative assignment $(h_1, h_2)$ for $c$.
       - Collect all displaced doctors (0, 1, or 2 doctors across $h_1, h_2$). For each displaced single, unmatch and push onto $\Sigma$. For each displaced couple member of $c' \neq c$, withdraw $c'$ in full, add the partner's vacated hospital(s) to $V$, and push `Couple(c')` onto $\Sigma$.
   - **Step 2b (Unstable-Chain / Vacancy Resolution):** Whenever $\Sigma$ becomes empty and $V \neq \emptyset$:
     - Drain $V$ and scan all active applicants $a \in A$ that can form a blocking pair/coalition involving any hospital $h \in V$ (i.e., an entry strictly preferred to $a$'s current assignment whose target hospital lies in $V$ and would now accept $a$).
     - Select the deterministic first blocking applicant $a^*$, withdraw $a^*$ from its current match (adding its vacated hospital(s) to $V$), reset its proposal cursor $p_{a^*}$ to the earliest blocking position involving $V$ (or $0$), and push $a^*$ onto $\Sigma$.
     - Repeat Step 2a–2b until both $\Sigma = \emptyset$ and $V = \emptyset$ (no blocking pairs exist among active applicants $A$).

#### Cycle Detection and Order-Permutation Restarts
- At each state transition (Step 2b boundary and every chain withdrawal), compute a 64-bit Zobrist / FNV-1a fingerprint of the current matching assignment vector $\mu$ combined with active cursor state, inserting into a `HashSet<u64>`.
- If a state hash repeats OR `chain_steps` reaches `max_chain_steps`:
  - Flag `cycle_detected = true` and halt the current attempt cleanly (never looping infinitely).
  - If `restarts_used < max_restarts`, generate the next deterministic couple insertion order $\pi^{(r)}$ via `SplitMix64`/`Xoshiro256PlusPlus` and rerun Phase 2 (following the Roth & Peranson 1999 order-sensitivity protocol).
- After termination, execute the exact couples stability verifier (Section 5) and return `RothPeransonStatus::Stable` (0 blocking pairs/coalitions), `ConvergedWithBlockingPairs(count)`, or `CycleLimitReached`.

**Complexity:**
- Phase 1: $O\big(\sum_{s \in S} |L_s| \log(\max_h q_h + 1)\big)$.
- Phase 2: In empirical NRMP-scale markets with short preference lists ($k \ll M$) and small couple share ($2K / N \approx 5\%$), Kojima, Pathak & Roth (2013) prove that vacancy chains terminate with high probability in $O(K \cdot \bar{k}_c)$ steps; worst-case steps are strictly bounded by `max_chain_steps`.

---

## 4. Top Trading Cycles (TTC)

### 4.1 Shapley-Scarf (1974) Housing & Paired Kidney Exchange TTC

**Model:** A set of $N$ agents (patient-donor pairs) $P = \{0, 1, \dots, N-1\}$. Each agent $i \in P$ brings an indivisible endowment $e_i$ (house or incompatible/compatible living donor kidney) and holds strict preferences $\succ_i$ over acceptable endowments $E_i \subseteq P$, encoded as ordered list $L_i = (j_{i,0}, \dots, j_{i,k_i - 1})$.
- In **Shapley-Scarf housing mode** (`allow_self_endowment = true`), $i \in L_i$ is always appended as the outside-option floor if not already ranked higher, ensuring every agent is individually rational ($\mu(i) \succeq_i i$).
- In **Kidney Exchange mode** (`allow_self_endowment = false`), $E_i$ reflects blood-type (ABO) and HLA tissue compatibility ($j \in L_i$ iff donor $j$ is biologically compatible with patient $i$); an incompatible own donor is omitted ($i \notin L_i$), so unmatched agents receive $\varnothing$.

*Complexity Boundary Note:* Unrestricted-length TTC finds the exact unique core allocation in linear time. In clinical kidney exchange with a hard maximum cycle-length constraint $K_{\max} \ge 3$, maximum-cardinality cycle packing is NP-hard (Abraham, Blum & Sandholm, 2007). `matchmed-core` implements exact unrestricted Shapley-Scarf TTC (Roth, Sönmez & Ünver, 2004).

**Linear-Time Pointer-Graph Algorithm:**
Maintain active mask `active[i] = true`, preference cursor `ptr[i] = 0`, and visit stamp `stamp[i] = 0` (`u32`). For each round:
1. Advance `ptr[i]` for active agent $i$ until `active[L_i[ptr[i]]]` holds; if `ptr[i] == |L_i|`, mark `active[i] = false` (agent exits unmatched; dead-end pruning).
2. For each remaining active agent $i$ with `stamp[i] == 0`, increment global `current_stamp` and follow the unique outgoing edge $u \leftarrow f(u) = L_u[\text{ptr}[u]]$:
   - If $u$ reaches a dead end (inactive target after advancing pointer): mark $u$ inactive and unwind.
   - If `stamp[u] == current_stamp`: we closed a directed cycle $C = (u \to f(u) \to \dots \to u)$! Record $C$, assign $\mu(v) = f(v)$ for every $v \in C$, and set `active[v] = false` for all $v \in C$.
   - If `0 < stamp[u] < current_stamp`: walk merges into a previously explored path whose cycle was already resolved (no new cycle on this walk); stop.
3. Repeat until no active agents remain.

**Theoretical Guarantees:**
- **Complexity:** Each preference list entry is inspected at most once across the entire algorithm: **exact $O\big(N + \sum_{i=0}^{N-1} |L_i|\big)$ time** and $O(N)$ auxiliary space.
- **Pareto Efficiency:** Every TTC outcome is Pareto efficient (no reallocation can strictly improve one agent without harming another).
- **Unique Core Allocation (Roth & Postlewaite, 1977):** Under strict preferences with `allow_self_endowment = true`, TTC computes the unique allocation in the strict core.
- **Strategy-Proofness (Roth, 1982):** Truthful reporting of $L_i$ is a dominant strategy.

### 4.2 Abdulkadiroğlu & Sönmez (2003, AER) Multi-Unit Priority School Choice TTC

**Model:** Students (applicants) $D = \{0, \dots, N-1\}$ with strict preference lists $L_d$ over schools $H = \{0, \dots, M-1\}$; schools $h \in H$ with capacities $q_h \in \mathbb{Z}_{\ge 0}$ and strict priority lists $L_h$ over acceptable students $D$.

**Bipartite Pointer-Graph Algorithm with Incomplete-List Dead-End Pruning:**
Initialize remaining student mask `active_d[d] = !L_d.is_empty()`, remaining hospital slots `rem_q[h] = q_h`, active hospital mask `active_h[h] = q_h > 0 && !L_h.is_empty()`, and cursors `ptr_d[d] = 0`, `ptr_h[h] = 0`.
1. Define dynamic pointers:
   - `next_hospital(d)`: advance `ptr_d[d]` past inactive hospitals; if exhausted, set `active_d[d] = false` and return `None`.
   - `next_student(h)`: advance `ptr_h[h]` past inactive students; if exhausted, set `active_h[h] = false` and return `None`.
2. In each round, construct/traverse the bipartite functional digraph on $V = D_{\mathrm{active}} \sqcup H_{\mathrm{active}}$ (encode student $d$ as vertex $d \in [0, N)$ and hospital $h$ as vertex $N + h \in [N, N+M)$):
   - Follow alternating edges $d \to h = \text{next\_hospital}(d) \to d' = \text{next\_student}(h) \to \dots$.
   - If any vertex along the walk returns `None` (dead end due to incomplete preference/priority lists), mark that vertex inactive immediately and restart traversal from the remaining active nodes.
   - Whenever a vertex is revisited within the current walk stamp, extract the alternating directed cycle $(d_0 \to h_0 \to d_1 \to h_1 \to \dots \to d_{r-1} \to h_{r-1} \to d_0)$:
     - Assign $\mu(d_k) = h_k$ for all $k = 0, \dots, r-1$;
     - Mark `active_d[d_k] = false`;
     - Decrement `rem_q[h_k] -= 1`; if `rem_q[h_k] == 0`, mark `active_h[h_k] = false`.
3. Terminate when no active student has a valid target hospital.

**Theoretical Guarantees (Abdulkadiroğlu & Sönmez, 2003, Propositions 1–2):**
- **Complexity:** Amortized $O\big(N + M + \sum_{d \in D} |L_d| + \sum_{h \in H} |L_h|\big)$ time; every preference/priority cursor advances monotonically.
- **Pareto Efficiency & Strategy-Proofness:** School-choice TTC is Pareto efficient and strategy-proof for students.
- **Efficiency vs. Stability Trade-Off:** Unlike DPDA, school-choice TTC does not eliminate justified envy (blocking pairs may exist when a high-priority student trades away her priority at school $h$ to a lower-priority student). Running the Section 5 stability verifier on `school_choice_ttc` output quantifies the exact justified-envy count on any market instance.

---

## 5. Exact $O(N \cdot M)$ Blocking-Pair and Couple-Coalition Verifier

### 5.1 Structural Validity and Individual Rationality Audit

Given market $\mathcal{M}$ (or $\mathcal{M}_C$) and candidate matching $\mu$:
1. **Dimension & Bijection Consistency:** Check `doctor_match.len() == N`, `hospital_matches.len() == M`, every $h = \mu(d)$ satisfies $h < M$ and $d \in \mu(h)$, every $d \in \mu(h)$ satisfies $\mu(d) = h$ with no duplicate $d$ inside $\mu(h)$.
2. **Capacity Audit:** Check $|\mu(h)| \le q_h$ for every $h \in H$.
3. **Individual Rationality Audit:** Check $R_d(\mu(d)) < \infty$ (singles), $R_c(\mu(d_1), \mu(d_2)) < \infty$ (couples), and $R_h(d) < \infty$ for all matched pairs.

### 5.2 Exact $O(N \cdot M)$ Single Blocking-Pair Enumeration

Precompute for every hospital $h \in H$ in $O\big(\sum_h |\mu(h)|\big) = O(N)$ time:
- $f_h = |\mu(h)|$;
- $w_h^{(1)} = \max_{d' \in \mu(h)} R_h(d')$ when $f_h > 0$.

For each single doctor $d \in S$:
- Determine threshold rank $r_{\mathrm{cur}} = R_d(\mu(d))$ (equal to $|L_d|$ if unmatched).
- Scan $r = 0, 1, \dots, r_{\mathrm{cur}} - 1$ with $h = L_d[r]$:
  - Skip if $q_h = 0$ or $R_h(d) = \infty$.
  - Record blocking pair $(d, h)$ iff $f_h < q_h$ or $R_h(d) < w_h^{(1)}$.

Total pairs examined is $\sum_{d \in S} r_{\mathrm{cur}}(d) \le \sum_{d \in S} |L_d| \le N \cdot M$, with $O(1)$ work per pair under dense rank lookup.

### 5.3 Exact $O(1)$-per-Entry Couple Blocking-Coalition Theorem

For each hospital $h \in H$, precompute in $O(N)$ total time its **three worst-ranked matched doctors** (highest rank indices) in descending rank order:

$$\big(w_h^{(1)}, d_h^{(1)}\big), \quad \big(w_h^{(2)}, d_h^{(2)}\big), \quad \big(w_h^{(3)}, d_h^{(3)}\big), \qquad w_h^{(1)} > w_h^{(2)} > w_h^{(3)},$$

(recording only as many entries as $|\mu(h)|$, up to 3).

**Proposition (Exact $O(1)$ Post-Departure Choice Test):**
Consider couple $c = (d_1, d_2)$ evaluating a strictly preferred candidate pair $(h_1, h_2) \succ_c (\mu(d_1), \mu(d_2))$. For any hospital $h$, let $r_c(h) = |\mu(h) \cap \{d_1, d_2\}| \in \{0, 1, 2\}$, post-departure fill $\tilde{f}_h = f_h - r_c(h)$, and post-departure vacancy count $v_h = q_h - \tilde{f}_h$. Let $\tilde{w}_h^{(1)}$ be the largest rank among the cached top-3 worst pairs of $h$ whose doctor ID is not in $\{d_1, d_2\}$ (which exists whenever $\tilde{f}_h \ge 1$, because at most 2 doctors belong to $\{d_1, d_2\}$). Then:
1. **Single-partner acceptance** ($d \in \{d_1, d_2\}$ applying to $h$):
   $$d \in \mathrm{Ch}_h\!\big(\tilde{\mu}_c(h) \cup \{d\}\big) \iff q_h \ge 1 \;\land\; R_h(d) < \infty \;\land\; \Big(v_h \ge 1 \;\lor\; R_h(d) < \tilde{w}_h^{(1)}\Big).$$
2. **Same-hospital joint acceptance** ($h_1 = h_2 = h$): let $b = \max(R_h(d_1), R_h(d_2))$ (and $a = \min(R_h(d_1), R_h(d_2)) < b$). Then:
   $$\{d_1, d_2\} \subseteq \mathrm{Ch}_h\!\big(\tilde{\mu}_c(h) \cup \{d_1, d_2\}\big) \iff q_h \ge 2 \;\land\; b < \infty \;\land\; \begin{cases} \text{true} & \text{if } v_h \ge 2, \\ b < \tilde{w}_h^{(1)} & \text{if } v_h = 1, \\ b < w_h^{(2)} & \text{if } v_h = 0. \end{cases}$$

*Proof of Case $v_h = 0$:* When $v_h = 0$, necessarily $f_h = q_h \ge 2$ and $r_c(h) = 0$, so $\tilde{\mu}_c(h) = \mu(h)$ has sorted ascending ranks $u_1 < u_2 < \dots < u_{q_h - 1} < u_{q_h}$ where $u_{q_h - 1} = w_h^{(2)}$ and $u_{q_h} = w_h^{(1)}$. Both $a < b$ lie among the $q_h$ smallest ranks of $\{u_1, \dots, u_{q_h}, a, b\}$ if and only if strictly fewer than $q_h$ elements of $\{u_1, \dots, u_{q_h}, a\}$ are smaller than $b$. Since $a < b$, this holds iff $|\{j : u_j < b\}| \le q_h - 2 \iff b < u_{q_h - 1} = w_h^{(2)}$. $\blacksquare$

Thus verifying all couple coalitions takes exact $O\big(\sum_{c \in C} |L_c|\big)$ time with $O(1)$ work per ranked pair.

---

## 6. Parallel Monte Carlo Market-Thickness & Strategic-Truncation Simulator

### 6.1 Random Utility Preference Generation & Empirical Quota Calibration

Let hospital capacities $q \in \mathbb{Z}_{\ge 1}^M$ be either supplied directly or calibrated from empirical hospital/provider volume counts $v_0, \dots, v_{M-1} > 0$ (e.g., CMS FY 2024 provider episode stays in `cms_hrrp_real.csv`) scaled to target total capacity $Q \ge M$ via **Hamilton's largest-remainder apportionment**:

$$q_h^{\mathrm{raw}} = 1 + (Q - M)\frac{v_h}{\sum_{j=0}^{M-1} v_j}, \qquad q_h = \lfloor q_h^{\mathrm{raw}} \rfloor + \mathbb{I}\!\left[h \text{ among top } \Big(Q - \sum_j \lfloor q_j^{\mathrm{raw}} \rfloor\Big) \text{ remainders } (q_h^{\mathrm{raw}} - \lfloor q_h^{\mathrm{raw}} \rfloor)\right],$$

with deterministic tie-breaking by smaller $h$, guaranteeing exact $\sum_{h=0}^{M-1} q_h = Q$ and $q_h \ge 1$.

Latent utilities for replication $b \in \{0, \dots, B-1\}$ follow a correlated vertical-horizontal random utility model (Ashlagi, Kanoria & Leshno, 2017; Coles & Shorrer, 2014):
- Common vertical components $\theta_h \sim \mathcal{N}(0, 1)$ (or standardized empirical log-volume/rate index) and $\phi_d \sim \mathcal{N}(0, 1)$;
- Idiosyncratic shocks $\varepsilon_{d,h}, \eta_{h,d} \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, 1)$ (or $\mathrm{Gumbel}(0, 1)$ scaled by $\sqrt{6}/\pi$ for unit variance);
- Doctor utility over hospital $h$:
  $$U_{d,h} = \alpha_D \theta_h + \sqrt{1 - \alpha_D^2}\,\varepsilon_{d,h}, \qquad \alpha_D \in [0, 1];$$
- Hospital utility over doctor $d$:
  $$V_{h,d} = \alpha_H \phi_d + \sqrt{1 - \alpha_H^2}\,\eta_{h,d}, \qquad \alpha_H \in [0, 1];$$
- Doctor $d$ ranks its top $k_d$ hospitals by descending $U_{d,h}$ (partial selection in $O(M + k_d \log k_d)$); hospital $h$ ranks its top $\ell_h$ doctors by descending $V_{h,d}$ (or all doctors who rank $h$, modeling NRMP interview-constrained rank order lists).
- Couple $c = (d_1, d_2)$ utility over candidate pairs $(h_1, h_2)$ formed from the Cartesian product of each partner's top-$m_c$ individual programs:
  $$W_c(h_1, h_2) = U_{d_1, h_1} + U_{d_2, h_2} + \gamma_{\mathrm{coloc}}\,\mathbb{I}[\mathrm{region}(h_1) = \mathrm{region}(h_2)].$$

### 6.2 Market-Thickness & Core-Collapse Statistics

For each simulated market $b$, let $\mu_D^{(b)}$ and $\mu_H^{(b)}$ be the exact DPDA and HPDA matchings, with imbalance ratio $\rho = N / Q$:
1. **Core Size (Doctor Multiplicity):**
   $$\mathrm{CoreFrac}_D^{(b)} = \frac{1}{N} \sum_{d \in D} \mathbb{I}\!\left[\mu_D^{(b)}(d) \neq \mu_H^{(b)}(d)\right].$$
2. **1-Indexed Mean Matched Rank:**
   $$\bar{r}_D(\mu) = \frac{1}{|D_{\mathrm{matched}}|} \sum_{d : \mu(d) \neq \varnothing} \big(1 + R_d(\mu(d))\big), \qquad \bar{r}_H(\mu) = \frac{1}{\sum_h |\mu(h)|} \sum_{h \in H} \sum_{d \in \mu(h)} \big(1 + R_h(d)\big).$$
3. **Unmatched Rate & Fill Rate:**
   $$u_D(\mu) = 1 - \frac{|D_{\mathrm{matched}}|}{N}, \qquad \phi_H(\mu) = \frac{\sum_{h \in H} |\mu(h)|}{Q}.$$
4. **Ashlagi-Kanoria-Leshno (2017) Competition Asymmetry:** Under i.i.d. uniform preferences ($\alpha_D = \alpha_H = 0$, complete lists), even a single extra applicant ($N = Q + 1$) collapses $\mathrm{CoreFrac}_D \to 0$ and shifts expected doctor rank from $\Theta(\log N)$ (short side) to $\Theta(N / \log N)$ (long side).

### 6.3 Strategic Preference Truncation Analysis

Two strategic-truncation regimes are quantified across $B$ Monte Carlo replications:
1. **Doctor Truncation under HPDA (Roth & Rothblum, 1999; Coles & Shorrer, 2014):**
   - For a sampled doctor $d$ matched under truthful HPDA to $\mu_H(d)$, test truncated list $L_d^{(\tau)} = L_d[0..\tau]$ for $\tau < R_d(\mu_H(d))$.
   - Note the exact theoretical characterization: a single doctor $d$ has a strictly profitable unilateral truncation under HPDA **if and only if** $\mu_D(d) \succ_d \mu_H(d)$ (i.e., $d$ has multiple stable partners!), and truncating immediately below $\mu_D(d)$ ($\tau = 1 + R_d(\mu_D(d))$) strictly improves $d$'s outcome to $\mu_D(d)$ without risk when $d$ knows $\mu_D(d)$. For an uninformed truncation fraction $\tau = \min\!\big(|L_d| - 1,\; \max(1, \lfloor \lambda |L_d| \rfloor)\big)$ evaluated across sampled doctors matched under truthful HPDA ($\mu_H(d) \neq \varnothing$), we measure both the exact gain probability $\mathbb{P}(\mu_H^{(\tau)}(d) \succ_d \mu_H(d) \mid \mu_H(d) \neq \varnothing)$ and the induced unmatch risk $\mathbb{P}(\mu_H^{(\tau)}(d) = \varnothing \mid \mu_H(d) \neq \varnothing)$.
2. **Hospital Truncation under DPDA (Kojima & Pathak, 2009):**
   - For a sampled hospital $h$ matched under truthful DPDA to $\mu_D(h)$, test truncated list $L_h^{(\tau)} = L_h[0..\tau]$ (dropping the worst-ranked tail of $\mu_D(h)$ or immediately above the worst matched doctor).
   - Measure profitable manipulation indicator $\mathbb{I}[\text{strictly better cohort}]$ and rank improvement $\Delta \bar{r}_h = \bar{r}_h(\mu_D) - \bar{r}_h(\mu_D^{(\tau)})$, empirically testing Kojima & Pathak's (2009) vanishing-manipulation theorem ($\hat{p}_{\mathrm{manip}} \to 0$ as $M \to \infty$ with bounded $k_d$).

### 6.4 Parallel Architecture, Deterministic Substreams, and Statistical Precision

- **Deterministic Thread-Invariant PRNG:** Replication $b \in \{0, \dots, B-1\}$ initializes its private `Xoshiro256PlusPlus` generator via `SplitMix64(base_seed ^ b.wrapping_mul(0x9E3779B97F4A7C15))`. Work partitions across $W$ OS threads via `std::thread::scope`. Because each replication's RNG state depends solely on `(base_seed, b)` and results are reduced in canonical index order, every aggregate statistic is **bit-for-bit identical** regardless of thread count $W$.
- **Chan-Golub-LeVeque (1979/1983) Parallel Welford Variance:**
  For each thread shard $A$ with count $n_A$, mean $\bar{x}_A$, and sum of squared deviations $M_{2,A} = \sum_{i \in A} (x_i - \bar{x}_A)^2$:
  $$n_{AB} = n_A + n_B, \qquad \delta = \bar{x}_B - \bar{x}_A, \qquad \bar{x}_{AB} = \bar{x}_A + \delta\frac{n_B}{n_{AB}}, \qquad M_{2,AB} = M_{2,A} + M_{2,B} + \delta^2\frac{n_A n_B}{n_{AB}}.$$
  Unbiased sample variance uses exact Bessel degrees-of-freedom correction $df = B - 1$:
  $$s^2 = \frac{M_2}{B - 1}, \qquad \mathrm{SE}(\bar{x}) = \frac{s}{\sqrt{B}}, \qquad \mathrm{CI}_{95\%}(\bar{x}) = \bar{x} \pm t_{B-1,\, 0.975}\,\mathrm{SE}(\bar{x}).$$
- **Kahan-Babuška-Neumaier Compensated Summation:** Used for rank sums, utility sums, and inner products in `linalg.rs` to eliminate $O(n \epsilon_{\mathrm{mach}})$ drift.
- **Wilson Score 95% Confidence Interval for Proportions** (blocking-free rate, profitable truncation rate $\hat{p} = k / B$):
  $$\mathrm{CI}_{\mathrm{Wilson}} = \frac{\hat{p} + \frac{z^2}{2B} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{B} + \frac{z^2}{4B^2}}}{1 + \frac{z^2}{B}}, \qquad z = 1.959963984540054.$$
  Avoids degenerate zero-width intervals at $\hat{p} \in \{0, 1\}$.
- **Log-Sum-Exp Stability:** For logit/Gumbel choice probabilities $P_j = \exp(u_j) / \sum_k \exp(u_k)$, compute $m = \max_k u_k$ and $\mathrm{LSE}(u) = m + \ln\sum_k \exp(u_k - m)$ to prevent IEEE-754 overflow/underflow.
- **Thickness Meta-Regression (OLS with Exact HC3 Inference):** For regressing simulation outcomes $y \in \mathbb{R}^B$ on market features $X \in \mathbb{R}^{B \times p}$ (e.g., $[1, \ln N, \rho, \alpha_D]$), factor $X = Q_1 R$ via in-place thin Householder QR ($O(Bp^2)$ time, $O(Bp)$ memory, conditioning $O(\kappa(X))$ rather than $O(\kappa(X)^2)$ from normal equations), compute $\hat{\beta} = R^{-1} Q_1^\top y$, $(X^\top X)^{-1} = R^{-1} R^{-\top}$, residual variance $\hat{\sigma}^2 = \frac{1}{B - p}\sum_{b=1}^B e_b^2$ with exact $df = B - p$, non-negative leverage $h_{bb} = \|R^{-\top} x_b\|_2^2$, and HC3 heteroskedasticity-consistent covariance:
  $$\widehat{\mathrm{Var}}_{\mathrm{HC3}}(\hat{\beta}) = (X^\top X)^{-1} \left(\sum_{b=1}^B \frac{e_b^2}{(1 - h_{bb})^2}\, x_b x_b^\top\right) (X^\top X)^{-1}.$$
  The overall $F$-test $p$-value uses the exact upper tail $I_{\mathrm{df}_2 / (\mathrm{df}_1 F + \mathrm{df}_2)}(\mathrm{df}_2 / 2, \mathrm{df}_1 / 2)$ to avoid $1 - F_{\mathrm{cdf}}$ cancellation.
- **Order-Statistic Quantiles:** Hyndman & Fan Type 7 linear interpolation at $h = p(n - 1)$ on sorted replication outputs for exact median (`p50`) and 95th percentile (`p95`).

---

## 7. Algorithmic Complexity Summary

| Algorithm | Worst-Case Time | Auxiliary Space | Exact Guarantee |
|---|---|---|---|
| Doctor-Proposing DA (DPDA) | $O\!\big(\sum_d |L_d| \log(\max_h q_h + 1)\big)$ | $O(N + M + Q + \text{rank index})$ | Unique doctor-optimal stable matching; 0 blocking pairs |
| Hospital-Proposing DA (HPDA) | $O\!\big(\sum_h |L_h|\big) \le O(NM)$ | $O(N + M + \text{rank index})$ | Unique hospital-optimal stable matching; 0 blocking pairs |
| Roth-Peranson (1999) Couples | $O(\text{Phase 1} + T_{\mathrm{chain}})$, bounded by `max_chain_steps` | $O(N + M + K + \text{state hashes})$ | Exact stability audit + cycle detection + order restarts |
| Shapley-Scarf / Kidney TTC | $O\!\big(N + \sum_i |L_i|\big)$ | $O(N)$ | Unique core (housing), Pareto efficient, strategy-proof |
| School Choice TTC (A&S 2003) | $O\!\big(N + M + \sum_d |L_d| + \sum_h |L_h|\big)$ | $O(N + M)$ | Pareto efficient & strategy-proof for students |
| Single Stability Verifier | $O\!\big(\sum_d |L_d|\big) \le O(NM)$ | $O(M)$ | Exact complete enumeration of all blocking pairs |
| Couples Stability Verifier | $O\!\big(\sum_s |L_s| + \sum_c |L_c|\big)$ | $O(M)$ (worst-3 ranks per $h$) | Exact complete enumeration of single & couple blocks |
| Parallel Monte Carlo ($B$ runs, $W$ threads) | $O\big((B / W) \cdot T_{\mathrm{market}}\big)$ | $O(W \cdot S_{\mathrm{market}} + B)$ | Thread-count-invariant deterministic streams; exact DOF |

---

## 8. Academic References

1. Abdulkadiroğlu, A., & Sönmez, T. (2003). School Choice: A Mechanism Design Approach. *American Economic Review*, 93(3), 729–747.
2. Abraham, D. J., Blum, A., & Sandholm, T. (2007). Clearing Algorithms for Barter Exchange Markets: Enabling Nationwide Kidney Exchanges. *Proceedings of the 8th ACM Conference on Electronic Commerce (EC '07)*, 295–304.
3. Ashlagi, I., Kanoria, Y., & Leshno, J. D. (2017). Unbalanced Random Matching Markets: The Stark Effect of Competition. *Journal of Political Economy*, 125(1), 69–98.
4. Baïou, M., & Balinski, M. (2000). The Stable Admissions Polytope. *Mathematical Programming*, 87(3), 427–439.
5. Blackman, D., & Vigna, S. (2021). Scrambled Linear Pseudorandom Number Generators. *ACM Transactions on Mathematical Software*, 47(4), Article 36, 1–32.
6. Chan, T. F., Golub, G. H., & LeVeque, R. J. (1983). Algorithms for Computing the Sample Variance: Analysis and Recommendations. *The American Statistician*, 37(3), 242–247.
7. Coles, P., & Shorrer, R. (2014). Optimal Truncation in Matching Markets. *Games and Economic Behavior*, 87, 591–615.
8. Dubins, L. E., & Freedman, D. A. (1981). Machiavelli and the Gale-Shapley Algorithm. *The American Mathematical Monthly*, 88(7), 485–494.
9. Gale, D., & Shapley, L. S. (1962). College Admissions and the Stability of Marriage. *The American Mathematical Monthly*, 69(1), 9–15.
10. Kelso, A. S., & Crawford, V. P. (1982). Job Matching, Coalition Formation, and Gross Substitutes. *Econometrica*, 50(6), 1483–1504.
11. Klaus, B., & Klijn, F. (2005). Stable Matchings and Preferences of Couples. *Journal of Economic Theory*, 121(1), 75–106.
12. Kojima, F., & Pathak, P. A. (2009). Incentives and Stability in Large Two-Sided Matching Markets. *American Economic Review*, 99(3), 608–627.
13. Kojima, F., Pathak, P. A., & Roth, A. E. (2013). Matching with Couples: Stability and Incentives in Large Markets. *Quarterly Journal of Economics*, 128(4), 1585–1632.
14. Roth, A. E. (1982). Incentive Compatibility in a Market with Indivisible Goods. *Economics Letters*, 9(2), 127–132.
15. Roth, A. E. (1982). The Economics of Matching: Stability and Incentives. *Mathematics of Operations Research*, 7(4), 617–628.
16. Roth, A. E. (1984). The Evolution of the Labor Market for Medical Interns and Residents: A Case Study in Game Theory. *Journal of Political Economy*, 92(6), 991–1016.
17. Roth, A. E. (1985). The College Admissions Problem is Not Equivalent to the Marriage Problem. *Journal of Economic Theory*, 36(2), 277–288.
18. Roth, A. E. (1986). On the Allocation of Residents to Rural Hospitals: A General Property of Two-Sided Matching Markets. *Econometrica*, 54(2), 425–427.
19. Roth, A. E., & Peranson, E. (1999). The Redesign of the Matching Market for American Physicians: Some Engineering Aspects of Economic Design. *American Economic Review*, 89(4), 748–780.
20. Roth, A. E., & Postlewaite, A. (1977). Weak versus Strong Domination in a Market with Indivisible Goods. *Journal of Mathematical Economics*, 4(2), 131–137.
21. Roth, A. E., & Rothblum, U. G. (1999). Truncation Strategies in Matching Markets — In Search of Advice for Participants. *Econometrica*, 67(1), 21–43.
22. Roth, A. E., Sönmez, T., & Ünver, M. U. (2004). Kidney Exchange. *Quarterly Journal of Economics*, 119(2), 457–488.
23. Roth, A. E., & Sotomayor, M. A. O. (1990). *Two-Sided Matching: A Study in Game-Theoretic Modeling and Analysis*. Econometric Society Monographs No. 18, Cambridge University Press.
24. Rothblum, U. G. (1992). Characterization of Stable Matchings as Extreme Points of a Polytope. *Mathematical Programming*, 54(1–3), 57–67.
25. Shapley, L., & Scarf, H. (1974). On Cores and Indivisibility. *Journal of Mathematical Economics*, 1(1), 23–37.

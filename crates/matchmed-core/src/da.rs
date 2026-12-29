//! Gale-Shapley (1962) Deferred Acceptance (DA) algorithms with arbitrary hospital quotas.
//!
//! Provides both Doctor-Proposing DA (resident-optimal, doctor-strategy-proof) and
//! Hospital-Proposing DA (program-optimal, doctor-pessimal), core-lattice comparison,
//! Rural Hospitals Theorem verification, and Rothblum (1992) stability polytope LP verification.

use std::collections::VecDeque;

use crate::error::{MatchmedError, Result};
use crate::linalg::{simplex_maximize, DenseMatrix};
use crate::market::{
    DoctorId, FlatMarketView, HospitalId, Market, Matching, MatchingSummary, Rank, UNACCEPTABLE,
};

/// Which side of the market issues proposals during Deferred Acceptance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProposingSide {
    /// Doctors propose to hospitals (yields unique doctor-optimal stable matching $\mu_D$).
    Doctor,
    /// Hospitals propose to doctors (yields unique hospital-optimal stable matching $\mu_H$).
    Hospital,
}

/// Configuration for [`solve_da`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DaConfig {
    /// Side of the market initiating proposals.
    pub proposing_side: ProposingSide,
    /// Whether to record detailed proposal/rejection telemetry.
    pub record_trace: bool,
}

impl Default for DaConfig {
    fn default() -> Self {
        Self {
            proposing_side: ProposingSide::Doctor,
            record_trace: true,
        }
    }
}

/// Diagnostic execution counters for a Deferred Acceptance run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DaTrace {
    /// Total proposals issued before convergence.
    pub proposals: usize,
    /// Total proposals rejected (immediate or subsequent displacement).
    pub rejections: usize,
    /// Number of proposal waves / queue iterations processed.
    pub rounds: usize,
}

/// Complete output of a Deferred Acceptance run.
#[derive(Debug, Clone, PartialEq)]
pub struct DaResult {
    /// Resulting stable matching ($\mu_D$ or $\mu_H$).
    pub matching: Matching,
    /// Proposal and rejection telemetry.
    pub trace: DaTrace,
    /// Welfare and rank summary statistics.
    pub summary: MatchingSummary,
}

/// Lattice comparison between the doctor-optimal ($\mu_D$) and hospital-optimal ($\mu_H$) stable matchings.
#[derive(Debug, Clone, PartialEq)]
pub struct CoreComparison {
    /// Doctor-proposing DA result ($\mu_D$).
    pub doctor_optimal: DaResult,
    /// Hospital-proposing DA result ($\mu_H$).
    pub hospital_optimal: DaResult,
    /// Count of doctors assigned different hospitals under $\mu_D$ versus $\mu_H$.
    pub doctors_with_multiple_stable_partners: usize,
    /// Share of doctors with multiple stable partners ($\mathrm{CoreFrac}_D$).
    pub core_fraction_doctors: f64,
    /// Whether the Rural Hospitals Theorem invariant holds identically across $\mu_D$ and $\mu_H$.
    pub rural_hospitals_invariant_holds: bool,
}

/// Flat contiguous workspace reused across DPDA, HPDA, and truncation counterfactual solves.
///
/// Stores all per-hospital binary max-heaps inside a single contiguous `Vec<(Rank, DoctorId)>`
/// slice (`heap_storage`) so repeated Monte Carlo and truncation evaluations incur zero heap
/// allocations after warm-up.
#[derive(Debug, Default)]
pub(crate) struct DaWorkspace {
    cursor: Vec<usize>,
    fill: Vec<usize>,
    in_queue: Vec<u8>,
    queue: VecDeque<usize>,
    pub(crate) doctor_match: Vec<Option<HospitalId>>,
    doctor_cur_rank: Vec<Rank>,
    heap_offsets: Vec<usize>,
    heap_len: Vec<usize>,
    heap_storage: Vec<(Rank, DoctorId)>,
}

impl DaWorkspace {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn prepare_dpda(&mut self, n: usize, m: usize, quotas: &[usize]) {
        self.cursor.clear();
        self.cursor.resize(n, 0);
        self.doctor_match.clear();
        self.doctor_match.resize(n, None);
        self.queue.clear();
        if self.queue.capacity() < n {
            self.queue.reserve(n - self.queue.capacity());
        }
        self.heap_len.clear();
        self.heap_len.resize(m, 0);
        self.heap_offsets.clear();
        self.heap_offsets.reserve(m + 1);
        self.heap_offsets.push(0);
        let mut total_cap = 0usize;
        for &q in quotas.iter().take(m) {
            total_cap += q.min(n);
            self.heap_offsets.push(total_cap);
        }
        if self.heap_storage.len() < total_cap {
            self.heap_storage.resize(total_cap, (UNACCEPTABLE, 0));
        }
    }

    fn prepare_hpda(&mut self, n: usize, m: usize) {
        self.cursor.clear();
        self.cursor.resize(m, 0);
        self.fill.clear();
        self.fill.resize(m, 0);
        self.in_queue.clear();
        self.in_queue.resize(m, 0);
        self.queue.clear();
        if self.queue.capacity() < m {
            self.queue.reserve(m - self.queue.capacity());
        }
        self.doctor_match.clear();
        self.doctor_match.resize(n, None);
        self.doctor_cur_rank.clear();
        self.doctor_cur_rank.resize(n, UNACCEPTABLE);
    }
}

/// Push `(rank, doctor)` into a flat binary max-heap slice (largest `rank` at index 0).
#[inline]
fn heap_push(heap: &mut [(Rank, DoctorId)], len: &mut usize, item: (Rank, DoctorId)) {
    let mut i = *len;
    *len = i + 1;
    while i > 0 {
        let parent = (i - 1) >> 1;
        if heap[parent].0 < item.0 {
            heap[i] = heap[parent];
            i = parent;
        } else {
            break;
        }
    }
    heap[i] = item;
}

/// Replace the root of a non-empty flat binary max-heap in a single sift-down pass.
#[inline]
fn heap_replace_root(heap: &mut [(Rank, DoctorId)], len: usize, item: (Rank, DoctorId)) {
    if len <= 1 {
        heap[0] = item;
        return;
    }
    let mut i = 0usize;
    loop {
        let left = (i << 1) + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let largest = if right < len && heap[right].0 > heap[left].0 {
            right
        } else {
            left
        };
        if heap[largest].0 > item.0 {
            heap[i] = heap[largest];
            i = largest;
        } else {
            break;
        }
    }
    heap[i] = item;
}

/// Zero-allocation Doctor-Proposing DA kernel operating on a flat CSR [`FlatMarketView`]
/// and reusable [`DaWorkspace`]. Optionally applies a hospital preference truncation
/// `(truncated_hosp, max_len)` without copying the market.
pub(crate) fn dpda_flat_into(
    view: FlatMarketView<'_>,
    ws: &mut DaWorkspace,
    record_trace: bool,
    truncated_hosp: Option<(HospitalId, usize)>,
) -> DaTrace {
    let n = view.num_doctors;
    let m = view.num_hospitals;
    ws.prepare_dpda(n, m, view.quotas);
    if n == 0 || m == 0 {
        return DaTrace::default();
    }

    for d in 0..n {
        if view.doc_offsets[d] < view.doc_offsets[d + 1] {
            ws.queue.push_back(d);
        }
    }

    let mut trace = DaTrace::default();
    let (trunc_h, trunc_lim) = match truncated_hosp {
        Some((h, lim)) => (h, lim),
        None => (usize::MAX, usize::MAX),
    };

    if record_trace {
        while !ws.queue.is_empty() {
            let wave_len = ws.queue.len();
            trace.rounds += 1;
            for _ in 0..wave_len {
                let Some(d) = ws.queue.pop_front() else {
                    break;
                };
                let list = view.doc_prefs(d);
                let cur = ws.cursor[d];
                if cur >= list.len() {
                    continue;
                }
                let h = list[cur];
                ws.cursor[d] = cur + 1;
                trace.proposals += 1;

                let q_h = view.quotas[h];
                let r_h = view.hospital_rank(h, d);
                if q_h == 0 || r_h == UNACCEPTABLE || (h == trunc_h && (r_h as usize) >= trunc_lim)
                {
                    trace.rejections += 1;
                    if cur + 1 < list.len() {
                        ws.queue.push_back(d);
                    }
                    continue;
                }

                let h_start = ws.heap_offsets[h];
                let h_end = ws.heap_offsets[h + 1];
                let heap_slice = &mut ws.heap_storage[h_start..h_end];
                let h_len = ws.heap_len[h];

                if h_len < q_h {
                    heap_push(heap_slice, &mut ws.heap_len[h], (r_h, d));
                    ws.doctor_match[d] = Some(h);
                } else {
                    let (worst_rank, worst_doc) = heap_slice[0];
                    if r_h < worst_rank {
                        ws.doctor_match[worst_doc] = None;
                        heap_replace_root(heap_slice, h_len, (r_h, d));
                        ws.doctor_match[d] = Some(h);
                        trace.rejections += 1;
                        if ws.cursor[worst_doc] < view.doc_prefs(worst_doc).len() {
                            ws.queue.push_back(worst_doc);
                        }
                    } else {
                        trace.rejections += 1;
                        if cur + 1 < list.len() {
                            ws.queue.push_back(d);
                        }
                    }
                }
            }
        }
    } else {
        while let Some(d) = ws.queue.pop_front() {
            let list = view.doc_prefs(d);
            let cur = ws.cursor[d];
            if cur >= list.len() {
                continue;
            }
            let h = list[cur];
            ws.cursor[d] = cur + 1;

            let q_h = view.quotas[h];
            let r_h = view.hospital_rank(h, d);
            if q_h == 0 || r_h == UNACCEPTABLE || (h == trunc_h && (r_h as usize) >= trunc_lim) {
                if cur + 1 < list.len() {
                    ws.queue.push_back(d);
                }
                continue;
            }

            let h_start = ws.heap_offsets[h];
            let h_end = ws.heap_offsets[h + 1];
            let heap_slice = &mut ws.heap_storage[h_start..h_end];
            let h_len = ws.heap_len[h];

            if h_len < q_h {
                heap_push(heap_slice, &mut ws.heap_len[h], (r_h, d));
                ws.doctor_match[d] = Some(h);
            } else {
                let (worst_rank, worst_doc) = heap_slice[0];
                if r_h < worst_rank {
                    ws.doctor_match[worst_doc] = None;
                    heap_replace_root(heap_slice, h_len, (r_h, d));
                    ws.doctor_match[d] = Some(h);
                    if ws.cursor[worst_doc] < view.doc_prefs(worst_doc).len() {
                        ws.queue.push_back(worst_doc);
                    }
                } else if cur + 1 < list.len() {
                    ws.queue.push_back(d);
                }
            }
        }
    }

    trace
}

/// Zero-allocation Hospital-Proposing DA kernel operating on a flat CSR [`FlatMarketView`]
/// and reusable [`DaWorkspace`]. Optionally applies a doctor preference truncation
/// `(truncated_doc, max_len)` without copying the market.
pub(crate) fn hpda_flat_into(
    view: FlatMarketView<'_>,
    ws: &mut DaWorkspace,
    record_trace: bool,
    truncated_doc: Option<(DoctorId, usize)>,
) -> DaTrace {
    let n = view.num_doctors;
    let m = view.num_hospitals;
    ws.prepare_hpda(n, m);
    if n == 0 || m == 0 {
        return DaTrace::default();
    }

    for h in 0..m {
        if view.quotas[h] > 0 && view.hosp_offsets[h] < view.hosp_offsets[h + 1] {
            ws.queue.push_back(h);
            ws.in_queue[h] = 1;
        }
    }

    let mut trace = DaTrace::default();
    let (trunc_d, trunc_lim) = match truncated_doc {
        Some((d, lim)) => (d, lim),
        None => (usize::MAX, usize::MAX),
    };

    if record_trace {
        while !ws.queue.is_empty() {
            let wave_len = ws.queue.len();
            trace.rounds += 1;
            for _ in 0..wave_len {
                let Some(h) = ws.queue.pop_front() else {
                    break;
                };
                ws.in_queue[h] = 0;
                let q_h = view.quotas[h];
                let list = view.hosp_prefs(h);

                while ws.fill[h] < q_h && ws.cursor[h] < list.len() {
                    let d = list[ws.cursor[h]];
                    ws.cursor[h] += 1;
                    trace.proposals += 1;

                    let r_d = view.doctor_rank(d, h);
                    if r_d == UNACCEPTABLE || (d == trunc_d && (r_d as usize) >= trunc_lim) {
                        trace.rejections += 1;
                        continue;
                    }

                    match ws.doctor_match[d] {
                        None => {
                            ws.doctor_match[d] = Some(h);
                            ws.doctor_cur_rank[d] = r_d;
                            ws.fill[h] += 1;
                        }
                        Some(h_old) => {
                            if r_d < ws.doctor_cur_rank[d] {
                                ws.doctor_match[d] = Some(h);
                                ws.doctor_cur_rank[d] = r_d;
                                ws.fill[h] += 1;
                                ws.fill[h_old] -= 1;
                                trace.rejections += 1;
                                if ws.cursor[h_old] < view.hosp_prefs(h_old).len()
                                    && ws.in_queue[h_old] == 0
                                {
                                    ws.in_queue[h_old] = 1;
                                    ws.queue.push_back(h_old);
                                }
                            } else {
                                trace.rejections += 1;
                            }
                        }
                    }
                }
            }
        }
    } else {
        while let Some(h) = ws.queue.pop_front() {
            ws.in_queue[h] = 0;
            let q_h = view.quotas[h];
            let list = view.hosp_prefs(h);

            while ws.fill[h] < q_h && ws.cursor[h] < list.len() {
                let d = list[ws.cursor[h]];
                ws.cursor[h] += 1;

                let r_d = view.doctor_rank(d, h);
                if r_d == UNACCEPTABLE || (d == trunc_d && (r_d as usize) >= trunc_lim) {
                    continue;
                }

                match ws.doctor_match[d] {
                    None => {
                        ws.doctor_match[d] = Some(h);
                        ws.doctor_cur_rank[d] = r_d;
                        ws.fill[h] += 1;
                    }
                    Some(h_old) if r_d < ws.doctor_cur_rank[d] => {
                        ws.doctor_match[d] = Some(h);
                        ws.doctor_cur_rank[d] = r_d;
                        ws.fill[h] += 1;
                        ws.fill[h_old] -= 1;
                        if ws.cursor[h_old] < view.hosp_prefs(h_old).len()
                            && ws.in_queue[h_old] == 0
                        {
                            ws.in_queue[h_old] = 1;
                            ws.queue.push_back(h_old);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    trace
}

/// Execute Doctor-Proposing Deferred Acceptance (DPDA) with arbitrary hospital quotas.
///
/// See `docs/MATH_SPEC.md`, Section 2.1.
pub fn doctor_proposing_da(market: &Market) -> Result<DaResult> {
    solve_da(
        market,
        &DaConfig {
            proposing_side: ProposingSide::Doctor,
            record_trace: true,
        },
    )
}

/// Execute Hospital-Proposing Deferred Acceptance (HPDA) with arbitrary hospital quotas.
///
/// See `docs/MATH_SPEC.md`, Section 2.2.
pub fn hospital_proposing_da(market: &Market) -> Result<DaResult> {
    solve_da(
        market,
        &DaConfig {
            proposing_side: ProposingSide::Hospital,
            record_trace: true,
        },
    )
}

/// Execute Deferred Acceptance according to `config`.
pub fn solve_da(market: &Market, config: &DaConfig) -> Result<DaResult> {
    let n = market.num_doctors();
    let m = market.num_hospitals();
    if n == 0 || m == 0 {
        let matching = Matching::empty(n, m);
        let summary = MatchingSummary::from_market_matching(market, &matching)?;
        return Ok(DaResult {
            matching,
            trace: DaTrace::default(),
            summary,
        });
    }

    let mut ws = DaWorkspace::new();
    let view = market.as_flat_view();
    let trace = match config.proposing_side {
        ProposingSide::Doctor => dpda_flat_into(view, &mut ws, config.record_trace, None),
        ProposingSide::Hospital => hpda_flat_into(view, &mut ws, config.record_trace, None),
    };
    let matching = Matching::from_doctor_matches(ws.doctor_match, m)?;
    let summary = MatchingSummary::from_market_matching(market, &matching)?;
    Ok(DaResult {
        matching,
        trace,
        summary,
    })
}

/// Compute both lattice extremes ($\mu_D$ and $\mu_H$), core multiplicity, and verify
/// the Rural Hospitals Theorem (Roth, 1986).
pub fn compute_stable_core_bounds(market: &Market) -> Result<CoreComparison> {
    let n = market.num_doctors();
    let m = market.num_hospitals();
    let view = market.as_flat_view();
    let mut ws = DaWorkspace::new();

    let trace_d = dpda_flat_into(view, &mut ws, true, None);
    let matching_d = Matching::from_doctor_matches(ws.doctor_match.clone(), m)?;
    let summary_d = MatchingSummary::from_market_matching(market, &matching_d)?;
    let doctor_optimal = DaResult {
        matching: matching_d,
        trace: trace_d,
        summary: summary_d,
    };

    let trace_h = hpda_flat_into(view, &mut ws, true, None);
    let matching_h = Matching::from_doctor_matches(ws.doctor_match, m)?;
    let summary_h = MatchingSummary::from_market_matching(market, &matching_h)?;
    let hospital_optimal = DaResult {
        matching: matching_h,
        trace: trace_h,
        summary: summary_h,
    };

    let quotas = market.hospital_quotas();
    let mut doctors_with_multiple_stable_partners = 0usize;
    let mut unmatched_set_identical = true;
    for d in 0..n {
        let md = doctor_optimal.matching.doctor_match[d];
        let mh = hospital_optimal.matching.doctor_match[d];
        if md != mh {
            doctors_with_multiple_stable_partners += 1;
        }
        if md.is_none() != mh.is_none() {
            unmatched_set_identical = false;
        }
    }

    let mut rural_hospitals_ok = unmatched_set_identical;
    for (h, &q_h) in quotas.iter().enumerate().take(m) {
        let cd = &doctor_optimal.matching.hospital_matches[h];
        let ch = &hospital_optimal.matching.hospital_matches[h];
        if cd.len() != ch.len() {
            rural_hospitals_ok = false;
            break;
        }
        if cd.len() < q_h && cd != ch {
            rural_hospitals_ok = false;
            break;
        }
    }

    let core_fraction_doctors = if n > 0 {
        (doctors_with_multiple_stable_partners as f64) / (n as f64)
    } else {
        0.0
    };

    Ok(CoreComparison {
        doctor_optimal,
        hospital_optimal,
        doctors_with_multiple_stable_partners,
        core_fraction_doctors,
        rural_hospitals_invariant_holds: rural_hospitals_ok,
    })
}

/// Solve Rothblum's (1992) stability polytope LP directly via two-phase simplex (`docs/MATH_SPEC.md`, Section 1.5).
///
/// For many-to-one markets with $q_h \ge 2$, expands each hospital $h$ into $q_h$ unit-capacity
/// clones (Roth & Sotomayor, 1990, Theorem 5.13) so that every extreme point of the resulting
/// Rothblum (1992) stability polytope is guaranteed integral ($x \in \{0, 1\}$). Intended for
/// small-to-medium markets to independently cross-verify bit-for-bit parity with Gale-Shapley DA.
pub fn solve_rothblum_lp(market: &Market, side: ProposingSide) -> Result<Matching> {
    let n = market.num_doctors();
    let m = market.num_hospitals();
    let quotas = market.hospital_quotas();

    // Expand each hospital h into q_h unit-capacity clones with contiguous clone index ranges.
    let mut clone_to_hosp: Vec<HospitalId> = Vec::new();
    let mut hosp_clone_offsets: Vec<usize> = Vec::with_capacity(m + 1);
    hosp_clone_offsets.push(0);
    for (h, &q) in quotas.iter().enumerate() {
        for _ in 0..q {
            clone_to_hosp.push(h);
        }
        hosp_clone_offsets.push(clone_to_hosp.len());
    }
    let num_clones = clone_to_hosp.len();
    if n == 0 || num_clones == 0 {
        return Ok(Matching::empty(n, m));
    }

    // Build expanded mutually acceptable edges (doctor, clone, doc_clone_rank, hosp_rank).
    let mut edges: Vec<(DoctorId, usize, usize, Rank)> = Vec::new();
    for d in 0..n {
        let mut doc_clone_rank = 0usize;
        for &h in market.doctor_pref_slice(d) {
            let rh = market.hospital_rank(h, d);
            if rh == UNACCEPTABLE {
                continue;
            }
            for cid in hosp_clone_offsets[h]..hosp_clone_offsets[h + 1] {
                edges.push((d, cid, doc_clone_rank, rh));
                doc_clone_rank += 1;
            }
        }
    }

    let num_vars = edges.len();
    if num_vars == 0 {
        return Ok(Matching::empty(n, m));
    }

    let num_constraints = n + num_clones + num_vars;
    let mut a = DenseMatrix::zeros(num_constraints, num_vars);
    let mut b = vec![0.0_f64; num_constraints];

    // Doctor capacity constraints: sum_c x_{d,c} <= 1.
    for (col, &(d, _, _, _)) in edges.iter().enumerate() {
        a.set(d, col, 1.0)?;
    }
    for bi in b.iter_mut().take(n) {
        *bi = 1.0;
    }

    // Clone capacity constraints: sum_d x_{d,c} <= 1.
    for (col, &(_, cid, _, _)) in edges.iter().enumerate() {
        a.set(n + cid, col, 1.0)?;
    }
    for bi in b.iter_mut().skip(n).take(num_clones) {
        *bi = 1.0;
    }

    // Exact Rothblum (1992) unit-capacity stability constraints for each (d, c):
    // -sum_{c': R_d(c') <= R_d(c)} x_{d,c'} - sum_{d': R_c(d') < R_c(d)} x_{d',c} <= -1.
    for (row_idx, &(d, cid, dr_target, hr_target)) in edges.iter().enumerate() {
        let row = n + num_clones + row_idx;
        for (col, &(d2, cid2, dr2, hr2)) in edges.iter().enumerate() {
            let mut coef = 0.0_f64;
            if d2 == d && dr2 <= dr_target {
                coef -= 1.0;
            }
            if cid2 == cid && hr2 < hr_target {
                coef -= 1.0;
            }
            if coef != 0.0 {
                a.set(row, col, coef)?;
            }
        }
        b[row] = -1.0;
    }

    // Strictly decreasing preference weights select the unique optimal extreme point.
    let mut c = vec![0.0_f64; num_vars];
    for (col, &(_, _, dr, hr)) in edges.iter().enumerate() {
        c[col] = match side {
            ProposingSide::Doctor => ((num_clones + 1) as f64) - (dr as f64),
            ProposingSide::Hospital => ((n + 1) as f64) - (hr as f64),
        };
    }

    let sol = simplex_maximize(&c, &a, &b, 100_000)?;

    let mut doctor_match: Vec<Option<HospitalId>> = vec![None; n];
    for (col, &(d, cid, _, _)) in edges.iter().enumerate() {
        let val = sol.x[col];
        if (val - 1.0).abs() <= 1e-6 {
            if doctor_match[d].is_some() {
                return Err(MatchmedError::InvalidParameter {
                    name: "lp_solution",
                    message: format!("non-integral LP assignment for doctor {d}"),
                });
            }
            doctor_match[d] = Some(clone_to_hosp[cid]);
        } else if val > 1e-6 {
            return Err(MatchmedError::InvalidParameter {
                name: "lp_solution",
                message: format!("fractional LP entry x[{d},{cid}] = {val}"),
            });
        }
    }

    Matching::from_doctor_matches(doctor_match, m)
}

//! Exact $O(N \cdot M)$ blocking-pair, couple-coalition, and TTC Pareto-efficiency verifiers.
//!
//! Implements the exact single-agent and 3-worst-rank couple blocking-coalition
//! verification theorems derived in `docs/MATH_SPEC.md`, Section 5.

use std::collections::HashSet;

use crate::error::{MatchmedError, Result};
use crate::io::escape_json_str;
use crate::market::{
    CoupleId, CouplePrefPair, CouplesMarket, DoctorId, FlatMarketView, HospitalId, Market,
    Matching, Rank, UNACCEPTABLE,
};
use crate::ttc::KidneyExchangeMarket;

/// Witness of a single-doctor blocking pair $(d, h)$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockingPair {
    /// Doctor preferring hospital `hospital` over current match.
    pub doctor: DoctorId,
    /// Hospital willing to accept `doctor` (vacant slot or displacing a lower-ranked doctor).
    pub hospital: HospitalId,
    /// Doctor's 0-indexed rank for current match (`None` if currently unmatched).
    pub doctor_current_rank: Option<Rank>,
    /// Doctor's 0-indexed rank for `hospital`.
    pub doctor_proposed_rank: Rank,
    /// Hospital's 0-indexed rank for `doctor`.
    pub hospital_proposed_rank: Rank,
}

/// Witness of a couple blocking coalition $(c, (h_1, h_2))$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoupleBlockingCoalition {
    /// Blocking couple identifier.
    pub couple_id: CoupleId,
    /// Strictly preferred feasible target pair $(h_1, h_2)$.
    pub proposed_pair: CouplePrefPair,
    /// Couple's current matched pair $(\mu(d_1), \mu(d_2))$.
    pub current_pair: CouplePrefPair,
    /// Couple's 0-indexed rank for `proposed_pair`.
    pub proposed_rank: Rank,
    /// Couple's 0-indexed rank for `current_pair` (`None` if currently unmatched).
    pub current_rank: Option<Rank>,
}

/// Witness of an individual rationality violation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrViolation {
    /// Side on which IR failed (`"doctor"`, `"hospital"`, or `"couple"`).
    pub agent_kind: &'static str,
    /// Offending agent identifier.
    pub agent_id: usize,
    /// Description of the unacceptable assignment.
    pub detail: String,
}

/// Complete stability, validity, capacity, and individual-rationality verification report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StabilityReport {
    /// Whether bijection consistency and structural dimensions hold.
    pub is_valid_matching: bool,
    /// Whether all agents and hospitals satisfy individual rationality.
    pub is_individually_rational: bool,
    /// Whether `is_valid_matching && is_individually_rational && total_blocking_count() == 0`.
    pub is_stable: bool,
    /// Hospitals exceeding their quota $|\mu(h)| > q_h$.
    pub capacity_violations: Vec<HospitalId>,
    /// All individual rationality violations discovered.
    pub ir_violations: Vec<IrViolation>,
    /// All single-doctor blocking pairs discovered.
    pub single_blocking_pairs: Vec<BlockingPair>,
    /// All couple blocking coalitions discovered.
    pub couple_blocking_coalitions: Vec<CoupleBlockingCoalition>,
    /// Total candidate pairs/coalitions audited during verification.
    pub pairs_checked: usize,
}

impl StabilityReport {
    /// Total count of blocking pairs and couple blocking coalitions.
    #[must_use]
    pub fn total_blocking_count(&self) -> usize {
        self.single_blocking_pairs.len() + self.couple_blocking_coalitions.len()
    }

    /// Serialize the stability audit report as a compact JSON object.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!(
            "  \"is_valid_matching\": {},\n",
            self.is_valid_matching
        ));
        out.push_str(&format!(
            "  \"is_individually_rational\": {},\n",
            self.is_individually_rational
        ));
        out.push_str(&format!("  \"is_stable\": {},\n", self.is_stable));
        out.push_str(&format!(
            "  \"capacity_violations\": {},\n",
            self.capacity_violations.len()
        ));
        out.push_str(&format!(
            "  \"ir_violations\": {},\n",
            self.ir_violations.len()
        ));
        out.push_str(&format!(
            "  \"single_blocking_pairs\": {},\n",
            self.single_blocking_pairs.len()
        ));
        out.push_str(&format!(
            "  \"couple_blocking_coalitions\": {},\n",
            self.couple_blocking_coalitions.len()
        ));
        out.push_str(&format!(
            "  \"total_blocking_count\": {},\n",
            self.total_blocking_count()
        ));
        out.push_str(&format!("  \"pairs_checked\": {}", self.pairs_checked));
        if !self.ir_violations.is_empty() {
            out.push_str(",\n  \"first_ir_violation\": ");
            out.push_str(&escape_json_str(&self.ir_violations[0].detail));
        }
        out.push_str("\n}");
        out
    }
}

/// Reusable flat workspace for zero-allocation stability and justified-envy verification
/// inside parallel Monte Carlo loops.
#[derive(Debug, Default)]
pub(crate) struct VerifyWorkspace {
    fill: Vec<usize>,
    worst_rank: Vec<Rank>,
}

impl VerifyWorkspace {
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

/// Zero-allocation exact stability / blocking-pair counter on a [`FlatMarketView`] and
/// `doctor_match` slice. Returns `None` if any IR or capacity violation is detected,
/// or `Some(blocking_pair_count)` otherwise.
pub(crate) fn count_blocking_pairs_flat(
    view: FlatMarketView<'_>,
    doctor_match: &[Option<HospitalId>],
    ws: &mut VerifyWorkspace,
    stop_on_first: bool,
) -> Option<usize> {
    let n = view.num_doctors;
    let m = view.num_hospitals;
    if doctor_match.len() != n {
        return None;
    }

    ws.fill.clear();
    ws.fill.resize(m, 0);
    ws.worst_rank.clear();
    ws.worst_rank.resize(m, 0);

    for (d, &opt_h) in doctor_match.iter().enumerate() {
        if let Some(h) = opt_h {
            if h >= m {
                return None;
            }
            if view.doctor_rank(d, h) == UNACCEPTABLE {
                return None;
            }
            let r_h = view.hospital_rank(h, d);
            if r_h == UNACCEPTABLE {
                return None;
            }
            ws.fill[h] += 1;
            if ws.fill[h] > view.quotas[h] {
                return None;
            }
            if r_h > ws.worst_rank[h] {
                ws.worst_rank[h] = r_h;
            }
        }
    }

    let mut blocking = 0usize;
    for (d, &opt_h) in doctor_match.iter().enumerate() {
        let list = view.doc_prefs(d);
        let scan_limit = match opt_h {
            Some(h_cur) => {
                let r = view.doctor_rank(d, h_cur);
                if r == UNACCEPTABLE {
                    list.len()
                } else {
                    r as usize
                }
            }
            None => list.len(),
        };
        for &h in list.iter().take(scan_limit) {
            let q_h = view.quotas[h];
            if q_h == 0 {
                continue;
            }
            let r_h = view.hospital_rank(h, d);
            if r_h == UNACCEPTABLE {
                continue;
            }
            if ws.fill[h] < q_h || r_h < ws.worst_rank[h] {
                blocking += 1;
                if stop_on_first {
                    return Some(blocking);
                }
            }
        }
    }
    Some(blocking)
}

/// Check structural bijection consistency and capacity constraints of `matching`
/// without per-hospital HashSet allocations (single flat `seen_doctors` bit-byte array).
fn audit_structure_and_capacity(
    num_doctors: usize,
    quotas: &[usize],
    matching: &Matching,
) -> Result<(bool, Vec<HospitalId>)> {
    let num_hospitals = quotas.len();
    if matching.doctor_match.len() != num_doctors
        || matching.hospital_matches.len() != num_hospitals
    {
        return Err(MatchmedError::DimensionMismatch {
            expected: format!("({num_doctors} doctors, {num_hospitals} hospitals)"),
            actual: format!(
                "({} doctors, {} hospitals)",
                matching.doctor_match.len(),
                matching.hospital_matches.len()
            ),
        });
    }

    let mut is_valid = true;
    let mut doctor_matched_count = 0usize;
    for &opt_h in &matching.doctor_match {
        if let Some(h) = opt_h {
            doctor_matched_count += 1;
            if h >= num_hospitals {
                is_valid = false;
            }
        }
    }

    let mut capacity_violations = Vec::new();
    let mut hospital_entry_count = 0usize;
    let mut seen_doctors_globally = vec![0u8; num_doctors];

    for (h, cohort) in matching.hospital_matches.iter().enumerate() {
        if cohort.len() > quotas[h] {
            capacity_violations.push(h);
        }
        for &d in cohort {
            hospital_entry_count += 1;
            if d >= num_doctors
                || seen_doctors_globally[d] != 0
                || matching.doctor_match[d] != Some(h)
            {
                is_valid = false;
                continue;
            }
            seen_doctors_globally[d] = 1;
        }
    }

    if hospital_entry_count != doctor_matched_count {
        is_valid = false;
    }

    Ok((is_valid, capacity_violations))
}

/// Verify structural validity, IR, capacity, and exact stability for a singles [`Market`].
///
/// Worst-case complexity is $O(N \cdot M)$ (and $O(\sum_d |L_d|)$ on sparse preference lists).
pub fn verify_stability(market: &Market, matching: &Matching) -> Result<StabilityReport> {
    let n = market.num_doctors();
    let m = market.num_hospitals();
    let quotas = market.hospital_quotas();

    let (is_valid_matching, capacity_violations) =
        audit_structure_and_capacity(n, quotas, matching)?;

    let mut ir_violations = Vec::new();
    for (d, &opt_h) in matching.doctor_match.iter().enumerate() {
        if let Some(h) = opt_h {
            if h >= m {
                ir_violations.push(IrViolation {
                    agent_kind: "doctor",
                    agent_id: d,
                    detail: format!("doctor {d} matched to out-of-bounds hospital {h}"),
                });
                continue;
            }
            if market.doctor_rank(d, h) == UNACCEPTABLE {
                ir_violations.push(IrViolation {
                    agent_kind: "doctor",
                    agent_id: d,
                    detail: format!("doctor {d} matched to unacceptable hospital {h}"),
                });
            }
            if market.hospital_rank(h, d) == UNACCEPTABLE {
                ir_violations.push(IrViolation {
                    agent_kind: "hospital",
                    agent_id: h,
                    detail: format!("hospital {h} matched to unacceptable doctor {d}"),
                });
            }
        }
    }

    // Precompute hospital fill counts and worst-ranked matched doctor rank in O(N).
    let mut fill = vec![0usize; m];
    let mut worst_rank = vec![0 as Rank; m];
    for h in 0..m {
        let cohort = &matching.hospital_matches[h];
        fill[h] = cohort.len();
        let mut w: Rank = 0;
        for &d in cohort {
            let r = if d < n {
                market.hospital_rank(h, d)
            } else {
                UNACCEPTABLE
            };
            if r > w {
                w = r;
            }
        }
        worst_rank[h] = w;
    }

    let mut single_blocking_pairs = Vec::new();
    let mut pairs_checked = 0usize;

    for d in 0..n {
        let list = market.doctor_pref_slice(d);
        let cur_rank_opt = match matching.doctor_match[d] {
            Some(h_cur) if h_cur < m => {
                let r = market.doctor_rank(d, h_cur);
                if r == UNACCEPTABLE {
                    None
                } else {
                    Some(r)
                }
            }
            _ => None,
        };
        let scan_limit = cur_rank_opt.map_or(list.len(), |r| r as usize);

        for (prop_idx, &h) in list.iter().take(scan_limit).enumerate() {
            pairs_checked += 1;
            let q_h = quotas[h];
            if q_h == 0 {
                continue;
            }
            let r_h = market.hospital_rank(h, d);
            if r_h == UNACCEPTABLE {
                continue;
            }
            let accepted = if fill[h] < q_h {
                true
            } else if fill[h] == q_h {
                r_h < worst_rank[h]
            } else {
                // Over-capacity invalid matching fallback: exact Ch_h membership test.
                let better_count = matching.hospital_matches[h]
                    .iter()
                    .filter(|&&d2| d2 < n && market.hospital_rank(h, d2) < r_h)
                    .count();
                better_count < q_h
            };
            if accepted {
                single_blocking_pairs.push(BlockingPair {
                    doctor: d,
                    hospital: h,
                    doctor_current_rank: cur_rank_opt,
                    doctor_proposed_rank: prop_idx as Rank,
                    hospital_proposed_rank: r_h,
                });
            }
        }
    }

    let is_individually_rational = ir_violations.is_empty() && capacity_violations.is_empty();
    let is_stable =
        is_valid_matching && is_individually_rational && single_blocking_pairs.is_empty();

    Ok(StabilityReport {
        is_valid_matching,
        is_individually_rational,
        is_stable,
        capacity_violations,
        ir_violations,
        single_blocking_pairs,
        couple_blocking_coalitions: Vec::new(),
        pairs_checked,
    })
}

/// Cached up-to-3 worst-ranked matched doctors at a hospital, sorted descending by rank.
#[derive(Debug, Clone, Copy, Default)]
struct WorstThree {
    len: usize,
    entries: [(Rank, DoctorId); 3],
}

impl WorstThree {
    fn insert(&mut self, rank: Rank, doc: DoctorId) {
        if self.len < 3 {
            self.entries[self.len] = (rank, doc);
            self.len += 1;
            let mut i = self.len - 1;
            while i > 0 && self.entries[i].0 > self.entries[i - 1].0 {
                self.entries.swap(i, i - 1);
                i -= 1;
            }
        } else if rank > self.entries[2].0 {
            self.entries[2] = (rank, doc);
            let mut i = 2;
            while i > 0 && self.entries[i].0 > self.entries[i - 1].0 {
                self.entries.swap(i, i - 1);
                i -= 1;
            }
        }
    }

    /// Return the largest (worst) rank among cached entries whose doctor is not `excl1` or `excl2`.
    #[inline]
    fn worst_excluding(&self, excl1: DoctorId, excl2: DoctorId) -> Option<Rank> {
        for &(r, d) in self.entries.iter().take(self.len) {
            if d != excl1 && d != excl2 {
                return Some(r);
            }
        }
        None
    }
}

/// Verify structural validity, IR, capacity, and exact single + couple stability for [`CouplesMarket`].
///
/// Uses the exact $O(1)$-per-entry worst-3-ranks theorem (`docs/MATH_SPEC.md`, Section 5.3).
pub fn verify_couples_stability(
    market: &CouplesMarket,
    matching: &Matching,
) -> Result<StabilityReport> {
    let n = market.num_doctors();
    let m = market.num_hospitals();
    let quotas = market.hospital_quotas();

    let (is_valid_matching, capacity_violations) =
        audit_structure_and_capacity(n, quotas, matching)?;

    let mut ir_violations = Vec::new();

    // Audit singles IR.
    for (s_idx, &s) in market.singles().iter().enumerate() {
        if let Some(h) = matching.doctor_match[s] {
            if h >= m {
                ir_violations.push(IrViolation {
                    agent_kind: "doctor",
                    agent_id: s,
                    detail: format!("single doctor {s} matched to out-of-bounds hospital {h}"),
                });
                continue;
            }
            if !market.single_pref_slice(s_idx).contains(&h) {
                ir_violations.push(IrViolation {
                    agent_kind: "doctor",
                    agent_id: s,
                    detail: format!("single doctor {s} matched to unacceptable hospital {h}"),
                });
            }
            if market.hospital_rank(h, s) == UNACCEPTABLE {
                ir_violations.push(IrViolation {
                    agent_kind: "hospital",
                    agent_id: h,
                    detail: format!("hospital {h} matched to unacceptable single doctor {s}"),
                });
            }
        }
    }

    // Audit couples IR.
    for couple in market.couples() {
        let d1 = couple.first_doctor;
        let d2 = couple.second_doctor;
        let cur_pair = CouplePrefPair {
            first: matching.doctor_match[d1],
            second: matching.doctor_match[d2],
        };
        if cur_pair.first.is_some() || cur_pair.second.is_some() {
            if !market.couple_pref_slice(couple.id).contains(&cur_pair) {
                ir_violations.push(IrViolation {
                    agent_kind: "couple",
                    agent_id: couple.id,
                    detail: format!(
                        "couple {} assigned unacceptable pair ({:?}, {:?})",
                        couple.id, cur_pair.first, cur_pair.second
                    ),
                });
            }
            if let Some(h1) = cur_pair.first {
                if h1 >= m || market.hospital_rank(h1, d1) == UNACCEPTABLE {
                    ir_violations.push(IrViolation {
                        agent_kind: "hospital",
                        agent_id: h1,
                        detail: format!(
                            "hospital {h1} matched to unacceptable couple partner {d1}"
                        ),
                    });
                }
            }
            if let Some(h2) = cur_pair.second {
                if h2 >= m || market.hospital_rank(h2, d2) == UNACCEPTABLE {
                    ir_violations.push(IrViolation {
                        agent_kind: "hospital",
                        agent_id: h2,
                        detail: format!(
                            "hospital {h2} matched to unacceptable couple partner {d2}"
                        ),
                    });
                }
            }
        }
    }

    // Precompute hospital fills and worst-3 ranks in O(N).
    let mut fill = vec![0usize; m];
    let mut worst3 = vec![WorstThree::default(); m];
    for h in 0..m {
        let cohort = &matching.hospital_matches[h];
        fill[h] = cohort.len();
        for &d in cohort {
            let r = if d < n {
                market.hospital_rank(h, d)
            } else {
                UNACCEPTABLE
            };
            worst3[h].insert(r, d);
        }
    }

    let mut pairs_checked = 0usize;

    // 1. Single blocking pairs.
    let mut single_blocking_pairs = Vec::new();
    for (s_idx, &s) in market.singles().iter().enumerate() {
        let list = market.single_pref_slice(s_idx);
        let cur_rank_opt = matching.doctor_match[s]
            .and_then(|h_cur| list.iter().position(|&h| h == h_cur).map(|i| i as Rank));
        let scan_limit = cur_rank_opt.map_or(list.len(), |r| r as usize);

        for (prop_idx, &h) in list.iter().take(scan_limit).enumerate() {
            pairs_checked += 1;
            let q_h = quotas[h];
            if q_h == 0 {
                continue;
            }
            let r_h = market.hospital_rank(h, s);
            if r_h == UNACCEPTABLE {
                continue;
            }
            let accepted = if fill[h] < q_h {
                true
            } else if fill[h] == q_h {
                worst3[h].len > 0 && r_h < worst3[h].entries[0].0
            } else {
                let better_count = matching.hospital_matches[h]
                    .iter()
                    .filter(|&&d2| d2 < n && market.hospital_rank(h, d2) < r_h)
                    .count();
                better_count < q_h
            };
            if accepted {
                single_blocking_pairs.push(BlockingPair {
                    doctor: s,
                    hospital: h,
                    doctor_current_rank: cur_rank_opt,
                    doctor_proposed_rank: prop_idx as Rank,
                    hospital_proposed_rank: r_h,
                });
            }
        }
    }

    // 2. Couple blocking coalitions (exact O(1)-per-entry worst-3 theorem).
    let mut couple_blocking_coalitions = Vec::new();
    for couple in market.couples() {
        let d1 = couple.first_doctor;
        let d2 = couple.second_doctor;
        let cur_h1 = matching.doctor_match[d1];
        let cur_h2 = matching.doctor_match[d2];
        let cur_pair = CouplePrefPair {
            first: cur_h1,
            second: cur_h2,
        };
        let couple_prefs = market.couple_pref_slice(couple.id);
        let cur_rank_opt = couple_prefs
            .iter()
            .position(|&p| p == cur_pair)
            .map(|i| i as Rank);
        let scan_limit = cur_rank_opt.map_or(couple_prefs.len(), |r| r as usize);

        for (prop_idx, &prop_pair) in couple_prefs.iter().take(scan_limit).enumerate() {
            pairs_checked += 1;
            let feasible = match (prop_pair.first, prop_pair.second) {
                (Some(h1), Some(h2)) if h1 != h2 => {
                    single_partner_accepted(
                        market, matching, &fill, &worst3, h1, d1, d1, d2, cur_h1, cur_h2,
                    ) && single_partner_accepted(
                        market, matching, &fill, &worst3, h2, d2, d1, d2, cur_h1, cur_h2,
                    )
                }
                (Some(h1), Some(h2)) if h1 == h2 => same_hospital_both_accepted(
                    market, matching, &fill, &worst3, h1, d1, d2, cur_h1, cur_h2,
                ),
                (Some(h1), None) => single_partner_accepted(
                    market, matching, &fill, &worst3, h1, d1, d1, d2, cur_h1, cur_h2,
                ),
                (None, Some(h2)) => single_partner_accepted(
                    market, matching, &fill, &worst3, h2, d2, d1, d2, cur_h1, cur_h2,
                ),
                _ => false,
            };

            if feasible {
                couple_blocking_coalitions.push(CoupleBlockingCoalition {
                    couple_id: couple.id,
                    proposed_pair: prop_pair,
                    current_pair: cur_pair,
                    proposed_rank: prop_idx as Rank,
                    current_rank: cur_rank_opt,
                });
            }
        }
    }

    let is_individually_rational = ir_violations.is_empty() && capacity_violations.is_empty();
    let is_stable = is_valid_matching
        && is_individually_rational
        && single_blocking_pairs.is_empty()
        && couple_blocking_coalitions.is_empty();

    Ok(StabilityReport {
        is_valid_matching,
        is_individually_rational,
        is_stable,
        capacity_violations,
        ir_violations,
        single_blocking_pairs,
        couple_blocking_coalitions,
        pairs_checked,
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn single_partner_accepted(
    market: &CouplesMarket,
    matching: &Matching,
    fill: &[usize],
    worst3: &[WorstThree],
    h: HospitalId,
    applicant: DoctorId,
    d1: DoctorId,
    d2: DoctorId,
    cur_h1: Option<HospitalId>,
    cur_h2: Option<HospitalId>,
) -> bool {
    let q_h = market.hospital_quotas()[h];
    if q_h == 0 {
        return false;
    }
    let r = market.hospital_rank(h, applicant);
    if r == UNACCEPTABLE {
        return false;
    }
    let f_h = fill[h];
    if f_h > q_h {
        let n = market.num_doctors();
        let better_count = matching.hospital_matches[h]
            .iter()
            .filter(|&&d| d != d1 && d != d2 && d < n && market.hospital_rank(h, d) < r)
            .count();
        return better_count < q_h;
    }
    let departures = usize::from(cur_h1 == Some(h)) + usize::from(cur_h2 == Some(h));
    let tilde_f = f_h.saturating_sub(departures);
    if tilde_f < q_h {
        return true;
    }
    worst3[h].worst_excluding(d1, d2).is_some_and(|w1| r < w1)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn same_hospital_both_accepted(
    market: &CouplesMarket,
    matching: &Matching,
    fill: &[usize],
    worst3: &[WorstThree],
    h: HospitalId,
    d1: DoctorId,
    d2: DoctorId,
    cur_h1: Option<HospitalId>,
    cur_h2: Option<HospitalId>,
) -> bool {
    let q_h = market.hospital_quotas()[h];
    if q_h < 2 {
        return false;
    }
    let r1 = market.hospital_rank(h, d1);
    let r2 = market.hospital_rank(h, d2);
    let worst_of_pair = r1.max(r2);
    if worst_of_pair == UNACCEPTABLE {
        return false;
    }
    let f_h = fill[h];
    if f_h > q_h {
        let n = market.num_doctors();
        let better_count = matching.hospital_matches[h]
            .iter()
            .filter(|&&d| d != d1 && d != d2 && d < n && market.hospital_rank(h, d) < worst_of_pair)
            .count();
        return better_count + 1 < q_h;
    }
    let departures = usize::from(cur_h1 == Some(h)) + usize::from(cur_h2 == Some(h));
    let tilde_f = f_h.saturating_sub(departures);
    let vacancies = q_h - tilde_f;
    if vacancies >= 2 {
        true
    } else if vacancies == 1 {
        worst3[h]
            .worst_excluding(d1, d2)
            .is_some_and(|w1| worst_of_pair < w1)
    } else {
        worst3[h].len >= 2 && worst_of_pair < worst3[h].entries[1].0
    }
}

/// Iterative 3-color DFS acyclicity test on a flat CSR directed graph `(offsets, targets)`.
fn csr_graph_is_acyclic(num_nodes: usize, offsets: &[usize], targets: &[usize]) -> bool {
    let mut color = vec![0u8; num_nodes];
    let mut dfs_stack: Vec<(usize, usize)> = Vec::with_capacity(num_nodes.min(256));
    for start in 0..num_nodes {
        if color[start] != 0 {
            continue;
        }
        color[start] = 1;
        dfs_stack.push((start, offsets[start]));
        while let Some((u, edge_pos)) = dfs_stack.pop() {
            let end = offsets[u + 1];
            if edge_pos < end {
                let v = targets[edge_pos];
                dfs_stack.push((u, edge_pos + 1));
                if color[v] == 1 {
                    return false;
                }
                if color[v] == 0 {
                    color[v] = 1;
                    dfs_stack.push((v, offsets[v]));
                }
            } else {
                color[u] = 2;
            }
        }
    }
    true
}

/// Verify Pareto efficiency of a Shapley-Scarf / kidney-exchange allocation by checking
/// for any strictly Pareto-improving directed trading cycle in the current-owner envy digraph.
///
/// Runs in exact $O(N + \sum_i |L_i|)$ time via flat CSR 3-color iterative DFS cycle detection.
pub fn verify_ttc_pareto_efficiency(
    market: &KidneyExchangeMarket,
    assignment: &[Option<usize>],
) -> Result<bool> {
    let n = market.num_agents();
    if assignment.len() != n {
        return Err(MatchmedError::DimensionMismatch {
            expected: n.to_string(),
            actual: assignment.len().to_string(),
        });
    }
    if n == 0 {
        return Ok(true);
    }

    let allow_self = market.allow_self_endowment();

    // Validate bijection on matched subset and individual rationality, and compute current item owners.
    let mut assigned_owner: Vec<Option<usize>> = vec![None; n];
    for (i, &opt_j) in assignment.iter().enumerate() {
        match opt_j {
            Some(j) => {
                if j >= n || assigned_owner[j].is_some() {
                    return Ok(false);
                }
                let list = market.pref_slice(i);
                let pos_j = list.iter().position(|&x| x == j);
                let acceptable = pos_j.is_some() || (allow_self && j == i);
                if !acceptable {
                    return Ok(false);
                }
                // In Shapley-Scarf housing mode (`allow_self = true`), individual rationality
                // requires every agent to weakly prefer its assignment to its own endowment `i`.
                if allow_self && j != i {
                    if let (Some(pj), Some(pi)) = (pos_j, list.iter().position(|&x| x == i)) {
                        if pi < pj {
                            return Ok(false);
                        }
                    }
                }
                assigned_owner[j] = Some(i);
            }
            None => {
                if allow_self {
                    return Ok(false);
                }
            }
        }
    }

    let mut owner = vec![0usize; n];
    for j in 0..n {
        if let Some(holder) = assigned_owner[j] {
            if assignment[j].is_none() {
                return Ok(false);
            }
            owner[j] = holder;
        } else {
            if assignment[j].is_some() {
                return Ok(false);
            }
            owner[j] = j;
        }
    }

    // Build flat CSR strict current-owner envy digraph: edge i -> owner[j] iff j >_i assignment[i].
    let mut adj_offsets = Vec::with_capacity(n + 1);
    let mut adj_targets = Vec::new();
    adj_offsets.push(0);
    for (i, &cur) in assignment.iter().enumerate().take(n) {
        for &j in market.pref_slice(i) {
            if cur == Some(j) {
                break;
            }
            let target = owner[j];
            if target == i {
                return Ok(false);
            }
            adj_targets.push(target);
        }
        adj_offsets.push(adj_targets.len());
    }

    Ok(csr_graph_is_acyclic(n, &adj_offsets, &adj_targets))
}

/// Verify student (doctor) Pareto efficiency of a many-to-one [`Matching`] on a [`Market`]
/// among all capacity-feasible, mutually acceptable ($E_{\mathrm{acc}}$) allocations.
///
/// An individually rational, mutually acceptable matching $\mu$ is Pareto-efficient for
/// students if and only if:
/// 1. No student $d$ strictly prefers an under-filled school $h$ ($|\mu(h)| < q_h$) at which
///    $d$ is acceptable ($R_h(d) < \infty$); and
/// 2. The school-to-school seat-trade digraph $G_H$ (with edge $h_a \to h_b$ whenever some
///    $d \in \mu(h_a)$ strictly prefers $h_b \succ_d h_a$ with $R_{h_b}(d) < \infty$) is acyclic.
pub fn verify_school_choice_pareto_efficiency(
    market: &Market,
    matching: &Matching,
) -> Result<bool> {
    let n = market.num_doctors();
    let m = market.num_hospitals();
    let quotas = market.hospital_quotas();

    let (is_valid, cap_violations) = audit_structure_and_capacity(n, quotas, matching)?;
    if !is_valid || !cap_violations.is_empty() {
        return Ok(false);
    }
    if n == 0 || m == 0 {
        return Ok(true);
    }

    // Collect deduplicated edges (h_cur, h_target) flat, then pack into CSR (zero Vec<Vec>).
    let use_dense_edges = m <= 4_096;
    let mut edge_seen_dense = if use_dense_edges {
        vec![0u8; m * m]
    } else {
        Vec::new()
    };
    let mut edge_seen_sparse: HashSet<(HospitalId, HospitalId)> = HashSet::new();
    let mut raw_edges: Vec<(HospitalId, HospitalId)> = Vec::new();
    let mut out_deg = vec![0usize; m];

    for d in 0..n {
        let list = market.doctor_pref_slice(d);
        let cur_h_opt = matching.doctor_match[d];
        let scan_limit = match cur_h_opt {
            Some(h_cur) => {
                let r_d = market.doctor_rank(d, h_cur);
                let r_h = market.hospital_rank(h_cur, d);
                if r_d == UNACCEPTABLE || r_h == UNACCEPTABLE {
                    return Ok(false);
                }
                r_d as usize
            }
            None => list.len(),
        };

        for &h_target in list.iter().take(scan_limit) {
            if quotas[h_target] == 0 || market.hospital_rank(h_target, d) == UNACCEPTABLE {
                continue;
            }
            if matching.hospital_matches[h_target].len() < quotas[h_target] {
                return Ok(false);
            }
            if let Some(h_cur) = cur_h_opt {
                if h_cur != h_target {
                    let inserted = if use_dense_edges {
                        let eidx = h_cur * m + h_target;
                        if edge_seen_dense[eidx] != 0 {
                            false
                        } else {
                            edge_seen_dense[eidx] = 1;
                            true
                        }
                    } else {
                        edge_seen_sparse.insert((h_cur, h_target))
                    };
                    if inserted {
                        raw_edges.push((h_cur, h_target));
                        out_deg[h_cur] += 1;
                    }
                }
            }
        }
    }

    let mut adj_offsets = Vec::with_capacity(m + 1);
    adj_offsets.push(0);
    let mut total_edges = 0usize;
    for &deg in &out_deg {
        total_edges += deg;
        adj_offsets.push(total_edges);
    }
    let mut write_pos = adj_offsets[..m].to_vec();
    let mut adj_targets = vec![0usize; total_edges];
    for (u, v) in raw_edges {
        let dst = write_pos[u];
        adj_targets[dst] = v;
        write_pos[u] = dst + 1;
    }

    Ok(csr_graph_is_acyclic(m, &adj_offsets, &adj_targets))
}

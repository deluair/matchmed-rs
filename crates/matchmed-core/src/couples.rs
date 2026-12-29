//! Roth & Peranson (1999) NRMP Couples Matching Algorithm with unstable-chain resolution.
//!
//! Implements Phase 1 base singles Deferred Acceptance followed by Phase 2 sequential
//! couple insertion, full couple withdrawal, flat CSR inverted-index vacancy-chain resolution,
//! $O(1)$ incremental Zobrist state-hash cycle detection, and deterministic order-permutation
//! restarts.

use std::collections::{HashSet, VecDeque};

use crate::error::{MatchmedError, Result};
use crate::market::{
    CoupleId, CouplePrefPair, CoupleSpec, CouplesMarket, DoctorId, HospitalId, Matching,
    MatchingSummary, Rank, UNACCEPTABLE,
};
use crate::rng::Xoshiro256PlusPlus;
use crate::verify::{verify_couples_stability, StabilityReport};

/// Ordering strategy for inserting couples during Phase 2 of Roth-Peranson.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoupleInsertionOrder {
    /// Insert couples in ascending input index order `0..K`.
    InputOrder,
    /// Insert couples in reverse index order `(0..K).rev()`.
    ReverseOrder,
    /// Deterministically shuffle couple order using the supplied 64-bit seed.
    DeterministicShuffle(u64),
}

/// Configuration for [`roth_peranson_match`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RothPeransonConfig {
    /// Hard cap on Phase 2 proposal/withdrawal chain steps per restart attempt.
    pub max_chain_steps: usize,
    /// Maximum number of deterministic couple-order restarts if a cycle is hit.
    pub max_restarts: usize,
    /// Initial couple insertion order.
    pub insertion_order: CoupleInsertionOrder,
    /// Whether to track 64-bit state fingerprints to detect cycles immediately.
    pub detect_cycles: bool,
}

impl Default for RothPeransonConfig {
    fn default() -> Self {
        Self {
            max_chain_steps: 250_000,
            max_restarts: 8,
            insertion_order: CoupleInsertionOrder::InputOrder,
            detect_cycles: true,
        }
    }
}

/// Convergence status returned by [`roth_peranson_match`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RothPeransonStatus {
    /// Terminated with an exact verified stable matching (0 single or couple blocking coalitions).
    Stable,
    /// Terminated cleanly after exhausting restarts with the reported count of remaining blocks.
    ConvergedWithBlockingPairs(usize),
    /// Hit `max_chain_steps` across all permitted restarts due to preference cycling.
    CycleLimitReached,
}

/// Telemetry counters recorded during Roth-Peranson execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RothPeransonTrace {
    /// Number of proposals issued during Phase 1 base singles DA.
    pub base_singles_proposals: usize,
    /// Number of joint pair proposals issued by couples in Phase 2.
    pub couple_proposals: usize,
    /// Number of full couple withdrawals triggered by partner displacement.
    pub couple_withdrawals: usize,
    /// Number of vacancy-chain re-evaluation passes performed.
    pub vacancy_rechecks: usize,
    /// Total Phase 2 chain steps executed in the final attempt.
    pub chain_steps: usize,
    /// Number of order-permutation restarts performed after cycle detection.
    pub restarts_used: usize,
    /// Whether any preference cycle was encountered across attempts.
    pub cycle_detected: bool,
}

/// Complete result of a Roth-Peranson (1999) couples matching solve.
#[derive(Debug, Clone, PartialEq)]
pub struct RothPeransonResult {
    /// Terminal matching across all singles and couple partners.
    pub matching: Matching,
    /// Exact convergence and stability classification.
    pub status: RothPeransonStatus,
    /// Phase 1 + Phase 2 execution telemetry.
    pub trace: RothPeransonTrace,
    /// Exact single-pair and couple-coalition stability verification report.
    pub stability_report: StabilityReport,
    /// Aggregate capacity, fill-rate, and rank welfare summary.
    pub summary: MatchingSummary,
}

impl RothPeransonResult {
    /// Serialize the Roth-Peranson result summary to JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        let status_str = match self.status {
            RothPeransonStatus::Stable => "stable".to_string(),
            RothPeransonStatus::ConvergedWithBlockingPairs(k) => {
                format!("converged_with_{k}_blocking_pairs")
            }
            RothPeransonStatus::CycleLimitReached => "cycle_limit_reached".to_string(),
        };
        format!(
            "{{\n  \"status\": \"{status_str}\",\n  \"base_singles_proposals\": {},\n  \"couple_proposals\": {},\n  \"couple_withdrawals\": {},\n  \"vacancy_rechecks\": {},\n  \"chain_steps\": {},\n  \"restarts_used\": {},\n  \"cycle_detected\": {},\n  \"is_stable\": {},\n  \"total_blocking_count\": {}\n}}",
            self.trace.base_singles_proposals,
            self.trace.couple_proposals,
            self.trace.couple_withdrawals,
            self.trace.vacancy_rechecks,
            self.trace.chain_steps,
            self.trace.restarts_used,
            self.trace.cycle_detected,
            self.stability_report.is_stable,
            self.stability_report.total_blocking_count(),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DoctorRole {
    Single(usize),
    Couple { couple_id: CoupleId },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Applicant {
    Single(usize),
    Couple(CoupleId),
}

#[derive(Debug, Clone, Copy)]
enum ApplicantRef {
    Single { s_idx: usize, rank: Rank },
    Couple { couple_id: CoupleId, rank: Rank },
}

/// Deterministic 64-bit SplitMix64 Zobrist hash key for incremental $O(1)$ state fingerprinting.
#[inline]
const fn zobrist_key(tag: u64, idx: usize, val: usize) -> u64 {
    let mut z = tag
        ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (val as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
const fn match_code(opt_h: Option<HospitalId>) -> usize {
    match opt_h {
        Some(h) => h + 1,
        None => 0,
    }
}

/// Mutable state for a single Phase 2 Roth-Peranson run with flat contiguous cohort storage
/// and $O(1)$ incremental Zobrist state hashing.
struct Phase2State<'a> {
    doctor_match: Vec<Option<HospitalId>>,
    cohort_offsets: &'a [usize],
    cohort_len: Vec<usize>,
    cohort_buf: Vec<(Rank, DoctorId)>,
    single_cursor: Vec<usize>,
    single_cur_rank: Vec<Rank>,
    couple_cursor: Vec<usize>,
    couple_cur_rank: Vec<Rank>,
    active_couple: Vec<bool>,
    stack: Vec<Applicant>,
    vacancies: VecDeque<HospitalId>,
    in_vacancies: Vec<u8>,
    state_hash: u64,
    trace: RothPeransonTrace,
}

impl<'a> Phase2State<'a> {
    #[inline]
    fn set_doctor_match(&mut self, d: DoctorId, new_val: Option<HospitalId>) {
        let old = self.doctor_match[d];
        if old != new_val {
            self.state_hash ^= zobrist_key(1, d, match_code(old));
            self.state_hash ^= zobrist_key(1, d, match_code(new_val));
            self.doctor_match[d] = new_val;
        }
    }

    #[inline]
    fn set_single_cursor(&mut self, s_idx: usize, new_val: usize) {
        let old = self.single_cursor[s_idx];
        if old != new_val {
            self.state_hash ^= zobrist_key(2, s_idx, old);
            self.state_hash ^= zobrist_key(2, s_idx, new_val);
            self.single_cursor[s_idx] = new_val;
        }
    }

    #[inline]
    fn set_couple_cursor(&mut self, c_id: CoupleId, new_val: usize) {
        let old = self.couple_cursor[c_id];
        if old != new_val {
            self.state_hash ^= zobrist_key(3, c_id, old);
            self.state_hash ^= zobrist_key(3, c_id, new_val);
            self.couple_cursor[c_id] = new_val;
        }
    }

    #[inline]
    fn fingerprint(&self, stage_idx: usize) -> u64 {
        const FNV_PRIME: u64 = 0x0100_0000_01b3;
        let mut h = self.state_hash ^ zobrist_key(4, stage_idx, self.vacancies.len());
        for &vh in &self.vacancies {
            h ^= (vh as u64).wrapping_add(0x9E37_79B9);
            h = h.wrapping_mul(FNV_PRIME);
        }
        h
    }

    #[inline]
    fn push_vacancy(&mut self, h: HospitalId) {
        if self.in_vacancies[h] == 0 {
            self.in_vacancies[h] = 1;
            self.vacancies.push_back(h);
        }
    }

    #[inline]
    fn cohort_slice(&self, h: HospitalId) -> &[(Rank, DoctorId)] {
        let off = self.cohort_offsets[h];
        &self.cohort_buf[off..off + self.cohort_len[h]]
    }

    #[inline]
    fn cohort_insert(&mut self, h: HospitalId, rank: Rank, doc: DoctorId) {
        let off = self.cohort_offsets[h];
        let len = self.cohort_len[h];
        let pos = self.cohort_buf[off..off + len].partition_point(|&(r, _)| r < rank);
        self.cohort_buf
            .copy_within(off + pos..off + len, off + pos + 1);
        self.cohort_buf[off + pos] = (rank, doc);
        self.cohort_len[h] = len + 1;
    }

    #[inline]
    fn cohort_pop(&mut self, h: HospitalId) -> Option<(Rank, DoctorId)> {
        let len = self.cohort_len[h];
        if len == 0 {
            None
        } else {
            let off = self.cohort_offsets[h];
            self.cohort_len[h] = len - 1;
            Some(self.cohort_buf[off + len - 1])
        }
    }

    #[inline]
    fn cohort_remove(&mut self, h: HospitalId, doc: DoctorId) {
        let off = self.cohort_offsets[h];
        let len = self.cohort_len[h];
        if let Some(pos) = self.cohort_buf[off..off + len]
            .iter()
            .position(|&(_, d)| d == doc)
        {
            self.cohort_buf
                .copy_within(off + pos + 1..off + len, off + pos);
            self.cohort_len[h] = len - 1;
        }
    }

    #[inline]
    fn can_accept_single_current(
        &self,
        market: &CouplesMarket,
        h: HospitalId,
        doc: DoctorId,
    ) -> bool {
        let q_h = market.hospital_quotas()[h];
        if q_h == 0 {
            return false;
        }
        let r_h = market.hospital_rank(h, doc);
        if r_h == UNACCEPTABLE {
            return false;
        }
        let c = self.cohort_slice(h);
        if c.len() < q_h {
            true
        } else {
            c.last().is_some_and(|&(worst_r, _)| r_h < worst_r)
        }
    }

    #[inline]
    fn worst_excluding(&self, h: HospitalId, excl1: DoctorId, excl2: DoctorId) -> Option<Rank> {
        for &(r, d) in self.cohort_slice(h).iter().rev() {
            if d != excl1 && d != excl2 {
                return Some(r);
            }
        }
        None
    }

    fn can_accept_partner_post_departure(
        &self,
        market: &CouplesMarket,
        h: HospitalId,
        applicant: DoctorId,
        d1: DoctorId,
        d2: DoctorId,
    ) -> bool {
        let q_h = market.hospital_quotas()[h];
        if q_h == 0 {
            return false;
        }
        let r_h = market.hospital_rank(h, applicant);
        if r_h == UNACCEPTABLE {
            return false;
        }
        let departures = usize::from(self.doctor_match[d1] == Some(h))
            + usize::from(self.doctor_match[d2] == Some(h));
        let tilde_f = self.cohort_len[h].saturating_sub(departures);
        if tilde_f < q_h {
            true
        } else {
            self.worst_excluding(h, d1, d2)
                .is_some_and(|worst_r| r_h < worst_r)
        }
    }

    fn can_accept_same_hospital_post_departure(
        &self,
        market: &CouplesMarket,
        h: HospitalId,
        d1: DoctorId,
        d2: DoctorId,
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
        let departures = usize::from(self.doctor_match[d1] == Some(h))
            + usize::from(self.doctor_match[d2] == Some(h));
        let tilde_f = self.cohort_len[h].saturating_sub(departures);
        let vac = q_h.saturating_sub(tilde_f);
        if vac >= 2 {
            true
        } else if vac == 1 {
            self.worst_excluding(h, d1, d2)
                .is_some_and(|w1| worst_of_pair < w1)
        } else {
            let c = self.cohort_slice(h);
            c.len() >= 2 && worst_of_pair < c[c.len() - 2].0
        }
    }

    fn can_couple_pair_accept_post_departure(
        &self,
        market: &CouplesMarket,
        couple: &CoupleSpec,
        pair: CouplePrefPair,
    ) -> bool {
        let d1 = couple.first_doctor;
        let d2 = couple.second_doctor;
        match (pair.first, pair.second) {
            (Some(h1), Some(h2)) if h1 != h2 => {
                self.can_accept_partner_post_departure(market, h1, d1, d1, d2)
                    && self.can_accept_partner_post_departure(market, h2, d2, d1, d2)
            }
            (Some(h1), Some(h2)) if h1 == h2 => {
                self.can_accept_same_hospital_post_departure(market, h1, d1, d2)
            }
            (Some(h1), None) => self.can_accept_partner_post_departure(market, h1, d1, d1, d2),
            (None, Some(h2)) => self.can_accept_partner_post_departure(market, h2, d2, d1, d2),
            _ => false,
        }
    }

    /// Handle 0, 1, or 2 doctors evicted from hospital cohorts without double-withdrawing a couple.
    fn displace_doctors(
        &mut self,
        market: &CouplesMarket,
        roles: &[DoctorRole],
        evicted: &[DoctorId],
    ) {
        let mut withdrawn_couples: [Option<CoupleId>; 2] = [None; 2];
        let mut withdrawn_len = 0usize;

        for &d_ev in evicted {
            match roles[d_ev] {
                DoctorRole::Single(s_out) => {
                    self.set_doctor_match(d_ev, None);
                    self.single_cur_rank[s_out] = UNACCEPTABLE;
                    self.stack.push(Applicant::Single(s_out));
                }
                DoctorRole::Couple { couple_id: c_out } => {
                    if withdrawn_couples[..withdrawn_len].contains(&Some(c_out)) {
                        continue;
                    }
                    if withdrawn_len < 2 {
                        withdrawn_couples[withdrawn_len] = Some(c_out);
                        withdrawn_len += 1;
                    }
                    self.trace.couple_withdrawals += 1;
                    let couple = &market.couples()[c_out];
                    let d1 = couple.first_doctor;
                    let d2 = couple.second_doctor;
                    let other_doc = if d_ev == d1 { d2 } else { d1 };
                    if !evicted.contains(&other_doc) {
                        if let Some(h_other) = self.doctor_match[other_doc] {
                            self.cohort_remove(h_other, other_doc);
                            self.push_vacancy(h_other);
                        }
                    }
                    self.set_doctor_match(d1, None);
                    self.set_doctor_match(d2, None);
                    self.couple_cur_rank[c_out] = UNACCEPTABLE;
                    self.stack.push(Applicant::Couple(c_out));
                }
            }
        }
    }
}

/// Solve a residency market with couples via the Roth & Peranson (1999) algorithm.
///
/// See `docs/MATH_SPEC.md`, Section 3.4.
pub fn roth_peranson_match(
    market: &CouplesMarket,
    config: &RothPeransonConfig,
) -> Result<RothPeransonResult> {
    if config.max_chain_steps == 0 {
        return Err(MatchmedError::InvalidParameter {
            name: "max_chain_steps",
            message: "max_chain_steps must be >= 1".to_string(),
        });
    }

    let n = market.num_doctors();
    let m = market.num_hospitals();
    let num_singles = market.num_singles();
    let num_couples = market.num_couples();

    if n == 0 || m == 0 {
        let matching = Matching::empty(n, m);
        let stability_report = verify_couples_stability(market, &matching)?;
        let summary = MatchingSummary::from_couples_matching(market, &matching)?;
        return Ok(RothPeransonResult {
            matching,
            status: RothPeransonStatus::Stable,
            trace: RothPeransonTrace::default(),
            stability_report,
            summary,
        });
    }

    // Build doctor role lookup table.
    let mut roles = vec![DoctorRole::Single(0); n];
    for (s_idx, &doc_id) in market.singles().iter().enumerate() {
        roles[doc_id] = DoctorRole::Single(s_idx);
    }
    for couple in market.couples() {
        roles[couple.first_doctor] = DoctorRole::Couple {
            couple_id: couple.id,
        };
        roles[couple.second_doctor] = DoctorRole::Couple {
            couple_id: couple.id,
        };
    }

    // Build flat CSR inverted index: hospital -> applicants who rank it (zero nested Vec<Vec>).
    let mut app_counts = vec![0usize; m];
    for s_idx in 0..num_singles {
        for &h in market.single_pref_slice(s_idx) {
            app_counts[h] += 1;
        }
    }
    for couple in market.couples() {
        for &pair in market.couple_pref_slice(couple.id) {
            if let Some(h1) = pair.first {
                app_counts[h1] += 1;
            }
            if let Some(h2) = pair.second {
                if pair.first != Some(h2) {
                    app_counts[h2] += 1;
                }
            }
        }
    }
    let mut hosp_app_offsets = Vec::with_capacity(m + 1);
    hosp_app_offsets.push(0);
    let mut total_app_refs = 0usize;
    for &c in &app_counts {
        total_app_refs += c;
        hosp_app_offsets.push(total_app_refs);
    }
    let mut write_pos = hosp_app_offsets[..m].to_vec();
    let mut hosp_app_flat = vec![ApplicantRef::Single { s_idx: 0, rank: 0 }; total_app_refs];
    for s_idx in 0..num_singles {
        for (r, &h) in market.single_pref_slice(s_idx).iter().enumerate() {
            let dst = write_pos[h];
            hosp_app_flat[dst] = ApplicantRef::Single {
                s_idx,
                rank: r as Rank,
            };
            write_pos[h] = dst + 1;
        }
    }
    for couple in market.couples() {
        for (r, &pair) in market.couple_pref_slice(couple.id).iter().enumerate() {
            let entry = ApplicantRef::Couple {
                couple_id: couple.id,
                rank: r as Rank,
            };
            if let Some(h1) = pair.first {
                let dst = write_pos[h1];
                hosp_app_flat[dst] = entry;
                write_pos[h1] = dst + 1;
            }
            if let Some(h2) = pair.second {
                if pair.first != Some(h2) {
                    let dst = write_pos[h2];
                    hosp_app_flat[dst] = entry;
                    write_pos[h2] = dst + 1;
                }
            }
        }
    }

    // Precompute flat contiguous cohort offsets (q_h.min(n) + 2 slots per hospital).
    let quotas = market.hospital_quotas();
    let mut cohort_offsets = Vec::with_capacity(m + 1);
    cohort_offsets.push(0);
    let mut cohort_total = 0usize;
    for &q in quotas {
        cohort_total += q.min(n) + 2;
        cohort_offsets.push(cohort_total);
    }

    // Phase 1: Base singles Doctor-Proposing DA (invariant across couple-order restarts).
    let base = run_phase1_singles(market, &cohort_offsets, cohort_total);

    if num_couples == 0 {
        let matching = Matching::from_doctor_matches(base.doctor_match, m)?;
        let stability_report = verify_couples_stability(market, &matching)?;
        let summary = MatchingSummary::from_couples_matching(market, &matching)?;
        let status = if stability_report.is_stable {
            RothPeransonStatus::Stable
        } else {
            RothPeransonStatus::ConvergedWithBlockingPairs(stability_report.total_blocking_count())
        };
        return Ok(RothPeransonResult {
            matching,
            status,
            trace: RothPeransonTrace {
                base_singles_proposals: base.proposals,
                ..RothPeransonTrace::default()
            },
            stability_report,
            summary,
        });
    }

    // Precompute initial Zobrist hash of base Phase 1 snapshot (reused across all restarts).
    let mut base_state_hash = 0u64;
    for (d, &opt_h) in base.doctor_match.iter().enumerate() {
        base_state_hash ^= zobrist_key(1, d, match_code(opt_h));
    }
    for (s_idx, &sc) in base.single_cursor.iter().enumerate() {
        base_state_hash ^= zobrist_key(2, s_idx, sc);
    }
    for c_id in 0..num_couples {
        base_state_hash ^= zobrist_key(3, c_id, 0);
    }

    let base_order: Vec<CoupleId> = match config.insertion_order {
        CoupleInsertionOrder::InputOrder => (0..num_couples).collect(),
        CoupleInsertionOrder::ReverseOrder => (0..num_couples).rev().collect(),
        CoupleInsertionOrder::DeterministicShuffle(seed) => {
            let mut v: Vec<CoupleId> = (0..num_couples).collect();
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            rng.shuffle(&mut v);
            v
        }
    };

    let restart_seed = match config.insertion_order {
        CoupleInsertionOrder::DeterministicShuffle(seed) => seed ^ 0x517C_C1B7_2722_0A95,
        _ => 0x2026_1228_9E37_79B9,
    };

    let mut any_cycle_detected = false;
    let mut best_attempt: Option<(Matching, RothPeransonTrace, StabilityReport, bool)> = None;

    // Pre-allocate Phase 2 scratch state, order buffer, and cycle hash table once across all restarts.
    let mut order: Vec<CoupleId> = vec![0usize; num_couples];
    let mut state = Phase2State {
        doctor_match: vec![None; n],
        cohort_offsets: &cohort_offsets,
        cohort_len: vec![0usize; m],
        cohort_buf: vec![(UNACCEPTABLE, 0usize); cohort_total],
        single_cursor: vec![0usize; num_singles],
        single_cur_rank: vec![UNACCEPTABLE; num_singles],
        couple_cursor: vec![0usize; num_couples],
        couple_cur_rank: vec![UNACCEPTABLE; num_couples],
        active_couple: vec![false; num_couples],
        stack: Vec::with_capacity(num_singles.min(64) + num_couples),
        vacancies: VecDeque::with_capacity(m.min(64)),
        in_vacancies: vec![0u8; m],
        state_hash: base_state_hash,
        trace: RothPeransonTrace::default(),
    };
    let mut visited_hashes: HashSet<u64> = HashSet::new();

    for restart_idx in 0..=config.max_restarts {
        order.copy_from_slice(&base_order);
        if restart_idx > 0 {
            let mut rng = Xoshiro256PlusPlus::from_replication(restart_seed, restart_idx as u64);
            rng.shuffle(&mut order);
        }

        state.doctor_match.copy_from_slice(&base.doctor_match);
        state.cohort_len.copy_from_slice(&base.cohort_len);
        state.cohort_buf.copy_from_slice(&base.cohort_buf);
        state.single_cursor.copy_from_slice(&base.single_cursor);
        state.single_cur_rank.copy_from_slice(&base.single_cur_rank);
        state.couple_cursor.fill(0);
        state.couple_cur_rank.fill(UNACCEPTABLE);
        state.active_couple.fill(false);
        state.stack.clear();
        state.vacancies.clear();
        state.in_vacancies.fill(0);
        state.state_hash = base_state_hash;
        state.trace = RothPeransonTrace {
            base_singles_proposals: base.proposals,
            restarts_used: restart_idx,
            ..RothPeransonTrace::default()
        };
        visited_hashes.clear();
        let mut hit_limit_or_cycle = false;

        for (stage_idx, &c_id) in order.iter().enumerate() {
            state.active_couple[c_id] = true;
            state.set_couple_cursor(c_id, 0);
            state.stack.push(Applicant::Couple(c_id));

            if !resolve_active_chains(
                market,
                config,
                &roles,
                &hosp_app_offsets,
                &hosp_app_flat,
                stage_idx,
                &mut state,
                &mut visited_hashes,
            ) {
                hit_limit_or_cycle = true;
                any_cycle_detected = true;
                break;
            }
        }

        let mut matching = Matching::from_doctor_matches(state.doctor_match.clone(), m)?;
        let mut stability_report = verify_couples_stability(market, &matching)?;

        // Safety resolution loop: while any blocking pair remains and no cycle/limit was hit,
        // seed vacancies with the target hospitals of reported blockers and re-converge.
        while !stability_report.is_stable
            && !hit_limit_or_cycle
            && state.trace.chain_steps < config.max_chain_steps
        {
            for bp in &stability_report.single_blocking_pairs {
                state.push_vacancy(bp.hospital);
            }
            for cb in &stability_report.couple_blocking_coalitions {
                if let Some(h1) = cb.proposed_pair.first {
                    state.push_vacancy(h1);
                }
                if let Some(h2) = cb.proposed_pair.second {
                    state.push_vacancy(h2);
                }
            }
            if !resolve_active_chains(
                market,
                config,
                &roles,
                &hosp_app_offsets,
                &hosp_app_flat,
                num_couples,
                &mut state,
                &mut visited_hashes,
            ) {
                hit_limit_or_cycle = true;
                any_cycle_detected = true;
            }
            matching = Matching::from_doctor_matches(state.doctor_match.clone(), m)?;
            stability_report = verify_couples_stability(market, &matching)?;
        }

        state.trace.cycle_detected = any_cycle_detected || state.trace.cycle_detected;

        if stability_report.is_stable {
            let summary = MatchingSummary::from_couples_matching(market, &matching)?;
            return Ok(RothPeransonResult {
                matching,
                status: RothPeransonStatus::Stable,
                trace: state.trace,
                stability_report,
                summary,
            });
        }

        let cur_blocks = stability_report.total_blocking_count();
        let replace_best = match &best_attempt {
            None => true,
            Some((_, _, best_rep, _)) => cur_blocks < best_rep.total_blocking_count(),
        };
        if replace_best {
            best_attempt = Some((matching, state.trace, stability_report, hit_limit_or_cycle));
        }
    }

    if let Some((matching, mut trace, stability_report, hit_limit)) = best_attempt {
        trace.cycle_detected = any_cycle_detected;
        trace.restarts_used = config.max_restarts;
        let summary = MatchingSummary::from_couples_matching(market, &matching)?;
        let status = if hit_limit || any_cycle_detected {
            RothPeransonStatus::CycleLimitReached
        } else {
            RothPeransonStatus::ConvergedWithBlockingPairs(stability_report.total_blocking_count())
        };
        Ok(RothPeransonResult {
            matching,
            status,
            trace,
            stability_report,
            summary,
        })
    } else {
        Err(MatchmedError::CycleDetected {
            steps: config.max_chain_steps,
            restarts: config.max_restarts,
        })
    }
}

struct Phase1Snapshot {
    doctor_match: Vec<Option<HospitalId>>,
    cohort_len: Vec<usize>,
    cohort_buf: Vec<(Rank, DoctorId)>,
    single_cursor: Vec<usize>,
    single_cur_rank: Vec<Rank>,
    proposals: usize,
}

fn run_phase1_singles(
    market: &CouplesMarket,
    cohort_offsets: &[usize],
    cohort_total: usize,
) -> Phase1Snapshot {
    let n = market.num_doctors();
    let m = market.num_hospitals();
    let s_count = market.num_singles();
    let quotas = market.hospital_quotas();
    let singles = market.singles();

    let mut doctor_match: Vec<Option<HospitalId>> = vec![None; n];
    let mut cohort_len = vec![0usize; m];
    let mut cohort_buf = vec![(UNACCEPTABLE, 0usize); cohort_total];
    let mut single_cursor = vec![0usize; s_count];
    let mut single_cur_rank = vec![UNACCEPTABLE; s_count];
    let mut doc_to_single_idx: Vec<usize> = vec![usize::MAX; n];
    let mut free: VecDeque<usize> = VecDeque::with_capacity(s_count);

    for (s_idx, &doc_id) in singles.iter().enumerate() {
        doc_to_single_idx[doc_id] = s_idx;
        if !market.single_pref_slice(s_idx).is_empty() {
            free.push_back(s_idx);
        }
    }

    let mut proposals = 0usize;

    while let Some(s_idx) = free.pop_front() {
        let d = singles[s_idx];
        let prefs = market.single_pref_slice(s_idx);
        while single_cursor[s_idx] < prefs.len() {
            let prop_rank = single_cursor[s_idx] as Rank;
            let h = prefs[single_cursor[s_idx]];
            single_cursor[s_idx] += 1;
            proposals += 1;

            let q_h = quotas[h];
            let r_h = market.hospital_rank(h, d);
            if q_h == 0 || r_h == UNACCEPTABLE {
                continue;
            }
            let off = cohort_offsets[h];
            let len = cohort_len[h];
            if len < q_h {
                let pos = cohort_buf[off..off + len].partition_point(|&(r, _)| r < r_h);
                cohort_buf.copy_within(off + pos..off + len, off + pos + 1);
                cohort_buf[off + pos] = (r_h, d);
                cohort_len[h] = len + 1;
                doctor_match[d] = Some(h);
                single_cur_rank[s_idx] = prop_rank;
                break;
            } else if len > 0 {
                let (worst_r, worst_doc) = cohort_buf[off + len - 1];
                if r_h < worst_r {
                    let trimmed = len - 1;
                    let pos = cohort_buf[off..off + trimmed].partition_point(|&(r, _)| r < r_h);
                    cohort_buf.copy_within(off + pos..off + trimmed, off + pos + 1);
                    cohort_buf[off + pos] = (r_h, d);
                    doctor_match[d] = Some(h);
                    single_cur_rank[s_idx] = prop_rank;

                    doctor_match[worst_doc] = None;
                    let s_out = doc_to_single_idx[worst_doc];
                    if s_out < s_count {
                        single_cur_rank[s_out] = UNACCEPTABLE;
                        if single_cursor[s_out] < market.single_pref_slice(s_out).len() {
                            free.push_back(s_out);
                        }
                    }
                    break;
                }
            }
        }
    }

    Phase1Snapshot {
        doctor_match,
        cohort_len,
        cohort_buf,
        single_cursor,
        single_cur_rank,
        proposals,
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_active_chains(
    market: &CouplesMarket,
    config: &RothPeransonConfig,
    roles: &[DoctorRole],
    hosp_app_offsets: &[usize],
    hosp_app_flat: &[ApplicantRef],
    stage_idx: usize,
    state: &mut Phase2State<'_>,
    visited_hashes: &mut HashSet<u64>,
) -> bool {
    let quotas = market.hospital_quotas();
    let singles = market.singles();

    while !state.stack.is_empty() || !state.vacancies.is_empty() {
        // Step 2a: Process proposal stack.
        while let Some(app) = state.stack.pop() {
            if state.trace.chain_steps >= config.max_chain_steps {
                state.trace.cycle_detected = true;
                return false;
            }
            state.trace.chain_steps += 1;

            match app {
                Applicant::Single(s_idx) => {
                    let d = singles[s_idx];
                    if state.doctor_match[d].is_some() {
                        continue;
                    }
                    let prefs = market.single_pref_slice(s_idx);
                    while state.single_cursor[s_idx] < prefs.len() {
                        let cur = state.single_cursor[s_idx];
                        let prop_rank = cur as Rank;
                        let h = prefs[cur];
                        state.set_single_cursor(s_idx, cur + 1);

                        let q_h = quotas[h];
                        let r_h = market.hospital_rank(h, d);
                        if q_h == 0 || r_h == UNACCEPTABLE {
                            continue;
                        }
                        if state.cohort_len[h] < q_h {
                            state.cohort_insert(h, r_h, d);
                            state.set_doctor_match(d, Some(h));
                            state.single_cur_rank[s_idx] = prop_rank;
                            break;
                        } else if let Some(&(worst_r, worst_doc)) = state.cohort_slice(h).last() {
                            if r_h < worst_r {
                                let _ = state.cohort_pop(h);
                                state.cohort_insert(h, r_h, d);
                                state.set_doctor_match(d, Some(h));
                                state.single_cur_rank[s_idx] = prop_rank;
                                state.displace_doctors(market, roles, &[worst_doc]);
                                break;
                            }
                        }
                    }
                }
                Applicant::Couple(c_id) => {
                    let couple = &market.couples()[c_id];
                    let d1 = couple.first_doctor;
                    let d2 = couple.second_doctor;
                    if state.doctor_match[d1].is_some() || state.doctor_match[d2].is_some() {
                        continue;
                    }
                    let couple_prefs = market.couple_pref_slice(c_id);
                    while state.couple_cursor[c_id] < couple_prefs.len() {
                        let cur = state.couple_cursor[c_id];
                        let prop_rank = cur as Rank;
                        let pair = couple_prefs[cur];
                        state.set_couple_cursor(c_id, cur + 1);
                        state.trace.couple_proposals += 1;

                        match (pair.first, pair.second) {
                            (Some(h1), Some(h2)) if h1 != h2 => {
                                if state.can_accept_single_current(market, h1, d1)
                                    && state.can_accept_single_current(market, h2, d2)
                                {
                                    let mut evicted = [0usize; 2];
                                    let mut ev_len = 0usize;

                                    let r1 = market.hospital_rank(h1, d1);
                                    if state.cohort_len[h1] == quotas[h1] {
                                        if let Some((_, d_out)) = state.cohort_pop(h1) {
                                            evicted[ev_len] = d_out;
                                            ev_len += 1;
                                        }
                                    }
                                    state.cohort_insert(h1, r1, d1);
                                    state.set_doctor_match(d1, Some(h1));

                                    let r2 = market.hospital_rank(h2, d2);
                                    if state.cohort_len[h2] == quotas[h2] {
                                        if let Some((_, d_out)) = state.cohort_pop(h2) {
                                            evicted[ev_len] = d_out;
                                            ev_len += 1;
                                        }
                                    }
                                    state.cohort_insert(h2, r2, d2);
                                    state.set_doctor_match(d2, Some(h2));

                                    state.couple_cur_rank[c_id] = prop_rank;
                                    if ev_len > 0 {
                                        state.displace_doctors(market, roles, &evicted[..ev_len]);
                                    }
                                    break;
                                }
                            }
                            (Some(h1), Some(h2)) if h1 == h2 => {
                                if state.can_accept_same_hospital_post_departure(market, h1, d1, d2)
                                {
                                    let r1 = market.hospital_rank(h1, d1);
                                    let r2 = market.hospital_rank(h1, d2);
                                    state.cohort_insert(h1, r1, d1);
                                    state.cohort_insert(h1, r2, d2);
                                    let mut evicted = [0usize; 2];
                                    let mut ev_len = 0usize;
                                    while state.cohort_len[h1] > quotas[h1] {
                                        if let Some((_, d_out)) = state.cohort_pop(h1) {
                                            if ev_len < 2 {
                                                evicted[ev_len] = d_out;
                                                ev_len += 1;
                                            }
                                        }
                                    }
                                    state.set_doctor_match(d1, Some(h1));
                                    state.set_doctor_match(d2, Some(h1));
                                    state.couple_cur_rank[c_id] = prop_rank;
                                    if ev_len > 0 {
                                        state.displace_doctors(market, roles, &evicted[..ev_len]);
                                    }
                                    break;
                                }
                            }
                            (Some(h1), None) => {
                                if state.can_accept_single_current(market, h1, d1) {
                                    let r1 = market.hospital_rank(h1, d1);
                                    let mut evicted = [0usize; 1];
                                    let mut ev_len = 0usize;
                                    if state.cohort_len[h1] == quotas[h1] {
                                        if let Some((_, d_out)) = state.cohort_pop(h1) {
                                            evicted[0] = d_out;
                                            ev_len = 1;
                                        }
                                    }
                                    state.cohort_insert(h1, r1, d1);
                                    state.set_doctor_match(d1, Some(h1));
                                    state.set_doctor_match(d2, None);
                                    state.couple_cur_rank[c_id] = prop_rank;
                                    if ev_len > 0 {
                                        state.displace_doctors(market, roles, &evicted[..ev_len]);
                                    }
                                    break;
                                }
                            }
                            (None, Some(h2)) if state.can_accept_single_current(market, h2, d2) => {
                                let r2 = market.hospital_rank(h2, d2);
                                let mut evicted = [0usize; 1];
                                let mut ev_len = 0usize;
                                if state.cohort_len[h2] == quotas[h2] {
                                    if let Some((_, d_out)) = state.cohort_pop(h2) {
                                        evicted[0] = d_out;
                                        ev_len = 1;
                                    }
                                }
                                state.cohort_insert(h2, r2, d2);
                                state.set_doctor_match(d1, None);
                                state.set_doctor_match(d2, Some(h2));
                                state.couple_cur_rank[c_id] = prop_rank;
                                if ev_len > 0 {
                                    state.displace_doctors(market, roles, &evicted[..ev_len]);
                                }
                                break;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        // Step 2b: Unstable-chain / vacancy resolution when stack is quiescent.
        if !state.vacancies.is_empty() {
            state.trace.vacancy_rechecks += 1;
            if state.trace.chain_steps >= config.max_chain_steps {
                state.trace.cycle_detected = true;
                return false;
            }
            state.trace.chain_steps += 1;
            if config.detect_cycles {
                let fp = state.fingerprint(stage_idx);
                if !visited_hashes.insert(fp) {
                    state.trace.cycle_detected = true;
                    return false;
                }
            }

            let mut triggered = false;
            while let Some(&h) = state.vacancies.front() {
                let mut found_blocker: Option<(Applicant, Rank)> = None;
                let app_slice = &hosp_app_flat[hosp_app_offsets[h]..hosp_app_offsets[h + 1]];

                for &entry in app_slice {
                    match entry {
                        ApplicantRef::Single { s_idx, rank } => {
                            if rank < state.single_cur_rank[s_idx] {
                                let d = singles[s_idx];
                                if state.can_accept_single_current(market, h, d) {
                                    found_blocker = Some((Applicant::Single(s_idx), rank));
                                    break;
                                }
                            }
                        }
                        ApplicantRef::Couple { couple_id, rank } => {
                            if state.active_couple[couple_id]
                                && rank < state.couple_cur_rank[couple_id]
                            {
                                let couple = &market.couples()[couple_id];
                                let pair = market.couple_pref_slice(couple_id)[rank as usize];
                                if state.can_couple_pair_accept_post_departure(market, couple, pair)
                                {
                                    found_blocker = Some((Applicant::Couple(couple_id), rank));
                                    break;
                                }
                            }
                        }
                    }
                }

                if let Some((blocker, block_rank)) = found_blocker {
                    match blocker {
                        Applicant::Single(s_idx) => {
                            let d = singles[s_idx];
                            if let Some(old_h) = state.doctor_match[d] {
                                state.cohort_remove(old_h, d);
                                state.push_vacancy(old_h);
                            }
                            state.set_doctor_match(d, None);
                            state.single_cur_rank[s_idx] = UNACCEPTABLE;
                            state.set_single_cursor(s_idx, block_rank as usize);
                            state.stack.push(Applicant::Single(s_idx));
                        }
                        Applicant::Couple(c_id) => {
                            let couple = &market.couples()[c_id];
                            let d1 = couple.first_doctor;
                            let d2 = couple.second_doctor;
                            let was_matched = state.doctor_match[d1].is_some()
                                || state.doctor_match[d2].is_some();
                            if let Some(old_h1) = state.doctor_match[d1] {
                                state.cohort_remove(old_h1, d1);
                                state.push_vacancy(old_h1);
                            }
                            if let Some(old_h2) = state.doctor_match[d2] {
                                state.cohort_remove(old_h2, d2);
                                state.push_vacancy(old_h2);
                            }
                            if was_matched {
                                state.trace.couple_withdrawals += 1;
                            }
                            state.set_doctor_match(d1, None);
                            state.set_doctor_match(d2, None);
                            state.couple_cur_rank[c_id] = UNACCEPTABLE;
                            state.set_couple_cursor(c_id, block_rank as usize);
                            state.stack.push(Applicant::Couple(c_id));
                        }
                    }
                    triggered = true;
                    break;
                } else {
                    let _ = state.vacancies.pop_front();
                    state.in_vacancies[h] = 0;
                }
            }

            if !triggered {
                break;
            }
        }
    }

    true
}

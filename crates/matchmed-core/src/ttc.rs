//! Top Trading Cycles (TTC) algorithms:
//! - Shapley & Scarf (1974) housing / paired kidney exchange TTC (Roth, Sönmez & Ünver, 2004);
//! - Abdulkadiroğlu & Sönmez (2003, AER) multi-unit priority school choice TTC.

use crate::error::{MatchmedError, Result};
use crate::io::format_f64_json;
use crate::linalg::KahanAccumulator;
use crate::market::{
    DoctorId, FlatMarketView, HospitalId, Market, Matching, MatchingSummary, UNACCEPTABLE,
};

/// Shapley-Scarf housing market / paired kidney exchange compatibility instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KidneyExchangeMarket {
    num_agents: usize,
    prefs: Vec<Vec<usize>>,
    pref_offsets: Vec<usize>,
    pref_flat: Vec<usize>,
    allow_self_endowment: bool,
}

impl KidneyExchangeMarket {
    /// Construct and validate a paired kidney exchange or Shapley-Scarf housing market.
    ///
    /// When `allow_self_endowment` is `true` (classic Shapley-Scarf housing mode), any agent
    /// whose own ID `i` is absent from `prefs[i]` implicitly treats `i` as its least-preferred
    /// acceptable outside option. When `false` (incompatible living-donor kidney exchange),
    /// only explicitly listed compatible donors may be assigned.
    pub fn new(prefs: Vec<Vec<usize>>, allow_self_endowment: bool) -> Result<Self> {
        let num_agents = prefs.len();
        let mut seen_stamp = vec![0u32; num_agents];
        let mut epoch: u32 = 0;
        let mut total = 0usize;

        for (agent_id, list) in prefs.iter().enumerate() {
            if !list.is_empty() {
                epoch = epoch.wrapping_add(1);
                if epoch == 0 {
                    seen_stamp.fill(0);
                    epoch = 1;
                }
                for &donor_id in list {
                    if donor_id >= num_agents {
                        return Err(MatchmedError::InvalidAgentId {
                            kind: "patient",
                            id: donor_id,
                            bound: num_agents,
                        });
                    }
                    if seen_stamp[donor_id] == epoch {
                        return Err(MatchmedError::DuplicatePreference {
                            owner_kind: "patient",
                            owner_id: agent_id,
                            target_id: donor_id,
                        });
                    }
                    seen_stamp[donor_id] = epoch;
                }
                total += list.len();
            }
        }

        let mut pref_offsets = Vec::with_capacity(num_agents + 1);
        let mut pref_flat = Vec::with_capacity(total);
        pref_offsets.push(0);
        for list in &prefs {
            pref_flat.extend_from_slice(list);
            pref_offsets.push(pref_flat.len());
        }

        Ok(Self {
            num_agents,
            prefs,
            pref_offsets,
            pref_flat,
            allow_self_endowment,
        })
    }

    /// Number of patient-donor pairs (agents) $N$.
    #[must_use]
    pub const fn num_agents(&self) -> usize {
        self.num_agents
    }

    /// Strict compatibility/preference lists $L_i$ for each agent `0..N`.
    #[must_use]
    pub fn prefs(&self) -> &[Vec<usize>] {
        &self.prefs
    }

    /// Contiguous CSR preference slice for agent `i` (zero double-indirection).
    #[inline]
    #[must_use]
    pub fn pref_slice(&self, agent: usize) -> &[usize] {
        &self.pref_flat[self.pref_offsets[agent]..self.pref_offsets[agent + 1]]
    }

    /// Whether each agent may keep its own endowment as an individually rational floor.
    #[must_use]
    pub const fn allow_self_endowment(&self) -> bool {
        self.allow_self_endowment
    }
}

/// Directed trading cycle resolved during a single TTC round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TtcCycle {
    /// 1-indexed round number in which the cycle was cleared.
    pub round: usize,
    /// Ordered cycle members `(v_0, v_1, ..., v_{L-1})` where `v_k` receives `v_{(k+1) mod L}`'s endowment.
    pub members: Vec<usize>,
}

/// Result of Shapley-Scarf / paired kidney exchange TTC.
#[derive(Debug, Clone, PartialEq)]
pub struct KidneyTtcResult {
    /// Assigned donor/endowment index for each agent `0..N` (`None` if unmatched).
    pub assignment: Vec<Option<usize>>,
    /// Chronological list of all directed trading cycles cleared.
    pub cycles: Vec<TtcCycle>,
    /// Count of agents receiving a match.
    pub total_matched: usize,
    /// Total TTC rounds executed until market clearance.
    pub rounds: usize,
    /// 1-indexed mean preference rank among matched agents (`NaN` if none matched).
    pub mean_rank: f64,
}

impl KidneyTtcResult {
    /// Serialize summary metrics of a Shapley-Scarf / kidney exchange TTC run to JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\n  \"num_agents\": {},\n  \"total_matched\": {},\n  \"num_cycles\": {},\n  \"rounds\": {},\n  \"mean_rank\": {}\n}}",
            self.assignment.len(),
            self.total_matched,
            self.cycles.len(),
            self.rounds,
            format_f64_json(self.mean_rank),
        )
    }
}

/// Result of Abdulkadiroğlu & Sönmez (2003, AER) multi-unit priority school choice TTC.
#[derive(Debug, Clone, PartialEq)]
pub struct SchoolChoiceTtcResult {
    /// Resulting Pareto-efficient student-to-school (doctor-to-hospital) matching.
    pub matching: Matching,
    /// Ordered alternating cycles `(doctor, hospital)` cleared at each step.
    pub cycles: Vec<Vec<(DoctorId, HospitalId)>>,
    /// Total TTC rounds executed.
    pub rounds: usize,
    /// Welfare and rank summary statistics.
    pub summary: MatchingSummary,
}

/// Reusable flat workspace for Abdulkadiroğlu-Sönmez school-choice TTC.
#[derive(Debug, Default)]
pub(crate) struct TtcWorkspace {
    active_d: Vec<u8>,
    rem_q: Vec<usize>,
    active_h: Vec<u8>,
    ptr_d: Vec<usize>,
    ptr_h: Vec<usize>,
    pub(crate) doctor_match: Vec<Option<HospitalId>>,
    min_ready_round: Vec<usize>,
    exit_round: Vec<usize>,
    in_stack: Vec<u8>,
    pos_in_stack: Vec<usize>,
    stack: Vec<usize>,
}

impl TtcWorkspace {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn prepare(&mut self, view: FlatMarketView<'_>) {
        let n = view.num_doctors;
        let m = view.num_hospitals;
        let total_nodes = n + m;

        self.active_d.clear();
        self.active_d.reserve(n);
        for d in 0..n {
            self.active_d
                .push(u8::from(view.doc_offsets[d] < view.doc_offsets[d + 1]));
        }

        self.rem_q.clear();
        self.rem_q.extend_from_slice(&view.quotas[..m]);

        self.active_h.clear();
        self.active_h.reserve(m);
        for h in 0..m {
            self.active_h.push(u8::from(
                self.rem_q[h] > 0 && view.hosp_offsets[h] < view.hosp_offsets[h + 1],
            ));
        }

        self.ptr_d.clear();
        self.ptr_d.resize(n, 0);
        self.ptr_h.clear();
        self.ptr_h.resize(m, 0);
        self.doctor_match.clear();
        self.doctor_match.resize(n, None);
        self.min_ready_round.clear();
        self.min_ready_round.resize(total_nodes, 0);
        self.exit_round.clear();
        self.exit_round.resize(total_nodes, 0);
        self.in_stack.clear();
        self.in_stack.resize(total_nodes, 0);
        self.pos_in_stack.clear();
        self.pos_in_stack.resize(total_nodes, 0);
        self.stack.clear();
        if self.stack.capacity() < total_nodes {
            self.stack.reserve(total_nodes - self.stack.capacity());
        }
    }
}

/// Zero-allocation school-choice TTC kernel on a flat CSR [`FlatMarketView`] and reusable [`TtcWorkspace`].
pub(crate) fn school_choice_ttc_flat_into(
    view: FlatMarketView<'_>,
    ws: &mut TtcWorkspace,
    record_cycles: bool,
) -> (usize, Vec<Vec<(DoctorId, HospitalId)>>) {
    let n = view.num_doctors;
    let m = view.num_hospitals;
    ws.prepare(view);
    if n == 0 || m == 0 {
        return (0, Vec::new());
    }

    let mut timed_cycles: Vec<(usize, Vec<(DoctorId, HospitalId)>)> = Vec::new();
    let mut max_round = 0usize;

    for start_d in 0..n {
        if ws.active_d[start_d] == 0 {
            continue;
        }
        ws.pos_in_stack[start_d] = 0;
        ws.in_stack[start_d] = 1;
        ws.stack.push(start_d);

        while let Some(&u) = ws.stack.last() {
            let next_vertex = if u < n {
                let d = u;
                let list = view.doc_prefs(d);
                let mut found: Option<usize> = None;
                while ws.ptr_d[d] < list.len() {
                    let h = list[ws.ptr_d[d]];
                    if view.hospital_rank(h, d) == UNACCEPTABLE {
                        ws.ptr_d[d] += 1;
                        continue;
                    }
                    if ws.active_h[h] != 0 {
                        found = Some(n + h);
                        break;
                    }
                    if ws.exit_round[n + h] > ws.min_ready_round[d] {
                        ws.min_ready_round[d] = ws.exit_round[n + h];
                    }
                    ws.ptr_d[d] += 1;
                }
                if found.is_none() {
                    ws.active_d[d] = 0;
                    ws.exit_round[d] = ws.min_ready_round[d];
                }
                found
            } else {
                let h = u - n;
                let list = view.hosp_prefs(h);
                let mut found: Option<usize> = None;
                while ws.ptr_h[h] < list.len() {
                    let d = list[ws.ptr_h[h]];
                    if ws.active_d[d] != 0 {
                        found = Some(d);
                        break;
                    }
                    if ws.exit_round[d] > ws.min_ready_round[u] {
                        ws.min_ready_round[u] = ws.exit_round[d];
                    }
                    ws.ptr_h[h] += 1;
                }
                if found.is_none() {
                    ws.active_h[h] = 0;
                    ws.exit_round[u] = ws.min_ready_round[u];
                }
                found
            };

            let Some(v) = next_vertex else {
                ws.in_stack[u] = 0;
                let _ = ws.stack.pop();
                continue;
            };

            if ws.in_stack[v] != 0 {
                let cycle_start = ws.pos_in_stack[v];
                let rlen = ws.stack.len() - cycle_start;
                let mut round = 1usize;
                for &node in &ws.stack[cycle_start..] {
                    let r = ws.min_ready_round[node] + 1;
                    if r > round {
                        round = r;
                    }
                    ws.in_stack[node] = 0;
                }
                if round > max_round {
                    max_round = round;
                }

                let start_offset = usize::from(ws.stack[cycle_start] >= n);
                if record_cycles {
                    let mut pairs: Vec<(DoctorId, HospitalId)> = Vec::with_capacity(rlen / 2);
                    let mut idx = 0usize;
                    while idx + 1 < rlen {
                        let d_node = ws.stack[cycle_start + ((start_offset + idx) % rlen)];
                        let h_node = ws.stack[cycle_start + ((start_offset + idx + 1) % rlen)];
                        let d = d_node;
                        let h = h_node - n;
                        ws.doctor_match[d] = Some(h);
                        ws.active_d[d] = 0;
                        ws.exit_round[d] = round;
                        ws.rem_q[h] = ws.rem_q[h].saturating_sub(1);
                        if ws.rem_q[h] == 0 {
                            ws.active_h[h] = 0;
                            ws.exit_round[h_node] = round;
                        }
                        pairs.push((d, h));
                        idx += 2;
                    }
                    timed_cycles.push((round, pairs));
                } else {
                    let mut idx = 0usize;
                    while idx + 1 < rlen {
                        let d_node = ws.stack[cycle_start + ((start_offset + idx) % rlen)];
                        let h_node = ws.stack[cycle_start + ((start_offset + idx + 1) % rlen)];
                        let d = d_node;
                        let h = h_node - n;
                        ws.doctor_match[d] = Some(h);
                        ws.active_d[d] = 0;
                        ws.exit_round[d] = round;
                        ws.rem_q[h] = ws.rem_q[h].saturating_sub(1);
                        if ws.rem_q[h] == 0 {
                            ws.active_h[h] = 0;
                            ws.exit_round[h_node] = round;
                        }
                        idx += 2;
                    }
                }
                ws.stack.truncate(cycle_start);
            } else {
                ws.pos_in_stack[v] = ws.stack.len();
                ws.in_stack[v] = 1;
                ws.stack.push(v);
            }
        }
    }

    if record_cycles {
        timed_cycles.sort_by_key(|&(r, _)| r);
        let cycles = timed_cycles.into_iter().map(|(_, p)| p).collect();
        (max_round, cycles)
    } else {
        (max_round, Vec::new())
    }
}

/// Solve Shapley-Scarf (1974) / paired kidney exchange Top Trading Cycles in exact $O(N + \sum_i |L_i|)$ time.
///
/// Uses a single-pass pointer-chasing stack over flat CSR preference buffers so every agent is
/// pushed at most once and every preference cursor advances monotonically, while computing exact
/// simultaneous-round numbers.
///
/// See `docs/MATH_SPEC.md`, Section 4.1.
pub fn shapley_scarf_ttc(market: &KidneyExchangeMarket) -> Result<KidneyTtcResult> {
    let n = market.num_agents();
    if n == 0 {
        return Ok(KidneyTtcResult {
            assignment: Vec::new(),
            cycles: Vec::new(),
            total_matched: 0,
            rounds: 0,
            mean_rank: f64::NAN,
        });
    }

    let allow_self = market.allow_self_endowment();
    let append_self: Vec<u8> = (0..n)
        .map(|i| u8::from(allow_self && !market.pref_slice(i).contains(&i)))
        .collect();

    let mut active = vec![1u8; n];
    let mut ptr = vec![0usize; n];
    let mut assignment: Vec<Option<usize>> = vec![None; n];
    let mut cycles: Vec<TtcCycle> = Vec::new();

    let mut min_ready_round = vec![0usize; n];
    let mut exit_round = vec![0usize; n];

    let mut in_stack = vec![0u8; n];
    let mut pos_in_stack = vec![0usize; n];
    let mut stack: Vec<usize> = Vec::with_capacity(n);

    for start in 0..n {
        if active[start] == 0 {
            continue;
        }
        pos_in_stack[start] = 0;
        in_stack[start] = 1;
        stack.push(start);

        while let Some(&u) = stack.last() {
            let list = market.pref_slice(u);
            let eff_len = list.len() + usize::from(append_self[u]);
            let mut next_target: Option<usize> = None;

            while ptr[u] < eff_len {
                let candidate = if ptr[u] < list.len() { list[ptr[u]] } else { u };
                if active[candidate] != 0 {
                    next_target = Some(candidate);
                    break;
                }
                if exit_round[candidate] > min_ready_round[u] {
                    min_ready_round[u] = exit_round[candidate];
                }
                ptr[u] += 1;
            }

            let Some(v) = next_target else {
                active[u] = 0;
                exit_round[u] = min_ready_round[u];
                in_stack[u] = 0;
                let _ = stack.pop();
                continue;
            };

            if in_stack[v] != 0 {
                let cycle_start = pos_in_stack[v];
                let members: Vec<usize> = stack[cycle_start..].to_vec();
                let mut round = 1usize;
                for &m in &members {
                    let r = min_ready_round[m] + 1;
                    if r > round {
                        round = r;
                    }
                }
                let clen = members.len();
                for idx in 0..clen {
                    let giver = members[idx];
                    let target = members[(idx + 1) % clen];
                    assignment[giver] = Some(target);
                    active[giver] = 0;
                    exit_round[giver] = round;
                    in_stack[giver] = 0;
                }
                stack.truncate(cycle_start);
                cycles.push(TtcCycle { round, members });
            } else {
                pos_in_stack[v] = stack.len();
                in_stack[v] = 1;
                stack.push(v);
            }
        }
    }

    cycles.sort_by_key(|c| c.round);

    let rounds = cycles.iter().map(|c| c.round).max().unwrap_or(0);
    let mut total_matched = 0usize;
    let mut rank_sum = KahanAccumulator::new();
    for (i, &opt_j) in assignment.iter().enumerate() {
        if let Some(j) = opt_j {
            total_matched += 1;
            let list = market.pref_slice(i);
            let rank0 = list.iter().position(|&x| x == j).unwrap_or(list.len());
            rank_sum.add((rank0 as f64) + 1.0);
        }
    }
    let mean_rank = if total_matched > 0 {
        rank_sum.sum() / (total_matched as f64)
    } else {
        f64::NAN
    };

    Ok(KidneyTtcResult {
        assignment,
        cycles,
        total_matched,
        rounds,
        mean_rank,
    })
}

/// Solve Abdulkadiroğlu & Sönmez (2003) multi-unit priority school choice TTC in
/// $O(N + M + \sum_d |L_d| + \sum_h |L_h|)$ amortized time.
///
/// See `docs/MATH_SPEC.md`, Section 4.2.
pub fn school_choice_ttc(market: &Market) -> Result<SchoolChoiceTtcResult> {
    let n = market.num_doctors();
    let m = market.num_hospitals();
    if n == 0 || m == 0 {
        let matching = Matching::empty(n, m);
        let summary = MatchingSummary::from_market_matching(market, &matching)?;
        return Ok(SchoolChoiceTtcResult {
            matching,
            cycles: Vec::new(),
            rounds: 0,
            summary,
        });
    }

    let mut ws = TtcWorkspace::new();
    let (rounds, cycles) = school_choice_ttc_flat_into(market.as_flat_view(), &mut ws, true);
    let matching = Matching::from_doctor_matches(ws.doctor_match, m)?;
    let summary = MatchingSummary::from_market_matching(market, &matching)?;
    Ok(SchoolChoiceTtcResult {
        matching,
        cycles,
        rounds,
        summary,
    })
}

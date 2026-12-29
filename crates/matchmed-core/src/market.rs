//! Core matching market data structures, rank lookup indices, and welfare summaries.

use std::collections::HashSet;

use crate::error::{MatchmedError, Result};
use crate::io::{escape_json_str, format_f64_json};
use crate::linalg::{quantile_type7, KahanAccumulator};

/// Zero-indexed doctor / applicant / student identifier.
pub type DoctorId = usize;

/// Zero-indexed hospital / residency program / school identifier.
pub type HospitalId = usize;

/// Zero-indexed couple identifier.
pub type CoupleId = usize;

/// Zero-indexed preference rank (`0` is most preferred).
pub type Rank = u32;

/// Sentinel rank denoting an unacceptable partner ($\infty$).
pub const UNACCEPTABLE: Rank = u32::MAX;

/// Maximum dense rank-matrix cell count ($N \cdot M$) before switching to sparse binary-search lookup.
pub const DENSE_MATRIX_CELL_LIMIT: usize = 50_000_000;

/// Adaptive rank lookup table supporting $O(1)$ dense lookup or $O(\log |L|)$ sparse lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RankTable {
    /// Row-major dense matrix of size `num_owners * num_targets`.
    Dense {
        /// Number of rows (owning agents).
        num_owners: usize,
        /// Number of columns (target agents).
        num_targets: usize,
        /// Flat row-major rank buffer filled with [`UNACCEPTABLE`] for unranked targets.
        ranks: Vec<Rank>,
    },
    /// Flat CSR sorted `(target_id, rank)` lists for very large sparse markets.
    Sparse {
        /// Row-pointer offsets of length `num_owners + 1`.
        offsets: Vec<usize>,
        /// Contiguous per-owner sorted `(target_id, rank)` entries.
        entries: Vec<(usize, Rank)>,
    },
}

impl RankTable {
    /// Build a [`RankTable`] from validated preference lists.
    #[must_use]
    pub fn from_prefs(prefs: &[Vec<usize>], num_targets: usize) -> Self {
        let num_owners = prefs.len();
        let dense_cells = num_owners.saturating_mul(num_targets);
        if dense_cells <= DENSE_MATRIX_CELL_LIMIT {
            let mut ranks = vec![UNACCEPTABLE; dense_cells];
            for (owner, list) in prefs.iter().enumerate() {
                let row_offset = owner * num_targets;
                for (rank_idx, &target) in list.iter().enumerate() {
                    if target < num_targets {
                        ranks[row_offset + target] = rank_idx as Rank;
                    }
                }
            }
            Self::Dense {
                num_owners,
                num_targets,
                ranks,
            }
        } else {
            let total: usize = prefs.iter().map(Vec::len).sum();
            let mut offsets = Vec::with_capacity(num_owners + 1);
            let mut entries = Vec::with_capacity(total);
            offsets.push(0);
            for list in prefs {
                let start = entries.len();
                for (r, &t) in list.iter().enumerate() {
                    entries.push((t, r as Rank));
                }
                entries[start..].sort_unstable_by_key(|&(t, _)| t);
                offsets.push(entries.len());
            }
            Self::Sparse { offsets, entries }
        }
    }

    /// Look up `owner`'s preference rank for `target` ([`UNACCEPTABLE`] if not ranked).
    #[inline]
    #[must_use]
    pub fn rank_of(&self, owner: usize, target: usize) -> Rank {
        match self {
            Self::Dense {
                num_owners,
                num_targets,
                ranks,
            } => {
                if owner >= *num_owners || target >= *num_targets {
                    UNACCEPTABLE
                } else {
                    ranks[owner * (*num_targets) + target]
                }
            }
            Self::Sparse { offsets, entries } => {
                if owner + 1 >= offsets.len() {
                    return UNACCEPTABLE;
                }
                let row = &entries[offsets[owner]..offsets[owner + 1]];
                match row.binary_search_by_key(&target, |&(t, _)| t) {
                    Ok(idx) => row[idx].1,
                    Err(_) => UNACCEPTABLE,
                }
            }
        }
    }
}

/// Many-to-one two-sided matching market $\mathcal{M} = (D, H, \succ_D, \succ_H, q)$.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Market {
    num_doctors: usize,
    num_hospitals: usize,
    hospital_quotas: Vec<usize>,
    doctor_prefs: Vec<Vec<HospitalId>>,
    hospital_prefs: Vec<Vec<DoctorId>>,
    doc_pref_offsets: Vec<usize>,
    doc_pref_flat: Vec<HospitalId>,
    hosp_pref_offsets: Vec<usize>,
    hosp_pref_flat: Vec<DoctorId>,
    doctor_ranks: RankTable,
    hospital_ranks: RankTable,
}

impl Market {
    /// Construct and validate a many-to-one matching market.
    ///
    /// Validates that:
    /// - `hospital_prefs.len() == hospital_quotas.len()`,
    /// - every hospital ID in `doctor_prefs` is `< num_hospitals` with no duplicates,
    /// - every doctor ID in `hospital_prefs` is `< num_doctors` with no duplicates.
    pub fn new(
        hospital_quotas: Vec<usize>,
        doctor_prefs: Vec<Vec<HospitalId>>,
        hospital_prefs: Vec<Vec<DoctorId>>,
    ) -> Result<Self> {
        let num_hospitals = hospital_quotas.len();
        if hospital_prefs.len() != num_hospitals {
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("hospital_prefs length {num_hospitals}"),
                actual: hospital_prefs.len().to_string(),
            });
        }
        let num_doctors = doctor_prefs.len();

        validate_pref_lists("doctor", "hospital", &doctor_prefs, num_hospitals)?;
        validate_pref_lists("hospital", "doctor", &hospital_prefs, num_doctors)?;

        let (doc_pref_offsets, doc_pref_flat) = flatten_lists(&doctor_prefs);
        let (hosp_pref_offsets, hosp_pref_flat) = flatten_lists(&hospital_prefs);

        let doctor_ranks = RankTable::from_prefs(&doctor_prefs, num_hospitals);
        let hospital_ranks = RankTable::from_prefs(&hospital_prefs, num_doctors);

        Ok(Self {
            num_doctors,
            num_hospitals,
            hospital_quotas,
            doctor_prefs,
            hospital_prefs,
            doc_pref_offsets,
            doc_pref_flat,
            hosp_pref_offsets,
            hosp_pref_flat,
            doctor_ranks,
            hospital_ranks,
        })
    }

    /// Number of doctors $N$.
    #[must_use]
    pub const fn num_doctors(&self) -> usize {
        self.num_doctors
    }

    /// Number of hospitals $M$.
    #[must_use]
    pub const fn num_hospitals(&self) -> usize {
        self.num_hospitals
    }

    /// Aggregate hospital slot capacity $Q = \sum_h q_h$.
    #[must_use]
    pub fn total_capacity(&self) -> usize {
        self.hospital_quotas.iter().sum()
    }

    /// Slice of hospital capacities $q_0, \dots, q_{M-1}$.
    #[must_use]
    pub fn hospital_quotas(&self) -> &[usize] {
        &self.hospital_quotas
    }

    /// Doctor preference lists $L_d$.
    #[must_use]
    pub fn doctor_prefs(&self) -> &[Vec<HospitalId>] {
        &self.doctor_prefs
    }

    /// Hospital preference lists $L_h$.
    #[must_use]
    pub fn hospital_prefs(&self) -> &[Vec<DoctorId>] {
        &self.hospital_prefs
    }

    /// Contiguous CSR preference slice for doctor `d` (zero double-indirection).
    #[inline]
    #[must_use]
    pub fn doctor_pref_slice(&self, d: DoctorId) -> &[HospitalId] {
        &self.doc_pref_flat[self.doc_pref_offsets[d]..self.doc_pref_offsets[d + 1]]
    }

    /// Contiguous CSR preference slice for hospital `h` (zero double-indirection).
    #[inline]
    #[must_use]
    pub fn hospital_pref_slice(&self, h: HospitalId) -> &[DoctorId] {
        &self.hosp_pref_flat[self.hosp_pref_offsets[h]..self.hosp_pref_offsets[h + 1]]
    }

    /// CSR row-pointer offsets for doctor preferences (length `N + 1`).
    #[inline]
    #[must_use]
    pub fn doctor_pref_offsets(&self) -> &[usize] {
        &self.doc_pref_offsets
    }

    /// Flat contiguous doctor preference targets.
    #[inline]
    #[must_use]
    pub fn doctor_pref_flat(&self) -> &[HospitalId] {
        &self.doc_pref_flat
    }

    /// CSR row-pointer offsets for hospital preferences (length `M + 1`).
    #[inline]
    #[must_use]
    pub fn hospital_pref_offsets(&self) -> &[usize] {
        &self.hosp_pref_offsets
    }

    /// Flat contiguous hospital preference targets.
    #[inline]
    #[must_use]
    pub fn hospital_pref_flat(&self) -> &[DoctorId] {
        &self.hosp_pref_flat
    }

    /// Return doctor `d`'s 0-indexed rank for hospital `h` ([`UNACCEPTABLE`] if unranked).
    #[inline]
    #[must_use]
    pub fn doctor_rank(&self, d: DoctorId, h: HospitalId) -> Rank {
        self.doctor_ranks.rank_of(d, h)
    }

    /// Return hospital `h`'s 0-indexed rank for doctor `d` ([`UNACCEPTABLE`] if unranked).
    #[inline]
    #[must_use]
    pub fn hospital_rank(&self, h: HospitalId, d: DoctorId) -> Rank {
        self.hospital_ranks.rank_of(h, d)
    }

    /// Zero-copy flat CSR + rank view used by workspace-reused solvers.
    #[inline]
    #[must_use]
    pub(crate) fn as_flat_view(&self) -> FlatMarketView<'_> {
        let doc_ranks = match &self.doctor_ranks {
            RankTable::Dense {
                num_owners,
                num_targets,
                ranks,
            } => FlatRankRef::Dense {
                num_owners: *num_owners,
                num_targets: *num_targets,
                ranks,
            },
            RankTable::Sparse { offsets, entries } => FlatRankRef::Sparse { offsets, entries },
        };
        let hosp_ranks = match &self.hospital_ranks {
            RankTable::Dense {
                num_owners,
                num_targets,
                ranks,
            } => FlatRankRef::Dense {
                num_owners: *num_owners,
                num_targets: *num_targets,
                ranks,
            },
            RankTable::Sparse { offsets, entries } => FlatRankRef::Sparse { offsets, entries },
        };
        FlatMarketView {
            num_doctors: self.num_doctors,
            num_hospitals: self.num_hospitals,
            quotas: &self.hospital_quotas,
            doc_offsets: &self.doc_pref_offsets,
            doc_flat: &self.doc_pref_flat,
            hosp_offsets: &self.hosp_pref_offsets,
            hosp_flat: &self.hosp_pref_flat,
            doc_ranks,
            hosp_ranks,
        }
    }
}

/// Zero-copy rank lookup reference (dense flat slice or flat CSR sparse table).
#[derive(Clone, Copy)]
pub(crate) enum FlatRankRef<'a> {
    Dense {
        num_owners: usize,
        num_targets: usize,
        ranks: &'a [Rank],
    },
    Sparse {
        offsets: &'a [usize],
        entries: &'a [(usize, Rank)],
    },
}

impl<'a> FlatRankRef<'a> {
    #[inline]
    pub(crate) fn rank_of(self, owner: usize, target: usize) -> Rank {
        match self {
            Self::Dense {
                num_owners,
                num_targets,
                ranks,
            } => {
                if owner >= num_owners || target >= num_targets {
                    UNACCEPTABLE
                } else {
                    ranks[owner * num_targets + target]
                }
            }
            Self::Sparse { offsets, entries } => {
                if owner + 1 >= offsets.len() {
                    return UNACCEPTABLE;
                }
                let row = &entries[offsets[owner]..offsets[owner + 1]];
                match row.binary_search_by_key(&target, |&(t, _)| t) {
                    Ok(idx) => row[idx].1,
                    Err(_) => UNACCEPTABLE,
                }
            }
        }
    }
}

/// Zero-copy flat CSR market view shared by `Market` and zero-allocation thread workspaces.
#[derive(Clone, Copy)]
pub(crate) struct FlatMarketView<'a> {
    pub(crate) num_doctors: usize,
    pub(crate) num_hospitals: usize,
    pub(crate) quotas: &'a [usize],
    pub(crate) doc_offsets: &'a [usize],
    pub(crate) doc_flat: &'a [HospitalId],
    pub(crate) hosp_offsets: &'a [usize],
    pub(crate) hosp_flat: &'a [DoctorId],
    pub(crate) doc_ranks: FlatRankRef<'a>,
    pub(crate) hosp_ranks: FlatRankRef<'a>,
}

impl<'a> FlatMarketView<'a> {
    #[inline]
    pub(crate) fn doc_prefs(&self, d: DoctorId) -> &'a [HospitalId] {
        &self.doc_flat[self.doc_offsets[d]..self.doc_offsets[d + 1]]
    }

    #[inline]
    pub(crate) fn hosp_prefs(&self, h: HospitalId) -> &'a [DoctorId] {
        &self.hosp_flat[self.hosp_offsets[h]..self.hosp_offsets[h + 1]]
    }

    #[inline]
    pub(crate) fn doctor_rank(&self, d: DoctorId, h: HospitalId) -> Rank {
        self.doc_ranks.rank_of(d, h)
    }

    #[inline]
    pub(crate) fn hospital_rank(&self, h: HospitalId, d: DoctorId) -> Rank {
        self.hosp_ranks.rank_of(h, d)
    }
}

/// Ordered hospital pair $(h_1, h_2)$ ranked by a couple $(d_1, d_2)$.
///
/// `None` denotes that partner remaining unmatched ($\varnothing$).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CouplePrefPair {
    /// Target hospital for the first partner $d_c^{(1)}$ (`None` = unmatched).
    pub first: Option<HospitalId>,
    /// Target hospital for the second partner $d_c^{(2)}$ (`None` = unmatched).
    pub second: Option<HospitalId>,
}

/// Specification of a single medical couple participating in the NRMP match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoupleSpec {
    /// Couple index in `0..num_couples`.
    pub id: CoupleId,
    /// Doctor ID of the first partner $d_c^{(1)}$.
    pub first_doctor: DoctorId,
    /// Doctor ID of the second partner $d_c^{(2)}$.
    pub second_doctor: DoctorId,
    /// Strict preference list of acceptable ordered hospital pairs $(h_1, h_2) \neq (\varnothing, \varnothing)$.
    pub prefs: Vec<CouplePrefPair>,
}

/// Two-sided residency matching market with single applicants and couples (Roth & Peranson, 1999).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CouplesMarket {
    num_doctors: usize,
    num_hospitals: usize,
    hospital_quotas: Vec<usize>,
    singles: Vec<DoctorId>,
    single_prefs: Vec<Vec<HospitalId>>,
    single_pref_offsets: Vec<usize>,
    single_pref_flat: Vec<HospitalId>,
    couples: Vec<CoupleSpec>,
    couple_pref_offsets: Vec<usize>,
    couple_pref_flat: Vec<CouplePrefPair>,
    hospital_prefs: Vec<Vec<DoctorId>>,
    hosp_pref_offsets: Vec<usize>,
    hosp_pref_flat: Vec<DoctorId>,
    hospital_ranks: RankTable,
}

impl CouplesMarket {
    /// Construct and validate a couples residency market.
    ///
    /// Enforces exact partitioning $D = S \sqcup \bigsqcup_{c \in C} \{d_c^{(1)}, d_c^{(2)}\}$,
    /// strict non-duplicate preference lists, no self-paired couples, and no `(None, None)` pair entries.
    pub fn new(
        num_doctors: usize,
        hospital_quotas: Vec<usize>,
        singles: Vec<DoctorId>,
        single_prefs: Vec<Vec<HospitalId>>,
        couples: Vec<CoupleSpec>,
        hospital_prefs: Vec<Vec<DoctorId>>,
    ) -> Result<Self> {
        let num_hospitals = hospital_quotas.len();
        if hospital_prefs.len() != num_hospitals {
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("hospital_prefs length {num_hospitals}"),
                actual: hospital_prefs.len().to_string(),
            });
        }
        if singles.len() != single_prefs.len() {
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("single_prefs length {}", singles.len()),
                actual: single_prefs.len().to_string(),
            });
        }

        let mut seen_doctor = vec![false; num_doctors];
        let mut hosp_stamp = vec![0u32; num_hospitals];
        let mut epoch: u32 = 0;

        for (idx, &doc_id) in singles.iter().enumerate() {
            if doc_id >= num_doctors {
                return Err(MatchmedError::InvalidAgentId {
                    kind: "doctor",
                    id: doc_id,
                    bound: num_doctors,
                });
            }
            if seen_doctor[doc_id] {
                return Err(MatchmedError::DuplicateCoupleMember { doctor_id: doc_id });
            }
            seen_doctor[doc_id] = true;
            validate_single_pref_list_stamped(
                "doctor",
                doc_id,
                "hospital",
                &single_prefs[idx],
                num_hospitals,
                &mut hosp_stamp,
                &mut epoch,
            )?;
        }

        let mut couple_total_prefs = 0usize;
        for (c_idx, couple) in couples.iter().enumerate() {
            if couple.id != c_idx {
                return Err(MatchmedError::InvalidCoupleSpec {
                    couple_id: couple.id,
                    message: format!("expected contiguous couple id {c_idx}, got {}", couple.id),
                });
            }
            if couple.first_doctor >= num_doctors {
                return Err(MatchmedError::InvalidAgentId {
                    kind: "doctor",
                    id: couple.first_doctor,
                    bound: num_doctors,
                });
            }
            if couple.second_doctor >= num_doctors {
                return Err(MatchmedError::InvalidAgentId {
                    kind: "doctor",
                    id: couple.second_doctor,
                    bound: num_doctors,
                });
            }
            if couple.first_doctor == couple.second_doctor {
                return Err(MatchmedError::InvalidCoupleSpec {
                    couple_id: couple.id,
                    message: format!(
                        "couple cannot pair doctor {} with self",
                        couple.first_doctor
                    ),
                });
            }
            if seen_doctor[couple.first_doctor] {
                return Err(MatchmedError::DuplicateCoupleMember {
                    doctor_id: couple.first_doctor,
                });
            }
            seen_doctor[couple.first_doctor] = true;
            if seen_doctor[couple.second_doctor] {
                return Err(MatchmedError::DuplicateCoupleMember {
                    doctor_id: couple.second_doctor,
                });
            }
            seen_doctor[couple.second_doctor] = true;

            let use_hash = couple.prefs.len() > 64;
            let mut seen_pairs: HashSet<CouplePrefPair> = if use_hash {
                HashSet::with_capacity(couple.prefs.len())
            } else {
                HashSet::new()
            };

            for (p_idx, &pair) in couple.prefs.iter().enumerate() {
                if pair.first.is_none() && pair.second.is_none() {
                    return Err(MatchmedError::InvalidCoupleSpec {
                        couple_id: couple.id,
                        message: "couple preference list may not include (None, None)".to_string(),
                    });
                }
                if let Some(h1) = pair.first {
                    if h1 >= num_hospitals {
                        return Err(MatchmedError::InvalidAgentId {
                            kind: "hospital",
                            id: h1,
                            bound: num_hospitals,
                        });
                    }
                }
                if let Some(h2) = pair.second {
                    if h2 >= num_hospitals {
                        return Err(MatchmedError::InvalidAgentId {
                            kind: "hospital",
                            id: h2,
                            bound: num_hospitals,
                        });
                    }
                }
                let is_dup = if use_hash {
                    !seen_pairs.insert(pair)
                } else {
                    couple.prefs[..p_idx].contains(&pair)
                };
                if is_dup {
                    return Err(MatchmedError::DuplicatePreference {
                        owner_kind: "couple",
                        owner_id: couple.id,
                        target_id: p_idx,
                    });
                }
            }
            couple_total_prefs += couple.prefs.len();
        }

        if seen_doctor.iter().any(|&present| !present) {
            let assigned = seen_doctor.iter().filter(|&&p| p).count();
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("{num_doctors} doctors partitioned into singles + 2*couples"),
                actual: format!("{assigned} doctors assigned"),
            });
        }

        validate_pref_lists("hospital", "doctor", &hospital_prefs, num_doctors)?;
        let (single_pref_offsets, single_pref_flat) = flatten_lists(&single_prefs);
        let (hosp_pref_offsets, hosp_pref_flat) = flatten_lists(&hospital_prefs);

        let mut couple_pref_offsets = Vec::with_capacity(couples.len() + 1);
        let mut couple_pref_flat = Vec::with_capacity(couple_total_prefs);
        couple_pref_offsets.push(0);
        for c in &couples {
            couple_pref_flat.extend_from_slice(&c.prefs);
            couple_pref_offsets.push(couple_pref_flat.len());
        }

        let hospital_ranks = RankTable::from_prefs(&hospital_prefs, num_doctors);

        Ok(Self {
            num_doctors,
            num_hospitals,
            hospital_quotas,
            singles,
            single_prefs,
            single_pref_offsets,
            single_pref_flat,
            couples,
            couple_pref_offsets,
            couple_pref_flat,
            hospital_prefs,
            hosp_pref_offsets,
            hosp_pref_flat,
            hospital_ranks,
        })
    }

    /// Total number of doctors $N = |S| + 2K$.
    #[must_use]
    pub const fn num_doctors(&self) -> usize {
        self.num_doctors
    }

    /// Number of hospitals $M$.
    #[must_use]
    pub const fn num_hospitals(&self) -> usize {
        self.num_hospitals
    }

    /// Number of single doctors $|S|$.
    #[must_use]
    pub fn num_singles(&self) -> usize {
        self.singles.len()
    }

    /// Number of couples $K = |C|$.
    #[must_use]
    pub fn num_couples(&self) -> usize {
        self.couples.len()
    }

    /// Aggregate hospital slot capacity $Q = \sum_h q_h$.
    #[must_use]
    pub fn total_capacity(&self) -> usize {
        self.hospital_quotas.iter().sum()
    }

    /// Hospital quota vector.
    #[must_use]
    pub fn hospital_quotas(&self) -> &[usize] {
        &self.hospital_quotas
    }

    /// Doctor IDs of single applicants.
    #[must_use]
    pub fn singles(&self) -> &[DoctorId] {
        &self.singles
    }

    /// Preference lists aligned with [`CouplesMarket::singles`].
    #[must_use]
    pub fn single_prefs(&self) -> &[Vec<HospitalId>] {
        &self.single_prefs
    }

    /// Couple specifications.
    #[must_use]
    pub fn couples(&self) -> &[CoupleSpec] {
        &self.couples
    }

    /// Hospital preference lists over all $N$ doctors.
    #[must_use]
    pub fn hospital_prefs(&self) -> &[Vec<DoctorId>] {
        &self.hospital_prefs
    }

    /// Contiguous CSR preference slice for single index `s_idx`.
    #[inline]
    #[must_use]
    pub fn single_pref_slice(&self, s_idx: usize) -> &[HospitalId] {
        &self.single_pref_flat[self.single_pref_offsets[s_idx]..self.single_pref_offsets[s_idx + 1]]
    }

    /// Contiguous CSR preference slice for couple `c_id`.
    #[inline]
    #[must_use]
    pub fn couple_pref_slice(&self, c_id: CoupleId) -> &[CouplePrefPair] {
        &self.couple_pref_flat[self.couple_pref_offsets[c_id]..self.couple_pref_offsets[c_id + 1]]
    }

    /// Contiguous CSR preference slice for hospital `h`.
    #[inline]
    #[must_use]
    pub fn hospital_pref_slice(&self, h: HospitalId) -> &[DoctorId] {
        &self.hosp_pref_flat[self.hosp_pref_offsets[h]..self.hosp_pref_offsets[h + 1]]
    }

    /// Return hospital `h`'s 0-indexed rank for doctor `d` ([`UNACCEPTABLE`] if unranked).
    #[inline]
    #[must_use]
    pub fn hospital_rank(&self, h: HospitalId, d: DoctorId) -> Rank {
        self.hospital_ranks.rank_of(h, d)
    }
}

/// Outcome of a many-to-one matching mapping doctors to hospitals and vice versa.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Matching {
    /// Assigned hospital for each doctor `0..N` (`None` if unmatched).
    pub doctor_match: Vec<Option<HospitalId>>,
    /// Assigned doctor cohort for each hospital `0..M`.
    pub hospital_matches: Vec<Vec<DoctorId>>,
}

impl Matching {
    /// Create an empty (all-unmatched) assignment for `num_doctors` and `num_hospitals`.
    #[must_use]
    pub fn empty(num_doctors: usize, num_hospitals: usize) -> Self {
        Self {
            doctor_match: vec![None; num_doctors],
            hospital_matches: vec![Vec::new(); num_hospitals],
        }
    }

    /// Build a consistent [`Matching`] from a doctor-to-hospital assignment vector.
    pub fn from_doctor_matches(
        doctor_match: Vec<Option<HospitalId>>,
        num_hospitals: usize,
    ) -> Result<Self> {
        let mut counts = vec![0usize; num_hospitals];
        for &opt_h in &doctor_match {
            if let Some(h) = opt_h {
                if h >= num_hospitals {
                    return Err(MatchmedError::InvalidAgentId {
                        kind: "hospital",
                        id: h,
                        bound: num_hospitals,
                    });
                }
                counts[h] += 1;
            }
        }
        let mut hospital_matches: Vec<Vec<DoctorId>> =
            counts.into_iter().map(Vec::with_capacity).collect();
        for (doc_id, &opt_h) in doctor_match.iter().enumerate() {
            if let Some(h) = opt_h {
                hospital_matches[h].push(doc_id);
            }
        }
        Ok(Self {
            doctor_match,
            hospital_matches,
        })
    }

    /// Count matched doctors.
    #[must_use]
    pub fn num_matched_doctors(&self) -> usize {
        self.doctor_match.iter().filter(|m| m.is_some()).count()
    }

    /// Count total filled hospital slots.
    #[must_use]
    pub fn num_filled_slots(&self) -> usize {
        self.hospital_matches.iter().map(Vec::len).sum()
    }

    /// Exact bit-for-bit equality check on doctor-to-hospital assignments.
    #[must_use]
    pub fn equals_assignment(&self, other: &Self) -> bool {
        self.doctor_match == other.doctor_match
    }

    /// Serialize matching assignments to CSV (`doctor_id,hospital_id`).
    #[must_use]
    pub fn to_csv(&self) -> String {
        let mut out = String::from("doctor_id,hospital_id\n");
        for (d, opt_h) in self.doctor_match.iter().enumerate() {
            match opt_h {
                Some(h) => out.push_str(&format!("{d},{h}\n")),
                None => out.push_str(&format!("{d},\n")),
            }
        }
        out
    }

    /// Serialize matching summary and doctor assignments to JSON.
    #[must_use]
    pub fn to_json(&self, label: &str) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"label\": {},\n", escape_json_str(label)));
        out.push_str(&format!(
            "  \"num_doctors\": {},\n",
            self.doctor_match.len()
        ));
        out.push_str(&format!(
            "  \"num_hospitals\": {},\n",
            self.hospital_matches.len()
        ));
        out.push_str(&format!(
            "  \"matched_doctors\": {},\n",
            self.num_matched_doctors()
        ));
        out.push_str("  \"doctor_match\": [");
        for (i, opt_h) in self.doctor_match.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            match opt_h {
                Some(h) => out.push_str(&h.to_string()),
                None => out.push_str("null"),
            }
        }
        out.push_str("]\n}\n");
        out
    }
}

/// Summary welfare and rank statistics for a matching outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchingSummary {
    /// Total doctors $N$.
    pub num_doctors: usize,
    /// Total hospitals $M$.
    pub num_hospitals: usize,
    /// Aggregate hospital quota capacity $Q$.
    pub total_capacity: usize,
    /// Number of matched doctors.
    pub matched_doctors: usize,
    /// Number of filled hospital slots.
    pub filled_slots: usize,
    /// Fraction of doctors left unmatched ($1 - |D_{\text{matched}}| / N$).
    pub unmatched_doctor_rate: f64,
    /// Fraction of hospital slots filled ($\sum_h |\mu(h)| / Q$).
    pub hospital_fill_rate: f64,
    /// 1-indexed mean matched preference rank across matched doctors (`NaN` if none matched).
    pub doctor_mean_rank: f64,
    /// 1-indexed median matched preference rank across matched doctors (`NaN` if none matched).
    pub doctor_median_rank: f64,
    /// 1-indexed 95th percentile matched preference rank across matched doctors (`NaN` if none).
    pub doctor_p95_rank: f64,
    /// 1-indexed mean matched preference rank across filled hospital slots (`NaN` if none filled).
    pub hospital_mean_rank: f64,
    /// 1-indexed median matched preference rank across filled hospital slots (`NaN` if none).
    pub hospital_median_rank: f64,
    /// Number of hospitals with $|\mu(h)| < q_h$.
    pub unfilled_hospitals: usize,
}

impl MatchingSummary {
    /// Compute exact welfare and rank summary statistics for a singles [`Market`] matching.
    pub fn from_market_matching(market: &Market, matching: &Matching) -> Result<Self> {
        let n = market.num_doctors();
        let m = market.num_hospitals();
        if matching.doctor_match.len() != n || matching.hospital_matches.len() != m {
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("({n} doctors, {m} hospitals)"),
                actual: format!(
                    "({} doctors, {} hospitals)",
                    matching.doctor_match.len(),
                    matching.hospital_matches.len()
                ),
            });
        }
        let total_capacity = market.total_capacity();
        let mut doc_ranks: Vec<f64> = Vec::with_capacity(n);
        let mut doc_sum = KahanAccumulator::new();
        let mut hosp_ranks: Vec<f64> = Vec::with_capacity(n);
        let mut hosp_sum = KahanAccumulator::new();

        for (d, opt_h) in matching.doctor_match.iter().enumerate() {
            if let Some(h) = *opt_h {
                let dr = market.doctor_rank(d, h);
                if dr != UNACCEPTABLE {
                    let r1 = (dr as f64) + 1.0;
                    doc_ranks.push(r1);
                    doc_sum.add(r1);
                }
                let hr = market.hospital_rank(h, d);
                if hr != UNACCEPTABLE {
                    let r1 = (hr as f64) + 1.0;
                    hosp_ranks.push(r1);
                    hosp_sum.add(r1);
                }
            }
        }

        doc_ranks.sort_by(f64::total_cmp);
        hosp_ranks.sort_by(f64::total_cmp);

        let matched_doctors = matching.num_matched_doctors();
        let filled_slots = matching.num_filled_slots();
        let unmatched_doctor_rate = if n > 0 {
            ((n - matched_doctors) as f64) / (n as f64)
        } else {
            0.0
        };
        let hospital_fill_rate = if total_capacity > 0 {
            (filled_slots as f64) / (total_capacity as f64)
        } else {
            0.0
        };

        let (doctor_mean_rank, doctor_median_rank, doctor_p95_rank) = if doc_ranks.is_empty() {
            (f64::NAN, f64::NAN, f64::NAN)
        } else {
            (
                doc_sum.sum() / (doc_ranks.len() as f64),
                quantile_type7(&doc_ranks, 0.50)?,
                quantile_type7(&doc_ranks, 0.95)?,
            )
        };

        let (hospital_mean_rank, hospital_median_rank) = if hosp_ranks.is_empty() {
            (f64::NAN, f64::NAN)
        } else {
            (
                hosp_sum.sum() / (hosp_ranks.len() as f64),
                quantile_type7(&hosp_ranks, 0.50)?,
            )
        };

        let unfilled_hospitals = market
            .hospital_quotas()
            .iter()
            .zip(matching.hospital_matches.iter())
            .filter(|(&q, cohort)| cohort.len() < q)
            .count();

        Ok(Self {
            num_doctors: n,
            num_hospitals: m,
            total_capacity,
            matched_doctors,
            filled_slots,
            unmatched_doctor_rate,
            hospital_fill_rate,
            doctor_mean_rank,
            doctor_median_rank,
            doctor_p95_rank,
            hospital_mean_rank,
            hospital_median_rank,
            unfilled_hospitals,
        })
    }

    /// Compute exact welfare and rank summary statistics for a [`CouplesMarket`] matching.
    ///
    /// Single doctors contribute their 1-indexed hospital rank; matched couples contribute
    /// their 1-indexed pair preference rank (recorded for each matched partner); hospitals
    /// contribute their 1-indexed doctor ranks across all filled slots.
    pub fn from_couples_matching(market: &CouplesMarket, matching: &Matching) -> Result<Self> {
        let n = market.num_doctors();
        let m = market.num_hospitals();
        if matching.doctor_match.len() != n || matching.hospital_matches.len() != m {
            return Err(MatchmedError::DimensionMismatch {
                expected: format!("({n} doctors, {m} hospitals)"),
                actual: format!(
                    "({} doctors, {} hospitals)",
                    matching.doctor_match.len(),
                    matching.hospital_matches.len()
                ),
            });
        }

        let total_capacity = market.total_capacity();
        let mut doc_ranks: Vec<f64> = Vec::with_capacity(n);
        let mut doc_sum = KahanAccumulator::new();
        let mut hosp_ranks: Vec<f64> = Vec::with_capacity(n);
        let mut hosp_sum = KahanAccumulator::new();

        for (s_idx, &d) in market.singles().iter().enumerate() {
            if let Some(h) = matching.doctor_match[d] {
                if let Some(pos) = market.single_pref_slice(s_idx).iter().position(|&x| x == h) {
                    let r1 = (pos as f64) + 1.0;
                    doc_ranks.push(r1);
                    doc_sum.add(r1);
                }
            }
        }

        for couple in market.couples() {
            let pair = CouplePrefPair {
                first: matching.doctor_match[couple.first_doctor],
                second: matching.doctor_match[couple.second_doctor],
            };
            if pair.first.is_some() || pair.second.is_some() {
                if let Some(pos) = market
                    .couple_pref_slice(couple.id)
                    .iter()
                    .position(|&p| p == pair)
                {
                    let r1 = (pos as f64) + 1.0;
                    if pair.first.is_some() {
                        doc_ranks.push(r1);
                        doc_sum.add(r1);
                    }
                    if pair.second.is_some() {
                        doc_ranks.push(r1);
                        doc_sum.add(r1);
                    }
                }
            }
        }

        for (d, opt_h) in matching.doctor_match.iter().enumerate() {
            if let Some(h) = *opt_h {
                let hr = market.hospital_rank(h, d);
                if hr != UNACCEPTABLE {
                    let r1 = (hr as f64) + 1.0;
                    hosp_ranks.push(r1);
                    hosp_sum.add(r1);
                }
            }
        }

        doc_ranks.sort_by(f64::total_cmp);
        hosp_ranks.sort_by(f64::total_cmp);

        let matched_doctors = matching.num_matched_doctors();
        let filled_slots = matching.num_filled_slots();
        let unmatched_doctor_rate = if n > 0 {
            ((n - matched_doctors) as f64) / (n as f64)
        } else {
            0.0
        };
        let hospital_fill_rate = if total_capacity > 0 {
            (filled_slots as f64) / (total_capacity as f64)
        } else {
            0.0
        };

        let (doctor_mean_rank, doctor_median_rank, doctor_p95_rank) = if doc_ranks.is_empty() {
            (f64::NAN, f64::NAN, f64::NAN)
        } else {
            (
                doc_sum.sum() / (doc_ranks.len() as f64),
                quantile_type7(&doc_ranks, 0.50)?,
                quantile_type7(&doc_ranks, 0.95)?,
            )
        };

        let (hospital_mean_rank, hospital_median_rank) = if hosp_ranks.is_empty() {
            (f64::NAN, f64::NAN)
        } else {
            (
                hosp_sum.sum() / (hosp_ranks.len() as f64),
                quantile_type7(&hosp_ranks, 0.50)?,
            )
        };

        let unfilled_hospitals = market
            .hospital_quotas()
            .iter()
            .zip(matching.hospital_matches.iter())
            .filter(|(&q, cohort)| cohort.len() < q)
            .count();

        Ok(Self {
            num_doctors: n,
            num_hospitals: m,
            total_capacity,
            matched_doctors,
            filled_slots,
            unmatched_doctor_rate,
            hospital_fill_rate,
            doctor_mean_rank,
            doctor_median_rank,
            doctor_p95_rank,
            hospital_mean_rank,
            hospital_median_rank,
            unfilled_hospitals,
        })
    }

    /// Format summary metrics as a compact JSON object.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\n  \"num_doctors\": {},\n  \"num_hospitals\": {},\n  \"total_capacity\": {},\n  \"matched_doctors\": {},\n  \"filled_slots\": {},\n  \"unmatched_doctor_rate\": {},\n  \"hospital_fill_rate\": {},\n  \"doctor_mean_rank\": {},\n  \"doctor_median_rank\": {},\n  \"doctor_p95_rank\": {},\n  \"hospital_mean_rank\": {},\n  \"hospital_median_rank\": {},\n  \"unfilled_hospitals\": {}\n}}",
            self.num_doctors,
            self.num_hospitals,
            self.total_capacity,
            self.matched_doctors,
            self.filled_slots,
            format_f64_json(self.unmatched_doctor_rate),
            format_f64_json(self.hospital_fill_rate),
            format_f64_json(self.doctor_mean_rank),
            format_f64_json(self.doctor_median_rank),
            format_f64_json(self.doctor_p95_rank),
            format_f64_json(self.hospital_mean_rank),
            format_f64_json(self.hospital_median_rank),
            self.unfilled_hospitals,
        )
    }
}

fn flatten_lists(lists: &[Vec<usize>]) -> (Vec<usize>, Vec<usize>) {
    let total: usize = lists.iter().map(Vec::len).sum();
    let mut offsets = Vec::with_capacity(lists.len() + 1);
    let mut flat = Vec::with_capacity(total);
    offsets.push(0);
    for list in lists {
        flat.extend_from_slice(list);
        offsets.push(flat.len());
    }
    (offsets, flat)
}

pub(crate) fn validate_pref_lists(
    owner_kind: &'static str,
    target_kind: &'static str,
    lists: &[Vec<usize>],
    target_bound: usize,
) -> Result<()> {
    let mut seen_stamp = vec![0u32; target_bound];
    let mut epoch: u32 = 0;
    for (owner_id, list) in lists.iter().enumerate() {
        validate_single_pref_list_stamped(
            owner_kind,
            owner_id,
            target_kind,
            list,
            target_bound,
            &mut seen_stamp,
            &mut epoch,
        )?;
    }
    Ok(())
}

pub(crate) fn validate_single_pref_list_stamped(
    owner_kind: &'static str,
    owner_id: usize,
    target_kind: &'static str,
    list: &[usize],
    target_bound: usize,
    seen_stamp: &mut [u32],
    epoch: &mut u32,
) -> Result<()> {
    if list.is_empty() {
        return Ok(());
    }
    *epoch = epoch.wrapping_add(1);
    if *epoch == 0 {
        seen_stamp.fill(0);
        *epoch = 1;
    }
    let cur = *epoch;
    for &target_id in list {
        if target_id >= target_bound {
            return Err(MatchmedError::InvalidAgentId {
                kind: target_kind,
                id: target_id,
                bound: target_bound,
            });
        }
        if seen_stamp[target_id] == cur {
            return Err(MatchmedError::DuplicatePreference {
                owner_kind,
                owner_id,
                target_id,
            });
        }
        seen_stamp[target_id] = cur;
    }
    Ok(())
}

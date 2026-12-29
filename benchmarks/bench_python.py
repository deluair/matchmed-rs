#!/usr/bin/env python3
"""Independent Python/NumPy benchmark and exact parity oracle for matchmed-rs.

Implements from first principles (no code shared with Rust):
- Gale & Shapley (1962) Doctor-Proposing Deferred Acceptance (DPDA) with arbitrary quotas
- Gale & Shapley (1962) Hospital-Proposing Deferred Acceptance (HPDA) with arbitrary quotas
- Exact O(N * M) blocking-pair, capacity, and individual-rationality stability verifier
- Abdulkadiroglu & Sonmez (2003, AER) synchronous round-by-round multi-unit School-Choice TTC
- Exact student Pareto-efficiency seat-trade digraph acyclicity verifier
- Shapley & Scarf (1974) synchronous round-by-round TTC for the canonical 6-agent parity check

Measures wall-clock milliseconds (cold + median of `--runs` warm runs) and peak RSS in MB.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import resource
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
UNACCEPTABLE = np.int32(0x7FFF_FFFF)


@dataclass
class ExplicitMarket:
    num_doctors: int
    num_hospitals: int
    quotas: np.ndarray          # int64 shape (M,)
    doctor_prefs: list[list[int]]
    hospital_prefs: list[list[int]]
    doctor_ranks: np.ndarray    # int32 shape (N, M), UNACCEPTABLE sentinel
    hospital_ranks: np.ndarray  # int32 shape (M, N), UNACCEPTABLE sentinel
    row_count: int


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB (handles macOS bytes vs Linux KiB)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def load_explicit_market_csv(path: Path) -> ExplicitMarket:
    """Parse `side,agent_id,quota,prefs` CSV into Python lists and dense NumPy rank matrices."""
    doc_entries: list[tuple[int, list[int]]] = []
    hosp_entries: list[tuple[int, int, list[int]]] = []
    row_count = 0

    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {path}")
        for row in reader:
            row_count += 1
            side = row["side"].strip().lower()
            agent_id = int(row["agent_id"])
            raw_prefs = row["prefs"].strip()
            prefs = [int(tok) for tok in raw_prefs.split(";") if tok] if raw_prefs else []
            if side in ("doctor", "d", "applicant", "student"):
                doc_entries.append((agent_id, prefs))
            elif side in ("hospital", "h", "program", "school"):
                quota = int(row.get("quota") or 1)
                hosp_entries.append((agent_id, quota, prefs))
            else:
                raise ValueError(f"Unknown side `{side}` at data row {row_count}")

    n = max((idx for idx, _ in doc_entries), default=-1) + 1
    m = max((idx for idx, _, _ in hosp_entries), default=-1) + 1

    doctor_prefs: list[list[int]] = [[] for _ in range(n)]
    for d, prefs in doc_entries:
        doctor_prefs[d] = prefs

    quotas = np.zeros(m, dtype=np.int64)
    hospital_prefs: list[list[int]] = [[] for _ in range(m)]
    for h, q, prefs in hosp_entries:
        quotas[h] = q
        hospital_prefs[h] = prefs

    doctor_ranks = np.full((n, m), UNACCEPTABLE, dtype=np.int32)
    for d, prefs in enumerate(doctor_prefs):
        if prefs:
            idx = np.asarray(prefs, dtype=np.int64)
            doctor_ranks[d, idx] = np.arange(len(prefs), dtype=np.int32)

    hospital_ranks = np.full((m, n), UNACCEPTABLE, dtype=np.int32)
    for h, prefs in enumerate(hospital_prefs):
        if prefs:
            idx = np.asarray(prefs, dtype=np.int64)
            hospital_ranks[h, idx] = np.arange(len(prefs), dtype=np.int32)

    return ExplicitMarket(
        num_doctors=n,
        num_hospitals=m,
        quotas=quotas,
        doctor_prefs=doctor_prefs,
        hospital_prefs=hospital_prefs,
        doctor_ranks=doctor_ranks,
        hospital_ranks=hospital_ranks,
        row_count=row_count,
    )


def dpda_python(mkt: ExplicitMarket) -> tuple[np.ndarray, int, int]:
    """Gale-Shapley (1962) Doctor-Proposing DA with binary max-heaps (via negated min-heap)."""
    n = mkt.num_doctors
    m = mkt.num_hospitals
    quotas = mkt.quotas.tolist()
    doc_prefs = mkt.doctor_prefs
    h_ranks = mkt.hospital_ranks

    doc_match = [-1] * n
    cursor = [0] * n
    heaps: list[list[tuple[int, int]]] = [[] for _ in range(m)]
    free = deque(d for d in range(n) if doc_prefs[d])

    proposals = 0
    rejections = 0
    unacc = int(UNACCEPTABLE)
    heappush = heapq.heappush
    heapreplace = heapq.heapreplace

    while free:
        d = free.popleft()
        cur = cursor[d]
        prefs = doc_prefs[d]
        if cur >= len(prefs):
            continue
        h = prefs[cur]
        cursor[d] = cur + 1
        proposals += 1

        q_h = quotas[h]
        r_h = int(h_ranks[h, d])
        if q_h == 0 or r_h == unacc:
            rejections += 1
            if cur + 1 < len(prefs):
                free.append(d)
            continue

        hh = heaps[h]
        if len(hh) < q_h:
            heappush(hh, (-r_h, d))
            doc_match[d] = h
        else:
            neg_worst_r, worst_d = hh[0]
            if r_h < -neg_worst_r:
                heapreplace(hh, (-r_h, d))
                doc_match[worst_d] = -1
                doc_match[d] = h
                rejections += 1
                if cursor[worst_d] < len(doc_prefs[worst_d]):
                    free.append(worst_d)
            else:
                rejections += 1
                if cur + 1 < len(prefs):
                    free.append(d)

    return np.asarray(doc_match, dtype=np.int32), proposals, rejections


def hpda_python(mkt: ExplicitMarket) -> tuple[np.ndarray, int, int]:
    """Gale-Shapley (1962) Hospital-Proposing DA."""
    n = mkt.num_doctors
    m = mkt.num_hospitals
    quotas = mkt.quotas.tolist()
    hosp_prefs = mkt.hospital_prefs
    d_ranks = mkt.doctor_ranks

    doc_match = [-1] * n
    unacc = int(UNACCEPTABLE)
    doc_cur_rank = [unacc] * n
    cursor = [0] * m
    fill = [0] * m
    in_queue = [False] * m
    active = deque()
    for h in range(m):
        if quotas[h] > 0 and hosp_prefs[h]:
            active.append(h)
            in_queue[h] = True

    proposals = 0
    rejections = 0

    while active:
        h = active.popleft()
        in_queue[h] = False
        q_h = quotas[h]
        prefs = hosp_prefs[h]
        len_p = len(prefs)

        while fill[h] < q_h and cursor[h] < len_p:
            d = prefs[cursor[h]]
            cursor[h] += 1
            proposals += 1

            r_d = int(d_ranks[d, h])
            if r_d == unacc:
                rejections += 1
                continue

            cur_h = doc_match[d]
            if cur_h == -1:
                doc_match[d] = h
                doc_cur_rank[d] = r_d
                fill[h] += 1
            elif r_d < doc_cur_rank[d]:
                doc_match[d] = h
                doc_cur_rank[d] = r_d
                fill[h] += 1
                fill[cur_h] -= 1
                rejections += 1
                if cursor[cur_h] < len(hosp_prefs[cur_h]) and not in_queue[cur_h]:
                    in_queue[cur_h] = True
                    active.append(cur_h)
            else:
                rejections += 1

    return np.asarray(doc_match, dtype=np.int32), proposals, rejections


def matching_mean_ranks(mkt: ExplicitMarket, doc_match: np.ndarray) -> tuple[int, float, float]:
    """Compute (matched_doctors, doctor_mean_rank_1idx, hospital_mean_rank_1idx) vectorized."""
    matched_mask = doc_match >= 0
    matched_docs = np.nonzero(matched_mask)[0]
    count = int(matched_docs.size)
    if count == 0:
        return 0, float("nan"), float("nan")
    matched_hosps = doc_match[matched_docs]
    d_r = mkt.doctor_ranks[matched_docs, matched_hosps].astype(np.float64) + 1.0
    h_r = mkt.hospital_ranks[matched_hosps, matched_docs].astype(np.float64) + 1.0
    return count, float(np.mean(d_r)), float(np.mean(h_r))


def verify_stability_python(mkt: ExplicitMarket, doc_match: np.ndarray) -> dict[str, Any]:
    """Exact validity, capacity, IR, and O(sum |L_d|) blocking-pair verifier."""
    n = mkt.num_doctors
    m = mkt.num_hospitals
    quotas = mkt.quotas
    d_ranks = mkt.doctor_ranks
    h_ranks = mkt.hospital_ranks
    unacc = int(UNACCEPTABLE)

    matched_docs = np.nonzero(doc_match >= 0)[0]
    matched_hosps = doc_match[matched_docs]

    # Vectorized capacity & IR audit.
    fill = np.bincount(matched_hosps, minlength=m)
    cap_violations = int(np.sum(fill > quotas))
    dr_cur = d_ranks[matched_docs, matched_hosps]
    hr_cur = h_ranks[matched_hosps, matched_docs]
    ir_violations = int(np.sum(dr_cur == unacc) + np.sum(hr_cur == unacc))

    # Vectorized worst-ranked matched doctor per hospital.
    worst_rank = np.zeros(m, dtype=np.int32)
    np.maximum.at(worst_rank, matched_hosps, hr_cur)

    fill_list = fill.tolist()
    quotas_list = quotas.tolist()
    worst_list = worst_rank.tolist()
    match_list = doc_match.tolist()
    doc_prefs = mkt.doctor_prefs

    blocking_count = 0
    for d in range(n):
        prefs = doc_prefs[d]
        cur_h = match_list[d]
        if cur_h >= 0:
            r_cur = int(d_ranks[d, cur_h])
            scan_limit = len(prefs) if r_cur == unacc else r_cur
        else:
            scan_limit = len(prefs)
        for idx in range(scan_limit):
            h = prefs[idx]
            q_h = quotas_list[h]
            if q_h == 0:
                continue
            r_h = int(h_ranks[h, d])
            if r_h == unacc:
                continue
            if fill_list[h] < q_h:
                blocking_count += 1
            elif fill_list[h] == q_h:
                if r_h < worst_list[h]:
                    blocking_count += 1
            else:
                cohort = np.nonzero(doc_match == h)[0]
                if int(np.sum(h_ranks[h, cohort] < r_h)) < q_h:
                    blocking_count += 1

    is_ir = cap_violations == 0 and ir_violations == 0
    return {
        "is_individually_rational": is_ir,
        "is_stable": is_ir and blocking_count == 0,
        "capacity_violations": cap_violations,
        "ir_violations": ir_violations,
        "blocking_pairs": blocking_count,
    }


def school_choice_ttc_python(mkt: ExplicitMarket) -> tuple[np.ndarray, int]:
    """Fair O(N + M + sum|L|) single-pass stack Abdulkadiroglu & Sonmez (2003) TTC.

    Every preference/priority cursor advances monotonically and every node is
    pushed onto the traversal stack at most once, while tracking exact
    simultaneous-clearing round numbers (matching textbook synchronous TTC).
    """
    n = mkt.num_doctors
    m = mkt.num_hospitals
    doc_prefs = mkt.doctor_prefs
    hosp_prefs = mkt.hospital_prefs
    h_ranks = mkt.hospital_ranks
    unacc = int(UNACCEPTABLE)

    rem_q = mkt.quotas.tolist()
    active_d = [bool(doc_prefs[d]) for d in range(n)]
    active_h = [rem_q[h] > 0 and bool(hosp_prefs[h]) for h in range(m)]
    ptr_d = [0] * n
    ptr_h = [0] * m
    doc_match = [-1] * n

    total_nodes = n + m
    min_ready = [0] * total_nodes
    exit_round = [0] * total_nodes
    in_stack = [False] * total_nodes
    pos_in_stack = [0] * total_nodes
    stack: list[int] = []
    max_round = 0

    for start_d in range(n):
        if not active_d[start_d]:
            continue
        pos_in_stack[start_d] = 0
        in_stack[start_d] = True
        stack.append(start_d)

        while stack:
            u = stack[-1]
            if u < n:
                prefs = doc_prefs[u]
                p = ptr_d[u]
                lp = len(prefs)
                v = -1
                mr = min_ready[u]
                while p < lp:
                    h = prefs[p]
                    if h_ranks[h, u] == unacc:
                        p += 1
                        continue
                    if active_h[h]:
                        v = n + h
                        break
                    er = exit_round[n + h]
                    mr = max(mr, er)
                    p += 1
                ptr_d[u] = p
                min_ready[u] = mr
                if v < 0:
                    active_d[u] = False
                    exit_round[u] = mr
                    in_stack[u] = False
                    stack.pop()
                    continue
            else:
                h = u - n
                prefs = hosp_prefs[h]
                p = ptr_h[h]
                lp = len(prefs)
                v = -1
                mr = min_ready[u]
                while p < lp:
                    d = prefs[p]
                    if active_d[d]:
                        v = d
                        break
                    er = exit_round[d]
                    mr = max(mr, er)
                    p += 1
                ptr_h[h] = p
                min_ready[u] = mr
                if v < 0:
                    active_h[h] = False
                    exit_round[u] = mr
                    in_stack[u] = False
                    stack.pop()
                    continue

            if in_stack[v]:
                cycle_start = pos_in_stack[v]
                rlen = len(stack) - cycle_start
                rnd = 1
                for k in range(cycle_start, len(stack)):
                    node = stack[k]
                    r = min_ready[node] + 1
                    rnd = max(rnd, r)
                    in_stack[node] = False
                max_round = max(max_round, rnd)

                start_off = 1 if stack[cycle_start] >= n else 0
                for idx in range(0, rlen, 2):
                    d_node = stack[cycle_start + ((start_off + idx) % rlen)]
                    h_node = stack[cycle_start + ((start_off + idx + 1) % rlen)]
                    h = h_node - n
                    doc_match[d_node] = h
                    active_d[d_node] = False
                    exit_round[d_node] = rnd
                    rem_q[h] -= 1
                    if rem_q[h] == 0:
                        active_h[h] = False
                        exit_round[h_node] = rnd
                del stack[cycle_start:]
            else:
                pos_in_stack[v] = len(stack)
                in_stack[v] = True
                stack.append(v)

    return np.asarray(doc_match, dtype=np.int32), max_round


def school_choice_ttc_sync_python(mkt: ExplicitMarket) -> tuple[np.ndarray, int]:
    """Textbook synchronous round-by-round Abdulkadiroglu & Sonmez (2003) TTC oracle.

    Used to independently verify exact matching and round-count equivalence of
    the linear-time stack implementation on `parity.csv`.
    """
    n = mkt.num_doctors
    m = mkt.num_hospitals
    doc_prefs = mkt.doctor_prefs
    hosp_prefs = mkt.hospital_prefs
    h_ranks = mkt.hospital_ranks
    unacc = int(UNACCEPTABLE)

    rem_q = mkt.quotas.tolist()
    active_d = [bool(doc_prefs[d]) for d in range(n)]
    active_h = [rem_q[h] > 0 and bool(hosp_prefs[h]) for h in range(m)]
    ptr_d = [0] * n
    ptr_h = [0] * m
    doc_match = [-1] * n

    active_doc_list = [d for d in range(n) if active_d[d]]
    active_hosp_list = [h for h in range(m) if active_h[h]]
    total_nodes = n + m
    stamp = [0] * total_nodes
    cur_stamp = 0
    rounds = 0

    while active_doc_list and active_hosp_list:
        # Advance doctor pointers until pointing to an active mutually-acceptable hospital.
        next_d_to_h = [-1] * n
        new_active_docs: list[int] = []
        for d in active_doc_list:
            if not active_d[d]:
                continue
            prefs = doc_prefs[d]
            p = ptr_d[d]
            lp = len(prefs)
            target_h = -1
            while p < lp:
                h = prefs[p]
                if h_ranks[h, d] == unacc or not active_h[h]:
                    p += 1
                    continue
                target_h = h
                break
            ptr_d[d] = p
            if target_h >= 0:
                next_d_to_h[d] = target_h
                new_active_docs.append(d)
            else:
                active_d[d] = False
        active_doc_list = new_active_docs
        if not active_doc_list:
            break

        # Advance hospital pointers until pointing to an active doctor.
        next_h_to_d = [-1] * m
        new_active_hosps: list[int] = []
        for h in active_hosp_list:
            if not active_h[h]:
                continue
            prefs = hosp_prefs[h]
            p = ptr_h[h]
            lp = len(prefs)
            target_d = -1
            while p < lp:
                d = prefs[p]
                if not active_d[d]:
                    p += 1
                    continue
                target_d = d
                break
            ptr_h[h] = p
            if target_d >= 0:
                next_h_to_d[h] = target_d
                new_active_hosps.append(h)
            else:
                active_h[h] = False
        active_hosp_list = new_active_hosps
        if not active_hosp_list:
            break

        # Synchronous round: clear every cycle formed simultaneously in the current digraph.
        # Note: if some doctor pointed to a hospital that just deactivated due to dead-end pruning
        # above, skip committing until dead ends stabilize (dead-end pruning belongs to the same round).
        dead_end_pruned = False
        for d in active_doc_list:
            if not active_h[next_d_to_h[d]]:
                dead_end_pruned = True
                break
        if dead_end_pruned:
            continue

        cur_stamp += 1
        mark = cur_stamp
        cycle_pairs: list[tuple[int, int]] = []
        for start_d in active_doc_list:
            if stamp[start_d] == mark:
                continue
            walk: list[int] = []
            u = start_d
            while True:
                if stamp[u] == mark:
                    break
                if stamp[u] == -mark:
                    # Reached a previously finished walk from this round.
                    break
                stamp[u] = mark
                walk.append(u)
                if u < n:
                    h = next_d_to_h[u]
                    if h < 0:
                        break
                    u = n + h
                else:
                    d = next_h_to_d[u - n]
                    if d < 0:
                        break
                    u = d
            if stamp[u] == mark:
                # Extract cycle starting at u inside walk.
                pos = walk.index(u)
                cyc = walk[pos:]
                clen = len(cyc)
                start_off = 1 if cyc[0] >= n else 0
                for idx in range(0, clen, 2):
                    d_node = cyc[(start_off + idx) % clen]
                    h_node = cyc[(start_off + idx + 1) % clen]
                    cycle_pairs.append((d_node, h_node - n))
            for node in walk:
                stamp[node] = -mark

        if not cycle_pairs:
            break

        rounds += 1
        for d, h in cycle_pairs:
            doc_match[d] = h
            active_d[d] = False
            rem_q[h] -= 1
            if rem_q[h] == 0:
                active_h[h] = False

        active_doc_list = [d for d in active_doc_list if active_d[d]]
        active_hosp_list = [h for h in active_hosp_list if active_h[h]]

    return np.asarray(doc_match, dtype=np.int32), rounds


def verify_sc_pareto_efficiency_python(mkt: ExplicitMarket, doc_match: np.ndarray) -> bool:
    """Exact student Pareto efficiency check via seat-trade digraph 3-color iterative DFS."""
    n = mkt.num_doctors
    m = mkt.num_hospitals
    quotas = mkt.quotas.tolist()
    d_ranks = mkt.doctor_ranks
    h_ranks = mkt.hospital_ranks
    unacc = int(UNACCEPTABLE)

    matched_docs = np.nonzero(doc_match >= 0)[0]
    matched_hosps = doc_match[matched_docs]
    fill = np.bincount(matched_hosps, minlength=m).tolist()
    if any(fill[h] > quotas[h] for h in range(m)):
        return False

    adj: list[set[int]] = [set() for _ in range(m)]
    doc_prefs = mkt.doctor_prefs
    match_list = doc_match.tolist()

    for d in range(n):
        cur_h = match_list[d]
        prefs = doc_prefs[d]
        if cur_h >= 0:
            r_d = int(d_ranks[d, cur_h])
            r_h = int(h_ranks[cur_h, d])
            if r_d == unacc or r_h == unacc:
                return False
            scan_limit = r_d
        else:
            scan_limit = len(prefs)

        for idx in range(scan_limit):
            h_target = prefs[idx]
            if quotas[h_target] == 0 or int(h_ranks[h_target, d]) == unacc:
                continue
            if fill[h_target] < quotas[h_target]:
                return False
            if cur_h >= 0 and cur_h != h_target:
                adj[cur_h].add(h_target)

    adj_lists = [list(s) for s in adj]
    color = [0] * m  # 0=unvisited, 1=visiting, 2=done
    for start in range(m):
        if color[start] != 0:
            continue
        color[start] = 1
        stack: list[tuple[int, int]] = [(start, 0)]
        while stack:
            u, pos = stack[-1]
            nbrs = adj_lists[u]
            if pos < len(nbrs):
                stack[-1] = (u, pos + 1)
                v = nbrs[pos]
                if color[v] == 1:
                    return False
                if color[v] == 0:
                    color[v] = 1
                    stack.append((v, 0))
            else:
                color[u] = 2
                stack.pop()
    return True


def shapley_scarf_ttc_python(prefs: list[list[int]], allow_self: bool = True) -> dict[str, Any]:
    """Independent synchronous round-by-round Shapley-Scarf TTC oracle."""
    n = len(prefs)
    eff_prefs = [
        (list(p) + ([i] if (allow_self and i not in p) else [])) for i, p in enumerate(prefs)
    ]
    active = [True] * n
    ptr = [0] * n
    assignment: list[int | None] = [None] * n
    rounds = 0

    while True:
        target = [-1] * n
        alive: list[int] = []
        for i in range(n):
            if not active[i]:
                continue
            while ptr[i] < len(eff_prefs[i]) and not active[eff_prefs[i][ptr[i]]]:
                ptr[i] += 1
            if ptr[i] < len(eff_prefs[i]):
                target[i] = eff_prefs[i][ptr[i]]
                alive.append(i)
            else:
                active[i] = False
        if not alive:
            break

        # Dead-end pruning within the same round.
        if any(not active[target[i]] for i in alive):
            continue

        state = [0] * n
        cycle_nodes: list[tuple[int, int]] = []
        for s in alive:
            if state[s] != 0:
                continue
            walk: list[int] = []
            u = s
            while state[u] == 0:
                state[u] = 1
                walk.append(u)
                u = target[u]
            if state[u] == 1:
                pos = walk.index(u)
                cyc = walk[pos:]
                for node in cyc:
                    cycle_nodes.append((node, target[node]))
            for node in walk:
                state[node] = 2

        if not cycle_nodes:
            break
        rounds += 1
        for g, t in cycle_nodes:
            assignment[g] = t
            active[g] = False

    matched = [i for i, j in enumerate(assignment) if j is not None]
    ranks = []
    for i in matched:
        j = assignment[i]
        assert j is not None
        rank0 = prefs[i].index(j) if j in prefs[i] else len(prefs[i])
        ranks.append(float(rank0 + 1))

    return {
        "assignment": assignment,
        "total_matched": len(matched),
        "rounds": rounds,
        "mean_rank": float(np.mean(ranks)) if ranks else float("nan"),
    }


def run_market_pipeline(csv_path: Path, include_vectors: bool = False) -> tuple[dict[str, Any], dict[str, float]]:
    """Run full independent Python matching pipeline end-to-end on one CSV file."""
    t0 = time.perf_counter()
    mkt = load_explicit_market_csv(csv_path)
    t_parse = time.perf_counter()

    dpda_match, dpda_props, _ = dpda_python(mkt)
    t_dpda = time.perf_counter()

    hpda_match, hpda_props, _ = hpda_python(mkt)
    t_hpda = time.perf_counter()

    dpda_matched, dpda_d_rank, dpda_h_rank = matching_mean_ranks(mkt, dpda_match)
    hpda_matched, hpda_d_rank, hpda_h_rank = matching_mean_ranks(mkt, hpda_match)
    stab_d = verify_stability_python(mkt, dpda_match)
    stab_h = verify_stability_python(mkt, hpda_match)
    t_verify = time.perf_counter()

    ttc_match, ttc_rounds = school_choice_ttc_python(mkt)
    t_ttc = time.perf_counter()

    _, ttc_d_rank, _ = matching_mean_ranks(mkt, ttc_match)
    ttc_pe = verify_sc_pareto_efficiency_python(mkt, ttc_match)
    t_ttc_pe = time.perf_counter()

    ttc_stab = verify_stability_python(mkt, ttc_match)
    t_end = time.perf_counter()

    # Core multiplicity & Rural Hospitals Theorem check.
    multi_stable = int(np.sum(dpda_match != hpda_match))
    core_fraction = float(multi_stable) / float(mkt.num_doctors) if mkt.num_doctors > 0 else 0.0
    rural_ok = bool(np.array_equal(dpda_match < 0, hpda_match < 0))
    if rural_ok:
        for h in range(mkt.num_hospitals):
            d_set = np.nonzero(dpda_match == h)[0]
            h_set = np.nonzero(hpda_match == h)[0]
            if d_set.size != h_set.size:
                rural_ok = False
                break
            if d_set.size < int(mkt.quotas[h]) and not np.array_equal(d_set, h_set):
                rural_ok = False
                break

    elapsed_ms = (t_end - t0) * 1000.0
    breakdown = {
        "parse_ms": (t_parse - t0) * 1000.0,
        "dpda_ms": (t_dpda - t_parse) * 1000.0,
        "hpda_ms": (t_hpda - t_dpda) * 1000.0,
        "da_verify_ms": (t_verify - t_hpda) * 1000.0,
        "ttc_ms": (t_ttc - t_verify) * 1000.0,
        "ttc_pe_ms": (t_ttc_pe - t_ttc) * 1000.0,
        "ttc_verify_ms": (t_end - t_ttc_pe) * 1000.0,
        "total_ms": elapsed_ms,
    }

    result: dict[str, Any] = {
        "mode": "explicit_market",
        "input_file": str(csv_path),
        "source_rows": mkt.row_count,
        "num_doctors": mkt.num_doctors,
        "num_hospitals": mkt.num_hospitals,
        "total_capacity": int(np.sum(mkt.quotas)),
        "dpda_matched_doctors": dpda_matched,
        "dpda_doctor_mean_rank": dpda_d_rank,
        "dpda_hospital_mean_rank": dpda_h_rank,
        "dpda_proposals": dpda_props,
        "dpda_blocking_pairs": stab_d["blocking_pairs"],
        "hpda_matched_doctors": hpda_matched,
        "hpda_doctor_mean_rank": hpda_d_rank,
        "hpda_hospital_mean_rank": hpda_h_rank,
        "hpda_proposals": hpda_props,
        "hpda_blocking_pairs": stab_h["blocking_pairs"],
        "core_fraction": core_fraction,
        "rural_hospitals_invariant_holds": rural_ok,
        "ttc_doctor_mean_rank": ttc_d_rank,
        "ttc_rounds": ttc_rounds,
        "ttc_pareto_efficient": bool(ttc_pe),
        "ttc_justified_envy_pairs": ttc_stab["blocking_pairs"],
        "elapsed_ms": elapsed_ms,
    }

    if include_vectors and mkt.num_doctors <= 1000:
        result["dpda_doctor_match"] = [None if x < 0 else int(x) for x in dpda_match.tolist()]
        result["hpda_doctor_match"] = [None if x < 0 else int(x) for x in hpda_match.tolist()]
        result["ttc_doctor_match"] = [None if x < 0 else int(x) for x in ttc_match.tolist()]

    return result, breakdown


def benchmark_dataset(csv_path: Path, runs: int, include_vectors: bool) -> dict[str, Any]:
    cold_res, cold_breakdown = run_market_pipeline(csv_path, include_vectors=include_vectors)
    warm_times: list[float] = []
    last_res = cold_res
    last_breakdown = cold_breakdown
    for _ in range(runs):
        res, brk = run_market_pipeline(csv_path, include_vectors=include_vectors)
        warm_times.append(brk["total_ms"])
        last_res = res
        last_breakdown = brk

    return {
        "input_file": str(csv_path),
        "runs": runs,
        "cold_ms": cold_breakdown["total_ms"],
        "median_ms": float(np.median(warm_times)),
        "min_ms": float(np.min(warm_times)),
        "max_ms": float(np.max(warm_times)),
        "warm_runs_ms": warm_times,
        "last_breakdown_ms": last_breakdown,
        "estimates": last_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python/NumPy benchmark & parity oracle for matchmed-rs")
    parser.add_argument(
        "--parity-csv",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "data" / "parity.csv",
        help="Path to parity.csv",
    )
    parser.add_argument(
        "--scale-csv",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "data" / "scale.csv",
        help="Path to scale.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "python_results.json",
        help="Output JSON path",
    )
    parser.add_argument("--runs", type=int, default=3, help="Number of warm benchmark runs for scale.csv")
    args = parser.parse_args()

    parity_bench = benchmark_dataset(args.parity_csv, runs=args.runs, include_vectors=True)
    # Cross-check linear-time stack TTC against independent synchronous round-by-round oracle.
    parity_mkt = load_explicit_market_csv(args.parity_csv)
    sync_ttc_match, sync_ttc_rounds = school_choice_ttc_sync_python(parity_mkt)
    sync_ttc_vec = [None if x < 0 else int(x) for x in sync_ttc_match.tolist()]
    if sync_ttc_vec != parity_bench["estimates"]["ttc_doctor_match"] or sync_ttc_rounds != parity_bench["estimates"]["ttc_rounds"]:
        raise AssertionError("Stack TTC diverged from synchronous round-by-round TTC oracle on parity.csv")
    scale_bench = benchmark_dataset(args.scale_csv, runs=args.runs, include_vectors=False)

    # Independent cross-check of the canonical 6-agent Shapley-Scarf kidney TTC fixture in matchmed-cli parity.
    kidney_prefs = [
        [1, 2, 0],
        [2, 0, 1],
        [0, 1, 2],
        [0, 4, 3],
        [3, 1, 4],
        [4, 5],
    ]
    kidney_res = shapley_scarf_ttc_python(kidney_prefs, allow_self=True)

    output = {
        "engine": "python_numpy",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "peak_rss_mb": peak_rss_mb(),
        "parity": parity_bench,
        "scale": scale_bench,
        "kidney_ttc_fixture": {
            "total_matched": kidney_res["total_matched"],
            "rounds": kidney_res["rounds"],
            "mean_rank": kidney_res["mean_rank"],
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "peak_rss_mb": output["peak_rss_mb"],
                "parity_cold_ms": parity_bench["cold_ms"],
                "parity_median_ms": parity_bench["median_ms"],
                "scale_cold_ms": scale_bench["cold_ms"],
                "scale_median_ms": scale_bench["median_ms"],
                "scale_breakdown_ms": scale_bench["last_breakdown_ms"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

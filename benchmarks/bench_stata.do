* Independent StataNow 19.5 SE reference oracle & benchmark for matchmed-rs (Stage 5b).
*
* Uses ONLY standard built-in Stata commands + compiled Mata (zero SSC packages).
* Implements the exact specification in docs/MATH_SPEC.md and benchmarks/bench_python.py:
*   - Explicit preference-list parser (`side,agent_id,quota,prefs`) via `import delimited`
*   - Gale & Shapley (1962) Doctor-Proposing Deferred Acceptance (DPDA) with binary max-heaps
*   - Gale & Shapley (1962) Hospital-Proposing Deferred Acceptance (HPDA)
*   - Exact O(N * M) blocking-pair, capacity, and individual-rationality stability verifier
*   - Core multiplicity & Rural Hospitals Theorem (Roth, 1986) invariant check
*   - Abdulkadiroglu & Sonmez (2003, AER) O(N + M + sum|L|) single-pass stack School-Choice TTC
*   - Exact student Pareto-efficiency seat-trade digraph 3-color DFS acyclicity verifier
*   - Shapley & Scarf (1974) TTC parity check on the canonical 6-agent kidney fixture
*   - Built-in Stata `summarize` / `regress` cross-checks on parity matched-rank columns
*
* Writes clean valid JSON to benchmarks/stata_results.json via Stata `file open` / `file write`.

clear all
set more off
set seed 42
timer clear

mata:
mata set matastrict on

struct ExplicitMarket {
    real scalar n
    real scalar m
    real scalar row_count
    real colvector quotas
    real colvector doc_off
    real colvector doc_len
    real colvector doc_flat
    real colvector hosp_off
    real colvector hosp_len
    real colvector hosp_flat
    real matrix doc_ranks
    real matrix hosp_ranks
}

struct DaOutcome {
    real colvector doc_match
    real scalar proposals
    real scalar rejections
}

struct VerifyOutcome {
    real scalar is_ir
    real scalar is_stable
    real scalar cap_violations
    real scalar ir_violations
    real scalar blocking_pairs
}

struct TtcOutcome {
    real colvector doc_match
    real scalar rounds
}

struct KidneyOutcome {
    real scalar total_matched
    real scalar rounds
    real scalar mean_rank
}

struct PipelineResult {
    real scalar n
    real scalar m
    real scalar row_count
    real scalar total_capacity
    real scalar dpda_matched
    real scalar dpda_d_rank
    real scalar dpda_h_rank
    real scalar dpda_proposals
    real scalar dpda_blocking
    real scalar hpda_matched
    real scalar hpda_d_rank
    real scalar hpda_h_rank
    real scalar hpda_proposals
    real scalar hpda_blocking
    real scalar core_fraction
    real scalar rural_ok
    real scalar ttc_d_rank
    real scalar ttc_rounds
    real scalar ttc_pe
    real scalar ttc_envy
    real colvector stage_ms
    real colvector dpda_match
    real colvector hpda_match
    real colvector ttc_match
}

string scalar json_num(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    if (x == 0) {
        return("0")
    }
    return(strtrim(strofreal(x, "%23.16e")))
}

string scalar json_int(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    return(strtrim(strofreal(round(x), "%18.0f")))
}

string scalar json_bool(real scalar x)
{
    if (x != 0) {
        return("true")
    }
    return("false")
}

string scalar json_vec(real rowvector v)
{
    string scalar out
    real scalar i, n
    n = cols(v)
    if (n == 0) {
        return("[]")
    }
    out = "["
    for (i = 1; i <= n; i++) {
        if (i > 1) out = out + ", "
        out = out + json_num(v[i])
    }
    out = out + "]"
    return(out)
}

string scalar format_match_chunk(real colvector v, real scalar a, real scalar b, real scalar n_total)
{
    string scalar out
    real scalar i, val
    out = ""
    for (i = a; i <= b; i++) {
        val = v[i]
        if (val > 0) {
            out = out + json_int(val - 1)
        } else {
            out = out + "null"
        }
        if (i < n_total) {
            out = out + ", "
        }
    }
    return(out)
}

real scalar unacc_sentinel()
{
    return(2147483647)
}

struct ExplicitMarket scalar build_market_from_stata()
{
    struct ExplicitMarket scalar mkt
    string colvector sides, prefs_s
    real colvector ids, qs, doc_row, hosp_row
    real scalar i, rc, n, m, aid, unacc, d, h, r, k, d_cap, d_sz, h_cap, h_sz, off
    string scalar sd, s
    string rowvector toks
    real rowvector vals

    sides = st_sdata(., "side")
    ids = st_data(., "agent_id")
    qs = st_data(., "quota")
    prefs_s = st_sdata(., "prefs")
    rc = rows(sides)

    n = 0
    m = 0
    for (i = 1; i <= rc; i++) {
        sd = strlower(strtrim(sides[i]))
        aid = ids[i] + 1
        if (sd == "doctor" | sd == "d" | sd == "applicant" | sd == "student") {
            if (aid > n) n = aid
        } else if (sd == "hospital" | sd == "h" | sd == "program" | sd == "school") {
            if (aid > m) m = aid
        } else {
            _error(3498, "Unknown side in CSV")
        }
    }

    doc_row = J(n, 1, 0)
    hosp_row = J(m, 1, 0)
    mkt.quotas = J(m, 1, 0)

    for (i = 1; i <= rc; i++) {
        sd = strlower(strtrim(sides[i]))
        aid = ids[i] + 1
        if (sd == "doctor" | sd == "d" | sd == "applicant" | sd == "student") {
            doc_row[aid] = i
        } else {
            hosp_row[aid] = i
            mkt.quotas[aid] = missing(qs[i]) ? 1 : qs[i]
        }
    }

    mkt.n = n
    mkt.m = m
    mkt.row_count = rc
    mkt.doc_off = J(n, 1, 1)
    mkt.doc_len = J(n, 1, 0)
    d_cap = (n > 0 ? n * 32 : 1)
    mkt.doc_flat = J(d_cap, 1, 0)
    d_sz = 0

    for (d = 1; d <= n; d++) {
        r = doc_row[d]
        if (r > 0) {
            s = strtrim(prefs_s[r])
            if (s != "") {
                toks = tokens(subinstr(s, ";", " ", .))
                k = cols(toks)
                if (k > 0) {
                    vals = strtoreal(toks) :+ 1
                    while (d_sz + k > d_cap) {
                        mkt.doc_flat = mkt.doc_flat \ J(d_cap, 1, 0)
                        d_cap = rows(mkt.doc_flat)
                    }
                    mkt.doc_off[d] = d_sz + 1
                    mkt.doc_len[d] = k
                    mkt.doc_flat[(d_sz + 1)::(d_sz + k)] = vals'
                    d_sz = d_sz + k
                }
            }
        }
    }
    if (d_sz > 0) {
        mkt.doc_flat = mkt.doc_flat[1::d_sz]
    } else {
        mkt.doc_flat = J(0, 1, 0)
    }

    mkt.hosp_off = J(m, 1, 1)
    mkt.hosp_len = J(m, 1, 0)
    h_cap = (d_sz > 0 ? d_sz : (m > 0 ? m * 32 : 1))
    mkt.hosp_flat = J(h_cap, 1, 0)
    h_sz = 0

    for (h = 1; h <= m; h++) {
        r = hosp_row[h]
        if (r > 0) {
            s = strtrim(prefs_s[r])
            if (s != "") {
                toks = tokens(subinstr(s, ";", " ", .))
                k = cols(toks)
                if (k > 0) {
                    vals = strtoreal(toks) :+ 1
                    while (h_sz + k > h_cap) {
                        mkt.hosp_flat = mkt.hosp_flat \ J(h_cap, 1, 0)
                        h_cap = rows(mkt.hosp_flat)
                    }
                    mkt.hosp_off[h] = h_sz + 1
                    mkt.hosp_len[h] = k
                    mkt.hosp_flat[(h_sz + 1)::(h_sz + k)] = vals'
                    h_sz = h_sz + k
                }
            }
        }
    }
    if (h_sz > 0) {
        mkt.hosp_flat = mkt.hosp_flat[1::h_sz]
    } else {
        mkt.hosp_flat = J(0, 1, 0)
    }

    unacc = unacc_sentinel()
    mkt.doc_ranks = J(n, m, unacc)
    for (d = 1; d <= n; d++) {
        off = mkt.doc_off[d]
        k = mkt.doc_len[d]
        for (r = 1; r <= k; r++) {
            mkt.doc_ranks[d, mkt.doc_flat[off + r - 1]] = r
        }
    }

    mkt.hosp_ranks = J(m, n, unacc)
    for (h = 1; h <= m; h++) {
        off = mkt.hosp_off[h]
        k = mkt.hosp_len[h]
        for (r = 1; r <= k; r++) {
            mkt.hosp_ranks[h, mkt.hosp_flat[off + r - 1]] = r
        }
    }

    return(mkt)
}

struct DaOutcome scalar dpda_mata(struct ExplicitMarket scalar mkt)
{
    struct DaOutcome scalar res
    real scalar n, m, unacc, total_cap, h, c, d, cur, len_d, q_h, r_h
    real scalar q_head, q_tail, h_base, h_len, idx, parent_idx, left_idx, right_idx, largest
    real scalar worst_r, worst_d, proposals, rejections
    real colvector doc_match, cursor, heap_off, heap_len, heap_rank, heap_doc, q_buf

    n = mkt.n
    m = mkt.m
    unacc = unacc_sentinel()
    doc_match = J(n, 1, 0)
    if (n == 0 | m == 0) {
        res.doc_match = doc_match
        res.proposals = 0
        res.rejections = 0
        return(res)
    }

    cursor = J(n, 1, 1)
    heap_off = J(m + 1, 1, 1)
    heap_len = J(m, 1, 0)
    total_cap = 0
    for (h = 1; h <= m; h++) {
        c = mkt.quotas[h]
        if (c > n) c = n
        heap_off[h] = total_cap + 1
        total_cap = total_cap + c
    }
    heap_off[m + 1] = total_cap + 1
    heap_rank = J((total_cap > 0 ? total_cap : 1), 1, 0)
    heap_doc = J((total_cap > 0 ? total_cap : 1), 1, 0)

    q_buf = J(n + rows(mkt.doc_flat) + 10, 1, 0)
    q_head = 1
    q_tail = 0
    for (d = 1; d <= n; d++) {
        if (mkt.doc_len[d] > 0) {
            q_tail++
            q_buf[q_tail] = d
        }
    }

    proposals = 0
    rejections = 0

    while (q_head <= q_tail) {
        d = q_buf[q_head]
        q_head++
        cur = cursor[d]
        len_d = mkt.doc_len[d]
        if (cur > len_d) {
            continue
        }
        h = mkt.doc_flat[mkt.doc_off[d] + cur - 1]
        cursor[d] = cur + 1
        proposals++

        q_h = mkt.quotas[h]
        r_h = mkt.hosp_ranks[h, d]
        if (q_h == 0 | r_h == unacc) {
            rejections++
            if (cur + 1 <= len_d) {
                q_tail++
                q_buf[q_tail] = d
            }
            continue
        }

        h_base = heap_off[h]
        h_len = heap_len[h]
        if (h_len < q_h) {
            idx = h_len + 1
            while (idx > 1) {
                parent_idx = floor(idx / 2)
                if (heap_rank[h_base + parent_idx - 1] < r_h) {
                    heap_rank[h_base + idx - 1] = heap_rank[h_base + parent_idx - 1]
                    heap_doc[h_base + idx - 1] = heap_doc[h_base + parent_idx - 1]
                    idx = parent_idx
                } else {
                    break
                }
            }
            heap_rank[h_base + idx - 1] = r_h
            heap_doc[h_base + idx - 1] = d
            heap_len[h] = h_len + 1
            doc_match[d] = h
        } else {
            worst_r = heap_rank[h_base]
            worst_d = heap_doc[h_base]
            if (r_h < worst_r) {
                if (h_len <= 1) {
                    heap_rank[h_base] = r_h
                    heap_doc[h_base] = d
                } else {
                    idx = 1
                    while (1) {
                        left_idx = 2 * idx
                        if (left_idx > h_len) break
                        right_idx = left_idx + 1
                        largest = left_idx
                        if (right_idx <= h_len) {
                            if (heap_rank[h_base + right_idx - 1] > heap_rank[h_base + left_idx - 1]) {
                                largest = right_idx
                            }
                        }
                        if (heap_rank[h_base + largest - 1] > r_h) {
                            heap_rank[h_base + idx - 1] = heap_rank[h_base + largest - 1]
                            heap_doc[h_base + idx - 1] = heap_doc[h_base + largest - 1]
                            idx = largest
                        } else {
                            break
                        }
                    }
                    heap_rank[h_base + idx - 1] = r_h
                    heap_doc[h_base + idx - 1] = d
                }
                doc_match[worst_d] = 0
                doc_match[d] = h
                rejections++
                if (cursor[worst_d] <= mkt.doc_len[worst_d]) {
                    q_tail++
                    q_buf[q_tail] = worst_d
                }
            } else {
                rejections++
                if (cur + 1 <= len_d) {
                    q_tail++
                    q_buf[q_tail] = d
                }
            }
        }
    }

    res.doc_match = doc_match
    res.proposals = proposals
    res.rejections = rejections
    return(res)
}

struct DaOutcome scalar hpda_mata(struct ExplicitMarket scalar mkt)
{
    struct DaOutcome scalar res
    real scalar n, m, unacc, h, d, q_h, len_p, off, r_d, cur_h
    real scalar q_head, q_tail, proposals, rejections
    real colvector doc_match, doc_cur_rank, cursor, fill, in_queue, q_buf

    n = mkt.n
    m = mkt.m
    unacc = unacc_sentinel()
    doc_match = J(n, 1, 0)
    if (n == 0 | m == 0) {
        res.doc_match = doc_match
        res.proposals = 0
        res.rejections = 0
        return(res)
    }

    doc_cur_rank = J(n, 1, unacc)
    cursor = J(m, 1, 1)
    fill = J(m, 1, 0)
    in_queue = J(m, 1, 0)
    q_buf = J(m + rows(mkt.hosp_flat) + 10, 1, 0)
    q_head = 1
    q_tail = 0

    for (h = 1; h <= m; h++) {
        if (mkt.quotas[h] > 0 & mkt.hosp_len[h] > 0) {
            q_tail++
            q_buf[q_tail] = h
            in_queue[h] = 1
        }
    }

    proposals = 0
    rejections = 0

    while (q_head <= q_tail) {
        h = q_buf[q_head]
        q_head++
        in_queue[h] = 0
        q_h = mkt.quotas[h]
        len_p = mkt.hosp_len[h]
        off = mkt.hosp_off[h]

        while (fill[h] < q_h & cursor[h] <= len_p) {
            d = mkt.hosp_flat[off + cursor[h] - 1]
            cursor[h] = cursor[h] + 1
            proposals++

            r_d = mkt.doc_ranks[d, h]
            if (r_d == unacc) {
                rejections++
                continue
            }

            cur_h = doc_match[d]
            if (cur_h == 0) {
                doc_match[d] = h
                doc_cur_rank[d] = r_d
                fill[h] = fill[h] + 1
            } else if (r_d < doc_cur_rank[d]) {
                doc_match[d] = h
                doc_cur_rank[d] = r_d
                fill[h] = fill[h] + 1
                fill[cur_h] = fill[cur_h] - 1
                rejections++
                if (cursor[cur_h] <= mkt.hosp_len[cur_h] & in_queue[cur_h] == 0) {
                    in_queue[cur_h] = 1
                    q_tail++
                    q_buf[q_tail] = cur_h
                }
            } else {
                rejections++
            }
        }
    }

    res.doc_match = doc_match
    res.proposals = proposals
    res.rejections = rejections
    return(res)
}

real rowvector matching_mean_ranks_mata(struct ExplicitMarket scalar mkt, real colvector doc_match)
{
    real colvector matched_docs, d_r, h_r
    real scalar cnt, k, d, h

    matched_docs = selectindex(doc_match :> 0)
    cnt = rows(matched_docs)
    if (cnt == 0) {
        return((0, ., .))
    }
    d_r = J(cnt, 1, 0)
    h_r = J(cnt, 1, 0)
    for (k = 1; k <= cnt; k++) {
        d = matched_docs[k]
        h = doc_match[d]
        d_r[k] = mkt.doc_ranks[d, h]
        h_r[k] = mkt.hosp_ranks[h, d]
    }
    return((cnt, quadsum(d_r) / cnt, quadsum(h_r) / cnt))
}

struct VerifyOutcome scalar verify_stability_mata(struct ExplicitMarket scalar mkt, real colvector doc_match)
{
    struct VerifyOutcome scalar out
    real scalar n, m, unacc, d, h, r_d, r_h, cur_h, r_cur, scan_lim, idx, q_h
    real scalar cap_v, ir_v, blocking, accepted, better_cnt, d2
    real colvector fill, worst_rank, cohort

    n = mkt.n
    m = mkt.m
    unacc = unacc_sentinel()
    fill = J(m, 1, 0)
    worst_rank = J(m, 1, 0)
    ir_v = 0

    for (d = 1; d <= n; d++) {
        h = doc_match[d]
        if (h > 0) {
            if (h > m) {
                ir_v++
                continue
            }
            r_d = mkt.doc_ranks[d, h]
            r_h = mkt.hosp_ranks[h, d]
            if (r_d == unacc) ir_v++
            if (r_h == unacc) ir_v++
            fill[h] = fill[h] + 1
            if (r_h < unacc & r_h > worst_rank[h]) {
                worst_rank[h] = r_h
            }
        }
    }

    cap_v = sum(fill :> mkt.quotas)
    blocking = 0
    for (d = 1; d <= n; d++) {
        cur_h = doc_match[d]
        if (cur_h > 0 & cur_h <= m) {
            r_cur = mkt.doc_ranks[d, cur_h]
            scan_lim = (r_cur == unacc ? mkt.doc_len[d] : r_cur - 1)
        } else {
            scan_lim = mkt.doc_len[d]
        }
        for (idx = 1; idx <= scan_lim; idx++) {
            h = mkt.doc_flat[mkt.doc_off[d] + idx - 1]
            q_h = mkt.quotas[h]
            if (q_h == 0) continue
            r_h = mkt.hosp_ranks[h, d]
            if (r_h == unacc) continue
            if (fill[h] < q_h) {
                blocking++
            } else if (fill[h] == q_h) {
                if (r_h < worst_rank[h]) blocking++
            } else {
                cohort = selectindex(doc_match :== h)
                better_cnt = 0
                for (d2 = 1; d2 <= rows(cohort); d2++) {
                    if (mkt.hosp_ranks[h, cohort[d2]] < r_h) better_cnt++
                }
                if (better_cnt < q_h) blocking++
            }
        }
    }

    out.cap_violations = cap_v
    out.ir_violations = ir_v
    out.blocking_pairs = blocking
    out.is_ir = (cap_v == 0 & ir_v == 0)
    out.is_stable = (out.is_ir & blocking == 0)
    return(out)
}

real scalar rural_hospitals_check_mata(
    struct ExplicitMarket scalar mkt,
    real colvector dpda_match,
    real colvector hpda_match
)
{
    real scalar h
    real colvector d_set, h_set
    if (any((dpda_match :> 0) :!= (hpda_match :> 0))) {
        return(0)
    }
    for (h = 1; h <= mkt.m; h++) {
        d_set = selectindex(dpda_match :== h)
        h_set = selectindex(hpda_match :== h)
        if (rows(d_set) != rows(h_set)) {
            return(0)
        }
        if (rows(d_set) < mkt.quotas[h]) {
            if (rows(d_set) > 0) {
                if (any(d_set :!= h_set)) return(0)
            }
        }
    }
    return(1)
}

struct TtcOutcome scalar school_choice_ttc_mata(struct ExplicitMarket scalar mkt)
{
    struct TtcOutcome scalar out
    real scalar n, m, unacc, total_nodes, start_d, sp, u, p, lp, off, v, mr, h, d, er
    real scalar cycle_start, rlen, rnd, k, node, r, max_round, start_off, idx, d_node, h_node
    real colvector rem_q, active_d, active_h, ptr_d, ptr_h, doc_match
    real colvector min_ready, exit_round, in_stack, pos_in_stack, stack

    n = mkt.n
    m = mkt.m
    unacc = unacc_sentinel()
    doc_match = J(n, 1, 0)
    if (n == 0 | m == 0) {
        out.doc_match = doc_match
        out.rounds = 0
        return(out)
    }

    rem_q = mkt.quotas
    active_d = (mkt.doc_len :> 0)
    active_h = (rem_q :> 0) :& (mkt.hosp_len :> 0)
    ptr_d = J(n, 1, 1)
    ptr_h = J(m, 1, 1)

    total_nodes = n + m
    min_ready = J(total_nodes, 1, 0)
    exit_round = J(total_nodes, 1, 0)
    in_stack = J(total_nodes, 1, 0)
    pos_in_stack = J(total_nodes, 1, 0)
    stack = J(total_nodes, 1, 0)
    max_round = 0

    for (start_d = 1; start_d <= n; start_d++) {
        if (!active_d[start_d]) continue
        sp = 1
        stack[1] = start_d
        pos_in_stack[start_d] = 1
        in_stack[start_d] = 1

        while (sp > 0) {
            u = stack[sp]
            if (u <= n) {
                p = ptr_d[u]
                lp = mkt.doc_len[u]
                off = mkt.doc_off[u]
                v = 0
                mr = min_ready[u]
                while (p <= lp) {
                    h = mkt.doc_flat[off + p - 1]
                    if (mkt.hosp_ranks[h, u] == unacc) {
                        p++
                        continue
                    }
                    if (active_h[h]) {
                        v = n + h
                        break
                    }
                    er = exit_round[n + h]
                    if (er > mr) mr = er
                    p++
                }
                ptr_d[u] = p
                min_ready[u] = mr
                if (v == 0) {
                    active_d[u] = 0
                    exit_round[u] = mr
                    in_stack[u] = 0
                    sp--
                    continue
                }
            } else {
                h = u - n
                p = ptr_h[h]
                lp = mkt.hosp_len[h]
                off = mkt.hosp_off[h]
                v = 0
                mr = min_ready[u]
                while (p <= lp) {
                    d = mkt.hosp_flat[off + p - 1]
                    if (active_d[d]) {
                        v = d
                        break
                    }
                    er = exit_round[d]
                    if (er > mr) mr = er
                    p++
                }
                ptr_h[h] = p
                min_ready[u] = mr
                if (v == 0) {
                    active_h[h] = 0
                    exit_round[u] = mr
                    in_stack[u] = 0
                    sp--
                    continue
                }
            }

            if (in_stack[v]) {
                cycle_start = pos_in_stack[v]
                rlen = sp - cycle_start + 1
                rnd = 1
                for (k = cycle_start; k <= sp; k++) {
                    node = stack[k]
                    r = min_ready[node] + 1
                    if (r > rnd) rnd = r
                    in_stack[node] = 0
                }
                if (rnd > max_round) max_round = rnd

                start_off = (stack[cycle_start] > n ? 1 : 0)
                for (idx = 0; idx < rlen; idx = idx + 2) {
                    d_node = stack[cycle_start + mod(start_off + idx, rlen)]
                    h_node = stack[cycle_start + mod(start_off + idx + 1, rlen)]
                    h = h_node - n
                    doc_match[d_node] = h
                    active_d[d_node] = 0
                    exit_round[d_node] = rnd
                    rem_q[h] = rem_q[h] - 1
                    if (rem_q[h] == 0) {
                        active_h[h] = 0
                        exit_round[h_node] = rnd
                    }
                }
                sp = cycle_start - 1
            } else {
                sp++
                stack[sp] = v
                pos_in_stack[v] = sp
                in_stack[v] = 1
            }
        }
    }

    out.doc_match = doc_match
    out.rounds = max_round
    return(out)
}

real scalar verify_sc_pe_mata(struct ExplicitMarket scalar mkt, real colvector doc_match)
{
    real scalar n, m, unacc, d, h, r_d, r_h, cur_h, scan_lim, idx, h_target
    real scalar tot_e, u, sp, pos, v, start
    real colvector fill, row_deg, adj_off, adj_end, adj_targets, nbrs, color, stk_u, stk_pos
    real matrix adj

    n = mkt.n
    m = mkt.m
    if (n == 0 | m == 0) return(1)
    unacc = unacc_sentinel()

    fill = J(m, 1, 0)
    for (d = 1; d <= n; d++) {
        h = doc_match[d]
        if (h > 0) {
            if (h > m) return(0)
            fill[h] = fill[h] + 1
        }
    }
    if (any(fill :> mkt.quotas)) return(0)

    adj = J(m, m, 0)
    for (d = 1; d <= n; d++) {
        cur_h = doc_match[d]
        if (cur_h > 0) {
            r_d = mkt.doc_ranks[d, cur_h]
            r_h = mkt.hosp_ranks[cur_h, d]
            if (r_d == unacc | r_h == unacc) return(0)
            scan_lim = r_d - 1
        } else {
            scan_lim = mkt.doc_len[d]
        }
        for (idx = 1; idx <= scan_lim; idx++) {
            h_target = mkt.doc_flat[mkt.doc_off[d] + idx - 1]
            if (mkt.quotas[h_target] == 0) continue
            if (mkt.hosp_ranks[h_target, d] == unacc) continue
            if (fill[h_target] < mkt.quotas[h_target]) return(0)
            if (cur_h > 0 & cur_h != h_target) {
                adj[cur_h, h_target] = 1
            }
        }
    }

    row_deg = rowsum(adj)
    tot_e = sum(row_deg)
    if (tot_e == 0) return(1)

    adj_off = J(m, 1, 1)
    adj_end = J(m, 1, 0)
    adj_targets = J(tot_e, 1, 0)
    pos = 1
    for (u = 1; u <= m; u++) {
        adj_off[u] = pos
        if (row_deg[u] > 0) {
            nbrs = selectindex(adj[u, .])'
            adj_targets[pos::(pos + rows(nbrs) - 1)] = nbrs
            pos = pos + rows(nbrs)
        }
        adj_end[u] = pos - 1
    }

    color = J(m, 1, 0)
    stk_u = J(m, 1, 0)
    stk_pos = J(m, 1, 0)
    for (start = 1; start <= m; start++) {
        if (color[start] != 0) continue
        color[start] = 1
        sp = 1
        stk_u[1] = start
        stk_pos[1] = adj_off[start]
        while (sp > 0) {
            u = stk_u[sp]
            pos = stk_pos[sp]
            if (pos <= adj_end[u]) {
                stk_pos[sp] = pos + 1
                v = adj_targets[pos]
                if (color[v] == 1) return(0)
                if (color[v] == 0) {
                    color[v] = 1
                    sp++
                    stk_u[sp] = v
                    stk_pos[sp] = adj_off[v]
                }
            } else {
                color[u] = 2
                sp--
            }
        }
    }
    return(1)
}

struct KidneyOutcome scalar kidney_ttc_fixture_mata()
{
    struct KidneyOutcome scalar out
    real scalar n, rounds, i, u, s, pos, k, cnt, found_cyc
    real matrix prefs
    real colvector pref_len, active, ptr, assign, target, state, walk, cyc_g, cyc_t, ranks

    // Canonical 6-agent Shapley-Scarf fixture (1-indexed):
    // [1,2,0], [2,0,1], [0,1,2], [0,4,3], [3,1,4], [4,5]
    n = 6
    prefs = (2, 3, 1 \ 3, 1, 2 \ 1, 2, 3 \ 1, 5, 4 \ 4, 2, 5 \ 5, 6, 0)
    pref_len = (3 \ 3 \ 3 \ 3 \ 3 \ 2)

    active = J(n, 1, 1)
    ptr = J(n, 1, 1)
    assign = J(n, 1, 0)
    rounds = 0

    while (1) {
        target = J(n, 1, 0)
        cnt = 0
        for (i = 1; i <= n; i++) {
            if (!active[i]) continue
            while (ptr[i] <= pref_len[i]) {
                if (active[prefs[i, ptr[i]]]) break
                ptr[i] = ptr[i] + 1
            }
            if (ptr[i] <= pref_len[i]) {
                target[i] = prefs[i, ptr[i]]
                cnt++
            } else {
                active[i] = 0
            }
        }
        if (cnt == 0) break

        found_cyc = 0
        for (i = 1; i <= n; i++) {
            if (active[i] & target[i] > 0) {
                if (!active[target[i]]) {
                    found_cyc = 1
                    break
                }
            }
        }
        if (found_cyc) continue

        state = J(n, 1, 0)
        cyc_g = J(0, 1, 0)
        cyc_t = J(0, 1, 0)
        for (s = 1; s <= n; s++) {
            if (!active[s] | state[s] != 0) continue
            walk = J(0, 1, 0)
            u = s
            while (state[u] == 0) {
                state[u] = 1
                walk = walk \ u
                u = target[u]
            }
            if (state[u] == 1) {
                pos = 1
                while (walk[pos] != u) pos++
                for (k = pos; k <= rows(walk); k++) {
                    cyc_g = cyc_g \ walk[k]
                    cyc_t = cyc_t \ target[walk[k]]
                }
            }
            for (k = 1; k <= rows(walk); k++) {
                state[walk[k]] = 2
            }
        }
        if (rows(cyc_g) == 0) break
        rounds++
        for (k = 1; k <= rows(cyc_g); k++) {
            assign[cyc_g[k]] = cyc_t[k]
            active[cyc_g[k]] = 0
        }
    }

    ranks = J(0, 1, 0)
    for (i = 1; i <= n; i++) {
        if (assign[i] > 0) {
            for (k = 1; k <= pref_len[i]; k++) {
                if (prefs[i, k] == assign[i]) {
                    ranks = ranks \ k
                    break
                }
            }
        }
    }
    out.total_matched = rows(ranks)
    out.rounds = rounds
    out.mean_rank = (rows(ranks) > 0 ? quadsum(ranks) / rows(ranks) : .)
    return(out)
}

struct PipelineResult scalar run_market_pipeline_mata()
{
    struct PipelineResult scalar out
    struct ExplicitMarket scalar mkt
    struct DaOutcome scalar dpda, hpda
    struct VerifyOutcome scalar stab_d, stab_h, ttc_stab
    struct TtcOutcome scalar ttc
    real scalar t_parse, t_dpda, t_hpda, t_daver, t_ttc, t_pe, t_ttcver, ttc_pe, multi
    real rowvector r_d, r_h, r_t

    timer_clear(10); timer_on(10)
    mkt = build_market_from_stata()
    timer_off(10); t_parse = timer_value(10)[1] * 1000.0

    timer_clear(11); timer_on(11)
    dpda = dpda_mata(mkt)
    timer_off(11); t_dpda = timer_value(11)[1] * 1000.0

    timer_clear(12); timer_on(12)
    hpda = hpda_mata(mkt)
    timer_off(12); t_hpda = timer_value(12)[1] * 1000.0

    timer_clear(13); timer_on(13)
    r_d = matching_mean_ranks_mata(mkt, dpda.doc_match)
    r_h = matching_mean_ranks_mata(mkt, hpda.doc_match)
    stab_d = verify_stability_mata(mkt, dpda.doc_match)
    stab_h = verify_stability_mata(mkt, hpda.doc_match)
    timer_off(13); t_daver = timer_value(13)[1] * 1000.0

    timer_clear(14); timer_on(14)
    ttc = school_choice_ttc_mata(mkt)
    timer_off(14); t_ttc = timer_value(14)[1] * 1000.0

    timer_clear(15); timer_on(15)
    ttc_pe = verify_sc_pe_mata(mkt, ttc.doc_match)
    timer_off(15); t_pe = timer_value(15)[1] * 1000.0

    timer_clear(16); timer_on(16)
    r_t = matching_mean_ranks_mata(mkt, ttc.doc_match)
    ttc_stab = verify_stability_mata(mkt, ttc.doc_match)
    timer_off(16); t_ttcver = timer_value(16)[1] * 1000.0

    timer_clear(10); timer_clear(11); timer_clear(12); timer_clear(13)
    timer_clear(14); timer_clear(15); timer_clear(16)

    multi = sum(dpda.doc_match :!= hpda.doc_match)

    out.n = mkt.n
    out.m = mkt.m
    out.row_count = mkt.row_count
    out.total_capacity = sum(mkt.quotas)
    out.dpda_matched = r_d[1]
    out.dpda_d_rank = r_d[2]
    out.dpda_h_rank = r_d[3]
    out.dpda_proposals = dpda.proposals
    out.dpda_blocking = stab_d.blocking_pairs
    out.hpda_matched = r_h[1]
    out.hpda_d_rank = r_h[2]
    out.hpda_h_rank = r_h[3]
    out.hpda_proposals = hpda.proposals
    out.hpda_blocking = stab_h.blocking_pairs
    out.core_fraction = (mkt.n > 0 ? multi / mkt.n : 0.0)
    out.rural_ok = rural_hospitals_check_mata(mkt, dpda.doc_match, hpda.doc_match)
    out.ttc_d_rank = r_t[2]
    out.ttc_rounds = ttc.rounds
    out.ttc_pe = ttc_pe
    out.ttc_envy = ttc_stab.blocking_pairs
    out.stage_ms = (t_parse \ t_dpda \ t_hpda \ t_daver \ t_ttc \ t_pe \ t_ttcver)
    out.dpda_match = dpda.doc_match
    out.hpda_match = hpda.doc_match
    out.ttc_match = ttc.doc_match
    return(out)
}

void store_parity_globals_and_vars(struct PipelineResult scalar res, real scalar par_e2e_ms)
{
    real scalar n, d, h
    real colvector d_rank_v, h_rank_v, t_rank_v
    real colvector ids_s
    string colvector sides_s
    struct ExplicitMarket scalar mkt

    st_global("STATA_PAR_ROWS", json_int(res.row_count))
    st_global("STATA_PAR_N", json_int(res.n))
    st_global("STATA_PAR_M", json_int(res.m))
    st_global("STATA_PAR_CAP", json_int(res.total_capacity))
    st_global("STATA_PAR_DPDA_MATCHED", json_int(res.dpda_matched))
    st_global("STATA_PAR_DPDA_D_RANK", json_num(res.dpda_d_rank))
    st_global("STATA_PAR_DPDA_H_RANK", json_num(res.dpda_h_rank))
    st_global("STATA_PAR_DPDA_PROPS", json_int(res.dpda_proposals))
    st_global("STATA_PAR_DPDA_BLOCK", json_int(res.dpda_blocking))
    st_global("STATA_PAR_HPDA_MATCHED", json_int(res.hpda_matched))
    st_global("STATA_PAR_HPDA_D_RANK", json_num(res.hpda_d_rank))
    st_global("STATA_PAR_HPDA_H_RANK", json_num(res.hpda_h_rank))
    st_global("STATA_PAR_HPDA_PROPS", json_int(res.hpda_proposals))
    st_global("STATA_PAR_HPDA_BLOCK", json_int(res.hpda_blocking))
    st_global("STATA_PAR_CORE_FRAC", json_num(res.core_fraction))
    st_global("STATA_PAR_RURAL_OK", json_bool(res.rural_ok))
    st_global("STATA_PAR_TTC_D_RANK", json_num(res.ttc_d_rank))
    st_global("STATA_PAR_TTC_ROUNDS", json_int(res.ttc_rounds))
    st_global("STATA_PAR_TTC_PE", json_bool(res.ttc_pe))
    st_global("STATA_PAR_TTC_ENVY", json_int(res.ttc_envy))
    st_global("STATA_PAR_PARSE_MS", json_num(res.stage_ms[1]))
    st_global("STATA_PAR_DPDA_MS", json_num(res.stage_ms[2]))
    st_global("STATA_PAR_HPDA_MS", json_num(res.stage_ms[3]))
    st_global("STATA_PAR_DAVER_MS", json_num(res.stage_ms[4]))
    st_global("STATA_PAR_TTC_MS", json_num(res.stage_ms[5]))
    st_global("STATA_PAR_TTCPE_MS", json_num(res.stage_ms[6]))
    st_global("STATA_PAR_TTCVER_MS", json_num(res.stage_ms[7]))
    st_global("STATA_PAR_COMP_MS", json_num(sum(res.stage_ms)))
    st_global("STATA_PAR_MS", json_num(par_e2e_ms))

    // Store 1-indexed matched ranks on parity doctor rows for built-in Stata `summarize` check.
    mkt = build_market_from_stata()
    n = res.n
    sides_s = st_sdata(., "side")
    ids_s = st_data(., "agent_id")
    d_rank_v = J(rows(sides_s), 1, .)
    h_rank_v = J(rows(sides_s), 1, .)
    t_rank_v = J(rows(sides_s), 1, .)
    for (d = 1; d <= rows(sides_s); d++) {
        if (strlower(strtrim(sides_s[d])) == "doctor") {
            h = res.dpda_match[ids_s[d] + 1]
            if (h > 0) d_rank_v[d] = mkt.doc_ranks[ids_s[d] + 1, h]
            h = res.hpda_match[ids_s[d] + 1]
            if (h > 0) h_rank_v[d] = mkt.doc_ranks[ids_s[d] + 1, h]
            h = res.ttc_match[ids_s[d] + 1]
            if (h > 0) t_rank_v[d] = mkt.doc_ranks[ids_s[d] + 1, h]
        }
    }
    (void) st_addvar("double", "_dpda_rank")
    (void) st_addvar("double", "_hpda_rank")
    (void) st_addvar("double", "_ttc_rank")
    st_store(., "_dpda_rank", d_rank_v)
    st_store(., "_hpda_rank", h_rank_v)
    st_store(., "_ttc_rank", t_rank_v)
}

void store_scale_globals(struct PipelineResult scalar res)
{
    st_global("STATA_SCL_ROWS", json_int(res.row_count))
    st_global("STATA_SCL_N", json_int(res.n))
    st_global("STATA_SCL_M", json_int(res.m))
    st_global("STATA_SCL_CAP", json_int(res.total_capacity))
    st_global("STATA_SCL_DPDA_MATCHED", json_int(res.dpda_matched))
    st_global("STATA_SCL_DPDA_D_RANK", json_num(res.dpda_d_rank))
    st_global("STATA_SCL_DPDA_H_RANK", json_num(res.dpda_h_rank))
    st_global("STATA_SCL_DPDA_PROPS", json_int(res.dpda_proposals))
    st_global("STATA_SCL_DPDA_BLOCK", json_int(res.dpda_blocking))
    st_global("STATA_SCL_HPDA_MATCHED", json_int(res.hpda_matched))
    st_global("STATA_SCL_HPDA_D_RANK", json_num(res.hpda_d_rank))
    st_global("STATA_SCL_HPDA_H_RANK", json_num(res.hpda_h_rank))
    st_global("STATA_SCL_HPDA_PROPS", json_int(res.hpda_proposals))
    st_global("STATA_SCL_HPDA_BLOCK", json_int(res.hpda_blocking))
    st_global("STATA_SCL_CORE_FRAC", json_num(res.core_fraction))
    st_global("STATA_SCL_RURAL_OK", json_bool(res.rural_ok))
    st_global("STATA_SCL_TTC_D_RANK", json_num(res.ttc_d_rank))
    st_global("STATA_SCL_TTC_ROUNDS", json_int(res.ttc_rounds))
    st_global("STATA_SCL_TTC_PE", json_bool(res.ttc_pe))
    st_global("STATA_SCL_TTC_ENVY", json_int(res.ttc_envy))
}

real scalar median_row(real rowvector x)
{
    real colvector s
    real scalar n
    n = cols(x)
    s = sort(x', 1)
    if (mod(n, 2) == 1) {
        return(s[(n + 1) / 2])
    }
    return(0.5 * (s[n / 2] + s[n / 2 + 1]))
}

real scalar record_scale_step(
    real scalar r_idx,
    real scalar e2e_ms,
    real scalar import_ms,
    struct PipelineResult scalar sr,
    real rowvector scale_runs_ms,
    real rowvector scale_comp_ms,
    real rowvector scale_imp_ms,
    real matrix stage_mat,
    real scalar total_scale_ms
)
{
    string scalar note
    scale_runs_ms = (scale_runs_ms, e2e_ms)
    scale_comp_ms = (scale_comp_ms, sum(sr.stage_ms))
    scale_imp_ms = (scale_imp_ms, import_ms)
    stage_mat = (stage_mat, sr.stage_ms)
    total_scale_ms = total_scale_ms + e2e_ms
    if (r_idx == 1 & e2e_ms > 15000.0) {
        note = "Capped to 1 iteration because single scale.csv pass exceeded 15s (keeping total Stata runtime <60s)"
        st_global("STATA_SCALE_NOTE", note)
        return(1)
    }
    if (r_idx < 3 & (total_scale_ms + e2e_ms) > 55000.0) {
        note = sprintf("Capped at %g iterations to stay under 60s timeout", r_idx)
        st_global("STATA_SCALE_NOTE", note)
        return(1)
    }
    return(0)
}
end

* ---------------------------------------------------------------------------
* 1. Parity suite on benchmarks/data/parity.csv
* ---------------------------------------------------------------------------
timer on 1
timer clear 18
timer on 18
import delimited using "benchmarks/data/parity.csv", clear delimiters(",") varnames(1) stringcols(1 4)
timer off 18
mata: _par_res = run_market_pipeline_mata()
timer off 1

quietly timer list 1
mata: st_numscalar("_par_ms", st_numscalar("r(t1)") * 1000.0)
quietly timer list 18
mata: st_global("STATA_PAR_IMPORT_MS", json_num(st_numscalar("r(t18)") * 1000.0))
timer clear 18
mata: store_parity_globals_and_vars(_par_res, st_numscalar("_par_ms"))
mata: _par_dpda_vec = _par_res.dpda_match; _par_hpda_vec = _par_res.hpda_match; _par_ttc_vec = _par_res.ttc_match

* Built-in Stata `summarize` & `regress` cross-checks on parity matched-rank columns
quietly summarize _dpda_rank
mata: st_global("STATA_CHK_DPDA_N", json_int(st_numscalar("r(N)")))
mata: st_global("STATA_CHK_DPDA_MEAN", json_num(st_numscalar("r(mean)")))
quietly summarize _hpda_rank
mata: st_global("STATA_CHK_HPDA_MEAN", json_num(st_numscalar("r(mean)")))
quietly summarize _ttc_rank
mata: st_global("STATA_CHK_TTC_MEAN", json_num(st_numscalar("r(mean)")))
quietly regress _dpda_rank agent_id if side == "doctor"
mata: st_global("STATA_CHK_REG_N", json_int(st_numscalar("e(N)")))

* Canonical 6-agent Shapley-Scarf TTC parity fixture
mata: _kid_res = kidney_ttc_fixture_mata()
mata: st_global("STATA_KID_MATCHED", json_int(_kid_res.total_matched))
mata: st_global("STATA_KID_ROUNDS", json_int(_kid_res.rounds))
mata: st_global("STATA_KID_MEAN_RANK", json_num(_kid_res.mean_rank))

* ---------------------------------------------------------------------------
* 2. Scale benchmark on benchmarks/data/scale.csv (up to 3 runs, <60s cap)
* ---------------------------------------------------------------------------
mata:
scale_runs_ms = J(1, 0, .)
scale_comp_ms = J(1, 0, .)
scale_imp_ms = J(1, 0, .)
stage_mat = J(7, 0, .)
total_scale_ms = 0.0
st_global("STATA_SCALE_NOTE", "")
end

forvalues r = 1/3 {
    timer clear 2
    timer clear 18
    timer on 2
    timer on 18
    import delimited using "benchmarks/data/scale.csv", clear delimiters(",") varnames(1) stringcols(1 4)
    timer off 18
    mata: _scl_res = run_market_pipeline_mata()
    timer off 2
    quietly timer list 2
    mata: st_numscalar("_scl_ms", st_numscalar("r(t2)") * 1000.0)
    quietly timer list 18
    mata: st_numscalar("_scl_imp_ms", st_numscalar("r(t18)") * 1000.0)
    timer clear 18
    mata: st_numscalar("_stop_scale", record_scale_step(`r', st_numscalar("_scl_ms"), st_numscalar("_scl_imp_ms"), _scl_res, scale_runs_ms, scale_comp_ms, scale_imp_ms, stage_mat, total_scale_ms))
    if scalar(_stop_scale) == 1 {
        continue, break
    }
}

mata:
store_scale_globals(_scl_res)
st_global("STATA_SCALE_MS_MEDIAN", json_num(median_row(scale_runs_ms)))
st_global("STATA_SCALE_COMP_MEDIAN", json_num(median_row(scale_comp_ms)))
st_global("STATA_SCALE_IMP_MEDIAN", json_num(median_row(scale_imp_ms)))
st_global("STATA_SCALE_RUNS_JSON", json_vec(scale_runs_ms))
st_global("STATA_STG_PARSE", json_num(median_row(stage_mat[1, .])))
st_global("STATA_STG_DPDA", json_num(median_row(stage_mat[2, .])))
st_global("STATA_STG_HPDA", json_num(median_row(stage_mat[3, .])))
st_global("STATA_STG_DAVER", json_num(median_row(stage_mat[4, .])))
st_global("STATA_STG_TTC", json_num(median_row(stage_mat[5, .])))
st_global("STATA_STG_TTCPE", json_num(median_row(stage_mat[6, .])))
st_global("STATA_STG_TTCVER", json_num(median_row(stage_mat[7, .])))
end

* ---------------------------------------------------------------------------
* 3. Write clean valid JSON via Stata `file open` / `file write`
* ---------------------------------------------------------------------------
local stata_ver "`c(stata_version)'"
local scale_note `"$STATA_SCALE_NOTE"'
local par_n = $STATA_PAR_N

file open fh using "benchmarks/stata_results.json", write replace
file write fh "{" _n
file write fh `"  "engine": "StataNow 19.5 SE","' _n
file write fh `"  "stata_version": "`stata_ver'","' _n
file write fh `"  "parity_metrics": {"' _n
file write fh `"    "mode": "explicit_market","' _n
file write fh `"    "input_file": "benchmarks/data/parity.csv","' _n
file write fh `"    "source_rows": $STATA_PAR_ROWS,"' _n
file write fh `"    "num_doctors": $STATA_PAR_N,"' _n
file write fh `"    "num_hospitals": $STATA_PAR_M,"' _n
file write fh `"    "total_capacity": $STATA_PAR_CAP,"' _n
file write fh `"    "dpda_matched_doctors": $STATA_PAR_DPDA_MATCHED,"' _n
file write fh `"    "dpda_doctor_mean_rank": $STATA_PAR_DPDA_D_RANK,"' _n
file write fh `"    "dpda_hospital_mean_rank": $STATA_PAR_DPDA_H_RANK,"' _n
file write fh `"    "dpda_proposals": $STATA_PAR_DPDA_PROPS,"' _n
file write fh `"    "dpda_blocking_pairs": $STATA_PAR_DPDA_BLOCK,"' _n
file write fh `"    "hpda_matched_doctors": $STATA_PAR_HPDA_MATCHED,"' _n
file write fh `"    "hpda_doctor_mean_rank": $STATA_PAR_HPDA_D_RANK,"' _n
file write fh `"    "hpda_hospital_mean_rank": $STATA_PAR_HPDA_H_RANK,"' _n
file write fh `"    "hpda_proposals": $STATA_PAR_HPDA_PROPS,"' _n
file write fh `"    "hpda_blocking_pairs": $STATA_PAR_HPDA_BLOCK,"' _n
file write fh `"    "core_fraction": $STATA_PAR_CORE_FRAC,"' _n
file write fh `"    "rural_hospitals_invariant_holds": $STATA_PAR_RURAL_OK,"' _n
file write fh `"    "ttc_doctor_mean_rank": $STATA_PAR_TTC_D_RANK,"' _n
file write fh `"    "ttc_rounds": $STATA_PAR_TTC_ROUNDS,"' _n
file write fh `"    "ttc_pareto_efficient": $STATA_PAR_TTC_PE,"' _n
file write fh `"    "ttc_justified_envy_pairs": $STATA_PAR_TTC_ENVY,"' _n
file write fh `"    "elapsed_ms": $STATA_PAR_MS,"' _n

file write fh `"    "dpda_doctor_match": ["'
if `par_n' > 0 {
    forvalues cs = 1(50)`par_n' {
        local ce = min(`cs' + 49, `par_n')
        mata: st_global("STATA_VEC_CHUNK", format_match_chunk(_par_dpda_vec, `cs', `ce', `par_n'))
        file write fh `"$STATA_VEC_CHUNK"'
    }
}
file write fh "]," _n

file write fh `"    "hpda_doctor_match": ["'
if `par_n' > 0 {
    forvalues cs = 1(50)`par_n' {
        local ce = min(`cs' + 49, `par_n')
        mata: st_global("STATA_VEC_CHUNK", format_match_chunk(_par_hpda_vec, `cs', `ce', `par_n'))
        file write fh `"$STATA_VEC_CHUNK"'
    }
}
file write fh "]," _n

file write fh `"    "ttc_doctor_match": ["'
if `par_n' > 0 {
    forvalues cs = 1(50)`par_n' {
        local ce = min(`cs' + 49, `par_n')
        mata: st_global("STATA_VEC_CHUNK", format_match_chunk(_par_ttc_vec, `cs', `ce', `par_n'))
        file write fh `"$STATA_VEC_CHUNK"'
    }
}
file write fh "]" _n

file write fh "  }," _n
file write fh `"  "parity_ms": $STATA_PAR_MS,"' _n
file write fh `"  "parity_compute_ms": $STATA_PAR_COMP_MS,"' _n
file write fh `"  "parity_n": $STATA_PAR_N,"' _n
file write fh `"  "parity_p": $STATA_PAR_M,"' _n
file write fh `"  "parity_breakdown_ms": {"' _n
file write fh `"    "import_ms": $STATA_PAR_IMPORT_MS,"' _n
file write fh `"    "parse_ms": $STATA_PAR_PARSE_MS,"' _n
file write fh `"    "dpda_ms": $STATA_PAR_DPDA_MS,"' _n
file write fh `"    "hpda_ms": $STATA_PAR_HPDA_MS,"' _n
file write fh `"    "da_verify_ms": $STATA_PAR_DAVER_MS,"' _n
file write fh `"    "ttc_ms": $STATA_PAR_TTC_MS,"' _n
file write fh `"    "ttc_pe_ms": $STATA_PAR_TTCPE_MS,"' _n
file write fh `"    "ttc_verify_ms": $STATA_PAR_TTCVER_MS,"' _n
file write fh `"    "compute_ms": $STATA_PAR_COMP_MS,"' _n
file write fh `"    "total_ms": $STATA_PAR_MS"' _n
file write fh "  }," _n
file write fh `"  "scale_ms_median": $STATA_SCALE_MS_MEDIAN,"' _n
file write fh `"  "scale_runs_ms": $STATA_SCALE_RUNS_JSON,"' _n
file write fh `"  "scale_n": $STATA_SCL_N,"' _n
file write fh `"  "scale_p": $STATA_SCL_M,"' _n
file write fh `"  "scale_compute_ms_median": $STATA_SCALE_COMP_MEDIAN,"' _n
if `"`scale_note'"' != "" {
    file write fh `"  "scale_note": "`scale_note'","' _n
}
file write fh `"  "scale_stage_median_ms": {"' _n
file write fh `"    "import_ms": $STATA_SCALE_IMP_MEDIAN,"' _n
file write fh `"    "parse_ms": $STATA_STG_PARSE,"' _n
file write fh `"    "dpda_ms": $STATA_STG_DPDA,"' _n
file write fh `"    "hpda_ms": $STATA_STG_HPDA,"' _n
file write fh `"    "da_verify_ms": $STATA_STG_DAVER,"' _n
file write fh `"    "ttc_ms": $STATA_STG_TTC,"' _n
file write fh `"    "ttc_pe_ms": $STATA_STG_TTCPE,"' _n
file write fh `"    "ttc_verify_ms": $STATA_STG_TTCVER"' _n
file write fh "  }," _n
file write fh `"  "scale_key_estimates": {"' _n
file write fh `"    "mode": "explicit_market","' _n
file write fh `"    "input_file": "benchmarks/data/scale.csv","' _n
file write fh `"    "source_rows": $STATA_SCL_ROWS,"' _n
file write fh `"    "num_doctors": $STATA_SCL_N,"' _n
file write fh `"    "num_hospitals": $STATA_SCL_M,"' _n
file write fh `"    "total_capacity": $STATA_SCL_CAP,"' _n
file write fh `"    "dpda_matched_doctors": $STATA_SCL_DPDA_MATCHED,"' _n
file write fh `"    "dpda_doctor_mean_rank": $STATA_SCL_DPDA_D_RANK,"' _n
file write fh `"    "dpda_hospital_mean_rank": $STATA_SCL_DPDA_H_RANK,"' _n
file write fh `"    "dpda_proposals": $STATA_SCL_DPDA_PROPS,"' _n
file write fh `"    "dpda_blocking_pairs": $STATA_SCL_DPDA_BLOCK,"' _n
file write fh `"    "hpda_matched_doctors": $STATA_SCL_HPDA_MATCHED,"' _n
file write fh `"    "hpda_doctor_mean_rank": $STATA_SCL_HPDA_D_RANK,"' _n
file write fh `"    "hpda_hospital_mean_rank": $STATA_SCL_HPDA_H_RANK,"' _n
file write fh `"    "hpda_proposals": $STATA_SCL_HPDA_PROPS,"' _n
file write fh `"    "hpda_blocking_pairs": $STATA_SCL_HPDA_BLOCK,"' _n
file write fh `"    "core_fraction": $STATA_SCL_CORE_FRAC,"' _n
file write fh `"    "rural_hospitals_invariant_holds": $STATA_SCL_RURAL_OK,"' _n
file write fh `"    "ttc_doctor_mean_rank": $STATA_SCL_TTC_D_RANK,"' _n
file write fh `"    "ttc_rounds": $STATA_SCL_TTC_ROUNDS,"' _n
file write fh `"    "ttc_pareto_efficient": $STATA_SCL_TTC_PE,"' _n
file write fh `"    "ttc_justified_envy_pairs": $STATA_SCL_TTC_ENVY,"' _n
file write fh `"    "elapsed_ms": $STATA_SCALE_MS_MEDIAN"' _n
file write fh "  }," _n
file write fh `"  "kidney_ttc_fixture": {"' _n
file write fh `"    "total_matched": $STATA_KID_MATCHED,"' _n
file write fh `"    "rounds": $STATA_KID_ROUNDS,"' _n
file write fh `"    "mean_rank": $STATA_KID_MEAN_RANK"' _n
file write fh "  }," _n
file write fh `"  "stata_builtin_checks": {"' _n
file write fh `"    "parity_dpda_n": $STATA_CHK_DPDA_N,"' _n
file write fh `"    "parity_dpda_mean_rank": $STATA_CHK_DPDA_MEAN,"' _n
file write fh `"    "parity_hpda_mean_rank": $STATA_CHK_HPDA_MEAN,"' _n
file write fh `"    "parity_ttc_mean_rank": $STATA_CHK_TTC_MEAN,"' _n
file write fh `"    "parity_reg_doctor_obs": $STATA_CHK_REG_N"' _n
file write fh "  }" _n
file write fh "}" _n
file close fh

exit, clear

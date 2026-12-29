#!/usr/bin/env Rscript
# Independent R 4.6.2 reference oracle and benchmark for matchmed-rs.
#
# Implements from first principles (zero external installs; uses data.table::fread
# when available with utils::read.csv fallback, plus base R formatting for JSON):
#   - Gale & Shapley (1962) Doctor-Proposing Deferred Acceptance (DPDA)
#   - Gale & Shapley (1962) Hospital-Proposing Deferred Acceptance (HPDA)
#   - Exact O(N * M) capacity, IR, and blocking-pair stability verifier
#   - Abdulkadiroglu & Sonmez (2003, AER) O(N + M + sum|L|) multi-unit School-Choice TTC
#     with exact synchronous-clearing round tracking
#   - Exact student Pareto-efficiency seat-trade digraph acyclicity verifier
#   - Shapley & Scarf (1974) synchronous round-by-round TTC fixture check
#
# Usage (from repository root):
#   Rscript benchmarks/bench_r.R
#   Rscript benchmarks/bench_r.R --parity-csv benchmarks/data/parity.csv \
#     --scale-csv benchmarks/data/scale.csv --output benchmarks/r_results.json --runs 3

UNACCEPTABLE <- 2147483647L  # 0x7FFFFFFF sentinel matching Python/Rust spec

elapsed_ms_since <- function(t0) {
  as.numeric((proc.time()[["elapsed"]] - t0) * 1000.0)
}

parse_cli_args <- function(args) {
  opts <- list(
    parity_csv = "benchmarks/data/parity.csv",
    scale_csv = "benchmarks/data/scale.csv",
    output = "benchmarks/r_results.json",
    runs = 3L
  )
  i <- 1L
  n_args <- length(args)
  while (i <= n_args) {
    key <- args[[i]]
    if (key %in% c("--parity-csv", "--scale-csv", "--output", "--runs")) {
      if (i == n_args) {
        stop(sprintf("Missing value for argument %s", key))
      }
      val <- args[[i + 1L]]
      if (key == "--parity-csv") {
        opts$parity_csv <- val
      } else if (key == "--scale-csv") {
        opts$scale_csv <- val
      } else if (key == "--output") {
        opts$output <- val
      } else if (key == "--runs") {
        opts$runs <- as.integer(val)
        if (is.na(opts$runs) || opts$runs < 1L) {
          stop("--runs must be a positive integer")
        }
      }
      i <- i + 2L
    } else {
      stop(sprintf("Unknown argument: %s", key))
    }
  }
  opts
}

read_market_table <- function(path) {
  if (!file.exists(path)) {
    stop(sprintf("Input CSV not found: %s (run from repo root)", path))
  }
  col_cls <- c(
    side = "character",
    agent_id = "integer",
    quota = "integer",
    prefs = "character"
  )
  if (requireNamespace("data.table", quietly = TRUE)) {
    df <- data.table::fread(
      path,
      colClasses = col_cls,
      na.strings = c("NA", ""),
      showProgress = FALSE,
      data.table = FALSE
    )
  } else {
    df <- utils::read.csv(
      path,
      colClasses = col_cls,
      stringsAsFactors = FALSE,
      check.names = FALSE,
      na.strings = c("NA", "")
    )
  }
  df
}

build_csr_from_prefs <- function(count, agent_ids_1b, raw_prefs) {
  starts <- rep.int(1L, count)
  ends <- integer(count)
  lens <- integer(count)
  total_edges <- 0L
  edge_target <- integer(0)
  edge_owner <- integer(0)
  edge_rank <- integer(0)

  if (count > 0L && length(agent_ids_1b) > 0L) {
    cleaned <- trimws(raw_prefs)
    cleaned[is.na(cleaned)] <- ""

    # Preserve input rows ordered by 1-based agent id for contiguous CSR layout.
    ord <- order(agent_ids_1b)
    ids_ord <- agent_ids_1b[ord]
    prefs_ord <- cleaned[ord]

    split_list <- strsplit(prefs_ord, ";", fixed = TRUE)
    has_nonempty <- nzchar(prefs_ord)
    row_lens <- lengths(split_list)
    row_lens[!has_nonempty] <- 0L
    raw_tokens <- if (any(has_nonempty)) unlist(split_list[has_nonempty], use.names = FALSE) else character(0L)
    if (length(raw_tokens) > 0L && any(!nzchar(raw_tokens))) {
      split_list <- lapply(split_list, function(tok) tok[nzchar(tok)])
      row_lens <- lengths(split_list)
      raw_tokens <- if (any(row_lens > 0L)) unlist(split_list[row_lens > 0L], use.names = FALSE) else character(0L)
    }

    lens[ids_ord] <- row_lens
    total_edges <- as.integer(sum(lens))

    if (total_edges > 0L) {
      # Build dense 1..count CSR offsets.
      cs <- cumsum(lens)
      starts <- cs - lens + 1L
      ends <- cs

      edge_target <- as.integer(raw_tokens) + 1L
      edge_owner <- rep.int(seq_len(count), lens)
      edge_rank <- sequence(lens) - 1L
    } else {
      starts <- rep.int(1L, count)
      ends <- integer(count)
    }
  }

  list(
    starts = starts,
    ends = ends,
    lens = lens,
    total_edges = total_edges,
    edge_target = edge_target,
    edge_owner = edge_owner,
    edge_rank = edge_rank
  )
}

load_explicit_market_csv <- function(path) {
  df <- read_market_table(path)
  row_count <- nrow(df)
  if (row_count == 0L) {
    stop(sprintf("Empty CSV: %s", path))
  }

  sides <- tolower(trimws(df$side))
  agent_ids_0b <- as.integer(df$agent_id)
  quotas_raw <- as.integer(df$quota)
  quotas_raw[is.na(quotas_raw)] <- 1L
  raw_prefs <- df$prefs

  is_doc <- sides %in% c("doctor", "d", "applicant", "student")
  is_hosp <- sides %in% c("hospital", "h", "program", "school")
  if (any(!(is_doc | is_hosp))) {
    bad_idx <- which(!(is_doc | is_hosp))[1L]
    stop(sprintf("Unknown side '%s' at data row %d", sides[bad_idx], bad_idx))
  }

  doc_ids_1b <- agent_ids_0b[is_doc] + 1L
  hosp_ids_1b <- agent_ids_0b[is_hosp] + 1L
  n <- if (length(doc_ids_1b) > 0L) max(doc_ids_1b) else 0L
  m <- if (length(hosp_ids_1b) > 0L) max(hosp_ids_1b) else 0L

  if (as.double(n) * as.double(m) > 2e9) {
    stop("Market dimensions exceed R 32-bit dense rank matrix index limit")
  }

  doc_csr <- build_csr_from_prefs(n, doc_ids_1b, raw_prefs[is_doc])
  hosp_csr <- build_csr_from_prefs(m, hosp_ids_1b, raw_prefs[is_hosp])

  quotas <- integer(m)
  if (length(hosp_ids_1b) > 0L) {
    quotas[hosp_ids_1b] <- quotas_raw[is_hosp]
  }

  # Column-major flat rank arrays matching row-major Python/NumPy cache locality:
  #   doc_ranks:  (h, d) -> h + (d - 1L) * m   (contiguous over h for fixed d)
  #   hosp_ranks: (d, h) -> d + (h - 1L) * n   (contiguous over d for fixed h)
  nm <- n * m
  doc_ranks <- rep.int(UNACCEPTABLE, nm)
  if (doc_csr$total_edges > 0L && nm > 0L) {
    doc_ranks[doc_csr$edge_target + (doc_csr$edge_owner - 1L) * m] <- doc_csr$edge_rank
  }

  hosp_ranks <- rep.int(UNACCEPTABLE, nm)
  if (hosp_csr$total_edges > 0L && nm > 0L) {
    hosp_ranks[hosp_csr$edge_target + (hosp_csr$edge_owner - 1L) * n] <- hosp_csr$edge_rank
  }

  list(
    n = n,
    m = m,
    quotas = quotas,
    total_capacity = sum(quotas),
    doc_start = doc_csr$starts,
    doc_end = doc_csr$ends,
    doc_len = doc_csr$lens,
    doc_edges = doc_csr$edge_target,
    doc_edge_owner = doc_csr$edge_owner,
    doc_edge_rank = doc_csr$edge_rank,
    hosp_start = hosp_csr$starts,
    hosp_end = hosp_csr$ends,
    hosp_len = hosp_csr$lens,
    hosp_edges = hosp_csr$edge_target,
    doc_ranks = doc_ranks,
    hosp_ranks = hosp_ranks,
    row_count = row_count
  )
}

dpda_r <- function(mkt) {
  n <- mkt$n
  m <- mkt$m
  quotas <- mkt$quotas
  doc_start <- mkt$doc_start
  doc_end <- mkt$doc_end
  doc_edges <- mkt$doc_edges
  hosp_ranks <- mkt$hosp_ranks

  doc_match <- integer(n)
  cursor <- doc_start
  h_fill <- integer(m)
  h_worst_r <- integer(m)
  h_worst_pos <- integer(m)

  total_cap <- mkt$total_capacity
  h_base <- if (m > 0L) c(0L, cumsum(quotas)[-m]) else integer(0L)
  slot_doc <- integer(total_cap)
  slot_rank <- integer(total_cap)

  # Preallocated FIFO queue; upper bound on pushes is n + length(doc_edges).
  free_q <- integer(max(1L, n + length(doc_edges) + 1L))
  q_head <- 1L
  q_tail <- 0L
  for (d in seq_len(n)) {
    if (doc_start[d] <= doc_end[d]) {
      q_tail <- q_tail + 1L
      free_q[q_tail] <- d
    }
  }

  proposals <- 0L
  rejections <- 0L

  while (q_head <= q_tail) {
    d <- free_q[q_head]
    q_head <- q_head + 1L
    cur <- cursor[d]
    end_p <- doc_end[d]
    if (cur > end_p) {
      next
    }
    h <- doc_edges[cur]
    cursor[d] <- cur + 1L
    proposals <- proposals + 1L

    q_h <- quotas[h]
    r_h <- hosp_ranks[d + (h - 1L) * n]
    if (q_h == 0L || r_h == UNACCEPTABLE) {
      rejections <- rejections + 1L
      if (cur < end_p) {
        q_tail <- q_tail + 1L
        free_q[q_tail] <- d
      }
      next
    }

    fh <- h_fill[h]
    if (fh < q_h) {
      nf <- fh + 1L
      h_fill[h] <- nf
      pos <- h_base[h] + nf
      slot_doc[pos] <- d
      slot_rank[pos] <- r_h
      if (nf == 1L || r_h > h_worst_r[h]) {
        h_worst_r[h] <- r_h
        h_worst_pos[h] <- pos
      }
      doc_match[d] <- h
    } else if (r_h < h_worst_r[h]) {
      wpos <- h_worst_pos[h]
      worst_d <- slot_doc[wpos]
      slot_doc[wpos] <- d
      slot_rank[wpos] <- r_h
      doc_match[worst_d] <- 0L
      doc_match[d] <- h
      rejections <- rejections + 1L

      if (q_h == 1L) {
        h_worst_r[h] <- r_h
        h_worst_pos[h] <- wpos
      } else {
        s <- h_base[h] + 1L
        e <- h_base[h] + q_h
        rel <- which.max(slot_rank[s:e])
        new_wpos <- s + rel - 1L
        h_worst_pos[h] <- new_wpos
        h_worst_r[h] <- slot_rank[new_wpos]
      }

      if (cursor[worst_d] <= doc_end[worst_d]) {
        q_tail <- q_tail + 1L
        free_q[q_tail] <- worst_d
      }
    } else {
      rejections <- rejections + 1L
      if (cur < end_p) {
        q_tail <- q_tail + 1L
        free_q[q_tail] <- d
      }
    }
  }

  list(doc_match = doc_match, proposals = proposals, rejections = rejections)
}

hpda_r <- function(mkt) {
  n <- mkt$n
  m <- mkt$m
  quotas <- mkt$quotas
  doc_ranks <- mkt$doc_ranks
  hosp_start <- mkt$hosp_start
  hosp_end <- mkt$hosp_end
  hosp_edges <- mkt$hosp_edges

  doc_match <- integer(n)
  doc_cur_rank <- rep.int(UNACCEPTABLE, n)
  cursor <- hosp_start
  fill <- integer(m)
  in_queue <- logical(m)

  # Ring buffer holds at most m distinct active hospitals simultaneously.
  q_cap <- m + 1L
  active_q <- integer(q_cap)
  q_head <- 1L
  q_tail <- 0L
  q_count <- 0L
  for (h in seq_len(m)) {
    if (quotas[h] > 0L && hosp_start[h] <= hosp_end[h]) {
      q_tail <- q_tail + 1L
      active_q[q_tail] <- h
      in_queue[h] <- TRUE
      q_count <- q_count + 1L
    }
  }

  proposals <- 0L
  rejections <- 0L

  while (q_count > 0L) {
    h <- active_q[q_head]
    q_head <- q_head + 1L
    if (q_head > q_cap) q_head <- 1L
    q_count <- q_count - 1L
    in_queue[h] <- FALSE

    q_h <- quotas[h]
    cur <- cursor[h]
    end_p <- hosp_end[h]
    fh <- fill[h]

    while (fh < q_h && cur <= end_p) {
      d <- hosp_edges[cur]
      cur <- cur + 1L
      proposals <- proposals + 1L

      r_d <- doc_ranks[h + (d - 1L) * m]
      if (r_d == UNACCEPTABLE) {
        rejections <- rejections + 1L
        next
      }

      cur_h <- doc_match[d]
      if (cur_h == 0L) {
        doc_match[d] <- h
        doc_cur_rank[d] <- r_d
        fh <- fh + 1L
      } else if (r_d < doc_cur_rank[d]) {
        doc_match[d] <- h
        doc_cur_rank[d] <- r_d
        fh <- fh + 1L
        fill[cur_h] <- fill[cur_h] - 1L
        rejections <- rejections + 1L
        if (cursor[cur_h] <= hosp_end[cur_h] && !in_queue[cur_h]) {
          in_queue[cur_h] <- TRUE
          q_tail <- q_tail + 1L
          if (q_tail > q_cap) q_tail <- 1L
          active_q[q_tail] <- cur_h
          q_count <- q_count + 1L
        }
      } else {
        rejections <- rejections + 1L
      }
    }
    cursor[h] <- cur
    fill[h] <- fh
  }

  list(doc_match = doc_match, proposals = proposals, rejections = rejections)
}

matching_mean_ranks <- function(mkt, doc_match) {
  n <- mkt$n
  m <- mkt$m
  matched_docs <- which(doc_match > 0L)
  count <- length(matched_docs)
  if (count == 0L) {
    return(list(matched = 0L, d_mean = NaN, h_mean = NaN))
  }
  matched_hosps <- doc_match[matched_docs]
  d_r <- as.double(mkt$doc_ranks[matched_hosps + (matched_docs - 1L) * m]) + 1.0
  h_r <- as.double(mkt$hosp_ranks[matched_docs + (matched_hosps - 1L) * n]) + 1.0
  list(matched = count, d_mean = mean(d_r), h_mean = mean(h_r))
}

verify_stability_r <- function(mkt, doc_match) {
  n <- mkt$n
  m <- mkt$m
  quotas <- mkt$quotas
  doc_ranks <- mkt$doc_ranks
  hosp_ranks <- mkt$hosp_ranks

  matched_docs <- which(doc_match > 0L)
  n_matched <- length(matched_docs)
  matched_hosps <- doc_match[matched_docs]

  fill <- if (m > 0L) tabulate(matched_hosps, nbins = m) else integer(0L)
  cap_violations <- as.integer(sum(fill > quotas))

  worst_rank <- integer(m)
  ir_violations <- 0L
  scan_limit <- mkt$doc_len

  if (n_matched > 0L) {
    dr_cur <- doc_ranks[matched_hosps + (matched_docs - 1L) * m]
    hr_cur <- hosp_ranks[matched_docs + (matched_hosps - 1L) * n]
    ir_violations <- as.integer(sum(dr_cur == UNACCEPTABLE) + sum(hr_cur == UNACCEPTABLE))

    ok_dr <- dr_cur != UNACCEPTABLE
    if (any(ok_dr)) {
      scan_limit[matched_docs[ok_dr]] <- dr_cur[ok_dr]
    }

    ord <- order(matched_hosps, hr_cur)
    mh_ord <- matched_hosps[ord]
    is_last <- c(mh_ord[-1L] != mh_ord[-n_matched], TRUE)
    worst_rank[mh_ord[is_last]] <- hr_cur[ord[is_last]]
  }

  blocking_count <- 0L
  if (length(mkt$doc_edges) > 0L) {
    ed <- mkt$doc_edge_owner
    eh <- mkt$doc_edges
    er <- mkt$doc_edge_rank
    cand <- er < scan_limit[ed]
    if (any(cand)) {
      cd <- ed[cand]
      ch <- eh[cand]
      cq <- quotas[ch]
      rh <- hosp_ranks[cd + (ch - 1L) * n]
      blocking_count <- as.integer(sum(
        cq > 0L & rh != UNACCEPTABLE & (fill[ch] < cq | rh < worst_rank[ch])
      ))
    }
  }

  is_ir <- (cap_violations == 0L && ir_violations == 0L)
  list(
    is_individually_rational = is_ir,
    is_stable = is_ir && blocking_count == 0L,
    capacity_violations = cap_violations,
    ir_violations = ir_violations,
    blocking_pairs = blocking_count
  )
}

school_choice_ttc_r <- function(mkt) {
  n <- mkt$n
  m <- mkt$m
  doc_start <- mkt$doc_start
  doc_end <- mkt$doc_end
  doc_edges <- mkt$doc_edges
  hosp_start <- mkt$hosp_start
  hosp_end <- mkt$hosp_end
  hosp_edges <- mkt$hosp_edges
  hosp_ranks <- mkt$hosp_ranks

  rem_q <- mkt$quotas
  active_d <- (doc_start <= doc_end)
  active_h <- (rem_q > 0L & hosp_start <= hosp_end)
  ptr_d <- doc_start
  ptr_h <- hosp_start
  doc_match <- integer(n)

  total_nodes <- n + m
  min_ready <- integer(total_nodes)
  exit_round <- integer(total_nodes)
  in_stack <- logical(total_nodes)
  pos_in_stack <- integer(total_nodes)
  stack <- integer(max(1L, total_nodes))
  sp <- 0L
  max_round <- 0L

  for (start_d in seq_len(n)) {
    if (!active_d[start_d]) {
      next
    }
    sp <- 1L
    stack[1L] <- start_d
    pos_in_stack[start_d] <- 1L
    in_stack[start_d] <- TRUE

    while (sp > 0L) {
      u <- stack[sp]
      if (u <= n) {
        p <- ptr_d[u]
        end_p <- doc_end[u]
        v <- 0L
        mr <- min_ready[u]
        while (p <= end_p) {
          h <- doc_edges[p]
          if (hosp_ranks[u + (h - 1L) * n] == UNACCEPTABLE) {
            p <- p + 1L
            next
          }
          if (active_h[h]) {
            v <- n + h
            break
          }
          er <- exit_round[n + h]
          if (er > mr) mr <- er
          p <- p + 1L
        }
        ptr_d[u] <- p
        min_ready[u] <- mr
        if (v == 0L) {
          active_d[u] <- FALSE
          exit_round[u] <- mr
          in_stack[u] <- FALSE
          sp <- sp - 1L
          next
        }
      } else {
        h <- u - n
        p <- ptr_h[h]
        end_p <- hosp_end[h]
        v <- 0L
        mr <- min_ready[u]
        while (p <= end_p) {
          d <- hosp_edges[p]
          if (active_d[d]) {
            v <- d
            break
          }
          er <- exit_round[d]
          if (er > mr) mr <- er
          p <- p + 1L
        }
        ptr_h[h] <- p
        min_ready[u] <- mr
        if (v == 0L) {
          active_h[h] <- FALSE
          exit_round[u] <- mr
          in_stack[u] <- FALSE
          sp <- sp - 1L
          next
        }
      }

      if (in_stack[v]) {
        cycle_start <- pos_in_stack[v]
        rlen <- sp - cycle_start + 1L
        rnd <- 1L
        for (k in cycle_start:sp) {
          node <- stack[k]
          r <- min_ready[node] + 1L
          if (r > rnd) rnd <- r
          in_stack[node] <- FALSE
        }
        if (rnd > max_round) max_round <- rnd

        start_off <- if (stack[cycle_start] > n) 1L else 0L
        idx <- 0L
        while (idx < rlen) {
          d_node <- stack[cycle_start + ((start_off + idx) %% rlen)]
          h_node <- stack[cycle_start + ((start_off + idx + 1L) %% rlen)]
          h <- h_node - n
          doc_match[d_node] <- h
          active_d[d_node] <- FALSE
          exit_round[d_node] <- rnd
          rem_q[h] <- rem_q[h] - 1L
          if (rem_q[h] == 0L) {
            active_h[h] <- FALSE
            exit_round[h_node] <- rnd
          }
          idx <- idx + 2L
        }
        sp <- cycle_start - 1L
      } else {
        sp <- sp + 1L
        stack[sp] <- v
        pos_in_stack[v] <- sp
        in_stack[v] <- TRUE
      }
    }
  }

  list(doc_match = doc_match, rounds = max_round)
}

verify_sc_pareto_efficiency_r <- function(mkt, doc_match) {
  n <- mkt$n
  m <- mkt$m
  quotas <- mkt$quotas
  doc_ranks <- mkt$doc_ranks
  hosp_ranks <- mkt$hosp_ranks

  matched_docs <- which(doc_match > 0L)
  matched_hosps <- doc_match[matched_docs]
  fill <- if (m > 0L) tabulate(matched_hosps, nbins = m) else integer(0L)
  if (any(fill > quotas)) {
    return(FALSE)
  }

  scan_limit <- mkt$doc_len
  if (length(matched_docs) > 0L) {
    dr_cur <- doc_ranks[matched_hosps + (matched_docs - 1L) * m]
    hr_cur <- hosp_ranks[matched_docs + (matched_hosps - 1L) * n]
    if (any(dr_cur == UNACCEPTABLE | hr_cur == UNACCEPTABLE)) {
      return(FALSE)
    }
    scan_limit[matched_docs] <- dr_cur
  }

  if (length(mkt$doc_edges) == 0L || m == 0L) {
    return(TRUE)
  }

  ed <- mkt$doc_edge_owner
  eh <- mkt$doc_edges
  er <- mkt$doc_edge_rank
  cand <- er < scan_limit[ed]
  if (!any(cand)) {
    return(TRUE)
  }

  cd <- ed[cand]
  ch <- eh[cand]
  cq <- quotas[ch]
  rh <- hosp_ranks[cd + (ch - 1L) * n]
  acc <- (cq > 0L & rh != UNACCEPTABLE)
  if (!any(acc)) {
    return(TRUE)
  }

  cd <- cd[acc]
  ch <- ch[acc]
  if (any(fill[ch] < quotas[ch])) {
    return(FALSE)
  }

  cur_h <- doc_match[cd]
  keep <- (cur_h > 0L & cur_h != ch)
  if (!any(keep)) {
    return(TRUE)
  }

  u_all <- cur_h[keep]
  v_all <- ch[keep]
  if (as.double(m) * as.double(m) <= 2e9) {
    keys <- u_all + (v_all - 1L) * m
    uniq <- !duplicated(keys)
  } else {
    keys <- as.double(u_all) + as.double(v_all - 1L) * as.double(m)
    uniq <- !duplicated(keys)
  }
  u_uniq <- u_all[uniq]
  v_uniq <- v_all[uniq]

  # Build CSR adjacency list over hospitals 1..m.
  ord <- order(u_uniq)
  u_ord <- u_uniq[ord]
  v_ord <- v_uniq[ord]
  deg <- tabulate(u_ord, nbins = m)
  cs <- cumsum(deg)
  adj_start <- cs - deg + 1L
  adj_end <- cs

  # Iterative 3-color DFS (0 = unvisited, 1 = visiting, 2 = done).
  color <- integer(m)
  dfs_node <- integer(m)
  dfs_pos <- integer(m)
  for (start in seq_len(m)) {
    if (color[start] != 0L || deg[start] == 0L) {
      next
    }
    sp <- 1L
    color[start] <- 1L
    dfs_node[1L] <- start
    dfs_pos[1L] <- adj_start[start]
    while (sp > 0L) {
      u <- dfs_node[sp]
      pos <- dfs_pos[sp]
      end_u <- adj_end[u]
      if (pos <= end_u) {
        dfs_pos[sp] <- pos + 1L
        v <- v_ord[pos]
        cv <- color[v]
        if (cv == 1L) {
          return(FALSE)
        }
        if (cv == 0L && deg[v] > 0L) {
          color[v] <- 1L
          sp <- sp + 1L
          dfs_node[sp] <- v
          dfs_pos[sp] <- adj_start[v]
        }
      } else {
        color[u] <- 2L
        sp <- sp - 1L
      }
    }
  }

  TRUE
}

shapley_scarf_ttc_r <- function(prefs_1b, allow_self = TRUE) {
  n <- length(prefs_1b)
  eff_prefs <- vector("list", n)
  for (i in seq_len(n)) {
    p <- as.integer(prefs_1b[[i]])
    if (allow_self && !(i %in% p)) {
      p <- c(p, i)
    }
    eff_prefs[[i]] <- p
  }

  active <- rep.int(TRUE, n)
  ptr <- rep.int(1L, n)
  assignment <- integer(n)
  rounds <- 0L

  repeat {
    target <- integer(n)
    alive <- integer(0L)
    for (i in seq_len(n)) {
      if (!active[i]) next
      ep <- eff_prefs[[i]]
      lp <- length(ep)
      while (ptr[i] <= lp && !active[ep[ptr[i]]]) {
        ptr[i] <- ptr[i] + 1L
      }
      if (ptr[i] <= lp) {
        target[i] <- ep[ptr[i]]
        alive <- c(alive, i)
      } else {
        active[i] <- FALSE
      }
    }
    if (length(alive) == 0L) break
    if (any(!active[target[alive]])) next

    state <- integer(n)
    cyc_g <- integer(0L)
    cyc_t <- integer(0L)
    for (s in alive) {
      if (state[s] != 0L) next
      walk <- integer(0L)
      u <- s
      while (state[u] == 0L) {
        state[u] <- 1L
        walk <- c(walk, u)
        u <- target[u]
      }
      if (state[u] == 1L) {
        pos <- match(u, walk)
        cyc <- walk[pos:length(walk)]
        cyc_g <- c(cyc_g, cyc)
        cyc_t <- c(cyc_t, target[cyc])
      }
      state[walk] <- 2L
    }
    if (length(cyc_g) == 0L) break
    rounds <- rounds + 1L
    assignment[cyc_g] <- cyc_t
    active[cyc_g] <- FALSE
  }

  matched <- which(assignment > 0L)
  ranks <- double(length(matched))
  for (k in seq_along(matched)) {
    i <- matched[k]
    j <- assignment[i]
    idx <- match(j, prefs_1b[[i]])
    rank0 <- if (!is.na(idx)) idx - 1L else length(prefs_1b[[i]])
    ranks[k] <- as.double(rank0) + 1.0
  }

  list(
    assignment = assignment,
    total_matched = length(matched),
    rounds = rounds,
    mean_rank = if (length(ranks) > 0L) mean(ranks) else NaN
  )
}

run_market_pipeline <- function(csv_path, include_vectors = FALSE) {
  t0 <- proc.time()[["elapsed"]]
  mkt <- load_explicit_market_csv(csv_path)
  t_parse <- proc.time()[["elapsed"]]

  dpda_res <- dpda_r(mkt)
  t_dpda <- proc.time()[["elapsed"]]

  hpda_res <- hpda_r(mkt)
  t_hpda <- proc.time()[["elapsed"]]

  dpda_ranks <- matching_mean_ranks(mkt, dpda_res$doc_match)
  hpda_ranks <- matching_mean_ranks(mkt, hpda_res$doc_match)
  stab_d <- verify_stability_r(mkt, dpda_res$doc_match)
  stab_h <- verify_stability_r(mkt, hpda_res$doc_match)
  t_verify <- proc.time()[["elapsed"]]

  ttc_res <- school_choice_ttc_r(mkt)
  t_ttc <- proc.time()[["elapsed"]]

  ttc_ranks <- matching_mean_ranks(mkt, ttc_res$doc_match)
  ttc_pe <- verify_sc_pareto_efficiency_r(mkt, ttc_res$doc_match)
  t_ttc_pe <- proc.time()[["elapsed"]]

  ttc_stab <- verify_stability_r(mkt, ttc_res$doc_match)
  t_end <- proc.time()[["elapsed"]]

  multi_stable <- as.integer(sum(dpda_res$doc_match != hpda_res$doc_match))
  core_fraction <- if (mkt$n > 0L) as.double(multi_stable) / as.double(mkt$n) else 0.0

  # Rural Hospitals Theorem check.
  rural_ok <- identical(dpda_res$doc_match == 0L, hpda_res$doc_match == 0L)
  if (rural_ok && mkt$m > 0L) {
    dm <- dpda_res$doc_match
    hm <- hpda_res$doc_match
    d_fill <- tabulate(dm[dm > 0L], nbins = mkt$m)
    h_fill <- tabulate(hm[hm > 0L], nbins = mkt$m)
    if (!identical(d_fill, h_fill)) {
      rural_ok <- FALSE
    } else {
      under <- which(d_fill < mkt$quotas)
      if (length(under) > 0L) {
        in_under_d <- (dm %in% under)
        in_under_h <- (hm %in% under)
        if (!identical(in_under_d, in_under_h) || !identical(dm[in_under_d], hm[in_under_h])) {
          rural_ok <- FALSE
        }
      }
    }
  }

  breakdown <- list(
    parse_ms = as.numeric((t_parse - t0) * 1000.0),
    dpda_ms = as.numeric((t_dpda - t_parse) * 1000.0),
    hpda_ms = as.numeric((t_hpda - t_dpda) * 1000.0),
    da_verify_ms = as.numeric((t_verify - t_hpda) * 1000.0),
    ttc_ms = as.numeric((t_ttc - t_verify) * 1000.0),
    ttc_pe_ms = as.numeric((t_ttc_pe - t_ttc) * 1000.0),
    ttc_verify_ms = as.numeric((t_end - t_ttc_pe) * 1000.0),
    total_ms = as.numeric((t_end - t0) * 1000.0)
  )

  metrics <- list(
    mode = "explicit_market",
    input_file = csv_path,
    source_rows = as.integer(mkt$row_count),
    num_doctors = as.integer(mkt$n),
    num_hospitals = as.integer(mkt$m),
    total_capacity = as.integer(mkt$total_capacity),
    dpda_matched_doctors = as.integer(dpda_ranks$matched),
    dpda_doctor_mean_rank = dpda_ranks$d_mean,
    dpda_hospital_mean_rank = dpda_ranks$h_mean,
    dpda_proposals = as.integer(dpda_res$proposals),
    dpda_blocking_pairs = as.integer(stab_d$blocking_pairs),
    hpda_matched_doctors = as.integer(hpda_ranks$matched),
    hpda_doctor_mean_rank = hpda_ranks$d_mean,
    hpda_hospital_mean_rank = hpda_ranks$h_mean,
    hpda_proposals = as.integer(hpda_res$proposals),
    hpda_blocking_pairs = as.integer(stab_h$blocking_pairs),
    core_fraction = core_fraction,
    rural_hospitals_invariant_holds = isTRUE(rural_ok),
    ttc_doctor_mean_rank = ttc_ranks$d_mean,
    ttc_rounds = as.integer(ttc_res$rounds),
    ttc_pareto_efficient = isTRUE(ttc_pe),
    ttc_justified_envy_pairs = as.integer(ttc_stab$blocking_pairs),
    elapsed_ms = breakdown$total_ms
  )

  if (include_vectors && mkt$n <= 1000L) {
    metrics$dpda_doctor_match <- dpda_res$doc_match
    metrics$hpda_doctor_match <- hpda_res$doc_match
    metrics$ttc_doctor_match <- ttc_res$doc_match
  }

  list(metrics = metrics, breakdown = breakdown)
}

# --- Base R JSON serializer (zero external dependencies) ---

json_escape_string <- function(s) {
  s <- as.character(s)
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_num <- function(x) {
  if (is.null(x) || length(x) == 0L || is.na(x) || !is.finite(x)) {
    return("null")
  }
  sprintf("%.17g", as.double(x))
}

json_int <- function(x) {
  if (is.null(x) || length(x) == 0L || is.na(x)) {
    return("null")
  }
  sprintf("%d", as.integer(x))
}

json_bool <- function(x) {
  if (isTRUE(x)) "true" else "false"
}

json_match_vec_0b <- function(v) {
  if (length(v) == 0L) {
    return("[]")
  }
  toks <- ifelse(is.na(v) | v <= 0L, "null", sprintf("%d", as.integer(v) - 1L))
  paste0("[", paste(toks, collapse = ", "), "]")
}

json_num_vec <- function(v) {
  if (length(v) == 0L) {
    return("[]")
  }
  toks <- vapply(v, json_num, character(1L))
  paste0("[", paste(toks, collapse = ", "), "]")
}

format_metrics_json <- function(m, include_vectors = FALSE, indent = "    ") {
  lines <- c(
    sprintf("%s\"mode\": %s", indent, json_escape_string(m$mode)),
    sprintf("%s\"input_file\": %s", indent, json_escape_string(m$input_file)),
    sprintf("%s\"source_rows\": %s", indent, json_int(m$source_rows)),
    sprintf("%s\"num_doctors\": %s", indent, json_int(m$num_doctors)),
    sprintf("%s\"num_hospitals\": %s", indent, json_int(m$num_hospitals)),
    sprintf("%s\"total_capacity\": %s", indent, json_int(m$total_capacity)),
    sprintf("%s\"dpda_matched_doctors\": %s", indent, json_int(m$dpda_matched_doctors)),
    sprintf("%s\"dpda_doctor_mean_rank\": %s", indent, json_num(m$dpda_doctor_mean_rank)),
    sprintf("%s\"dpda_hospital_mean_rank\": %s", indent, json_num(m$dpda_hospital_mean_rank)),
    sprintf("%s\"dpda_proposals\": %s", indent, json_int(m$dpda_proposals)),
    sprintf("%s\"dpda_blocking_pairs\": %s", indent, json_int(m$dpda_blocking_pairs)),
    sprintf("%s\"hpda_matched_doctors\": %s", indent, json_int(m$hpda_matched_doctors)),
    sprintf("%s\"hpda_doctor_mean_rank\": %s", indent, json_num(m$hpda_doctor_mean_rank)),
    sprintf("%s\"hpda_hospital_mean_rank\": %s", indent, json_num(m$hpda_hospital_mean_rank)),
    sprintf("%s\"hpda_proposals\": %s", indent, json_int(m$hpda_proposals)),
    sprintf("%s\"hpda_blocking_pairs\": %s", indent, json_int(m$hpda_blocking_pairs)),
    sprintf("%s\"core_fraction\": %s", indent, json_num(m$core_fraction)),
    sprintf("%s\"rural_hospitals_invariant_holds\": %s", indent, json_bool(m$rural_hospitals_invariant_holds)),
    sprintf("%s\"ttc_doctor_mean_rank\": %s", indent, json_num(m$ttc_doctor_mean_rank)),
    sprintf("%s\"ttc_rounds\": %s", indent, json_int(m$ttc_rounds)),
    sprintf("%s\"ttc_pareto_efficient\": %s", indent, json_bool(m$ttc_pareto_efficient)),
    sprintf("%s\"ttc_justified_envy_pairs\": %s", indent, json_int(m$ttc_justified_envy_pairs)),
    sprintf("%s\"elapsed_ms\": %s", indent, json_num(m$elapsed_ms))
  )
  if (include_vectors && !is.null(m$dpda_doctor_match)) {
    lines <- c(
      lines,
      sprintf("%s\"dpda_doctor_match\": %s", indent, json_match_vec_0b(m$dpda_doctor_match)),
      sprintf("%s\"hpda_doctor_match\": %s", indent, json_match_vec_0b(m$hpda_doctor_match)),
      sprintf("%s\"ttc_doctor_match\": %s", indent, json_match_vec_0b(m$ttc_doctor_match))
    )
  }
  paste0("{\n", paste(lines, collapse = ",\n"), "\n", substr(indent, 1L, max(0L, nchar(indent) - 2L)), "}")
}

format_breakdown_json <- function(b, indent = "    ") {
  lines <- c(
    sprintf("%s\"parse_ms\": %s", indent, json_num(b$parse_ms)),
    sprintf("%s\"dpda_ms\": %s", indent, json_num(b$dpda_ms)),
    sprintf("%s\"hpda_ms\": %s", indent, json_num(b$hpda_ms)),
    sprintf("%s\"da_verify_ms\": %s", indent, json_num(b$da_verify_ms)),
    sprintf("%s\"ttc_ms\": %s", indent, json_num(b$ttc_ms)),
    sprintf("%s\"ttc_pe_ms\": %s", indent, json_num(b$ttc_pe_ms)),
    sprintf("%s\"ttc_verify_ms\": %s", indent, json_num(b$ttc_verify_ms)),
    sprintf("%s\"total_ms\": %s", indent, json_num(b$total_ms))
  )
  paste0("{\n", paste(lines, collapse = ",\n"), "\n", substr(indent, 1L, max(0L, nchar(indent) - 2L)), "}")
}

main <- function() {
  opts <- parse_cli_args(commandArgs(trailingOnly = TRUE))

  # 1. Parity run on parity.csv.
  parity_res <- run_market_pipeline(opts$parity_csv, include_vectors = TRUE)
  pm <- parity_res$metrics
  if (pm$dpda_blocking_pairs != 0L || pm$hpda_blocking_pairs != 0L) {
    stop(sprintf(
      "Stability violation on parity.csv: dpda=%d, hpda=%d",
      pm$dpda_blocking_pairs, pm$hpda_blocking_pairs
    ))
  }
  if (!isTRUE(pm$rural_hospitals_invariant_holds)) {
    stop("Rural Hospitals Theorem invariant failed on parity.csv")
  }
  if (!isTRUE(pm$ttc_pareto_efficient)) {
    stop("School-Choice TTC Pareto efficiency check failed on parity.csv")
  }

  # 2. Canonical 6-agent Shapley-Scarf kidney TTC fixture (1-based agent IDs).
  kidney_prefs_1b <- list(
    c(2L, 3L, 1L),
    c(3L, 1L, 2L),
    c(1L, 2L, 3L),
    c(1L, 5L, 4L),
    c(4L, 2L, 5L),
    c(5L, 6L)
  )
  kidney_res <- shapley_scarf_ttc_r(kidney_prefs_1b, allow_self = TRUE)

  # 3. Timed scale runs (3 runs, or 1 if >15s per run, capped under ~55s total).
  scale_runs_ms <- numeric(0L)
  last_scale <- NULL
  t_scale_start <- proc.time()[["elapsed"]]
  for (r in seq_len(opts$runs)) {
    if (r > 1L) {
      est_next_ms <- scale_runs_ms[length(scale_runs_ms)]
      if (est_next_ms > 15000.0 || elapsed_ms_since(t_scale_start) + est_next_ms > 55000.0) {
        break
      }
    }
    res <- run_market_pipeline(opts$scale_csv, include_vectors = FALSE)
    scale_runs_ms <- c(scale_runs_ms, res$breakdown$total_ms)
    last_scale <- res
    if (r == 1L && res$breakdown$total_ms > 15000.0) {
      break
    }
  }
  scale_ms_median <- as.numeric(stats::median(scale_runs_ms))

  out_dir <- dirname(opts$output)
  if (!dir.exists(out_dir)) {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  }

  json_lines <- c(
    "{",
    sprintf("  \"engine\": %s,", json_escape_string("R")),
    sprintf("  \"r_version\": %s,", json_escape_string(R.version.string)),
    sprintf("  \"parity_metrics\": %s,", format_metrics_json(pm, include_vectors = TRUE, indent = "    ")),
    sprintf("  \"parity_ms\": %s,", json_num(parity_res$breakdown$total_ms)),
    sprintf("  \"parity_breakdown_ms\": %s,", format_breakdown_json(parity_res$breakdown, indent = "    ")),
    sprintf("  \"scale_ms_median\": %s,", json_num(scale_ms_median)),
    sprintf("  \"scale_runs_ms\": %s,", json_num_vec(scale_runs_ms)),
    sprintf("  \"scale_n\": %s,", json_int(last_scale$metrics$num_doctors)),
    sprintf("  \"scale_metrics\": %s,", format_metrics_json(last_scale$metrics, include_vectors = FALSE, indent = "    ")),
    sprintf("  \"scale_last_breakdown_ms\": %s,", format_breakdown_json(last_scale$breakdown, indent = "    ")),
    "  \"kidney_ttc_fixture\": {",
    sprintf("    \"total_matched\": %s,", json_int(kidney_res$total_matched)),
    sprintf("    \"rounds\": %s,", json_int(kidney_res$rounds)),
    sprintf("    \"mean_rank\": %s", json_num(kidney_res$mean_rank)),
    "  }",
    "}"
  )
  writeLines(paste(json_lines, collapse = "\n"), con = opts$output, useBytes = TRUE)

  cat(sprintf(
    "Wrote %s | R=%s | parity=%.2f ms | scale_median=%.2f ms (%d run(s), n=%d)\n",
    opts$output,
    R.version.string,
    parity_res$breakdown$total_ms,
    scale_ms_median,
    length(scale_runs_ms),
    last_scale$metrics$num_doctors
  ))
}

main()

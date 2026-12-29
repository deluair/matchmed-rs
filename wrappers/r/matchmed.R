# Zero-extra-crate R wrapper for the pure-Rust `matchmed-cli` binary.
#
# Marshals explicit preference-list markets or empirical hospital-capacity
# tables to temporary CSV via `data.table::fwrite` (with a base `utils::write.csv`
# fallback), calls the compiled `matchmed-cli` executable, parses the JSON
# output (using `jsonlite::fromJSON` if installed, or the built-in pure-base-R
# RFC 8259 parser), and returns a tidy R list / data.frame object.
#
# Quick usage:
#   source("wrappers/r/matchmed.R")
#   res <- matchmed_estimate(
#     doctor_prefs    = list(c(0L, 1L, 2L), c(1L, 2L, 0L), c(2L, 0L, 1L)),
#     hospital_prefs  = list(c(1L, 2L, 0L), c(2L, 0L, 1L), c(0L, 1L, 2L)),
#     hospital_quotas = c(1L, 1L, 1L)
#   )
#   print(res)
#   res$summary
#   res$assignments

# -----------------------------------------------------------------------------
# Binary discovery
# -----------------------------------------------------------------------------

.matchmed_script_dir <- local({
  dir_found <- ""
  # Check `source()` frame metadata (`ofile`) first.
  for (k in rev(seq_len(sys.nframe()))) {
    ofile <- sys.frame(k)$ofile
    if (!is.null(ofile) && nzchar(ofile)) {
      dir_found <- dirname(normalizePath(ofile, mustWork = FALSE))
      break
    }
  }
  # Fallback to `Rscript --file=...` command-line argument.
  if (!nzchar(dir_found)) {
    cargs <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("^--file=", cargs, value = TRUE)
    if (length(file_arg) > 0L) {
      spath <- sub("^--file=", "", file_arg[1L])
      dir_found <- dirname(normalizePath(spath, mustWork = FALSE))
    }
  }
  dir_found
})

matchmed_find_binary <- function(bin = NULL) {
  is_win <- identical(.Platform$OS.type, "windows")
  exe <- if (is_win) "matchmed-cli.exe" else "matchmed-cli"

  if (!is.null(bin)) {
    cand <- path.expand(as.character(bin)[1L])
    if (file.exists(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
    stop(sprintf("Specified matchmed-cli binary not found: %s", cand), call. = FALSE)
  }

  candidates <- character(0L)
  for (env_var in c("MATCHMED_CLI", "MATCHMED_BIN")) {
    val <- Sys.getenv(env_var, unset = "")
    if (nzchar(val)) {
      candidates <- c(candidates, path.expand(val))
    }
  }

  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    ctd <- path.expand(cargo_target)
    candidates <- c(
      candidates,
      file.path(ctd, "release", exe),
      file.path(ctd, "debug", exe)
    )
  }

  # Check repo-relative path from this wrapper script (`wrappers/r/matchmed.R`) first.
  if (nzchar(.matchmed_script_dir)) {
    repo_root <- normalizePath(file.path(.matchmed_script_dir, "..", ".."), mustWork = FALSE)
    candidates <- c(
      candidates,
      file.path(repo_root, "target", "release", exe),
      file.path(repo_root, "target", "debug", exe)
    )
  }

  # Check common working-directory and repo-relative locations.
  rel_roots <- c(".", "..", file.path("..", ".."))
  for (root in rel_roots) {
    candidates <- c(
      candidates,
      file.path(root, "target", "release", exe),
      file.path(root, "target", "debug", exe)
    )
  }

  for (cand in candidates) {
    if (file.exists(cand) && !dir.exists(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }

  which_hit <- Sys.which(exe)
  if (!nzchar(which_hit)) {
    which_hit <- Sys.which("matchmed-cli")
  }
  if (nzchar(which_hit)) {
    return(unname(which_hit))
  }

  stop(
    paste0(
      "Could not locate compiled `matchmed-cli` binary. ",
      "Build it with `cargo build --release` in matchmed-rs, ",
      "or pass `bin = '/path/to/matchmed-cli'` / set `MATCHMED_CLI`."
    ),
    call. = FALSE
  )
}

# -----------------------------------------------------------------------------
# CSV marshaling (`data.table::fwrite` primary path)
# -----------------------------------------------------------------------------

matchmed_write_csv <- function(df, path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(df, file = path, quote = "auto", na = "")
  } else {
    utils::write.csv(df, file = path, row.names = FALSE, na = "")
  }
  invisible(path)
}

#' Build a canonical `side,agent_id,quota,prefs` data.frame for `matchmed-cli`.
#'
#' @param doctor_prefs List of integer vectors (hospital IDs per doctor).
#' @param hospital_prefs List of integer vectors (doctor IDs per hospital).
#' @param hospital_quotas Integer vector of hospital seat quotas.
#' @param one_based Logical; if TRUE, subtracts 1 from preference IDs to convert
#'   R's 1-based indexing to `matchmed-cli`'s 0-based IDs (default FALSE).
matchmed_market_df <- function(doctor_prefs,
                               hospital_prefs,
                               hospital_quotas,
                               one_based = FALSE) {
  if (!is.list(doctor_prefs)) {
    stop("`doctor_prefs` must be a list of integer vectors.", call. = FALSE)
  }
  if (!is.list(hospital_prefs)) {
    stop("`hospital_prefs` must be a list of integer vectors.", call. = FALSE)
  }
  quotas <- as.integer(hospital_quotas)
  if (length(hospital_prefs) != length(quotas)) {
    stop(
      sprintf(
        "length(hospital_prefs)=%d does not match length(hospital_quotas)=%d",
        length(hospital_prefs),
        length(quotas)
      ),
      call. = FALSE
    )
  }
  if (any(is.na(quotas) | quotas < 0L)) {
    stop("`hospital_quotas` must contain non-negative integers.", call. = FALSE)
  }

  fmt_prefs <- function(pref_list, label) {
    vapply(seq_along(pref_list), function(idx) {
      vec <- pref_list[[idx]]
      if (is.null(vec) || length(vec) == 0L) {
        return("")
      }
      ids <- as.integer(vec)
      if (any(is.na(ids))) {
        stop(sprintf("%s[[%d]] contains NA values.", label, idx), call. = FALSE)
      }
      if (isTRUE(one_based)) {
        if (any(ids < 1L)) {
          stop(
            sprintf("%s[[%d]] contains ID < 1 with one_based = TRUE.", label, idx),
            call. = FALSE
          )
        }
        ids <- ids - 1L
      } else if (any(ids < 0L)) {
        stop(sprintf("%s[[%d]] contains negative IDs.", label, idx), call. = FALSE)
      }
      paste(ids, collapse = ";")
    }, character(1L))
  }

  n_doc <- length(doctor_prefs)
  n_hosp <- length(hospital_prefs)
  doc_str <- fmt_prefs(doctor_prefs, "doctor_prefs")
  hosp_str <- fmt_prefs(hospital_prefs, "hospital_prefs")

  data.frame(
    side = c(rep.int("doctor", n_doc), rep.int("hospital", n_hosp)),
    agent_id = c(seq_len(n_doc) - 1L, seq_len(n_hosp) - 1L),
    quota = c(rep.int(0L, n_doc), quotas),
    prefs = c(doc_str, hosp_str),
    stringsAsFactors = FALSE
  )
}

# -----------------------------------------------------------------------------
# Zero-dependency JSON parser (`jsonlite::fromJSON` fast path + base R fallback)
# -----------------------------------------------------------------------------

.matchmed_parse_json_base <- function(text) {
  chars <- strsplit(text, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  st <- new.env(parent = emptyenv())
  st$i <- 1L

  skip_ws <- function() {
    while (st$i <= n && chars[st$i] %in% c(" ", "\t", "\n", "\r")) {
      st$i <- st$i + 1L
    }
  }

  parse_string <- function() {
    st$i <- st$i + 1L  # consume opening '"'
    out <- character(0L)
    start <- st$i
    while (st$i <= n) {
      ch <- chars[st$i]
      if (ch == "\"") {
        if (st$i > start) {
          out <- c(out, paste0(chars[start:(st$i - 1L)], collapse = ""))
        }
        st$i <- st$i + 1L
        return(paste0(out, collapse = ""))
      }
      if (ch == "\\") {
        if (st$i > start) {
          out <- c(out, paste0(chars[start:(st$i - 1L)], collapse = ""))
        }
        st$i <- st$i + 1L
        if (st$i > n) stop("Unterminated JSON string escape", call. = FALSE)
        esc <- chars[st$i]
        if (esc == "\"") {
          out <- c(out, "\"")
        } else if (esc == "\\") {
          out <- c(out, "\\")
        } else if (esc == "/") {
          out <- c(out, "/")
        } else if (esc == "n") {
          out <- c(out, "\n")
        } else if (esc == "r") {
          out <- c(out, "\r")
        } else if (esc == "t") {
          out <- c(out, "\t")
        } else if (esc == "b") {
          out <- c(out, "\b")
        } else if (esc == "f") {
          out <- c(out, "\f")
        } else if (esc == "u") {
          if (st$i + 4L > n) stop("Truncated \\u escape in JSON", call. = FALSE)
          hex <- paste0(chars[(st$i + 1L):(st$i + 4L)], collapse = "")
          out <- c(out, intToUtf8(strtoi(hex, base = 16L)))
          st$i <- st$i + 4L
        } else {
          out <- c(out, esc)
        }
        st$i <- st$i + 1L
        start <- st$i
      } else {
        st$i <- st$i + 1L
      }
    }
    stop("Unterminated JSON string", call. = FALSE)
  }

  parse_number <- function() {
    start <- st$i
    while (st$i <= n && grepl("^[0-9eE.+\\-]$", chars[st$i])) {
      st$i <- st$i + 1L
    }
    raw_num <- paste0(chars[start:(st$i - 1L)], collapse = "")
    val <- as.numeric(raw_num)
    if (is.na(val)) {
      stop(sprintf("Invalid JSON number: %s", raw_num), call. = FALSE)
    }
    if (!grepl("[.eE]", raw_num) && abs(val) <= 2147483647) {
      return(as.integer(val))
    }
    val
  }

  parse_array <- function() {
    st$i <- st$i + 1L  # consume '['
    skip_ws()
    if (st$i <= n && chars[st$i] == "]") {
      st$i <- st$i + 1L
      return(list())
    }
    items <- list()
    k <- 0L
    repeat {
      skip_ws()
      k <- k + 1L
      items[k] <- list(parse_value())
      skip_ws()
      if (st$i <= n && chars[st$i] == ",") {
        st$i <- st$i + 1L
      } else if (st$i <= n && chars[st$i] == "]") {
        st$i <- st$i + 1L
        break
      } else {
        stop(sprintf("Expected ',' or ']' in JSON array at pos %d", st$i), call. = FALSE)
      }
    }
    # Simplify homogeneous scalar/null arrays to atomic R vectors.
    is_scalar_or_null <- vapply(
      items,
      function(x) is.null(x) || (is.atomic(x) && length(x) == 1L),
      logical(1L)
    )
    if (all(is_scalar_or_null)) {
      non_null <- Filter(Negate(is.null), items)
      if (length(non_null) == 0L) {
        return(rep.int(NA, length(items)))
      }
      if (all(vapply(non_null, is.integer, logical(1L)))) {
        return(vapply(items, function(x) if (is.null(x)) NA_integer_ else x, integer(1L)))
      }
      if (all(vapply(non_null, is.numeric, logical(1L)))) {
        return(vapply(items, function(x) if (is.null(x)) NA_real_ else as.numeric(x), numeric(1L)))
      }
      if (all(vapply(non_null, is.logical, logical(1L)))) {
        return(vapply(items, function(x) if (is.null(x)) NA else x, logical(1L)))
      }
      if (all(vapply(non_null, is.character, logical(1L)))) {
        return(vapply(items, function(x) if (is.null(x)) NA_character_ else x, character(1L)))
      }
    }
    items
  }

  parse_object <- function() {
    st$i <- st$i + 1L  # consume '{'
    skip_ws()
    if (st$i <= n && chars[st$i] == "}") {
      st$i <- st$i + 1L
      return(list())
    }
    keys <- character(0L)
    vals <- list()
    k <- 0L
    repeat {
      skip_ws()
      if (st$i > n || chars[st$i] != "\"") {
        stop(sprintf("Expected JSON object key at pos %d", st$i), call. = FALSE)
      }
      key <- parse_string()
      skip_ws()
      if (st$i > n || chars[st$i] != ":") {
        stop(sprintf("Expected ':' after JSON key '%s'", key), call. = FALSE)
      }
      st$i <- st$i + 1L
      skip_ws()
      k <- k + 1L
      keys[k] <- key
      vals[k] <- list(parse_value())
      skip_ws()
      if (st$i <= n && chars[st$i] == ",") {
        st$i <- st$i + 1L
      } else if (st$i <= n && chars[st$i] == "}") {
        st$i <- st$i + 1L
        break
      } else {
        stop(sprintf("Expected ',' or '}' in JSON object at pos %d", st$i), call. = FALSE)
      }
    }
    names(vals) <- keys
    vals
  }

  parse_value <- function() {
    skip_ws()
    if (st$i > n) stop("Unexpected end of JSON input", call. = FALSE)
    ch <- chars[st$i]
    if (ch == "{") return(parse_object())
    if (ch == "[") return(parse_array())
    if (ch == "\"") return(parse_string())
    if (ch == "t") {
      if (paste0(chars[st$i:min(n, st$i + 3L)], collapse = "") != "true") {
        stop("Invalid JSON literal starting with 't'", call. = FALSE)
      }
      st$i <- st$i + 4L
      return(TRUE)
    }
    if (ch == "f") {
      if (paste0(chars[st$i:min(n, st$i + 4L)], collapse = "") != "false") {
        stop("Invalid JSON literal starting with 'f'", call. = FALSE)
      }
      st$i <- st$i + 5L
      return(FALSE)
    }
    if (ch == "n") {
      if (paste0(chars[st$i:min(n, st$i + 3L)], collapse = "") != "null") {
        stop("Invalid JSON literal starting with 'n'", call. = FALSE)
      }
      st$i <- st$i + 4L
      return(NULL)
    }
    parse_number()
  }

  parse_value()
}

matchmed_parse_json <- function(text) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(text, simplifyVector = TRUE))
  }
  .matchmed_parse_json_base(text)
}

# -----------------------------------------------------------------------------
# CLI invocation helpers
# -----------------------------------------------------------------------------

.matchmed_run_cli <- function(args, bin = NULL, use_output_file = TRUE) {
  cli_bin <- matchmed_find_binary(bin)

  if (isTRUE(use_output_file)) {
    out_json <- tempfile(pattern = "matchmed_out_", fileext = ".json")
    on.exit(unlink(out_json, force = TRUE), add = TRUE)
    full_args <- c(args, "--output", shQuote(out_json), "--quiet")
    output <- suppressWarnings(system2(cli_bin, args = full_args, stdout = TRUE, stderr = TRUE))
    status <- attr(output, "status")
    if (!is.null(status) && status != 0L) {
      stop(
        sprintf(
          "matchmed-cli failed (exit %d): %s",
          status,
          paste(output, collapse = "\n")
        ),
        call. = FALSE
      )
    }
    if (!file.exists(out_json)) {
      stop("matchmed-cli did not create expected JSON output file.", call. = FALSE)
    }
    json_text <- paste(readLines(out_json, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
    return(matchmed_parse_json(json_text))
  }

  output <- suppressWarnings(system2(cli_bin, args = args, stdout = TRUE, stderr = TRUE))
  status <- attr(output, "status")
  if (!is.null(status) && status != 0L) {
    stop(
      sprintf(
        "matchmed-cli failed (exit %d): %s",
        status,
        paste(output, collapse = "\n")
      ),
      call. = FALSE
    )
  }
  matchmed_parse_json(paste(output, collapse = "\n"))
}

.matchmed_as_match_vec <- function(x, one_based = FALSE) {
  if (is.null(x)) {
    return(NULL)
  }
  if (is.list(x)) {
    vec <- vapply(
      x,
      function(el) if (is.null(el) || is.na(el)) NA_integer_ else as.integer(el),
      integer(1L)
    )
  } else {
    vec <- as.integer(x)
  }
  if (isTRUE(one_based)) {
    matched <- !is.na(vec)
    vec[matched] <- vec[matched] + 1L
  }
  vec
}

.matchmed_scalar_df <- function(raw) {
  keep <- vapply(
    raw,
    function(x) is.atomic(x) && length(x) == 1L,
    logical(1L)
  )
  scalars <- raw[keep]
  if (length(scalars) == 0L) {
    return(data.frame())
  }
  as.data.frame(scalars, stringsAsFactors = FALSE, check.names = FALSE)
}

.matchmed_assignments_df <- function(raw, one_based = FALSE) {
  dpda <- .matchmed_as_match_vec(raw$dpda_doctor_match, one_based = one_based)
  hpda <- .matchmed_as_match_vec(raw$hpda_doctor_match, one_based = one_based)
  ttc <- .matchmed_as_match_vec(raw$ttc_doctor_match, one_based = one_based)
  if (is.null(dpda) || is.null(hpda) || is.null(ttc)) {
    return(NULL)
  }
  n_doc <- length(dpda)
  doc_id <- if (isTRUE(one_based)) seq_len(n_doc) else seq_len(n_doc) - 1L
  in_core <- (is.na(dpda) != is.na(hpda)) | (!is.na(dpda) & !is.na(hpda) & dpda != hpda)

  df <- data.frame(
    doctor_id = doc_id,
    dpda_hospital = dpda,
    hpda_hospital = hpda,
    ttc_hospital = ttc,
    in_core_multiplicity = in_core,
    stringsAsFactors = FALSE
  )
  couples <- .matchmed_as_match_vec(raw$couples_doctor_match, one_based = one_based)
  if (!is.null(couples) && length(couples) == n_doc) {
    df$couples_hospital <- couples
  }
  df
}

# -----------------------------------------------------------------------------
# Public PhD-facing API
# -----------------------------------------------------------------------------

#' Return build metadata and supported algorithms from `matchmed-cli info`.
matchmed_info <- function(bin = NULL) {
  .matchmed_run_cli("info", bin = bin, use_output_file = FALSE)
}

#' Estimate two-sided matching mechanisms via the pure-Rust `matchmed-cli` engine.
#'
#' Accepts either:
#' - `data`: a `data.frame` / `data.table` (explicit `side,agent_id,quota,prefs`
#'   or empirical hospital quotas) written via `data.table::fwrite`,
#' - `doctor_prefs`, `hospital_prefs`, `hospital_quotas`: R lists and integer vector,
#' - `csv_path`: path to an existing CSV file on disk.
#'
#' Returns a tidy S3 object of class `"matchmed_result"` containing:
#' - `$summary`: 1-row tidy `data.frame` of all scalar market-design metrics,
#' - `$assignments`: per-doctor tidy `data.frame` (`doctor_id`, `dpda_hospital`,
#'   `hpda_hospital`, `ttc_hospital`, `in_core_multiplicity`),
#' - `$metrics`: named list of scalar estimates,
#' - `$raw`: complete parsed JSON response from `matchmed-cli`.
matchmed_estimate <- function(data = NULL,
                              doctor_prefs = NULL,
                              hospital_prefs = NULL,
                              hospital_quotas = NULL,
                              csv_path = NULL,
                              one_based = FALSE,
                              threads = 0L,
                              doctors = NULL,
                              hospitals = NULL,
                              couples = NULL,
                              mc_markets = NULL,
                              seed = NULL,
                              include_assignments = TRUE,
                              bin = NULL) {
  tmp_csv <- NULL
  on.exit({
    if (!is.null(tmp_csv) && file.exists(tmp_csv)) {
      unlink(tmp_csv, force = TRUE)
    }
  }, add = TRUE)

  if (!is.null(csv_path)) {
    in_csv <- path.expand(as.character(csv_path)[1L])
    if (!file.exists(in_csv)) {
      stop(sprintf("Input CSV not found: %s", in_csv), call. = FALSE)
    }
  } else {
    if (is.null(data)) {
      if (is.null(doctor_prefs) || is.null(hospital_prefs) || is.null(hospital_quotas)) {
        stop(
          "Provide one of: `csv_path`, `data`, or (`doctor_prefs`, `hospital_prefs`, `hospital_quotas`).",
          call. = FALSE
        )
      }
      data <- matchmed_market_df(
        doctor_prefs = doctor_prefs,
        hospital_prefs = hospital_prefs,
        hospital_quotas = hospital_quotas,
        one_based = one_based
      )
    }
    tmp_csv <- tempfile(pattern = "matchmed_in_", fileext = ".csv")
    matchmed_write_csv(data, tmp_csv)
    in_csv <- tmp_csv
  }

  args <- c("estimate", "--input", shQuote(in_csv))
  if (!is.null(threads) && as.integer(threads) > 0L) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }
  if (!is.null(doctors)) {
    args <- c(args, "--doctors", as.character(as.integer(doctors)))
  }
  if (!is.null(hospitals)) {
    args <- c(args, "--hospitals", as.character(as.integer(hospitals)))
  }
  if (!is.null(couples)) {
    args <- c(args, "--couples", as.character(as.integer(couples)))
  }
  if (!is.null(mc_markets)) {
    args <- c(args, "--mc-markets", as.character(as.integer(mc_markets)))
  }
  if (!is.null(seed)) {
    args <- c(args, "--seed", format(seed, scientific = FALSE, trim = TRUE))
  }
  if (isTRUE(include_assignments)) {
    args <- c(args, "--assignments")
  }

  raw <- .matchmed_run_cli(args, bin = bin, use_output_file = TRUE)
  summary_df <- .matchmed_scalar_df(raw)
  assign_df <- .matchmed_assignments_df(raw, one_based = one_based)
  scalar_mask <- vapply(raw, function(x) is.atomic(x) && length(x) == 1L, logical(1L))

  structure(
    list(
      mode = if (!is.null(raw$mode)) as.character(raw$mode) else "unknown",
      summary = summary_df,
      assignments = assign_df,
      metrics = raw[scalar_mask],
      raw = raw
    ),
    class = "matchmed_result"
  )
}

#' Run the full `matchmed-cli parity` verification suite (DA, Rothblum LP,
#' couples, kidney TTC, and thickness OLS/HC3/CR1 meta-regression).
matchmed_parity <- function(data = NULL,
                            doctor_prefs = NULL,
                            hospital_prefs = NULL,
                            hospital_quotas = NULL,
                            csv_path = NULL,
                            one_based = FALSE,
                            threads = 0L,
                            doctors = NULL,
                            hospitals = NULL,
                            couples = NULL,
                            bin = NULL) {
  tmp_csv <- NULL
  on.exit({
    if (!is.null(tmp_csv) && file.exists(tmp_csv)) {
      unlink(tmp_csv, force = TRUE)
    }
  }, add = TRUE)

  if (!is.null(csv_path)) {
    in_csv <- path.expand(as.character(csv_path)[1L])
  } else {
    if (is.null(data)) {
      data <- matchmed_market_df(doctor_prefs, hospital_prefs, hospital_quotas, one_based = one_based)
    }
    tmp_csv <- tempfile(pattern = "matchmed_par_", fileext = ".csv")
    matchmed_write_csv(data, tmp_csv)
    in_csv <- tmp_csv
  }

  args <- c("parity", "--input", shQuote(in_csv))
  if (!is.null(threads) && as.integer(threads) > 0L) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }
  if (!is.null(doctors)) args <- c(args, "--doctors", as.character(as.integer(doctors)))
  if (!is.null(hospitals)) args <- c(args, "--hospitals", as.character(as.integer(hospitals)))
  if (!is.null(couples)) args <- c(args, "--couples", as.character(as.integer(couples)))

  raw <- .matchmed_run_cli(args, bin = bin, use_output_file = TRUE)
  thickness_ols <- data.frame(
    term = seq_along(raw$thickness_core_ols_coefficients) - 1L,
    core_coef = as.numeric(raw$thickness_core_ols_coefficients),
    core_hc3_se = as.numeric(raw$thickness_core_ols_hc3_se),
    core_cr1_se = as.numeric(raw$thickness_core_cr1_se),
    rank_coef = as.numeric(raw$thickness_rank_ols_coefficients),
    rank_hc3_se = as.numeric(raw$thickness_rank_ols_hc3_se),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      mode = "parity",
      summary = .matchmed_scalar_df(raw),
      assignments = .matchmed_assignments_df(raw, one_based = one_based),
      thickness_ols = thickness_ols,
      raw = raw
    ),
    class = "matchmed_result"
  )
}

#' Run parallel Monte Carlo thickness & strategic-truncation simulation.
matchmed_simulate <- function(mc_markets = 200L,
                              threads = 0L,
                              seed = NULL,
                              bin = NULL) {
  args <- c("simulate", "--mc-markets", as.character(as.integer(mc_markets)))
  if (!is.null(threads) && as.integer(threads) > 0L) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }
  if (!is.null(seed)) {
    args <- c(args, "--seed", format(seed, scientific = FALSE, trim = TRUE))
  }

  raw <- .matchmed_run_cli(args, bin = bin, use_output_file = TRUE)
  metric_keys <- c(
    "dpda_doctor_rank",
    "hpda_doctor_rank",
    "dpda_hospital_rank",
    "hpda_hospital_rank",
    "core_fraction",
    "doctor_unmatched_rate",
    "hospital_fill_rate"
  )
  rows <- lapply(metric_keys, function(k) {
    b <- raw[[k]]
    data.frame(
      metric = k,
      mean = as.numeric(b$mean),
      std_dev = as.numeric(b$std_dev),
      std_error = as.numeric(b$std_error),
      ci95_low = as.numeric(b$ci95_low),
      ci95_high = as.numeric(b$ci95_high),
      p50 = as.numeric(b$p50),
      p95 = as.numeric(b$p95),
      n = as.integer(b$n),
      stringsAsFactors = FALSE
    )
  })
  metrics_df <- do.call(rbind, rows)
  rownames(metrics_df) <- NULL

  structure(
    list(
      mode = "simulate",
      summary = data.frame(
        num_markets = as.integer(raw$num_markets),
        threads_used = as.integer(raw$threads_used),
        imbalance_ratio = as.numeric(raw$imbalance_ratio),
        wall_clock_ms = as.numeric(raw$wall_clock_ms),
        stringsAsFactors = FALSE
      ),
      metrics = metrics_df,
      raw = raw
    ),
    class = "matchmed_result"
  )
}

print.matchmed_result <- function(x, ...) {
  cat(sprintf("<matchmed_result: %s>\n", x$mode))
  s <- x$summary
  if (is.data.frame(s) && nrow(s) > 0L) {
    if ("num_doctors" %in% names(s)) {
      cat(sprintf(
        "  Market: N=%d doctors, M=%d hospitals, Q=%d slots\n",
        s$num_doctors[1L],
        s$num_hospitals[1L],
        if ("total_capacity" %in% names(s)) s$total_capacity[1L] else s$total_slots[1L]
      ))
    }
    if ("dpda_doctor_mean_rank" %in% names(s)) {
      cat(sprintf(
        "  DPDA: mean_doc_rank=%.4f | mean_hosp_rank=%.4f | blocking_pairs=%d\n",
        s$dpda_doctor_mean_rank[1L],
        s$dpda_hospital_mean_rank[1L],
        s$dpda_blocking_pairs[1L]
      ))
      cat(sprintf(
        "  HPDA: mean_doc_rank=%.4f | mean_hosp_rank=%.4f | blocking_pairs=%d\n",
        s$hpda_doctor_mean_rank[1L],
        s$hpda_hospital_mean_rank[1L],
        s$hpda_blocking_pairs[1L]
      ))
      cat(sprintf(
        "  Core fraction=%.4f | Rural Hospitals=%s | TTC rank=%.4f (PE=%s, envy=%d)\n",
        s$core_fraction[1L],
        s$rural_hospitals_invariant_holds[1L],
        s$ttc_doctor_mean_rank[1L],
        s$ttc_pareto_efficient[1L],
        s$ttc_justified_envy_pairs[1L]
      ))
    } else if ("num_markets" %in% names(s)) {
      cat(sprintf(
        "  Monte Carlo: B=%d markets on %d threads (%.2f ms)\n",
        s$num_markets[1L],
        s$threads_used[1L],
        s$wall_clock_ms[1L]
      ))
    }
  }
  if (!is.null(x$assignments)) {
    cat(sprintf("  Assignments: %d rows (access via $assignments)\n", nrow(x$assignments)))
  }
  invisible(x)
}

# Runnable self-check when invoked directly via `Rscript wrappers/r/matchmed.R`.
if (sys.nframe() == 0L) {
  res <- matchmed_estimate(
    doctor_prefs = list(c(0L, 1L, 2L), c(1L, 2L, 0L), c(2L, 0L, 1L)),
    hospital_prefs = list(c(1L, 2L, 0L), c(2L, 0L, 1L), c(0L, 1L, 2L)),
    hospital_quotas = c(1L, 1L, 1L)
  )
  print(res)
  print(res$assignments)
  stopifnot(
    identical(res$assignments$dpda_hospital, c(0L, 1L, 2L)),
    identical(res$assignments$hpda_hospital, c(2L, 0L, 1L)),
    identical(res$summary$dpda_blocking_pairs, 0L),
    identical(res$summary$hpda_blocking_pairs, 0L),
    isTRUE(res$summary$rural_hospitals_invariant_holds)
  )
  cat("R wrapper self-check PASSED.\n")
}

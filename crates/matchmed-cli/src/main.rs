//! Zero-dependency production command-line interface for `matchmed-core`.
//!
//! Subcommands:
//! - `estimate --input <csv> [--output <json>] [--threads N]`
//! - `parity   --input <csv> [--output <json>]`
//! - `bench    --input <csv> [--runs 3] [--threads N] [--output <json>]`
//! - `scaling  [--mc-markets 2000] [--runs 3] [--thread-counts 1,2,4,8] [--output <json>]`
//! - `demo`
//! - `info`, `da`, `couples`, `ttc`, `simulate`

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use matchmed_core::{
    compute_stable_core_bounds, doctor_proposing_da, escape_json_str, format_f64_json,
    generate_random_couples_market, generate_random_market, hospital_proposing_da,
    load_hospital_quotas_auto, quantile_type7, roth_peranson_match, run_monte_carlo,
    run_thickness_meta_regression, school_choice_ttc, shapley_scarf_ttc, solve_rothblum_lp,
    verify_couples_stability, verify_school_choice_pareto_efficiency, verify_stability,
    verify_ttc_pareto_efficiency, CoupleInsertionOrder, CouplePrefPair, CoupleSpec, CouplesMarket,
    CsvTable, DoctorId, HospitalId, JsonValue, KidneyExchangeMarket, Market, MarketGeneratorConfig,
    MatchmedError, MonteCarloConfig, ProposingSide, RothPeransonConfig, RothPeransonStatus,
    TruncationSide, Xoshiro256PlusPlus,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Parsed CLI options (zero-dependency std parser).
#[derive(Debug, Clone)]
struct CliOpts {
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    threads: usize,
    thread_counts: Option<Vec<usize>>,
    runs: usize,
    doctors: Option<usize>,
    hospitals: Option<usize>,
    couples: Option<usize>,
    mc_markets: Option<usize>,
    seed: u64,
    assignments: bool,
    quiet: bool,
}

impl Default for CliOpts {
    fn default() -> Self {
        Self {
            input: None,
            output: None,
            threads: 0,
            thread_counts: None,
            runs: 3,
            doctors: None,
            hospitals: None,
            couples: None,
            mc_markets: None,
            seed: 2026_1228,
            assignments: false,
            quiet: false,
        }
    }
}

fn parse_opts(args: &[String]) -> Result<CliOpts, MatchmedError> {
    let mut opts = CliOpts::default();
    let mut i = 0usize;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline_val) = match raw.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (raw, None),
        };
        let mut take_val = |name: &'static str| -> Result<String, MatchmedError> {
            if let Some(v) = inline_val {
                Ok(v.to_string())
            } else if i + 1 < args.len() {
                i += 1;
                Ok(args[i].clone())
            } else {
                Err(MatchmedError::InvalidParameter {
                    name,
                    message: format!("missing value for option `{flag}`"),
                })
            }
        };

        match flag {
            "--input" | "-i" => opts.input = Some(PathBuf::from(take_val("input")?)),
            "--output" | "-o" => opts.output = Some(PathBuf::from(take_val("output")?)),
            "--threads" | "-t" => {
                let s = take_val("threads")?;
                opts.threads = s.parse::<usize>().map_err(|e| MatchmedError::ParseError {
                    line: 0,
                    column: 0,
                    message: format!("invalid --threads `{s}`: {e}"),
                })?;
            }
            "--thread-counts" => {
                let s = take_val("thread_counts")?;
                let mut counts = Vec::new();
                for tok in s.split(',').filter(|t| !t.trim().is_empty()) {
                    let t = tok
                        .trim()
                        .parse::<usize>()
                        .map_err(|e| MatchmedError::ParseError {
                            line: 0,
                            column: 0,
                            message: format!("invalid --thread-counts entry `{tok}`: {e}"),
                        })?;
                    if t == 0 {
                        return Err(MatchmedError::InvalidParameter {
                            name: "thread_counts",
                            message: "every thread count must be >= 1".to_string(),
                        });
                    }
                    counts.push(t);
                }
                if counts.is_empty() {
                    return Err(MatchmedError::InvalidParameter {
                        name: "thread_counts",
                        message: "--thread-counts must list at least one thread count".to_string(),
                    });
                }
                opts.thread_counts = Some(counts);
            }
            "--runs" | "-r" => {
                let s = take_val("runs")?;
                let r = s.parse::<usize>().map_err(|e| MatchmedError::ParseError {
                    line: 0,
                    column: 0,
                    message: format!("invalid --runs `{s}`: {e}"),
                })?;
                if r == 0 {
                    return Err(MatchmedError::InvalidParameter {
                        name: "runs",
                        message: "--runs must be >= 1".to_string(),
                    });
                }
                opts.runs = r;
            }
            "--doctors" => {
                let s = take_val("doctors")?;
                opts.doctors = Some(s.parse::<usize>().map_err(|e| MatchmedError::ParseError {
                    line: 0,
                    column: 0,
                    message: format!("invalid --doctors `{s}`: {e}"),
                })?);
            }
            "--hospitals" => {
                let s = take_val("hospitals")?;
                opts.hospitals =
                    Some(s.parse::<usize>().map_err(|e| MatchmedError::ParseError {
                        line: 0,
                        column: 0,
                        message: format!("invalid --hospitals `{s}`: {e}"),
                    })?);
            }
            "--couples" => {
                let s = take_val("couples")?;
                opts.couples = Some(s.parse::<usize>().map_err(|e| MatchmedError::ParseError {
                    line: 0,
                    column: 0,
                    message: format!("invalid --couples `{s}`: {e}"),
                })?);
            }
            "--mc-markets" => {
                let s = take_val("mc_markets")?;
                opts.mc_markets =
                    Some(s.parse::<usize>().map_err(|e| MatchmedError::ParseError {
                        line: 0,
                        column: 0,
                        message: format!("invalid --mc-markets `{s}`: {e}"),
                    })?);
            }
            "--seed" => {
                let s = take_val("seed")?;
                opts.seed = s.parse::<u64>().map_err(|e| MatchmedError::ParseError {
                    line: 0,
                    column: 0,
                    message: format!("invalid --seed `{s}`: {e}"),
                })?;
            }
            "--assignments" => {
                if inline_val.is_some() {
                    return Err(MatchmedError::InvalidParameter {
                        name: "assignments",
                        message: "`--assignments` is a flag and takes no value".to_string(),
                    });
                }
                opts.assignments = true;
            }
            "--quiet" | "-q" => {
                if inline_val.is_some() {
                    return Err(MatchmedError::InvalidParameter {
                        name: "quiet",
                        message: "`--quiet` is a flag and takes no value".to_string(),
                    });
                }
                opts.quiet = true;
            }
            other => {
                return Err(MatchmedError::InvalidParameter {
                    name: "option",
                    message: format!("unrecognized option `{other}`"),
                });
            }
        }
        i += 1;
    }
    Ok(opts)
}

fn write_json_output(output: Option<&Path>, json: &str) -> Result<(), MatchmedError> {
    if let Some(path) = output {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, format!("{json}\n"))?;
    }
    Ok(())
}

/// Detected CSV input schema for matching workloads.
enum LoadedCsvMarket {
    /// Explicit preference-list CSV specifying exact doctor & hospital strict preferences.
    ExplicitMarket {
        market: Box<Market>,
        row_count: usize,
    },
    /// Empirical hospital capacity / CMS facility dataset (quotas + state regions).
    EmpiricalQuotas {
        quotas: Vec<usize>,
        regions: Vec<usize>,
        total_slots: usize,
        num_doctors: usize,
        num_couples: usize,
        source_rows: usize,
    },
}

fn parse_id_list(raw: &str, line: usize) -> Result<Vec<usize>, MatchmedError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in trimmed.split([';', '|', ' ']).filter(|s| !s.is_empty()) {
        let id = tok
            .parse::<usize>()
            .map_err(|e| MatchmedError::ParseError {
                line,
                column: 0,
                message: format!("invalid integer id `{tok}` in preference list: {e}"),
            })?;
        out.push(id);
    }
    Ok(out)
}

fn parse_ascii_usize(bytes: &[u8], line: usize, label: &str) -> Result<usize, MatchmedError> {
    let mut s = 0usize;
    let mut e = bytes.len();
    while s < e && bytes[s].is_ascii_whitespace() {
        s += 1;
    }
    while e > s && bytes[e - 1].is_ascii_whitespace() {
        e -= 1;
    }
    if s == e {
        return Err(MatchmedError::ParseError {
            line,
            column: 0,
            message: format!("empty integer field `{label}`"),
        });
    }
    if bytes[s] == b'-' {
        return Err(MatchmedError::ParseError {
            line,
            column: 0,
            message: format!("negative {label} {}", String::from_utf8_lossy(&bytes[s..e])),
        });
    }
    let mut val: usize = 0;
    for &b in &bytes[s..e] {
        if !b.is_ascii_digit() {
            return Err(MatchmedError::ParseError {
                line,
                column: 0,
                message: format!(
                    "invalid integer `{}` in `{label}`",
                    String::from_utf8_lossy(&bytes[s..e])
                ),
            });
        }
        val = val
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as usize))
            .ok_or_else(|| MatchmedError::ParseError {
                line,
                column: 0,
                message: format!("integer overflow in `{label}`"),
            })?;
    }
    Ok(val)
}

fn parse_id_list_bytes(raw: &[u8], line: usize) -> Result<Vec<usize>, MatchmedError> {
    let mut out = Vec::new();
    let len = raw.len();
    let mut i = 0usize;
    while i < len {
        while i < len
            && (raw[i] == b';'
                || raw[i] == b'|'
                || raw[i] == b' '
                || raw[i] == b'\t'
                || raw[i] == b'\r')
        {
            i += 1;
        }
        if i >= len {
            break;
        }
        let start = i;
        let mut val: usize = 0;
        while i < len
            && raw[i] != b';'
            && raw[i] != b'|'
            && raw[i] != b' '
            && raw[i] != b'\t'
            && raw[i] != b'\r'
        {
            let b = raw[i];
            if !b.is_ascii_digit() {
                let mut end = i;
                while end < len
                    && raw[end] != b';'
                    && raw[end] != b'|'
                    && raw[end] != b' '
                    && raw[end] != b'\t'
                {
                    end += 1;
                }
                return Err(MatchmedError::ParseError {
                    line,
                    column: 0,
                    message: format!(
                        "invalid integer id `{}` in preference list",
                        String::from_utf8_lossy(&raw[start..end])
                    ),
                });
            }
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add((b - b'0') as usize))
                .ok_or_else(|| MatchmedError::ParseError {
                    line,
                    column: 0,
                    message: "integer overflow in preference list".to_string(),
                })?;
            i += 1;
        }
        out.push(val);
    }
    Ok(out)
}

/// Fast zero-copy byte-level loader for unquoted explicit market CSVs (`side,agent_id,quota,prefs`).
/// Returns `Ok(None)` if the file uses quoting or does not have explicit market headers.
fn try_load_explicit_market_fast(path: &Path) -> Result<Option<LoadedCsvMarket>, MatchmedError> {
    let raw = fs::read(path)?;
    if raw.is_empty() || raw.contains(&b'"') {
        return Ok(None);
    }

    let mut lines = raw.split(|&b| b == b'\n');
    let Some(header_raw) = lines.next() else {
        return Ok(None);
    };
    let header_line = header_raw.strip_suffix(b"\r").unwrap_or(header_raw);
    let mut side_col: Option<usize> = None;
    let mut id_col: Option<usize> = None;
    let mut quota_col: Option<usize> = None;
    let mut prefs_col: Option<usize> = None;
    for (idx, col) in header_line.split(|&b| b == b',').enumerate() {
        let trimmed = trim_ascii(col);
        match trimmed {
            b"side" => side_col = Some(idx),
            b"agent_id" => id_col = Some(idx),
            b"quota" => quota_col = Some(idx),
            b"prefs" => prefs_col = Some(idx),
            _ => {}
        }
    }
    let (Some(side_c), Some(id_c), Some(prefs_c)) = (side_col, id_col, prefs_col) else {
        return Ok(None);
    };
    let max_needed = side_c.max(id_c).max(prefs_c).max(quota_col.unwrap_or(0));

    let mut doc_entries: Vec<(DoctorId, Vec<HospitalId>)> = Vec::new();
    let mut hosp_entries: Vec<(HospitalId, usize, Vec<DoctorId>)> = Vec::new();
    let mut row_count = 0usize;

    for (line_idx, raw_line) in lines.enumerate() {
        let line_no = line_idx + 2;
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        row_count += 1;

        let mut side_bytes: &[u8] = b"";
        let mut id_bytes: &[u8] = b"";
        let mut quota_bytes: &[u8] = b"";
        let mut prefs_bytes: &[u8] = b"";
        for (col_idx, field) in line.split(|&b| b == b',').enumerate() {
            if col_idx == side_c {
                side_bytes = trim_ascii(field);
            }
            if col_idx == id_c {
                id_bytes = field;
            }
            if Some(col_idx) == quota_col {
                quota_bytes = field;
            }
            if col_idx == prefs_c {
                prefs_bytes = field;
            }
            if col_idx > max_needed {
                break;
            }
        }

        let uid = parse_ascii_usize(id_bytes, line_no, "agent_id")?;
        let prefs = parse_id_list_bytes(prefs_bytes, line_no)?;
        if side_bytes.eq_ignore_ascii_case(b"doctor")
            || side_bytes.eq_ignore_ascii_case(b"d")
            || side_bytes.eq_ignore_ascii_case(b"applicant")
            || side_bytes.eq_ignore_ascii_case(b"student")
        {
            doc_entries.push((uid, prefs));
        } else if side_bytes.eq_ignore_ascii_case(b"hospital")
            || side_bytes.eq_ignore_ascii_case(b"h")
            || side_bytes.eq_ignore_ascii_case(b"program")
            || side_bytes.eq_ignore_ascii_case(b"school")
        {
            let q = if quota_col.is_some() {
                parse_ascii_usize(quota_bytes, line_no, "quota")?
            } else {
                1
            };
            hosp_entries.push((uid, q, prefs));
        } else {
            return Err(MatchmedError::ParseError {
                line: line_no,
                column: 1,
                message: format!(
                    "unknown side `{}` (expected `doctor` or `hospital`)",
                    String::from_utf8_lossy(side_bytes)
                ),
            });
        }
    }

    let n = doc_entries.iter().map(|&(id, _)| id + 1).max().unwrap_or(0);
    let m = hosp_entries
        .iter()
        .map(|&(id, _, _)| id + 1)
        .max()
        .unwrap_or(0);
    let mut doc_seen = vec![false; n];
    let mut doctor_prefs = vec![Vec::new(); n];
    for (id, prefs) in doc_entries {
        if doc_seen[id] {
            return Err(MatchmedError::ParseError {
                line: 0,
                column: 0,
                message: format!("duplicate explicit market row for doctor {id}"),
            });
        }
        doc_seen[id] = true;
        doctor_prefs[id] = prefs;
    }
    let mut hosp_seen = vec![false; m];
    let mut hospital_quotas = vec![0usize; m];
    let mut hospital_prefs = vec![Vec::new(); m];
    for (id, q, prefs) in hosp_entries {
        if hosp_seen[id] {
            return Err(MatchmedError::ParseError {
                line: 0,
                column: 0,
                message: format!("duplicate explicit market row for hospital {id}"),
            });
        }
        hosp_seen[id] = true;
        hospital_quotas[id] = q;
        hospital_prefs[id] = prefs;
    }
    let market = Market::new(hospital_quotas, doctor_prefs, hospital_prefs)?;
    Ok(Some(LoadedCsvMarket::ExplicitMarket {
        market: Box::new(market),
        row_count,
    }))
}

#[inline]
fn trim_ascii(bytes: &[u8]) -> &[u8] {
    let mut s = 0usize;
    let mut e = bytes.len();
    while s < e && bytes[s].is_ascii_whitespace() {
        s += 1;
    }
    while e > s && bytes[e - 1].is_ascii_whitespace() {
        e -= 1;
    }
    &bytes[s..e]
}

/// Inspect CSV headers and load either an explicit preference-list market CSV
/// (`side,agent_id,quota,prefs`) or an empirical hospital capacity CSV (`cms_hrrp_real.csv`,
/// `cms_nppes_real.csv`, or `hospital_id,quota,...`).
fn load_csv_market(
    path: &Path,
    opts: &CliOpts,
    default_max_hospitals: usize,
    default_doctors_per_hospital: usize,
) -> Result<LoadedCsvMarket, MatchmedError> {
    if let Some(fast) = try_load_explicit_market_fast(path)? {
        return Ok(fast);
    }
    let table = CsvTable::from_file(path)?;
    let has_explicit = table.column_index("side").is_some()
        && table.column_index("agent_id").is_some()
        && table.column_index("prefs").is_some();

    if has_explicit {
        let mut doc_entries: Vec<(DoctorId, Vec<HospitalId>)> = Vec::new();
        let mut hosp_entries: Vec<(HospitalId, usize, Vec<DoctorId>)> = Vec::new();

        for i in 0..table.rows.len() {
            let side = table.get_str(i, "side")?.trim().to_ascii_lowercase();
            let id = table.get_i64(i, "agent_id")?;
            if id < 0 {
                return Err(MatchmedError::ParseError {
                    line: i + 2,
                    column: 0,
                    message: format!("negative agent_id {id}"),
                });
            }
            let uid = id as usize;
            let prefs = parse_id_list(table.get_str(i, "prefs")?, i + 2)?;
            match side.as_str() {
                "doctor" | "d" | "applicant" | "student" => doc_entries.push((uid, prefs)),
                "hospital" | "h" | "program" | "school" => {
                    let q = if table.column_index("quota").is_some() {
                        let q_i = table.get_i64(i, "quota")?;
                        if q_i < 0 {
                            return Err(MatchmedError::ParseError {
                                line: i + 2,
                                column: 0,
                                message: format!("negative quota {q_i}"),
                            });
                        }
                        q_i as usize
                    } else {
                        1
                    };
                    hosp_entries.push((uid, q, prefs));
                }
                other => {
                    return Err(MatchmedError::ParseError {
                        line: i + 2,
                        column: 1,
                        message: format!(
                            "unknown side `{other}` (expected `doctor` or `hospital`)"
                        ),
                    });
                }
            }
        }

        let n = doc_entries.iter().map(|&(id, _)| id + 1).max().unwrap_or(0);
        let m = hosp_entries
            .iter()
            .map(|&(id, _, _)| id + 1)
            .max()
            .unwrap_or(0);
        let mut doc_seen = vec![false; n];
        let mut doctor_prefs = vec![Vec::new(); n];
        for (id, prefs) in doc_entries {
            if doc_seen[id] {
                return Err(MatchmedError::ParseError {
                    line: 0,
                    column: 0,
                    message: format!("duplicate explicit market row for doctor {id}"),
                });
            }
            doc_seen[id] = true;
            doctor_prefs[id] = prefs;
        }
        let mut hosp_seen = vec![false; m];
        let mut hospital_quotas = vec![0usize; m];
        let mut hospital_prefs = vec![Vec::new(); m];
        for (id, q, prefs) in hosp_entries {
            if hosp_seen[id] {
                return Err(MatchmedError::ParseError {
                    line: 0,
                    column: 0,
                    message: format!("duplicate explicit market row for hospital {id}"),
                });
            }
            hosp_seen[id] = true;
            hospital_quotas[id] = q;
            hospital_prefs[id] = prefs;
        }
        let market = Market::new(hospital_quotas, doctor_prefs, hospital_prefs)?;
        return Ok(LoadedCsvMarket::ExplicitMarket {
            market: Box::new(market),
            row_count: table.rows.len(),
        });
    }

    let source_rows = table.rows.len();
    let max_h = opts.hospitals.unwrap_or(default_max_hospitals).max(1);

    // Check if the CSV directly specifies small integer quotas so we honor exact total_slots when --doctors is omitted.
    let raw_quota_sum: Option<(usize, usize)> = if table.column_index("tot_epsd_stay_cnt").is_none()
    {
        ["quota", "capacity"]
            .into_iter()
            .find(|&c| table.column_index(c).is_some())
            .and_then(|col| {
                let mut sum = 0usize;
                let mut cnt = 0usize;
                for i in 0..table.rows.len().min(max_h) {
                    if let Ok(v) = table.get_f64(i, col) {
                        if v.is_finite() && v > 0.0 {
                            sum += v.round() as usize;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 && sum > 0 {
                    Some((cnt, sum))
                } else {
                    None
                }
            })
    } else {
        None
    };

    let (target_h, total_slots, num_doctors) = match raw_quota_sum {
        Some((cnt, sum_q)) => {
            let n = opts.doctors.unwrap_or(sum_q);
            (cnt.min(max_h), sum_q.max(cnt.min(max_h)), n)
        }
        None => {
            let approx_h = source_rows.min(max_h).max(1);
            let n = opts
                .doctors
                .unwrap_or_else(|| approx_h.saturating_mul(default_doctors_per_hospital));
            (approx_h, n.max(approx_h), n)
        }
    };

    let records = load_hospital_quotas_auto(path, target_h, total_slots)?;
    let actual_h = records.len();
    let quotas: Vec<usize> = records.iter().map(|r| r.quota).collect();
    let regions: Vec<usize> = records.iter().map(|r| r.region_id).collect();
    let sum_slots: usize = quotas.iter().sum();

    let default_couples = (num_doctors / 40).min(num_doctors / 4);
    let num_couples = opts.couples.unwrap_or(default_couples).min(num_doctors / 2);

    let _ = actual_h;
    Ok(LoadedCsvMarket::EmpiricalQuotas {
        quotas,
        regions,
        total_slots: sum_slots,
        num_doctors,
        num_couples,
        source_rows,
    })
}

fn rp_status_str(status: RothPeransonStatus) -> String {
    match status {
        RothPeransonStatus::Stable => "stable".to_string(),
        RothPeransonStatus::ConvergedWithBlockingPairs(k) => {
            format!("converged_with_{k}_blocking_pairs")
        }
        RothPeransonStatus::CycleLimitReached => "cycle_limit_reached".to_string(),
    }
}

/// Core execution routine shared by `estimate` and `bench`.
fn run_estimation_pipeline(
    input_path: &Path,
    opts: &CliOpts,
    default_max_hospitals: usize,
    default_docs_per_hosp: usize,
    default_mc_markets: usize,
) -> Result<(JsonValue, f64), MatchmedError> {
    let t0 = Instant::now();
    let loaded = load_csv_market(
        input_path,
        opts,
        default_max_hospitals,
        default_docs_per_hosp,
    )?;

    let payload = match loaded {
        LoadedCsvMarket::ExplicitMarket { market, row_count } => {
            let core = compute_stable_core_bounds(&market)?;
            let stab_d = verify_stability(&market, &core.doctor_optimal.matching)?;
            let stab_h = verify_stability(&market, &core.hospital_optimal.matching)?;
            let ttc_res = school_choice_ttc(&market)?;
            let ttc_pe = verify_school_choice_pareto_efficiency(&market, &ttc_res.matching)?;
            let ttc_stab = verify_stability(&market, &ttc_res.matching)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

            let mut fields = vec![
                (
                    "mode".to_string(),
                    JsonValue::String("explicit_market".to_string()),
                ),
                (
                    "input_file".to_string(),
                    JsonValue::String(input_path.display().to_string()),
                ),
                ("source_rows".to_string(), JsonValue::UInt(row_count as u64)),
                (
                    "num_doctors".to_string(),
                    JsonValue::UInt(market.num_doctors() as u64),
                ),
                (
                    "num_hospitals".to_string(),
                    JsonValue::UInt(market.num_hospitals() as u64),
                ),
                (
                    "total_capacity".to_string(),
                    JsonValue::UInt(market.total_capacity() as u64),
                ),
                (
                    "dpda_matched_doctors".to_string(),
                    JsonValue::UInt(core.doctor_optimal.summary.matched_doctors as u64),
                ),
                (
                    "dpda_doctor_mean_rank".to_string(),
                    JsonValue::Float(core.doctor_optimal.summary.doctor_mean_rank),
                ),
                (
                    "dpda_hospital_mean_rank".to_string(),
                    JsonValue::Float(core.doctor_optimal.summary.hospital_mean_rank),
                ),
                (
                    "dpda_proposals".to_string(),
                    JsonValue::UInt(core.doctor_optimal.trace.proposals as u64),
                ),
                (
                    "hpda_matched_doctors".to_string(),
                    JsonValue::UInt(core.hospital_optimal.summary.matched_doctors as u64),
                ),
                (
                    "hpda_doctor_mean_rank".to_string(),
                    JsonValue::Float(core.hospital_optimal.summary.doctor_mean_rank),
                ),
                (
                    "hpda_hospital_mean_rank".to_string(),
                    JsonValue::Float(core.hospital_optimal.summary.hospital_mean_rank),
                ),
                (
                    "hpda_proposals".to_string(),
                    JsonValue::UInt(core.hospital_optimal.trace.proposals as u64),
                ),
                (
                    "core_fraction".to_string(),
                    JsonValue::Float(core.core_fraction_doctors),
                ),
                (
                    "rural_hospitals_invariant_holds".to_string(),
                    JsonValue::Bool(core.rural_hospitals_invariant_holds),
                ),
                (
                    "dpda_blocking_pairs".to_string(),
                    JsonValue::UInt(stab_d.total_blocking_count() as u64),
                ),
                (
                    "hpda_blocking_pairs".to_string(),
                    JsonValue::UInt(stab_h.total_blocking_count() as u64),
                ),
                (
                    "ttc_doctor_mean_rank".to_string(),
                    JsonValue::Float(ttc_res.summary.doctor_mean_rank),
                ),
                (
                    "ttc_rounds".to_string(),
                    JsonValue::UInt(ttc_res.rounds as u64),
                ),
                ("ttc_pareto_efficient".to_string(), JsonValue::Bool(ttc_pe)),
                (
                    "ttc_justified_envy_pairs".to_string(),
                    JsonValue::UInt(ttc_stab.single_blocking_pairs.len() as u64),
                ),
                ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
            ];
            if opts.assignments {
                fields.push((
                    "dpda_doctor_match".to_string(),
                    match_vec_to_json(&core.doctor_optimal.matching.doctor_match),
                ));
                fields.push((
                    "hpda_doctor_match".to_string(),
                    match_vec_to_json(&core.hospital_optimal.matching.doctor_match),
                ));
                fields.push((
                    "ttc_doctor_match".to_string(),
                    match_vec_to_json(&ttc_res.matching.doctor_match),
                ));
            }
            let json = JsonValue::Object(fields);
            (json, elapsed_ms)
        }
        LoadedCsvMarket::EmpiricalQuotas {
            quotas,
            regions,
            total_slots,
            num_doctors,
            num_couples,
            source_rows,
        } => {
            let num_hospitals = quotas.len();
            let doc_list_len = 15usize.min(num_hospitals);
            let hosp_list_len = 150usize.min(num_doctors);

            let mkt_cfg = MarketGeneratorConfig {
                num_doctors,
                num_hospitals,
                total_slots,
                num_couples,
                doctor_list_len: doc_list_len,
                hospital_list_len: hosp_list_len,
                couple_list_len: 25,
                doctor_common_weight: 0.4,
                hospital_common_weight: 0.4,
                colocation_bonus: 1.5,
                num_regions: regions.iter().copied().max().unwrap_or(0) + 1,
                custom_quotas: Some(quotas.clone()),
                hospital_quality: None,
                hospital_regions: Some(regions.clone()),
            };

            // 1. Singles market DPDA / HPDA / Core Lattice + School-Choice TTC.
            let mut rng_da = Xoshiro256PlusPlus::seed_from_u64(opts.seed);
            let singles_market = generate_random_market(&mkt_cfg, &mut rng_da)?;
            let core = compute_stable_core_bounds(&singles_market)?;
            let stab_d = verify_stability(&singles_market, &core.doctor_optimal.matching)?;
            let stab_h = verify_stability(&singles_market, &core.hospital_optimal.matching)?;

            let ttc_res = school_choice_ttc(&singles_market)?;
            let ttc_pe =
                verify_school_choice_pareto_efficiency(&singles_market, &ttc_res.matching)?;
            let ttc_stab = verify_stability(&singles_market, &ttc_res.matching)?;

            // 2. Roth-Peranson (1999) NRMP Couples Residency Match.
            let mut rng_rp = Xoshiro256PlusPlus::seed_from_u64(opts.seed ^ 0xC00B_1E50);
            let couples_market = generate_random_couples_market(&mkt_cfg, &mut rng_rp)?;
            let rp_res = roth_peranson_match(&couples_market, &RothPeransonConfig::default())?;

            // 3. Parallel Monte Carlo preference-draw / strategic-truncation study.
            let mc_markets = opts.mc_markets.unwrap_or(default_mc_markets);
            let mc_h = num_hospitals.min(50);
            let mc_q: Vec<usize> = {
                let slice: Vec<f64> = quotas.iter().take(mc_h).map(|&q| q as f64).collect();
                let mc_slots = (mc_h * 10).min(num_doctors).max(mc_h);
                matchmed_core::hamilton_apportion(&slice, mc_slots, 1)?
            };
            let mc_slots_total: usize = mc_q.iter().sum();
            let mc_cfg = MonteCarloConfig {
                market_config: MarketGeneratorConfig {
                    num_doctors: mc_slots_total,
                    num_hospitals: mc_h,
                    total_slots: mc_slots_total,
                    num_couples: 0,
                    doctor_list_len: 12usize.min(mc_h),
                    hospital_list_len: 80usize.min(mc_slots_total),
                    couple_list_len: 20,
                    doctor_common_weight: 0.4,
                    hospital_common_weight: 0.4,
                    colocation_bonus: 1.5,
                    num_regions: 10,
                    custom_quotas: Some(mc_q),
                    hospital_quality: None,
                    hospital_regions: None,
                },
                num_markets: mc_markets,
                base_seed: opts.seed ^ 0x517C_C1B7,
                num_threads: opts.threads,
                evaluate_truncation: true,
                truncation_side: TruncationSide::DoctorUnderHpda,
                truncation_retain_fraction: 0.75,
                truncation_sample_agents: 4,
                run_ttc_comparison: true,
            };
            let mc_report = run_monte_carlo(&mc_cfg)?;

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

            let mut fields = vec![
                (
                    "mode".to_string(),
                    JsonValue::String("empirical_nrmp_residency_match".to_string()),
                ),
                (
                    "input_file".to_string(),
                    JsonValue::String(input_path.display().to_string()),
                ),
                (
                    "source_rows".to_string(),
                    JsonValue::UInt(source_rows as u64),
                ),
                (
                    "num_doctors".to_string(),
                    JsonValue::UInt(num_doctors as u64),
                ),
                (
                    "num_hospitals".to_string(),
                    JsonValue::UInt(num_hospitals as u64),
                ),
                (
                    "total_slots".to_string(),
                    JsonValue::UInt(total_slots as u64),
                ),
                (
                    "num_couples".to_string(),
                    JsonValue::UInt(num_couples as u64),
                ),
                (
                    "threads_used".to_string(),
                    JsonValue::UInt(mc_report.threads_used as u64),
                ),
                (
                    "dpda_matched_doctors".to_string(),
                    JsonValue::UInt(core.doctor_optimal.summary.matched_doctors as u64),
                ),
                (
                    "dpda_fill_rate".to_string(),
                    JsonValue::Float(core.doctor_optimal.summary.hospital_fill_rate),
                ),
                (
                    "dpda_doctor_mean_rank".to_string(),
                    JsonValue::Float(core.doctor_optimal.summary.doctor_mean_rank),
                ),
                (
                    "dpda_hospital_mean_rank".to_string(),
                    JsonValue::Float(core.doctor_optimal.summary.hospital_mean_rank),
                ),
                (
                    "hpda_doctor_mean_rank".to_string(),
                    JsonValue::Float(core.hospital_optimal.summary.doctor_mean_rank),
                ),
                (
                    "hpda_hospital_mean_rank".to_string(),
                    JsonValue::Float(core.hospital_optimal.summary.hospital_mean_rank),
                ),
                (
                    "core_fraction".to_string(),
                    JsonValue::Float(core.core_fraction_doctors),
                ),
                (
                    "rural_hospitals_invariant_holds".to_string(),
                    JsonValue::Bool(core.rural_hospitals_invariant_holds),
                ),
                (
                    "dpda_blocking_pairs".to_string(),
                    JsonValue::UInt(stab_d.total_blocking_count() as u64),
                ),
                (
                    "hpda_blocking_pairs".to_string(),
                    JsonValue::UInt(stab_h.total_blocking_count() as u64),
                ),
                (
                    "ttc_doctor_mean_rank".to_string(),
                    JsonValue::Float(ttc_res.summary.doctor_mean_rank),
                ),
                ("ttc_pareto_efficient".to_string(), JsonValue::Bool(ttc_pe)),
                (
                    "ttc_justified_envy_pairs".to_string(),
                    JsonValue::UInt(ttc_stab.single_blocking_pairs.len() as u64),
                ),
                (
                    "couples_status".to_string(),
                    JsonValue::String(rp_status_str(rp_res.status)),
                ),
                (
                    "couples_matched_doctors".to_string(),
                    JsonValue::UInt(rp_res.summary.matched_doctors as u64),
                ),
                (
                    "couples_doctor_mean_rank".to_string(),
                    JsonValue::Float(rp_res.summary.doctor_mean_rank),
                ),
                (
                    "couples_blocking_pairs".to_string(),
                    JsonValue::UInt(rp_res.stability_report.total_blocking_count() as u64),
                ),
                (
                    "couples_chain_steps".to_string(),
                    JsonValue::UInt(rp_res.trace.chain_steps as u64),
                ),
                (
                    "mc_num_markets".to_string(),
                    JsonValue::UInt(mc_report.num_markets as u64),
                ),
                (
                    "mc_dpda_doctor_rank_mean".to_string(),
                    JsonValue::Float(mc_report.dpda_doctor_rank.mean),
                ),
                (
                    "mc_dpda_doctor_rank_se".to_string(),
                    JsonValue::Float(mc_report.dpda_doctor_rank.std_error),
                ),
                (
                    "mc_hpda_doctor_rank_mean".to_string(),
                    JsonValue::Float(mc_report.hpda_doctor_rank.mean),
                ),
                (
                    "mc_core_fraction_mean".to_string(),
                    JsonValue::Float(mc_report.core_fraction.mean),
                ),
                (
                    "mc_core_fraction_se".to_string(),
                    JsonValue::Float(mc_report.core_fraction.std_error),
                ),
                (
                    "mc_stability_pass_rate".to_string(),
                    JsonValue::Float(mc_report.stability_pass_rate.rate),
                ),
                (
                    "mc_truncation_gain_rate".to_string(),
                    JsonValue::Float(mc_report.truncation_gain_rate.map_or(f64::NAN, |p| p.rate)),
                ),
                (
                    "mc_ttc_doctor_rank_mean".to_string(),
                    JsonValue::Float(mc_report.ttc_doctor_rank.map_or(f64::NAN, |m| m.mean)),
                ),
                (
                    "mc_dpda_vs_hpda_t_stat".to_string(),
                    JsonValue::Float(mc_report.dpda_vs_hpda_doctor_test.t_stat),
                ),
                (
                    "mc_wall_clock_ms".to_string(),
                    JsonValue::Float(mc_report.wall_clock_ms),
                ),
                ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
            ];
            if opts.assignments {
                fields.push((
                    "hospital_quotas".to_string(),
                    JsonValue::Array(quotas.iter().map(|&q| JsonValue::UInt(q as u64)).collect()),
                ));
                fields.push((
                    "dpda_doctor_match".to_string(),
                    match_vec_to_json(&core.doctor_optimal.matching.doctor_match),
                ));
                fields.push((
                    "hpda_doctor_match".to_string(),
                    match_vec_to_json(&core.hospital_optimal.matching.doctor_match),
                ));
                fields.push((
                    "ttc_doctor_match".to_string(),
                    match_vec_to_json(&ttc_res.matching.doctor_match),
                ));
                fields.push((
                    "couples_doctor_match".to_string(),
                    match_vec_to_json(&rp_res.matching.doctor_match),
                ));
            }
            let json = JsonValue::Object(fields);
            (json, elapsed_ms)
        }
    };

    Ok(payload)
}

fn match_vec_to_json(v: &[Option<HospitalId>]) -> JsonValue {
    JsonValue::Array(
        v.iter()
            .map(|&opt| match opt {
                Some(h) => JsonValue::UInt(h as u64),
                None => JsonValue::Null,
            })
            .collect(),
    )
}

fn cmd_estimate(args: &[String]) -> Result<(), MatchmedError> {
    let opts = parse_opts(args)?;
    let input = opts
        .input
        .clone()
        .ok_or_else(|| MatchmedError::InvalidParameter {
            name: "input",
            message: "`estimate` requires --input <csv>".to_string(),
        })?;
    let (json_val, _) = run_estimation_pipeline(&input, &opts, 1_000, 20, 500)?;
    let rendered = json_val.to_pretty_string(2);
    write_json_output(opts.output.as_deref(), &rendered)?;
    if !opts.quiet || opts.output.is_none() {
        println!("{rendered}");
    }
    Ok(())
}

fn cmd_parity(args: &[String]) -> Result<(), MatchmedError> {
    let opts = parse_opts(args)?;
    let input = opts
        .input
        .clone()
        .ok_or_else(|| MatchmedError::InvalidParameter {
            name: "input",
            message: "`parity` requires --input <csv>".to_string(),
        })?;
    let t0 = Instant::now();

    // Load either an explicit preference CSV or build the canonical 500-doctor parity instance
    // parameterized from the empirical quota CSV.
    let mut parity_opts = opts.clone();
    if parity_opts.doctors.is_none() {
        parity_opts.doctors = Some(500);
    }
    if parity_opts.hospitals.is_none() {
        parity_opts.hospitals = Some(50);
    }
    if parity_opts.couples.is_none() {
        parity_opts.couples = Some(25);
    }
    let loaded = load_csv_market(&input, &parity_opts, 50, 10)?;

    let (market, couples_market) = match loaded {
        LoadedCsvMarket::ExplicitMarket { market, .. } => {
            let market = *market;
            let n = market.num_doctors();
            let cm = CouplesMarket::new(
                n,
                market.hospital_quotas().to_vec(),
                (0..n).collect(),
                market.doctor_prefs().to_vec(),
                Vec::new(),
                market.hospital_prefs().to_vec(),
            )?;
            (market, cm)
        }
        LoadedCsvMarket::EmpiricalQuotas {
            quotas,
            regions,
            total_slots,
            num_doctors,
            num_couples,
            ..
        } => {
            let m = quotas.len();
            let cfg = MarketGeneratorConfig {
                num_doctors,
                num_hospitals: m,
                total_slots,
                num_couples,
                doctor_list_len: 12usize.min(m),
                hospital_list_len: 80usize.min(num_doctors),
                couple_list_len: 25,
                doctor_common_weight: 0.4,
                hospital_common_weight: 0.4,
                colocation_bonus: 1.5,
                num_regions: regions.iter().copied().max().unwrap_or(0) + 1,
                custom_quotas: Some(quotas),
                hospital_quality: None,
                hospital_regions: Some(regions),
            };
            let mut rng_s = Xoshiro256PlusPlus::seed_from_u64(2026_0500);
            let mkt = generate_random_market(&cfg, &mut rng_s)?;
            let mut rng_c = Xoshiro256PlusPlus::seed_from_u64(2026_0501);
            let cm = generate_random_couples_market(&cfg, &mut rng_c)?;
            (mkt, cm)
        }
    };

    // 1. Exact DA Core Lattice & stability verification on the parity market.
    let core = compute_stable_core_bounds(&market)?;
    let stab_d = verify_stability(&market, &core.doctor_optimal.matching)?;
    let stab_h = verify_stability(&market, &core.hospital_optimal.matching)?;

    // 2. Exact School-Choice TTC & Pareto efficiency verification.
    let ttc_sc = school_choice_ttc(&market)?;
    let ttc_pe = verify_school_choice_pareto_efficiency(&market, &ttc_sc.matching)?;
    let ttc_stab = verify_stability(&market, &ttc_sc.matching)?;

    // 3. Exact Rothblum (1992) stability polytope LP bit-for-bit cross-check on a deterministic
    //    many-to-one instance (10 doctors, 4 hospitals, 9 slots).
    let mut lp_rng = Xoshiro256PlusPlus::seed_from_u64(1992_0001);
    let lp_cfg = MarketGeneratorConfig {
        num_doctors: 10,
        num_hospitals: 4,
        total_slots: 9,
        doctor_list_len: 4,
        hospital_list_len: 10,
        doctor_common_weight: 0.2,
        hospital_common_weight: 0.2,
        ..MarketGeneratorConfig::default()
    };
    let lp_mkt = generate_random_market(&lp_cfg, &mut lp_rng)?;
    let lp_dpda = doctor_proposing_da(&lp_mkt)?;
    let lp_hpda = hospital_proposing_da(&lp_mkt)?;
    let lp_sol_d = solve_rothblum_lp(&lp_mkt, ProposingSide::Doctor)?;
    let lp_sol_h = solve_rothblum_lp(&lp_mkt, ProposingSide::Hospital)?;
    let lp_exact_dpda = lp_dpda.matching.equals_assignment(&lp_sol_d);
    let lp_exact_hpda = lp_hpda.matching.equals_assignment(&lp_sol_h);

    // 4. Roth-Peranson couples match & exact couple-coalition stability check + Roth (1984) cycle check.
    let rp_res = roth_peranson_match(&couples_market, &RothPeransonConfig::default())?;
    let rp_recheck = verify_couples_stability(&couples_market, &rp_res.matching)?;

    let roth84 = CouplesMarket::new(
        3,
        vec![1, 1],
        vec![2],
        vec![vec![0, 1]],
        vec![CoupleSpec {
            id: 0,
            first_doctor: 0,
            second_doctor: 1,
            prefs: vec![CouplePrefPair {
                first: Some(0),
                second: Some(1),
            }],
        }],
        vec![vec![0, 2], vec![2, 1]],
    )?;
    let roth84_res = roth_peranson_match(
        &roth84,
        &RothPeransonConfig {
            max_chain_steps: 2_000,
            max_restarts: 2,
            insertion_order: CoupleInsertionOrder::InputOrder,
            detect_cycles: true,
        },
    )?;

    // 5. Shapley-Scarf / paired kidney exchange TTC & Pareto efficiency verification.
    let kidney_mkt = KidneyExchangeMarket::new(
        vec![
            vec![1, 2, 0],
            vec![2, 0, 1],
            vec![0, 1, 2],
            vec![0, 4, 3],
            vec![3, 1, 4],
            vec![4, 5],
        ],
        true,
    )?;
    let kidney_res = shapley_scarf_ttc(&kidney_mkt)?;
    let kidney_pe = verify_ttc_pareto_efficiency(&kidney_mkt, &kidney_res.assignment)?;

    // 6. Multi-regime thickness meta-regression (OLS + HC3 + CR1 cluster-robust SEs).
    let regime_specs = [
        (25usize, 25usize, 0.0_f64),
        (30, 25, 0.0),
        (35, 35, 0.3),
        (42, 35, 0.3),
        (45, 45, 0.6),
    ];
    let regimes: Vec<MonteCarloConfig> = regime_specs
        .iter()
        .enumerate()
        .map(|(idx, &(n_d, slots, alpha))| MonteCarloConfig {
            market_config: MarketGeneratorConfig {
                num_doctors: n_d,
                num_hospitals: 10,
                total_slots: slots,
                doctor_list_len: 10,
                hospital_list_len: n_d,
                doctor_common_weight: alpha,
                hospital_common_weight: alpha,
                ..MarketGeneratorConfig::default()
            },
            num_markets: 16,
            base_seed: 2026_7000 + (idx as u64),
            num_threads: opts.threads,
            evaluate_truncation: false,
            run_ttc_comparison: false,
            ..MonteCarloConfig::default()
        })
        .collect();
    let meta = run_thickness_meta_regression(&regimes)?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let mut fields = vec![
        (
            "input_file".to_string(),
            JsonValue::String(input.display().to_string()),
        ),
        (
            "num_doctors".to_string(),
            JsonValue::UInt(market.num_doctors() as u64),
        ),
        (
            "num_hospitals".to_string(),
            JsonValue::UInt(market.num_hospitals() as u64),
        ),
        (
            "total_capacity".to_string(),
            JsonValue::UInt(market.total_capacity() as u64),
        ),
        (
            "dpda_matched_doctors".to_string(),
            JsonValue::UInt(core.doctor_optimal.summary.matched_doctors as u64),
        ),
        (
            "dpda_doctor_mean_rank".to_string(),
            JsonValue::Float(core.doctor_optimal.summary.doctor_mean_rank),
        ),
        (
            "dpda_hospital_mean_rank".to_string(),
            JsonValue::Float(core.doctor_optimal.summary.hospital_mean_rank),
        ),
        (
            "dpda_proposals".to_string(),
            JsonValue::UInt(core.doctor_optimal.trace.proposals as u64),
        ),
        (
            "dpda_blocking_pairs".to_string(),
            JsonValue::UInt(stab_d.total_blocking_count() as u64),
        ),
        (
            "hpda_doctor_mean_rank".to_string(),
            JsonValue::Float(core.hospital_optimal.summary.doctor_mean_rank),
        ),
        (
            "hpda_hospital_mean_rank".to_string(),
            JsonValue::Float(core.hospital_optimal.summary.hospital_mean_rank),
        ),
        (
            "hpda_proposals".to_string(),
            JsonValue::UInt(core.hospital_optimal.trace.proposals as u64),
        ),
        (
            "hpda_blocking_pairs".to_string(),
            JsonValue::UInt(stab_h.total_blocking_count() as u64),
        ),
        (
            "core_fraction".to_string(),
            JsonValue::Float(core.core_fraction_doctors),
        ),
        (
            "rural_hospitals_invariant_holds".to_string(),
            JsonValue::Bool(core.rural_hospitals_invariant_holds),
        ),
        (
            "rothblum_lp_dpda_exact_parity".to_string(),
            JsonValue::Bool(lp_exact_dpda),
        ),
        (
            "rothblum_lp_hpda_exact_parity".to_string(),
            JsonValue::Bool(lp_exact_hpda),
        ),
        (
            "ttc_doctor_mean_rank".to_string(),
            JsonValue::Float(ttc_sc.summary.doctor_mean_rank),
        ),
        (
            "ttc_rounds".to_string(),
            JsonValue::UInt(ttc_sc.rounds as u64),
        ),
        ("ttc_pareto_efficient".to_string(), JsonValue::Bool(ttc_pe)),
        (
            "ttc_justified_envy_pairs".to_string(),
            JsonValue::UInt(ttc_stab.single_blocking_pairs.len() as u64),
        ),
        (
            "couples_status".to_string(),
            JsonValue::String(rp_status_str(rp_res.status)),
        ),
        (
            "couples_blocking_pairs".to_string(),
            JsonValue::UInt(rp_recheck.total_blocking_count() as u64),
        ),
        (
            "couples_doctor_mean_rank".to_string(),
            JsonValue::Float(rp_res.summary.doctor_mean_rank),
        ),
        (
            "roth_1984_cycle_detected".to_string(),
            JsonValue::Bool(roth84_res.trace.cycle_detected),
        ),
        (
            "kidney_ttc_total_matched".to_string(),
            JsonValue::UInt(kidney_res.total_matched as u64),
        ),
        (
            "kidney_ttc_rounds".to_string(),
            JsonValue::UInt(kidney_res.rounds as u64),
        ),
        (
            "kidney_ttc_mean_rank".to_string(),
            JsonValue::Float(kidney_res.mean_rank),
        ),
        (
            "kidney_ttc_pareto_efficient".to_string(),
            JsonValue::Bool(kidney_pe),
        ),
        (
            "thickness_core_ols_coefficients".to_string(),
            JsonValue::Array(
                meta.core_fraction_ols
                    .coefficients
                    .iter()
                    .copied()
                    .map(JsonValue::Float)
                    .collect(),
            ),
        ),
        (
            "thickness_core_ols_hc3_se".to_string(),
            JsonValue::Array(
                meta.core_fraction_ols
                    .hc3_se
                    .iter()
                    .copied()
                    .map(JsonValue::Float)
                    .collect(),
            ),
        ),
        (
            "thickness_core_cr1_se".to_string(),
            JsonValue::Array(
                meta.core_fraction_clustered
                    .cluster_se
                    .iter()
                    .copied()
                    .map(JsonValue::Float)
                    .collect(),
            ),
        ),
        (
            "thickness_core_r_squared".to_string(),
            JsonValue::Float(meta.core_fraction_ols.r_squared),
        ),
        (
            "thickness_rank_ols_coefficients".to_string(),
            JsonValue::Array(
                meta.doctor_rank_ols
                    .coefficients
                    .iter()
                    .copied()
                    .map(JsonValue::Float)
                    .collect(),
            ),
        ),
        (
            "thickness_rank_ols_hc3_se".to_string(),
            JsonValue::Array(
                meta.doctor_rank_ols
                    .hc3_se
                    .iter()
                    .copied()
                    .map(JsonValue::Float)
                    .collect(),
            ),
        ),
        ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
    ];

    if market.num_doctors() <= 1_000 {
        fields.push((
            "dpda_doctor_match".to_string(),
            match_vec_to_json(&core.doctor_optimal.matching.doctor_match),
        ));
        fields.push((
            "hpda_doctor_match".to_string(),
            match_vec_to_json(&core.hospital_optimal.matching.doctor_match),
        ));
        fields.push((
            "ttc_doctor_match".to_string(),
            match_vec_to_json(&ttc_sc.matching.doctor_match),
        ));
    }

    let json_val = JsonValue::Object(fields);
    let rendered = json_val.to_pretty_string(2);
    write_json_output(opts.output.as_deref(), &rendered)?;
    if !opts.quiet || opts.output.is_none() {
        println!("{rendered}");
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), MatchmedError> {
    let opts = parse_opts(args)?;
    let input = opts
        .input
        .clone()
        .ok_or_else(|| MatchmedError::InvalidParameter {
            name: "input",
            message: "`bench` requires --input <csv>".to_string(),
        })?;

    // Cold run (end-to-end including CSV I/O and first-touch memory initialization).
    let (cold_est, cold_ms) = run_estimation_pipeline(&input, &opts, 1_000, 20, 500)?;

    // Warm runs.
    let mut warm_times = Vec::with_capacity(opts.runs);
    let mut last_est = cold_est;
    for _ in 0..opts.runs {
        let (est, ms) = run_estimation_pipeline(&input, &opts, 1_000, 20, 500)?;
        warm_times.push(ms);
        last_est = est;
    }

    let mut sorted_warm = warm_times.clone();
    sorted_warm.sort_by(f64::total_cmp);
    let median_ms = quantile_type7(&sorted_warm, 0.50)?;
    let min_ms = sorted_warm.first().copied().unwrap_or(cold_ms);
    let max_ms = sorted_warm.last().copied().unwrap_or(cold_ms);

    let threads_resolved = if opts.threads == 0 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    } else {
        opts.threads
    };

    let bench_json = JsonValue::Object(vec![
        (
            "input_file".to_string(),
            JsonValue::String(input.display().to_string()),
        ),
        ("runs".to_string(), JsonValue::UInt(opts.runs as u64)),
        (
            "threads".to_string(),
            JsonValue::UInt(threads_resolved as u64),
        ),
        ("cold_ms".to_string(), JsonValue::Float(cold_ms)),
        ("median_ms".to_string(), JsonValue::Float(median_ms)),
        ("min_ms".to_string(), JsonValue::Float(min_ms)),
        ("max_ms".to_string(), JsonValue::Float(max_ms)),
        (
            "warm_runs_ms".to_string(),
            JsonValue::Array(warm_times.into_iter().map(JsonValue::Float).collect()),
        ),
        ("estimates".to_string(), last_est),
    ]);

    let rendered = bench_json.to_pretty_string(2);
    write_json_output(opts.output.as_deref(), &rendered)?;
    if !opts.quiet || opts.output.is_none() {
        println!("{rendered}");
    }
    Ok(())
}

/// Multi-threaded Monte Carlo scaling benchmark across 1, 2, 4, 8 threads (configurable via
/// `--thread-counts`) recording single-thread vs multi-thread speedup and bit-for-bit parity.
fn cmd_scaling(args: &[String]) -> Result<(), MatchmedError> {
    let opts = parse_opts(args)?;
    let thread_counts = opts
        .thread_counts
        .clone()
        .unwrap_or_else(|| vec![1, 2, 4, 8]);
    let num_doctors = opts.doctors.unwrap_or(200).max(2);
    let num_hospitals = opts.hospitals.unwrap_or(40).max(1);
    let num_markets = opts.mc_markets.unwrap_or(2_000).max(1);
    let runs = opts.runs;

    let base_market_cfg = MarketGeneratorConfig {
        num_doctors,
        num_hospitals,
        total_slots: num_doctors,
        num_couples: 0,
        doctor_list_len: 15usize.min(num_hospitals),
        hospital_list_len: 50usize.min(num_doctors),
        couple_list_len: 25,
        doctor_common_weight: 0.5,
        hospital_common_weight: 0.5,
        colocation_bonus: 1.5,
        num_regions: 10,
        custom_quotas: None,
        hospital_quality: None,
        hospital_regions: None,
    };

    let available_cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);

    type ScalingSig = [u64; 5];
    struct ScalingRunOutcome {
        median_ms: f64,
        min_ms: f64,
        max_ms: f64,
        times: Vec<f64>,
        sig: ScalingSig,
    }

    // Ensure 1-thread baseline is always measured first for accurate speedup calculation.
    let mut baseline_ms: Option<f64> = None;
    let mut baseline_sig: Option<ScalingSig> = None;

    let run_for_threads = |t: usize| -> Result<ScalingRunOutcome, MatchmedError> {
        let cfg = MonteCarloConfig {
            market_config: base_market_cfg.clone(),
            num_markets,
            base_seed: opts.seed,
            num_threads: t,
            evaluate_truncation: true,
            truncation_side: TruncationSide::DoctorUnderHpda,
            truncation_retain_fraction: 0.75,
            truncation_sample_agents: 5,
            run_ttc_comparison: true,
        };
        let mut times = Vec::with_capacity(runs);
        let mut sig: ScalingSig = [0u64; 5];
        for _ in 0..runs {
            let rep = run_monte_carlo(&cfg)?;
            times.push(rep.wall_clock_ms);
            sig = [
                rep.dpda_doctor_rank.mean.to_bits(),
                rep.hpda_doctor_rank.mean.to_bits(),
                rep.core_fraction.mean.to_bits(),
                rep.ttc_doctor_rank.map_or(0, |m| m.mean.to_bits()),
                rep.dpda_vs_hpda_doctor_test.t_stat.to_bits(),
            ];
        }
        let mut sorted = times.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        let median_ms = quantile_type7(&sorted, 0.50)?;
        let min_ms = sorted.first().copied().unwrap_or(median_ms);
        let max_ms = sorted.last().copied().unwrap_or(median_ms);
        Ok(ScalingRunOutcome {
            median_ms,
            min_ms,
            max_ms,
            times,
            sig,
        })
    };

    if !thread_counts.contains(&1) {
        let base_out = run_for_threads(1)?;
        baseline_ms = Some(base_out.median_ms);
        baseline_sig = Some(base_out.sig);
    }

    let mut rows = Vec::with_capacity(thread_counts.len());
    let mut best_threads = 1usize;
    let mut best_median_ms = f64::INFINITY;
    let mut all_bit_exact = true;

    for &t in &thread_counts {
        let ScalingRunOutcome {
            median_ms,
            min_ms,
            max_ms,
            times,
            sig,
        } = run_for_threads(t)?;
        if t == 1 && baseline_ms.is_none() {
            baseline_ms = Some(median_ms);
            baseline_sig = Some(sig);
        }
        let ref_ms = baseline_ms.unwrap_or(median_ms);
        let speedup = if median_ms > 0.0 {
            ref_ms / median_ms
        } else {
            f64::NAN
        };
        let efficiency = speedup / (t as f64);
        let markets_per_sec = if median_ms > 0.0 {
            (num_markets as f64) / (median_ms / 1_000.0)
        } else {
            f64::NAN
        };
        let bit_exact = baseline_sig.is_none_or(|b| b == sig);
        if !bit_exact {
            all_bit_exact = false;
        }
        if median_ms < best_median_ms {
            best_median_ms = median_ms;
            best_threads = t;
        }
        rows.push(JsonValue::Object(vec![
            ("threads".to_string(), JsonValue::UInt(t as u64)),
            ("median_ms".to_string(), JsonValue::Float(median_ms)),
            ("min_ms".to_string(), JsonValue::Float(min_ms)),
            ("max_ms".to_string(), JsonValue::Float(max_ms)),
            ("speedup_vs_1t".to_string(), JsonValue::Float(speedup)),
            (
                "parallel_efficiency".to_string(),
                JsonValue::Float(efficiency),
            ),
            (
                "markets_per_sec".to_string(),
                JsonValue::Float(markets_per_sec),
            ),
            ("bit_exact_vs_1t".to_string(), JsonValue::Bool(bit_exact)),
            (
                "runs_ms".to_string(),
                JsonValue::Array(times.into_iter().map(JsonValue::Float).collect()),
            ),
        ]));
    }

    let t1_ms = baseline_ms.unwrap_or(best_median_ms);
    let max_speedup = if best_median_ms > 0.0 {
        t1_ms / best_median_ms
    } else {
        f64::NAN
    };

    let payload = JsonValue::Object(vec![
        (
            "benchmark".to_string(),
            JsonValue::String("monte_carlo_thread_scaling".to_string()),
        ),
        (
            "available_cores".to_string(),
            JsonValue::UInt(available_cores as u64),
        ),
        (
            "num_markets".to_string(),
            JsonValue::UInt(num_markets as u64),
        ),
        (
            "num_doctors".to_string(),
            JsonValue::UInt(num_doctors as u64),
        ),
        (
            "num_hospitals".to_string(),
            JsonValue::UInt(num_hospitals as u64),
        ),
        ("runs_per_point".to_string(), JsonValue::UInt(runs as u64)),
        ("seed".to_string(), JsonValue::UInt(opts.seed)),
        (
            "single_thread_median_ms".to_string(),
            JsonValue::Float(t1_ms),
        ),
        (
            "best_threads".to_string(),
            JsonValue::UInt(best_threads as u64),
        ),
        (
            "best_median_ms".to_string(),
            JsonValue::Float(best_median_ms),
        ),
        (
            "max_speedup_vs_1t".to_string(),
            JsonValue::Float(max_speedup),
        ),
        (
            "all_thread_counts_bit_exact".to_string(),
            JsonValue::Bool(all_bit_exact),
        ),
        ("scaling".to_string(), JsonValue::Array(rows)),
    ]);

    let rendered = payload.to_pretty_string(2);
    write_json_output(opts.output.as_deref(), &rendered)?;
    if !opts.quiet || opts.output.is_none() {
        println!("{rendered}");
    }
    Ok(())
}

fn cmd_demo() -> Result<(), MatchmedError> {
    let t0 = Instant::now();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1228);

    // 1. 1,000-doctor, 50-hospital residency market (DPDA vs HPDA vs TTC).
    let cfg = MarketGeneratorConfig {
        num_doctors: 1_000,
        num_hospitals: 50,
        total_slots: 1_000,
        num_couples: 50,
        doctor_list_len: 15,
        hospital_list_len: 100,
        couple_list_len: 25,
        doctor_common_weight: 0.4,
        hospital_common_weight: 0.4,
        colocation_bonus: 1.5,
        num_regions: 8,
        ..MarketGeneratorConfig::default()
    };
    let market = generate_random_market(&cfg, &mut rng)?;
    let core = compute_stable_core_bounds(&market)?;
    let stab_d = verify_stability(&market, &core.doctor_optimal.matching)?;
    let stab_h = verify_stability(&market, &core.hospital_optimal.matching)?;
    let ttc_sc = school_choice_ttc(&market)?;
    let ttc_pe = verify_school_choice_pareto_efficiency(&market, &ttc_sc.matching)?;
    let ttc_envy = verify_stability(&market, &ttc_sc.matching)?;

    // 2. Roth-Peranson couples residency match (1,000 doctors including 50 couples).
    let couples_mkt = generate_random_couples_market(&cfg, &mut rng)?;
    let rp_res = roth_peranson_match(&couples_mkt, &RothPeransonConfig::default())?;

    // 3. Shapley-Scarf / paired kidney exchange TTC (500 patient-donor pairs).
    let n_k = 500usize;
    let mut k_prefs = Vec::with_capacity(n_k);
    for i in 0..n_k {
        let mut list = Vec::with_capacity(12);
        let mut seen = [usize::MAX; 12];
        let mut len = 0usize;
        while len < 12 {
            let cand = rng.next_usize_bounded(n_k)?;
            if !seen[..len].contains(&cand) {
                seen[len] = cand;
                len += 1;
                list.push(cand);
            }
        }
        if !list.contains(&i) {
            list.push(i);
        }
        k_prefs.push(list);
    }
    let kidney_mkt = KidneyExchangeMarket::new(k_prefs, true)?;
    let kidney_res = shapley_scarf_ttc(&kidney_mkt)?;
    let kidney_pe = verify_ttc_pareto_efficiency(&kidney_mkt, &kidney_res.assignment)?;

    // 4. Parallel 500-market Monte Carlo thickness & strategic truncation study.
    let mc_cfg = MonteCarloConfig {
        market_config: MarketGeneratorConfig {
            num_doctors: 200,
            num_hospitals: 20,
            total_slots: 200,
            doctor_list_len: 12,
            hospital_list_len: 60,
            doctor_common_weight: 0.3,
            hospital_common_weight: 0.3,
            ..MarketGeneratorConfig::default()
        },
        num_markets: 500,
        base_seed: 2026_1228,
        num_threads: 0,
        evaluate_truncation: true,
        truncation_side: TruncationSide::DoctorUnderHpda,
        truncation_retain_fraction: 0.75,
        truncation_sample_agents: 4,
        run_ttc_comparison: true,
    };
    let mc = run_monte_carlo(&mc_cfg)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    println!("matchmed-rs {VERSION} — Pure Base Rust Two-Sided Market Matching Demo");
    println!("====================================================================");
    println!(
        "1. Gale-Shapley DA Core Lattice (N={}, M={}, Q={}):",
        market.num_doctors(),
        market.num_hospitals(),
        market.total_capacity()
    );
    println!(
        "   DPDA: matched={}/{} | doc_rank={:.3} | hosp_rank={:.3} | blocking_pairs={}",
        core.doctor_optimal.summary.matched_doctors,
        market.num_doctors(),
        core.doctor_optimal.summary.doctor_mean_rank,
        core.doctor_optimal.summary.hospital_mean_rank,
        stab_d.total_blocking_count()
    );
    println!(
        "   HPDA: matched={}/{} | doc_rank={:.3} | hosp_rank={:.3} | blocking_pairs={}",
        core.hospital_optimal.summary.matched_doctors,
        market.num_doctors(),
        core.hospital_optimal.summary.doctor_mean_rank,
        core.hospital_optimal.summary.hospital_mean_rank,
        stab_h.total_blocking_count()
    );
    println!(
        "   Core multiplicity: {:.4} | Rural Hospitals Theorem holds: {}",
        core.core_fraction_doctors, core.rural_hospitals_invariant_holds
    );
    println!(
        "2. Abdulkadiroglu-Sonmez School-Choice TTC (N={}, M={}):",
        market.num_doctors(),
        market.num_hospitals()
    );
    println!(
        "   doc_rank={:.3} | rounds={} | pareto_efficient={} | justified_envy_pairs={}",
        ttc_sc.summary.doctor_mean_rank,
        ttc_sc.rounds,
        ttc_pe,
        ttc_envy.single_blocking_pairs.len()
    );
    println!(
        "3. Roth-Peranson (1999) Couples Residency Match (N={}, K={} couples):",
        couples_mkt.num_doctors(),
        couples_mkt.num_couples()
    );
    println!(
        "   status={} | matched={} | doc_rank={:.3} | blocking_pairs={} | chain_steps={}",
        rp_status_str(rp_res.status),
        rp_res.summary.matched_doctors,
        rp_res.summary.doctor_mean_rank,
        rp_res.stability_report.total_blocking_count(),
        rp_res.trace.chain_steps
    );
    println!(
        "4. Shapley-Scarf / Kidney Exchange TTC (N={} patient-donor pairs):",
        kidney_mkt.num_agents()
    );
    println!(
        "   matched={}/{} | cycles={} | rounds={} | mean_rank={:.3} | pareto_efficient={}",
        kidney_res.total_matched,
        kidney_mkt.num_agents(),
        kidney_res.cycles.len(),
        kidney_res.rounds,
        kidney_res.mean_rank,
        kidney_pe
    );
    println!(
        "5. Parallel Monte Carlo ({} markets on {} threads, {:.2} ms):",
        mc.num_markets, mc.threads_used, mc.wall_clock_ms
    );
    println!(
        "   DPDA doc_rank={:.4} (SE {:.4}) | HPDA doc_rank={:.4} | core_frac={:.4} | stability={:.4}",
        mc.dpda_doctor_rank.mean,
        mc.dpda_doctor_rank.std_error,
        mc.hpda_doctor_rank.mean,
        mc.core_fraction.mean,
        mc.stability_pass_rate.rate
    );
    if let Some(tg) = mc.truncation_gain_rate {
        println!(
            "   Strategic truncation gain rate: {:.4} ({}/{}) | 95% Wilson CI [{:.4}, {:.4}]",
            tg.rate, tg.successes, tg.trials, tg.wilson_ci95_low, tg.wilson_ci95_high
        );
    }
    println!("Total demo elapsed: {} ms", format_f64_json(elapsed_ms));
    Ok(())
}

fn print_usage() {
    println!(
        "matchmed-cli {VERSION} — Two-Sided Market Matching Engine (Pure Base Rust)\n\
         \n\
         USAGE:\n\
           matchmed-cli <COMMAND> [OPTIONS]\n\
         \n\
         COMMANDS:\n\
           estimate   --input <csv> [--output <json>] [--assignments] [--quiet] [--threads N] [--doctors N] [--hospitals M] [--couples K] [--mc-markets B]\n\
                      Run full matching estimator (DPDA, HPDA, TTC, Roth-Peranson couples, parallel MC) on CSV data\n\
           parity     --input <csv> [--output <json>] [--quiet] [--threads N]\n\
                      Run exact parity verification suite (DA, Rothblum LP, TTC, couples, OLS/HC3/CR1) and write JSON\n\
           bench      --input <csv> [--runs 3] [--threads N] [--output <json>] [--quiet]\n\
                      Run cold + warm end-to-end benchmarks and report median/min/max ms + key estimates\n\
           scaling    [--mc-markets 2000] [--runs 3] [--thread-counts 1,2,4,8] [--doctors 200] [--hospitals 40] [--output <json>] [--quiet]\n\
                      Run multi-threaded Monte Carlo scaling benchmark (1, 2, 4, 8 threads) with bit-exact parity check\n\
           demo       Run self-contained synthetic matching & parallel Monte Carlo demonstration\n\
           info       Print crate capabilities and build metadata as JSON\n\
           da         Run Gale-Shapley Deferred Acceptance (doctor- or hospital-proposing)\n\
           couples    Run Roth-Peranson (1999) NRMP Couples Matching Algorithm\n\
           ttc        Run Shapley-Scarf / Abdulkadiroglu-Sonmez Top Trading Cycles\n\
           simulate   Run parallel Monte Carlo market-thickness & strategic-truncation study\n\
           help       Show this help message\n\
         \n\
         OPTIONS:\n\
           -h, --help     Print help information\n\
           -V, --version  Print version information"
    );
}

fn print_info_json() {
    let threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    println!(
        "{{\n  \"crate\": {},\n  \"version\": {},\n  \"dependencies\": 0,\n  \"available_threads\": {},\n  \"algorithms\": [\"dpda\", \"hpda\", \"rothblum_lp\", \"roth_peranson_couples\", \"shapley_scarf_ttc\", \"school_choice_ttc\", \"exact_stability_verifier\", \"parallel_monte_carlo\"]\n}}",
        escape_json_str("matchmed-cli"),
        escape_json_str(VERSION),
        threads
    );
}

fn run_cli(args: &[String]) -> Result<(), MatchmedError> {
    let Some(cmd) = args.get(1).map(String::as_str) else {
        print_usage();
        return Ok(());
    };
    let rest = if args.len() > 2 { &args[2..] } else { &[] };

    match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("matchmed-cli {VERSION}");
            Ok(())
        }
        "info" => {
            print_info_json();
            Ok(())
        }
        "estimate" => cmd_estimate(rest),
        "parity" => cmd_parity(rest),
        "bench" => cmd_bench(rest),
        "scaling" => cmd_scaling(rest),
        "demo" => cmd_demo(),
        "da" => {
            let side = rest.first().map(String::as_str).unwrap_or("doctor");
            let empty_market = Market::new(Vec::new(), Vec::new(), Vec::new())?;
            let res = match side {
                "hospital" => hospital_proposing_da(&empty_market)?,
                _ => doctor_proposing_da(&empty_market)?,
            };
            println!("{}", res.summary.to_json());
            Ok(())
        }
        "couples" => {
            let empty = CouplesMarket::new(
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )?;
            let res = roth_peranson_match(&empty, &RothPeransonConfig::default())?;
            println!("{}", res.to_json());
            Ok(())
        }
        "ttc" => {
            let mode = rest.first().map(String::as_str).unwrap_or("kidney");
            if mode == "school" {
                let empty = Market::new(Vec::new(), Vec::new(), Vec::new())?;
                let res = school_choice_ttc(&empty)?;
                println!("{}", res.summary.to_json());
            } else {
                let empty = KidneyExchangeMarket::new(Vec::new(), true)?;
                let res = shapley_scarf_ttc(&empty)?;
                println!("{}", res.to_json());
            }
            Ok(())
        }
        "simulate" => {
            let opts = parse_opts(rest)?;
            let cfg = MonteCarloConfig {
                num_threads: opts.threads,
                num_markets: opts
                    .mc_markets
                    .unwrap_or(MonteCarloConfig::default().num_markets),
                base_seed: opts.seed,
                ..MonteCarloConfig::default()
            };
            let rep = run_monte_carlo(&cfg)?;
            let rendered = rep.to_json();
            write_json_output(opts.output.as_deref(), &rendered)?;
            if !opts.quiet || opts.output.is_none() {
                println!("{rendered}");
            }
            Ok(())
        }
        other => Err(MatchmedError::InvalidParameter {
            name: "command",
            message: format!("unknown subcommand `{other}` (run `matchmed-cli --help`)"),
        }),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    match run_cli(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

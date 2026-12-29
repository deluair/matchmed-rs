//! Pure-std CSV, JSON, and empirical CMS dataset I/O utilities.
//!
//! Zero external dependencies: includes an RFC 4180 CSV parser, JSON string/number
//! formatters, and loaders for verified CMS empirical capacity and rate files.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::error::{MatchmedError, Result};
use crate::linalg::hamilton_apportion;

/// Parsed in-memory CSV table with header index lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column header names from the first line.
    pub headers: Vec<String>,
    /// Data rows (each row has one `String` entry per parsed field).
    pub rows: Vec<Vec<String>>,
    header_index: HashMap<String, usize>,
}

impl CsvTable {
    /// Parse RFC 4180 CSV text (supporting quoted fields, escaped `""`, and CRLF/LF).
    pub fn parse_str(content: &str) -> Result<Self> {
        let mut records = parse_csv_records(content)?;
        if records.is_empty() {
            return Err(MatchmedError::EmptyMarket {
                reason: "CSV input contains no header row".to_string(),
            });
        }
        let headers = records.remove(0);
        let mut header_index = HashMap::with_capacity(headers.len());
        for (idx, h) in headers.iter().enumerate() {
            header_index.insert(h.trim().to_string(), idx);
        }
        Ok(Self {
            headers,
            rows: records,
            header_index,
        })
    }

    /// Read and parse a CSV file from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)?;
        Self::parse_str(&content)
    }

    /// Look up column index by header name.
    #[must_use]
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.header_index.get(name).copied()
    }

    /// Read a string cell at `(row_idx, col_name)`.
    pub fn get_str(&self, row_idx: usize, col_name: &str) -> Result<&str> {
        let col = self
            .column_index(col_name)
            .ok_or_else(|| missing_col(col_name))?;
        let row = self
            .rows
            .get(row_idx)
            .ok_or_else(|| MatchmedError::DimensionMismatch {
                expected: format!("row index < {}", self.rows.len()),
                actual: row_idx.to_string(),
            })?;
        Ok(row.get(col).map(String::as_str).unwrap_or(""))
    }

    /// Parse an `f64` cell at `(row_idx, col_name)`.
    pub fn get_f64(&self, row_idx: usize, col_name: &str) -> Result<f64> {
        let col = self
            .column_index(col_name)
            .ok_or_else(|| missing_col(col_name))?;
        let s = self.get_str(row_idx, col_name)?.trim();
        s.parse::<f64>().map_err(|e| MatchmedError::ParseError {
            line: row_idx + 2,
            column: col + 1,
            message: format!("invalid f64 `{s}` in column `{col_name}`: {e}"),
        })
    }

    /// Parse an `i64` cell at `(row_idx, col_name)`.
    pub fn get_i64(&self, row_idx: usize, col_name: &str) -> Result<i64> {
        let col = self
            .column_index(col_name)
            .ok_or_else(|| missing_col(col_name))?;
        let s = self.get_str(row_idx, col_name)?.trim();
        s.parse::<i64>().map_err(|e| MatchmedError::ParseError {
            line: row_idx + 2,
            column: col + 1,
            message: format!("invalid i64 `{s}` in column `{col_name}`: {e}"),
        })
    }

    /// Parse an entire numeric column as `Vec<f64>`.
    pub fn column_f64(&self, col_name: &str) -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(self.rows.len());
        for i in 0..self.rows.len() {
            out.push(self.get_f64(i, col_name)?);
        }
        Ok(out)
    }

    /// Parse an entire integer column as `Vec<i64>`.
    pub fn column_i64(&self, col_name: &str) -> Result<Vec<i64>> {
        let mut out = Vec::with_capacity(self.rows.len());
        for i in 0..self.rows.len() {
            out.push(self.get_i64(i, col_name)?);
        }
        Ok(out)
    }
}

/// Fast streaming RFC 4180 CSV reader over any [`BufRead`] source.
///
/// Parses one record at a time without loading the full file into memory, supporting
/// quoted fields, embedded commas/newlines, and escaped `""`.
#[derive(Debug)]
pub struct CsvStreamReader<R: BufRead> {
    reader: R,
    headers: Vec<String>,
    header_index: HashMap<String, usize>,
    line_num: usize,
    buf: String,
}

impl CsvStreamReader<BufReader<File>> {
    /// Open a CSV file on disk for streaming record-by-record parsing.
    pub fn from_file(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        Self::new(BufReader::new(file))
    }
}

impl<R: BufRead> CsvStreamReader<R> {
    /// Initialize a streaming CSV reader by parsing the header record.
    pub fn new(mut reader: R) -> Result<Self> {
        let mut line_num = 1usize;
        let mut buf = String::new();
        let Some(headers) = read_next_csv_record(&mut reader, &mut buf, &mut line_num)? else {
            return Err(MatchmedError::EmptyMarket {
                reason: "CSV stream contains no header row".to_string(),
            });
        };
        let mut header_index = HashMap::with_capacity(headers.len());
        for (idx, h) in headers.iter().enumerate() {
            header_index.insert(h.trim().to_string(), idx);
        }
        Ok(Self {
            reader,
            headers,
            header_index,
            line_num,
            buf,
        })
    }

    /// Header column names.
    #[must_use]
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Look up column index by header name.
    #[must_use]
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.header_index.get(name).copied()
    }

    /// Read the next non-empty CSV data record (`Ok(None)` at EOF).
    pub fn next_record(&mut self) -> Result<Option<Vec<String>>> {
        read_next_csv_record(&mut self.reader, &mut self.buf, &mut self.line_num)
    }

    /// Extract a string slice from a streamed `record` by header column name.
    pub fn record_str<'a>(&self, record: &'a [String], col_name: &str) -> Result<&'a str> {
        let col = self
            .column_index(col_name)
            .ok_or_else(|| missing_col(col_name))?;
        Ok(record.get(col).map(String::as_str).unwrap_or(""))
    }

    /// Parse an `f64` field from a streamed `record` by header column name.
    pub fn record_f64(&self, record: &[String], col_name: &str) -> Result<f64> {
        let col = self
            .column_index(col_name)
            .ok_or_else(|| missing_col(col_name))?;
        let s = record.get(col).map(String::as_str).unwrap_or("").trim();
        s.parse::<f64>().map_err(|e| MatchmedError::ParseError {
            line: self.line_num.saturating_sub(1),
            column: col + 1,
            message: format!("invalid f64 `{s}` in column `{col_name}`: {e}"),
        })
    }

    /// Parse an `i64` field from a streamed `record` by header column name.
    pub fn record_i64(&self, record: &[String], col_name: &str) -> Result<i64> {
        let col = self
            .column_index(col_name)
            .ok_or_else(|| missing_col(col_name))?;
        let s = record.get(col).map(String::as_str).unwrap_or("").trim();
        s.parse::<i64>().map_err(|e| MatchmedError::ParseError {
            line: self.line_num.saturating_sub(1),
            column: col + 1,
            message: format!("invalid i64 `{s}` in column `{col_name}`: {e}"),
        })
    }
}

fn read_next_csv_record<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    line_num: &mut usize,
) -> Result<Option<Vec<String>>> {
    let mut record_text = String::new();
    let mut in_quotes = false;
    let start_line = *line_num;

    loop {
        buf.clear();
        let bytes = reader.read_line(buf)?;
        if bytes == 0 {
            if record_text.is_empty() {
                return Ok(None);
            }
            if in_quotes {
                return Err(MatchmedError::ParseError {
                    line: *line_num,
                    column: 1,
                    message: "unterminated quoted CSV field at EOF".to_string(),
                });
            }
            break;
        }
        if !in_quotes && record_text.is_empty() && buf.trim().is_empty() {
            *line_num += 1;
            continue;
        }
        for ch in buf.chars() {
            if ch == '"' {
                in_quotes = !in_quotes;
            }
        }
        record_text.push_str(buf);
        *line_num += 1;
        if !in_quotes {
            break;
        }
    }

    let mut parsed = parse_csv_records(&record_text).map_err(|err| match err {
        MatchmedError::ParseError {
            column, message, ..
        } => MatchmedError::ParseError {
            line: start_line,
            column,
            message,
        },
        other => other,
    })?;
    Ok(parsed.pop())
}

/// Low-level RFC 4180 CSV record splitter using byte-slice scanning for unquoted fields.
fn parse_csv_records(content: &str) -> Result<Vec<Vec<String>>> {
    let bytes = content.as_bytes();
    let len = bytes.len();
    let mut records: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut line_num: usize = 1;
    let mut i: usize = 0;

    while i < len {
        let mut field_is_empty_line_candidate = row.is_empty();
        if bytes[i] == b'"' {
            field_is_empty_line_candidate = false;
            i += 1;
            let mut field = String::new();
            let mut closed = false;
            let mut seg_start = i;
            while i < len {
                match bytes[i] {
                    b'"' => {
                        if i > seg_start {
                            field.push_str(&content[seg_start..i]);
                        }
                        if i + 1 < len && bytes[i + 1] == b'"' {
                            field.push('"');
                            i += 2;
                            seg_start = i;
                        } else {
                            i += 1;
                            closed = true;
                            break;
                        }
                    }
                    b'\n' => {
                        line_num += 1;
                        i += 1;
                    }
                    _ => {
                        i += 1;
                    }
                }
            }
            if !closed {
                return Err(MatchmedError::ParseError {
                    line: line_num,
                    column: row.len() + 1,
                    message: "unterminated quoted CSV field at EOF".to_string(),
                });
            }
            row.push(field);
            if i < len {
                match bytes[i] {
                    b',' => {
                        i += 1;
                        if i == len {
                            row.push(String::new());
                        }
                    }
                    b'\r' => {
                        i += 1;
                        if i < len && bytes[i] == b'\n' {
                            i += 1;
                        }
                        records.push(std::mem::take(&mut row));
                        line_num += 1;
                    }
                    b'\n' => {
                        i += 1;
                        records.push(std::mem::take(&mut row));
                        line_num += 1;
                    }
                    _ => {
                        // Trailing characters after closing quote: scan to delimiter.
                        let extra_start = i;
                        while i < len && bytes[i] != b',' && bytes[i] != b'\r' && bytes[i] != b'\n'
                        {
                            if bytes[i] == b'"' {
                                return Err(MatchmedError::ParseError {
                                    line: line_num,
                                    column: row.len(),
                                    message: "unexpected quote inside unquoted CSV field"
                                        .to_string(),
                                });
                            }
                            i += 1;
                        }
                        if let Some(last) = row.last_mut() {
                            last.push_str(&content[extra_start..i]);
                        }
                        if i < len && bytes[i] == b',' {
                            i += 1;
                            if i == len {
                                row.push(String::new());
                            }
                        } else if i < len {
                            if bytes[i] == b'\r' && i + 1 < len && bytes[i + 1] == b'\n' {
                                i += 2;
                            } else {
                                i += 1;
                            }
                            records.push(std::mem::take(&mut row));
                            line_num += 1;
                        }
                    }
                }
            }
        } else {
            let start = i;
            while i < len {
                match bytes[i] {
                    b',' | b'\r' | b'\n' => break,
                    b'"' => {
                        return Err(MatchmedError::ParseError {
                            line: line_num,
                            column: row.len() + 1,
                            message: "unexpected quote inside unquoted CSV field".to_string(),
                        });
                    }
                    _ => i += 1,
                }
            }
            if i == start && field_is_empty_line_candidate && (i == len || bytes[i] != b',') {
                // Skip empty line without allocating.
                if i < len {
                    if bytes[i] == b'\r' && i + 1 < len && bytes[i + 1] == b'\n' {
                        i += 2;
                    } else {
                        i += 1;
                    }
                    line_num += 1;
                }
                continue;
            }
            row.push(content[start..i].to_owned());
            if i < len {
                match bytes[i] {
                    b',' => {
                        i += 1;
                        if i == len {
                            row.push(String::new());
                        }
                    }
                    b'\r' => {
                        i += 1;
                        if i < len && bytes[i] == b'\n' {
                            i += 1;
                        }
                        records.push(std::mem::take(&mut row));
                        line_num += 1;
                    }
                    b'\n' => {
                        i += 1;
                        records.push(std::mem::take(&mut row));
                        line_num += 1;
                    }
                    _ => {}
                }
            }
        }
    }

    if !row.is_empty() && !(row.len() == 1 && row[0].is_empty()) {
        records.push(row);
    }

    Ok(records)
}

/// Empirical hospital/facility capacity record extracted from CMS provider utilization data.
#[derive(Debug, Clone, PartialEq)]
pub struct EmpiricalHospitalRecord {
    /// CMS provider identifier (`prvdr_id`).
    pub provider_id: String,
    /// Facility name (`prvdr_name`).
    pub provider_name: String,
    /// Two-letter U.S. state/territory code (`state`).
    pub state: String,
    /// Observed empirical volume weight (`tot_epsd_stay_cnt`).
    pub episode_stays: f64,
    /// Observed beneficiary average risk score (`bene_avg_risk_scre`), if present.
    pub avg_risk_score: Option<f64>,
    /// Apportioned integer residency quota assigned for the matching market.
    pub quota: usize,
    /// Assigned integer region ID derived deterministically from `state`.
    pub region_id: usize,
}

/// Empirical Transparency in Coverage (TiC) negotiated rate record from `cms_nppes_real.csv`.
#[derive(Debug, Clone, PartialEq)]
pub struct EmpiricalTicRateRecord {
    /// Payer organization name.
    pub payer: String,
    /// Billing code (e.g. CPT code).
    pub billing_code: String,
    /// Billing class (`professional` or `institutional`).
    pub billing_class: String,
    /// Negotiated reimbursement rate in USD.
    pub negotiated_rate: f64,
    /// Provider reference count reported in the MRF slice.
    pub n_provider_refs: usize,
}

/// Load empirical provider capacity rows from CMS `cms_hrrp_real.csv` and apportion `total_slots`
/// across up to `max_hospitals` facilities using Hamilton's largest-remainder method.
pub fn load_cms_hrrp_quotas(
    path: &Path,
    max_hospitals: usize,
    total_slots: usize,
) -> Result<Vec<EmpiricalHospitalRecord>> {
    if max_hospitals == 0 {
        return Err(MatchmedError::InvalidParameter {
            name: "max_hospitals",
            message: "max_hospitals must be >= 1".to_string(),
        });
    }
    let table = CsvTable::from_file(path)?;
    let idx_ctgry = table
        .column_index("smry_ctgry")
        .ok_or_else(|| missing_col("smry_ctgry"))?;
    let idx_id = table
        .column_index("prvdr_id")
        .ok_or_else(|| missing_col("prvdr_id"))?;
    let idx_name = table
        .column_index("prvdr_name")
        .ok_or_else(|| missing_col("prvdr_name"))?;
    let idx_state = table
        .column_index("state")
        .ok_or_else(|| missing_col("state"))?;
    let idx_stays = table
        .column_index("tot_epsd_stay_cnt")
        .ok_or_else(|| missing_col("tot_epsd_stay_cnt"))?;
    let idx_risk = table.column_index("bene_avg_risk_scre");

    let mut raw: Vec<EmpiricalHospitalRecord> = Vec::new();
    let mut state_map: HashMap<String, usize> = HashMap::new();

    for row in &table.rows {
        let ctgry = row.get(idx_ctgry).map(String::as_str).unwrap_or("");
        if ctgry != "PROVIDER" {
            continue;
        }
        let stays_str = row.get(idx_stays).map(String::as_str).unwrap_or("").trim();
        let Ok(stays) = stays_str.parse::<f64>() else {
            continue;
        };
        if !stays.is_finite() || stays <= 0.0 {
            continue;
        }
        let state = row
            .get(idx_state)
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let next_region = state_map.len();
        let region_id = *state_map.entry(state.clone()).or_insert(next_region);
        let avg_risk_score = idx_risk
            .and_then(|ci| row.get(ci))
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite());

        raw.push(EmpiricalHospitalRecord {
            provider_id: row.get(idx_id).cloned().unwrap_or_default(),
            provider_name: row.get(idx_name).cloned().unwrap_or_default(),
            state,
            episode_stays: stays,
            avg_risk_score,
            quota: 0,
            region_id,
        });
    }

    if raw.is_empty() {
        return Err(MatchmedError::EmptyMarket {
            reason: "no valid PROVIDER rows with positive episode stays found".to_string(),
        });
    }

    // Deterministically select the top `max_hospitals` providers by volume (tie-break by provider_id).
    raw.sort_by(|a, b| {
        b.episode_stays
            .total_cmp(&a.episode_stays)
            .then_with(|| a.provider_id.cmp(&b.provider_id))
    });
    raw.truncate(max_hospitals);

    let weights: Vec<f64> = raw.iter().map(|r| r.episode_stays).collect();
    let quotas = hamilton_apportion(&weights, total_slots, 1)?;
    for (rec, q) in raw.iter_mut().zip(quotas) {
        rec.quota = q;
    }

    Ok(raw)
}

/// Load empirical negotiated reimbursement rates from `cms_nppes_real.csv`.
pub fn load_cms_tic_rates(
    path: &Path,
    max_rows: Option<usize>,
) -> Result<Vec<EmpiricalTicRateRecord>> {
    let table = CsvTable::from_file(path)?;
    let idx_payer = table
        .column_index("payer")
        .ok_or_else(|| missing_col("payer"))?;
    let idx_code = table
        .column_index("billing_code")
        .ok_or_else(|| missing_col("billing_code"))?;
    let idx_class = table
        .column_index("billing_class")
        .ok_or_else(|| missing_col("billing_class"))?;
    let idx_rate = table
        .column_index("negotiated_rate")
        .ok_or_else(|| missing_col("negotiated_rate"))?;
    let idx_refs = table
        .column_index("n_provider_refs")
        .ok_or_else(|| missing_col("n_provider_refs"))?;

    let limit = max_rows.unwrap_or(table.rows.len());
    let mut out = Vec::with_capacity(limit.min(table.rows.len()));
    for (row_idx, row) in table.rows.iter().enumerate() {
        if out.len() >= limit {
            break;
        }
        let rate_str = row.get(idx_rate).map(String::as_str).unwrap_or("").trim();
        let rate = rate_str
            .parse::<f64>()
            .map_err(|e| MatchmedError::ParseError {
                line: row_idx + 2,
                column: idx_rate + 1,
                message: format!("invalid negotiated_rate `{rate_str}`: {e}"),
            })?;
        if !rate.is_finite() || rate < 0.0 {
            continue;
        }
        let refs_str = row.get(idx_refs).map(String::as_str).unwrap_or("1").trim();
        let n_refs = refs_str.parse::<f64>().unwrap_or(1.0).max(0.0) as usize;
        out.push(EmpiricalTicRateRecord {
            payer: row.get(idx_payer).cloned().unwrap_or_default(),
            billing_code: row.get(idx_code).cloned().unwrap_or_default(),
            billing_class: row.get(idx_class).cloned().unwrap_or_default(),
            negotiated_rate: rate,
            n_provider_refs: n_refs,
        });
    }
    if out.is_empty() {
        return Err(MatchmedError::EmptyMarket {
            reason: "no valid negotiated rate rows found".to_string(),
        });
    }
    Ok(out)
}

/// Auto-detect and load empirical hospital capacities from either CMS HRRP (`cms_hrrp_real.csv`)
/// or a generic `(provider_id/hospital_id, quota/capacity/provider_count)` CSV, apportioning
/// `total_slots` across up to `max_hospitals` facilities via Hamilton's largest-remainder method.
pub fn load_hospital_quotas_auto(
    path: &Path,
    max_hospitals: usize,
    total_slots: usize,
) -> Result<Vec<EmpiricalHospitalRecord>> {
    if max_hospitals == 0 {
        return Err(MatchmedError::InvalidParameter {
            name: "max_hospitals",
            message: "max_hospitals must be >= 1".to_string(),
        });
    }
    let mut stream = CsvStreamReader::from_file(path)?;
    if stream.column_index("tot_epsd_stay_cnt").is_some()
        && stream.column_index("smry_ctgry").is_some()
    {
        return load_cms_hrrp_quotas(path, max_hospitals, total_slots);
    }

    let weight_col = [
        "quota",
        "capacity",
        "provider_count",
        "n_provider_refs",
        "weight",
    ]
    .into_iter()
    .find(|&c| stream.column_index(c).is_some())
    .ok_or_else(|| missing_col("tot_epsd_stay_cnt or quota/capacity/provider_count"))?;
    let id_col = [
        "prvdr_id",
        "provider_id",
        "hospital_id",
        "id",
        "billing_code",
    ]
    .into_iter()
    .find(|&c| stream.column_index(c).is_some());
    let state_col = ["state", "region"]
        .into_iter()
        .find(|&c| stream.column_index(c).is_some());

    let mut raw: Vec<EmpiricalHospitalRecord> = Vec::new();
    let mut state_map: HashMap<String, usize> = HashMap::new();
    let mut row_num = 0usize;

    while let Some(rec) = stream.next_record()? {
        row_num += 1;
        let Ok(w) = stream.record_f64(&rec, weight_col) else {
            continue;
        };
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        let pid = match id_col {
            Some(c) => stream.record_str(&rec, c)?.trim().to_string(),
            None => format!("H{row_num:05}"),
        };
        let st = match state_col {
            Some(c) => stream.record_str(&rec, c)?.trim().to_string(),
            None => "US".to_string(),
        };
        let next_reg = state_map.len();
        let region_id = *state_map.entry(st.clone()).or_insert(next_reg);
        raw.push(EmpiricalHospitalRecord {
            provider_id: pid.clone(),
            provider_name: pid,
            state: st,
            episode_stays: w,
            avg_risk_score: None,
            quota: 0,
            region_id,
        });
    }

    if raw.is_empty() {
        return Err(MatchmedError::EmptyMarket {
            reason: "no positive quota weight rows found in CSV".to_string(),
        });
    }
    raw.sort_by(|a, b| {
        b.episode_stays
            .total_cmp(&a.episode_stays)
            .then_with(|| a.provider_id.cmp(&b.provider_id))
    });
    raw.truncate(max_hospitals);
    let weights: Vec<f64> = raw.iter().map(|r| r.episode_stays).collect();
    let quotas = hamilton_apportion(&weights, total_slots, 1)?;
    for (rec, q) in raw.iter_mut().zip(quotas) {
        rec.quota = q;
    }
    Ok(raw)
}

/// Escape an arbitrary UTF-8 string into a valid JSON string literal (including outer quotes).
#[must_use]
pub fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Format an `f64` for strict RFC 8259 JSON output (`null` if `NaN` or infinite)
/// while preserving full 53-bit IEEE-754 precision without truncating small `p`-values.
#[must_use]
pub fn format_f64_json(val: f64) -> String {
    if !val.is_finite() {
        return "null".to_string();
    }
    if val == 0.0 {
        return "0".to_string();
    }
    let abs = val.abs();
    if !(1e-4..1e15).contains(&abs) {
        format!("{val:.16e}")
    } else {
        format!("{val}")
    }
}

/// Zero-dependency JSON value tree for deterministic RFC 8259 serialization.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON signed integer.
    Int(i64),
    /// JSON unsigned integer.
    UInt(u64),
    /// JSON IEEE-754 floating-point number (serialized as `null` if non-finite).
    Float(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object preserving insertion order.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serialize this value to compact RFC 8259 JSON.
    #[must_use]
    pub fn to_compact_string(&self) -> String {
        let mut out = String::new();
        self.write_fmt(&mut out, None, 0);
        out
    }

    /// Serialize this value to pretty-printed RFC 8259 JSON with `indent` spaces per level.
    #[must_use]
    pub fn to_pretty_string(&self, indent: usize) -> String {
        let mut out = String::new();
        self.write_fmt(&mut out, Some(indent), 0);
        out
    }

    fn write_fmt(&self, out: &mut String, indent: Option<usize>, depth: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(v) => out.push_str(&v.to_string()),
            Self::UInt(v) => out.push_str(&v.to_string()),
            Self::Float(v) => out.push_str(&format_f64_json(*v)),
            Self::String(s) => out.push_str(&escape_json_str(s)),
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(sp) = indent {
                        out.push('\n');
                        for _ in 0..((depth + 1) * sp) {
                            out.push(' ');
                        }
                    }
                    item.write_fmt(out, indent, depth + 1);
                }
                if let Some(sp) = indent {
                    out.push('\n');
                    for _ in 0..(depth * sp) {
                        out.push(' ');
                    }
                }
                out.push(']');
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(sp) = indent {
                        out.push('\n');
                        for _ in 0..((depth + 1) * sp) {
                            out.push(' ');
                        }
                    }
                    out.push_str(&escape_json_str(k));
                    out.push(':');
                    if indent.is_some() {
                        out.push(' ');
                    }
                    v.write_fmt(out, indent, depth + 1);
                }
                if let Some(sp) = indent {
                    out.push('\n');
                    for _ in 0..(depth * sp) {
                        out.push(' ');
                    }
                }
                out.push('}');
            }
        }
    }
}

fn missing_col(name: &str) -> MatchmedError {
    MatchmedError::ParseError {
        line: 1,
        column: 0,
        message: format!("required CSV column `{name}` not found in header"),
    }
}

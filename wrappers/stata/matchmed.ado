*! version 0.1.0  29dec2026  Md Deluair Hossen
*! Zero-dependency Stata wrapper for pure-Rust `matchmed-cli` (matchmed-rs).
*!
*! Wraps `matchmed-cli` via temporary CSV + `shell`, parses RFC 8259 JSON in
*! pure built-in Mata (zero SSC packages), and stores all scalar estimates in
*! BOTH `e()` and `r()` (plus optional `generate()` doctor-assignment columns).
*!
*! Syntax:
*!   matchmed [estimate|parity|bench|simulate] [using filename] [if] [in] [,
*!       bin(path) side(varname) agentid(varname) quota(varname) prefs(varname)
*!       threads(#) doctors(#) hospitals(#) couples(#) mcmarkets(#) seed(str)
*!       runs(#) assignments generate(namelist) replace noisily]
*!
*! Quick examples:
*!   adopath ++ "wrappers/stata"
*!   matchmed using "benchmarks/data/parity.csv"
*!   display "DPDA rank = " e(dpda_doctor_mean_rank) " | core = " r(core_fraction)
*!
*!   * From an in-memory Stata dataset with columns (side, agent_id, quota, prefs):
*!   matchmed, generate(dpda_h hpda_h ttc_h) replace

program define matchmed, eclass
    version 15.0
    syntax [anything(name=subcmd id="subcommand")] [using/] [if] [in] [, ///
        Bin(string) ///
        Side(varname) ///
        Agentid(varname) ///
        Quota(varname) ///
        Prefs(varname) ///
        Threads(integer 0) ///
        Doctors(integer 0) ///
        Hospitals(integer 0) ///
        Couples(integer -1) ///
        Mcmarkets(integer 0) ///
        Seed(string) ///
        Runs(integer 3) ///
        Assignments ///
        Generate(namelist min=1 max=3) ///
        Replace ///
        NOIsily ///
    ]

    local subcmd = strlower(strtrim(`"`subcmd'"'))
    if `"`subcmd'"' == "" {
        local subcmd "estimate"
    }
    if !inlist(`"`subcmd'"', "estimate", "parity", "bench", "simulate") {
        di as error `"matchmed: unknown subcommand "`subcmd'" (expected estimate, parity, bench, or simulate)"'
        exit 198
    }

    * Validate generate() options early before invoking matchmed-cli.
    local gen_dpda ""
    local gen_hpda ""
    local gen_ttc ""
    if `"`generate'"' != "" {
        if `"`using'"' != "" {
            di as error "matchmed: generate() requires an in-memory dataset (cannot be combined with using)"
            exit 198
        }
        if !inlist(`"`subcmd'"', "estimate", "parity") {
            di as error "matchmed: generate() is only supported for estimate and parity subcommands"
            exit 198
        }
        local ngen : word count `generate'
        local gen_dpda : word 1 of `generate'
        if `ngen' >= 2 {
            local gen_hpda : word 2 of `generate'
        }
        if `ngen' >= 3 {
            local gen_ttc : word 3 of `generate'
        }
        if "`replace'" == "" {
            foreach v of local generate {
                confirm new variable `v'
            }
        }
        local assignments "assignments"
    }

    * Locate compiled matchmed-cli binary.
    _matchmed_find_bin, bin(`"`bin'"')
    local cli_bin `"`r(cli_bin)'"'

    * Determine input CSV path (either `using` file or temporary export of current dataset).
    local side_col = cond(`"`side'"' != "", `"`side'"', "side")
    local id_col   = cond(`"`agentid'"' != "", `"`agentid'"', "agent_id")
    local q_col    = cond(`"`quota'"' != "", `"`quota'"', "quota")
    local p_col    = cond(`"`prefs'"' != "", `"`prefs'"', "prefs")

    tempfile csv_in json_out err_log
    local touse_var ""
    local in_path ""

    if `"`subcmd'"' != "simulate" {
        if `"`using'"' != "" {
            confirm file `"`using'"'
            local in_path `"`using'"'
        }
        else {
            marksample touse, novarlist
            local touse_var "`touse'"
            quietly count if `touse'
            if r(N) == 0 {
                di as error "matchmed: no observations in active dataset"
                exit 2000
            }
            preserve
            quietly keep if `touse'
            if `"`side'`agentid'`quota'`prefs'"' != "" {
                confirm variable `side_col' `id_col' `q_col' `p_col'
                keep `side_col' `id_col' `q_col' `p_col'
                tempvar __mm_s __mm_id __mm_q __mm_p
                rename `side_col' `__mm_s'
                rename `id_col'   `__mm_id'
                rename `q_col'    `__mm_q'
                rename `p_col'    `__mm_p'
                rename `__mm_s'   side
                rename `__mm_id'  agent_id
                rename `__mm_q'   quota
                rename `__mm_p'   prefs
            }
            quietly export delimited using `"`csv_in'"', replace
            restore
            local in_path `"`csv_in'"'
        }
    }

    * Assemble CLI arguments.
    local cli_args `"`subcmd'"'
    if `"`subcmd'"' != "simulate" {
        local cli_args `"`cli_args' --input "`in_path'""'
    }
    local cli_args `"`cli_args' --output "`json_out'" --quiet"'
    if `threads' > 0 {
        local cli_args `"`cli_args' --threads `threads'"'
    }
    if `doctors' > 0 {
        local cli_args `"`cli_args' --doctors `doctors'"'
    }
    if `hospitals' > 0 {
        local cli_args `"`cli_args' --hospitals `hospitals'"'
    }
    if `couples' >= 0 {
        local cli_args `"`cli_args' --couples `couples'"'
    }
    if `mcmarkets' > 0 {
        local cli_args `"`cli_args' --mc-markets `mcmarkets'"'
    }
    if `"`seed'"' != "" {
        local cli_args `"`cli_args' --seed `seed'"'
    }
    if `"`subcmd'"' == "bench" {
        local cli_args `"`cli_args' --runs `runs'"'
    }
    if `"`subcmd'"' == "estimate" & "`assignments'" != "" {
        local cli_args `"`cli_args' --assignments"'
    }

    * Execute Rust engine via shell (extra outer quotes on Windows cmd.exe).
    if c(os) == "Windows" {
        if "`noisily'" != "" {
            shell ""`cli_bin'" `cli_args' 2> "`err_log'""
        }
        else {
            quietly shell ""`cli_bin'" `cli_args' 2> "`err_log'""
        }
    }
    else {
        if "`noisily'" != "" {
            shell "`cli_bin'" `cli_args' 2> "`err_log'"
        }
        else {
            quietly shell "`cli_bin'" `cli_args' 2> "`err_log'"
        }
    }

    * Create target assignment variables only after binary execution succeeds.
    if `"`generate'"' != "" {
        capture confirm file `"`json_out'"'
        if _rc == 0 {
            foreach v of local generate {
                if "`replace'" != "" {
                    capture drop `v'
                }
                quietly generate long `v' = .
            }
        }
    }

    * Parse JSON in Mata and populate e() scalars, macros, matrices, and variables.
    ereturn clear
    tempname mm_scal mm_mat
    local mm_loc "__mm_loc_val"

    mata: _matchmed_ingest_json( ///
        `"`json_out'"', ///
        `"`err_log'"', ///
        "`mm_scal'", ///
        "`mm_mat'", ///
        "`mm_loc'", ///
        "`gen_dpda'", ///
        "`gen_hpda'", ///
        "`gen_ttc'", ///
        "`touse_var'", ///
        "`side_col'", ///
        "`id_col'" ///
    )

    if missing(e(N)) & !missing(e(num_doctors)) {
        ereturn scalar N = e(num_doctors)
    }
    ereturn local cmd "matchmed"
    ereturn local cmdline `"matchmed `0'"'
    ereturn local subcmd `"`subcmd'"'
    ereturn local cli_bin `"`cli_bin'"'

    * Concise formatted summary table.
    di as text _newline "{hline 66}"
    di as text "matchmed-rs (pure-Rust engine via matchmed-cli)  " ///
        as result "[`subcmd']"
    di as text "{hline 66}"
    if !missing(e(num_doctors)) {
        local q_show = cond(!missing(e(total_capacity)), e(total_capacity), e(total_slots))
        di as text "Doctors: " as result %10.0fc e(num_doctors) ///
            as text "   Hospitals: " as result %8.0fc e(num_hospitals) ///
            as text "   Slots: " as result %10.0fc `q_show'
    }
    if !missing(e(dpda_doctor_mean_rank)) {
        di as text "DPDA  mean doc rank: " as result %9.4f e(dpda_doctor_mean_rank) ///
            as text "   hosp rank: " as result %9.4f e(dpda_hospital_mean_rank) ///
            as text "   blocks: " as result %6.0f e(dpda_blocking_pairs)
        di as text "HPDA  mean doc rank: " as result %9.4f e(hpda_doctor_mean_rank) ///
            as text "   hosp rank: " as result %9.4f e(hpda_hospital_mean_rank) ///
            as text "   blocks: " as result %6.0f e(hpda_blocking_pairs)
        di as text "Core fraction:       " as result %9.4f e(core_fraction) ///
            as text "   Rural Hosp:" as result %9.0f e(rural_hospitals_invariant_holds) ///
            as text "   TTC rk: " as result %6.3f e(ttc_doctor_mean_rank)
    }
    if !missing(e(num_markets)) & `"`subcmd'"' == "simulate" {
        di as text "Monte Carlo markets: " as result %9.0fc e(num_markets) ///
            as text "   Threads:   " as result %9.0f e(threads_used) ///
            as text "   Time:   " as result %6.2f e(wall_clock_ms) as text " ms"
    }
    else if !missing(e(elapsed_ms)) {
        di as text "Rust elapsed time:   " as result %9.3f e(elapsed_ms) as text " ms"
    }
    di as text "{hline 66}"

    * Mirror all e() scalars and macros into r() as the final r-class call.
    _matchmed_export_r
end

program define _matchmed_find_bin, rclass
    version 15.0
    syntax [, Bin(string)]

    local exe "matchmed-cli"
    if c(os) == "Windows" {
        local exe "matchmed-cli.exe"
    }

    if `"`bin'"' != "" {
        capture confirm file `"`bin'"'
        if _rc != 0 {
            di as error `"matchmed: specified binary not found: `bin'"'
            exit 601
        }
        return local cli_bin `"`bin'"'
        exit
    }

    local env_cli : environment MATCHMED_CLI
    local env_bin : environment MATCHMED_BIN
    local env_ctd : environment CARGO_TARGET_DIR

    local cands ""
    if `"`env_cli'"' != "" {
        local cands `"`cands' `"`env_cli'"'"'
    }
    if `"`env_bin'"' != "" {
        local cands `"`cands' `"`env_bin'"'"'
    }
    if `"`env_ctd'"' != "" {
        local cands `"`cands' `"`env_ctd'/release/`exe'"' `"`env_ctd'/debug/`exe'"'"'
    }
    local cands `"`cands' `"target/release/`exe'"' `"target/debug/`exe'"' `"../target/release/`exe'"' `"../../target/release/`exe'"'"'

    local found ""
    foreach cand of local cands {
        capture confirm file `"`cand'"'
        if _rc == 0 {
            local found `"`cand'"'
            continue, break
        }
    }

    if `"`found'"' == "" {
        local found `"`exe'"'
    }
    return local cli_bin `"`found'"'
end

program define _matchmed_export_r, rclass
    version 15.0
    local snames : e(scalars)
    foreach s of local snames {
        return scalar `s' = e(`s')
    }
    local mnames : e(macros)
    foreach m of local mnames {
        if !inlist("`m'", "cmd", "cmdline", "properties") {
            return local `m' `"`e(`m')'"'
        }
    }
end

* -----------------------------------------------------------------------------
* Zero-dependency Mata RFC 8259 JSON parser & Stata e() / variable populator
* -----------------------------------------------------------------------------
version 15.0
mata:
mata set matastrict on

struct _MatchmedJsonBuf {
    real rowvector b
    real scalar n
    real scalar pos
}

void _mm_skip_ws(struct _MatchmedJsonBuf scalar st)
{
    real scalar c
    while (st.pos <= st.n) {
        c = st.b[st.pos]
        if (c == 32 | c == 9 | c == 10 | c == 13) {
            st.pos = st.pos + 1
        }
        else {
            break
        }
    }
}

string scalar _mm_parse_string(struct _MatchmedJsonBuf scalar st)
{
    real rowvector out
    real scalar cap, len, c, esc, code, k, d
    string scalar hex

    if (st.pos > st.n | st.b[st.pos] != 34) {
        _error(3498, "matchmed JSON parser: expected opening quote")
    }
    st.pos = st.pos + 1
    cap = 64
    out = J(1, cap, 0)
    len = 0

    while (st.pos <= st.n) {
        c = st.b[st.pos]
        st.pos = st.pos + 1
        if (c == 34) {
            return(len > 0 ? char(out[1..len]) : "")
        }
        if (c == 92) {
            if (st.pos > st.n) _error(3498, "matchmed JSON parser: truncated escape")
            esc = st.b[st.pos]
            st.pos = st.pos + 1
            if (esc == 34)       c = 34
            else if (esc == 92)  c = 92
            else if (esc == 47)  c = 47
            else if (esc == 98)  c = 8
            else if (esc == 102) c = 12
            else if (esc == 110) c = 10
            else if (esc == 114) c = 13
            else if (esc == 116) c = 9
            else if (esc == 117) {
                if (st.pos + 3 > st.n) _error(3498, "matchmed JSON parser: truncated unicode escape")
                hex = char(st.b[st.pos..(st.pos + 3)])
                st.pos = st.pos + 4
                code = 0
                for (k = 1; k <= 4; k++) {
                    d = ascii(substr(hex, k, 1))
                    if (d >= 48 & d <= 57)       code = code * 16 + (d - 48)
                    else if (d >= 65 & d <= 70)  code = code * 16 + (d - 55)
                    else if (d >= 97 & d <= 102) code = code * 16 + (d - 87)
                }
                c = (code >= 0 & code <= 127 ? code : 63)
            }
            else {
                c = esc
            }
        }
        if (len + 1 > cap) {
            out = out, J(1, cap, 0)
            cap = cols(out)
        }
        len = len + 1
        out[len] = c
    }
    _error(3498, "matchmed JSON parser: unterminated string")
}

real scalar _mm_parse_number(struct _MatchmedJsonBuf scalar st)
{
    real scalar start, c
    string scalar tok

    start = st.pos
    while (st.pos <= st.n) {
        c = st.b[st.pos]
        if ((c >= 48 & c <= 57) | c == 45 | c == 43 | c == 46 | c == 69 | c == 101) {
            st.pos = st.pos + 1
        }
        else {
            break
        }
    }
    tok = char(st.b[start..(st.pos - 1)])
    return(strtoreal(tok))
}

void _mm_skip_value(struct _MatchmedJsonBuf scalar st)
{
    real scalar c
    string scalar dummy
    _mm_skip_ws(st)
    if (st.pos > st.n) return
    c = st.b[st.pos]
    if (c == 34) {
        dummy = _mm_parse_string(st)
    }
    else if (c == 123) {
        st.pos = st.pos + 1
        _mm_skip_ws(st)
        if (st.pos <= st.n & st.b[st.pos] == 125) {
            st.pos = st.pos + 1
            return
        }
        while (st.pos <= st.n) {
            _mm_skip_ws(st)
            dummy = _mm_parse_string(st)
            _mm_skip_ws(st)
            if (st.pos <= st.n & st.b[st.pos] == 58) st.pos = st.pos + 1
            _mm_skip_value(st)
            _mm_skip_ws(st)
            if (st.pos <= st.n & st.b[st.pos] == 44) {
                st.pos = st.pos + 1
            }
            else if (st.pos <= st.n & st.b[st.pos] == 125) {
                st.pos = st.pos + 1
                return
            }
            else {
                break
            }
        }
    }
    else if (c == 91) {
        st.pos = st.pos + 1
        _mm_skip_ws(st)
        if (st.pos <= st.n & st.b[st.pos] == 93) {
            st.pos = st.pos + 1
            return
        }
        while (st.pos <= st.n) {
            _mm_skip_value(st)
            _mm_skip_ws(st)
            if (st.pos <= st.n & st.b[st.pos] == 44) {
                st.pos = st.pos + 1
            }
            else if (st.pos <= st.n & st.b[st.pos] == 93) {
                st.pos = st.pos + 1
                return
            }
            else {
                break
            }
        }
    }
    else if (c == 116) {
        st.pos = st.pos + 4
    }
    else if (c == 102) {
        st.pos = st.pos + 5
    }
    else if (c == 110) {
        st.pos = st.pos + 4
    }
    else {
        (void) _mm_parse_number(st)
    }
}

real colvector _mm_parse_num_array(struct _MatchmedJsonBuf scalar st, real scalar ok)
{
    real colvector vec
    real scalar cap, len, c, v

    ok = 1
    st.pos = st.pos + 1
    _mm_skip_ws(st)
    if (st.pos <= st.n & st.b[st.pos] == 93) {
        st.pos = st.pos + 1
        return(J(0, 1, .))
    }

    cap = 64
    vec = J(cap, 1, .)
    len = 0

    while (st.pos <= st.n) {
        _mm_skip_ws(st)
        if (st.pos > st.n) _error(3498, "matchmed JSON parser: unexpected EOF in array")
        c = st.b[st.pos]
        if (c == 110) {
            st.pos = st.pos + 4
            v = .
        }
        else if (c == 116) {
            st.pos = st.pos + 4
            v = 1
        }
        else if (c == 102) {
            st.pos = st.pos + 5
            v = 0
        }
        else if ((c >= 48 & c <= 57) | c == 45) {
            v = _mm_parse_number(st)
        }
        else {
            ok = 0
            _mm_skip_value(st)
            v = .
        }

        if (len + 1 > cap) {
            vec = vec \ J(cap, 1, .)
            cap = rows(vec)
        }
        len = len + 1
        vec[len] = v

        _mm_skip_ws(st)
        if (st.pos <= st.n & st.b[st.pos] == 44) {
            st.pos = st.pos + 1
        }
        else if (st.pos <= st.n & st.b[st.pos] == 93) {
            st.pos = st.pos + 1
            break
        }
        else {
            _error(3498, "matchmed JSON parser: malformed array")
        }
    }
    return(len > 0 ? vec[1..len] : J(0, 1, .))
}

string scalar _mm_stata_name(string scalar raw)
{
    real rowvector bytes, out
    real scalar i, n, c, k
    string scalar s

    bytes = ascii(raw)
    n = cols(bytes)
    out = J(1, n, 95)
    for (i = 1; i <= n; i++) {
        c = bytes[i]
        if ((c >= 65 & c <= 90) | (c >= 97 & c <= 122) | (c >= 48 & c <= 57) | c == 95) {
            out[i] = c
        }
    }
    s = (n > 0 ? char(out) : "val")
    if (ascii(substr(s, 1, 1)) >= 48 & ascii(substr(s, 1, 1)) <= 57) {
        s = "_" + s
    }
    k = strlen(s)
    if (k > 32) {
        s = substr(s, 1, 32)
    }
    return(s)
}

void _mm_post_scalar(string scalar key, real scalar val, string scalar tmpscal)
{
    string scalar skey
    skey = _mm_stata_name(key)
    st_numscalar(tmpscal, val)
    stata("ereturn scalar " + skey + " = scalar(" + tmpscal + ")")
}

void _mm_post_local(string scalar key, string scalar sval, string scalar tmploc)
{
    string scalar skey, cmd
    skey = _mm_stata_name(key)
    st_local(tmploc, sval)
    cmd = "ereturn local " + skey + " " + char(96) + char(34) + char(96) + tmploc + char(39) + char(34) + char(39)
    stata(cmd)
}

void _mm_post_matrix(string scalar key, real colvector vec, string scalar tmpmat)
{
    string scalar skey
    if (rows(vec) == 0 | rows(vec) > 800) {
        return
    }
    skey = _mm_stata_name(key)
    st_matrix(tmpmat, vec)
    stata("ereturn matrix " + skey + " = " + tmpmat)
}

void _mm_store_match_var(
    string scalar varname,
    real colvector match_vec,
    string scalar touse_var,
    string scalar side_col,
    string scalar id_col
)
{
    string colvector sides
    real colvector ids, out
    real scalar i, nobs, idx
    string scalar sd

    if (varname == "" | touse_var == "") {
        return
    }
    if (!st_isstrvar(side_col)) {
        _error(109, "matchmed: side() variable must be a string variable when using generate()")
    }
    sides = st_sdata(., side_col, touse_var)
    ids = st_data(., id_col, touse_var)
    nobs = rows(ids)
    out = J(nobs, 1, .)
    for (i = 1; i <= nobs; i++) {
        sd = strlower(strtrim(sides[i]))
        if (sd == "doctor" | sd == "d" | sd == "applicant" | sd == "student") {
            idx = ids[i] + 1
            if (!missing(idx) & idx >= 1 & idx <= rows(match_vec)) {
                out[i] = match_vec[idx]
            }
        }
    }
    st_store(., varname, touse_var, out)
}

void _mm_parse_nested_obj(
    struct _MatchmedJsonBuf scalar st,
    string scalar prefix,
    string scalar tmpscal,
    string scalar tmploc
)
{
    string scalar k, pfx, fkey, sval
    real scalar c, v

    if (prefix == "truncation_unmatch_risk_rate")      pfx = "trunc_unmatch"
    else if (prefix == "truncation_gain_rate")         pfx = "trunc_gain"
    else if (prefix == "truncation_mean_rank_gain")    pfx = "trunc_rank_gain"
    else if (prefix == "ttc_justified_envy_pairs")     pfx = "ttc_envy"
    else if (prefix == "dpda_vs_hpda_doctor_test")     pfx = "diff_da"
    else if (prefix == "dpda_vs_ttc_doctor_test")      pfx = "diff_ttc"
    else if (prefix == "stability_pass_rate")          pfx = "stab_pass"
    else                                               pfx = prefix

    st.pos = st.pos + 1
    _mm_skip_ws(st)
    if (st.pos <= st.n & st.b[st.pos] == 125) {
        st.pos = st.pos + 1
        return
    }
    while (st.pos <= st.n) {
        _mm_skip_ws(st)
        k = _mm_parse_string(st)
        _mm_skip_ws(st)
        if (st.pos <= st.n & st.b[st.pos] == 58) st.pos = st.pos + 1
        _mm_skip_ws(st)
        if (st.pos > st.n) _error(3498, "matchmed JSON parser: unexpected EOF in nested object")
        fkey = (pfx == "estimates" ? k : pfx + "_" + k)
        c = st.b[st.pos]
        if (c == 34) {
            sval = _mm_parse_string(st)
            _mm_post_local(fkey, sval, tmploc)
        }
        else if (c == 116) {
            st.pos = st.pos + 4
            _mm_post_scalar(fkey, 1, tmpscal)
        }
        else if (c == 102) {
            st.pos = st.pos + 5
            _mm_post_scalar(fkey, 0, tmpscal)
        }
        else if (c == 110) {
            st.pos = st.pos + 4
            _mm_post_scalar(fkey, ., tmpscal)
        }
        else if ((c >= 48 & c <= 57) | c == 45) {
            v = _mm_parse_number(st)
            _mm_post_scalar(fkey, v, tmpscal)
        }
        else {
            _mm_skip_value(st)
        }

        _mm_skip_ws(st)
        if (st.pos <= st.n & st.b[st.pos] == 44) {
            st.pos = st.pos + 1
        }
        else if (st.pos <= st.n & st.b[st.pos] == 125) {
            st.pos = st.pos + 1
            return
        }
        else {
            _error(3498, "matchmed JSON parser: malformed nested object")
        }
    }
}

void _matchmed_ingest_json(
    string scalar json_path,
    string scalar err_path,
    string scalar tmpscal,
    string scalar tmpmat,
    string scalar tmploc,
    string scalar gen_dpda,
    string scalar gen_hpda,
    string scalar gen_ttc,
    string scalar touse_var,
    string scalar side_col,
    string scalar id_col
)
{
    string colvector lines, err_lines
    string scalar text, key, sval
    struct _MatchmedJsonBuf scalar st
    real scalar c, v, ok, n_val
    real colvector vec

    if (!fileexists(json_path)) {
        if (fileexists(err_path)) {
            err_lines = cat(err_path)
            if (rows(err_lines) > 0) {
                errprintf("%s\n", invtokens(err_lines', char(10)))
            }
        }
        _error(198, "matchmed-cli did not produce JSON output; verify binary path with bin()")
    }

    lines = cat(json_path)
    if (rows(lines) == 0) {
        if (fileexists(err_path)) {
            err_lines = cat(err_path)
            if (rows(err_lines) > 0) {
                errprintf("%s\n", invtokens(err_lines', char(10)))
            }
        }
        _error(198, "matchmed-cli produced empty JSON output")
    }

    text = invtokens(lines', char(10))
    st.b = ascii(text)
    st.n = cols(st.b)
    st.pos = 1

    _mm_skip_ws(st)
    if (st.pos > st.n | st.b[st.pos] != 123) {
        _error(3498, "matchmed JSON parser: expected top-level JSON object")
    }
    st.pos = st.pos + 1
    _mm_skip_ws(st)
    if (st.pos <= st.n & st.b[st.pos] == 125) {
        return
    }

    n_val = .
    while (st.pos <= st.n) {
        _mm_skip_ws(st)
        key = _mm_parse_string(st)
        _mm_skip_ws(st)
        if (st.pos > st.n | st.b[st.pos] != 58) {
            _error(3498, "matchmed JSON parser: expected ':' after object key")
        }
        st.pos = st.pos + 1
        _mm_skip_ws(st)
        if (st.pos > st.n) _error(3498, "matchmed JSON parser: unexpected EOF after ':'")
        c = st.b[st.pos]

        if (c == 34) {
            sval = _mm_parse_string(st)
            _mm_post_local(key, sval, tmploc)
        }
        else if (c == 116) {
            st.pos = st.pos + 4
            _mm_post_scalar(key, 1, tmpscal)
        }
        else if (c == 102) {
            st.pos = st.pos + 5
            _mm_post_scalar(key, 0, tmpscal)
        }
        else if (c == 110) {
            st.pos = st.pos + 4
            _mm_post_scalar(key, ., tmpscal)
        }
        else if ((c >= 48 & c <= 57) | c == 45) {
            v = _mm_parse_number(st)
            _mm_post_scalar(key, v, tmpscal)
            if (key == "num_doctors") {
                n_val = v
            }
            else if (key == "num_markets" & missing(n_val)) {
                n_val = v
            }
        }
        else if (c == 91) {
            ok = 1
            vec = _mm_parse_num_array(st, ok)
            if (ok) {
                if (key == "dpda_doctor_match" & gen_dpda != "") {
                    _mm_store_match_var(gen_dpda, vec, touse_var, side_col, id_col)
                }
                else if (key == "hpda_doctor_match" & gen_hpda != "") {
                    _mm_store_match_var(gen_hpda, vec, touse_var, side_col, id_col)
                }
                else if (key == "ttc_doctor_match" & gen_ttc != "") {
                    _mm_store_match_var(gen_ttc, vec, touse_var, side_col, id_col)
                }
                _mm_post_matrix(key, vec, tmpmat)
            }
        }
        else if (c == 123) {
            _mm_parse_nested_obj(st, key, tmpscal, tmploc)
        }
        else {
            _mm_skip_value(st)
        }

        _mm_skip_ws(st)
        if (st.pos <= st.n & st.b[st.pos] == 44) {
            st.pos = st.pos + 1
        }
        else if (st.pos <= st.n & st.b[st.pos] == 125) {
            st.pos = st.pos + 1
            break
        }
        else {
            _error(3498, "matchmed JSON parser: expected ',' or '}' at top level")
        }
    }

    if (!missing(n_val)) {
        _mm_post_scalar("N", n_val, tmpscal)
    }
}
end

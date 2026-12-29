use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_matchmed-cli")
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "matchmed_cli_test_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_explicit_market_csv(path: &Path) {
    let content = "\
side,agent_id,quota,prefs
doctor,0,0,0;1;2
doctor,1,0,1;2;0
doctor,2,0,2;0;1
doctor,3,0,0;2;1
hospital,0,1,1;2;0;3
hospital,1,2,2;0;1;3
hospital,2,1,0;1;2;3
";
    fs::write(path, content).expect("write explicit market csv");
}

fn write_empirical_quota_csv(path: &Path) {
    let content = "\
hospital_id,state,quota
H001,NY,12
H002,CA,18
H003,TX,10
H004,MA,15
H005,IL,10
H006,WA,15
";
    fs::write(path, content).expect("write empirical quota csv");
}

#[test]
fn cli_help_version_and_info_succeed() {
    let help = Command::new(cli_bin()).arg("--help").output().unwrap();
    assert!(help.status.success());
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("matchmed-cli"));
    assert!(help_out.contains("estimate"));
    assert!(help_out.contains("parity"));
    assert!(help_out.contains("bench"));
    assert!(help_out.contains("scaling"));
    assert!(help_out.contains("demo"));

    let ver = Command::new(cli_bin()).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).contains("matchmed-cli"));

    let info = Command::new(cli_bin()).arg("info").output().unwrap();
    assert!(info.status.success());
    let info_out = String::from_utf8_lossy(&info.stdout);
    assert!(info_out.contains("\"dependencies\": 0"));
    assert!(info_out.contains("\"dpda\""));
}

#[test]
fn cli_demo_runs_and_reports_zero_blocking_pairs() {
    let out = Command::new(cli_bin()).arg("demo").output().unwrap();
    assert!(
        out.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Gale-Shapley DA Core Lattice"));
    assert!(stdout.contains("blocking_pairs=0"));
    assert!(stdout.contains("Rural Hospitals Theorem holds: true"));
    assert!(stdout.contains("pareto_efficient=true"));
    assert!(stdout.contains("Parallel Monte Carlo"));
}

#[test]
fn cli_estimate_explicit_csv_and_writes_output_json() {
    let tmp = TempDir::new("estimate_explicit");
    let csv_path = tmp.file("explicit.csv");
    let json_path = tmp.file("out/estimate.json");
    write_explicit_market_csv(&csv_path);

    let out = Command::new(cli_bin())
        .args([
            "estimate",
            "--input",
            csv_path.to_str().unwrap(),
            "--output",
            json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "estimate explicit failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let file_json = fs::read_to_string(&json_path).expect("read output json");
    assert_eq!(stdout.trim(), file_json.trim());
    assert!(file_json.contains("\"mode\": \"explicit_market\""));
    assert!(file_json.contains("\"dpda_blocking_pairs\": 0"));
    assert!(file_json.contains("\"hpda_blocking_pairs\": 0"));
    assert!(file_json.contains("\"ttc_pareto_efficient\": true"));
    assert!(file_json.contains("\"rural_hospitals_invariant_holds\": true"));
    assert!(!file_json.contains("\"dpda_doctor_match\""));
}

#[test]
fn cli_estimate_assignments_and_quiet_flags() {
    let tmp = TempDir::new("estimate_assignments");
    let csv_path = tmp.file("explicit.csv");
    let json_path = tmp.file("out/estimate_assign.json");
    write_explicit_market_csv(&csv_path);

    let out = Command::new(cli_bin())
        .args([
            "estimate",
            "--input",
            csv_path.to_str().unwrap(),
            "--output",
            json_path.to_str().unwrap(),
            "--assignments",
            "--quiet",
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "estimate --assignments --quiet failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stdout.is_empty(),
        "expected empty stdout with --quiet --output"
    );
    let file_json = fs::read_to_string(&json_path).expect("read output json");
    assert!(file_json.contains("\"dpda_doctor_match\""));
    assert!(file_json.contains("\"hpda_doctor_match\""));
    assert!(file_json.contains("\"ttc_doctor_match\""));
    assert!(file_json.contains("\"dpda_blocking_pairs\": 0"));

    // Empirical quota mode with --assignments also emits couples_doctor_match and hospital_quotas.
    let emp_csv = tmp.file("quotas.csv");
    let emp_json = tmp.file("emp_assign.json");
    write_empirical_quota_csv(&emp_csv);
    let out_emp = Command::new(cli_bin())
        .args([
            "estimate",
            "--input",
            emp_csv.to_str().unwrap(),
            "--output",
            emp_json.to_str().unwrap(),
            "--doctors",
            "40",
            "--hospitals",
            "6",
            "--couples",
            "2",
            "--mc-markets",
            "8",
            "--threads",
            "2",
            "--assignments",
            "--quiet",
        ])
        .output()
        .unwrap();
    assert!(out_emp.status.success());
    assert!(out_emp.stdout.is_empty());
    let emp_text = fs::read_to_string(&emp_json).expect("read empirical assign json");
    assert!(emp_text.contains("\"hospital_quotas\""));
    assert!(emp_text.contains("\"dpda_doctor_match\""));
    assert!(emp_text.contains("\"couples_doctor_match\""));
}

#[test]
fn cli_estimate_empirical_quotas_and_parallel_mc() {
    let tmp = TempDir::new("estimate_empirical");
    let csv_path = tmp.file("quotas.csv");
    let json_path = tmp.file("emp_est.json");
    write_empirical_quota_csv(&csv_path);

    let out = Command::new(cli_bin())
        .args([
            "estimate",
            "--input",
            csv_path.to_str().unwrap(),
            "--output",
            json_path.to_str().unwrap(),
            "--doctors",
            "80",
            "--hospitals",
            "6",
            "--couples",
            "4",
            "--mc-markets",
            "16",
            "--threads",
            "2",
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "estimate empirical failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let file_json = fs::read_to_string(&json_path).expect("read empirical json");
    assert!(file_json.contains("\"mode\": \"empirical_nrmp_residency_match\""));
    assert!(file_json.contains("\"threads_used\": 2"));
    assert!(file_json.contains("\"dpda_blocking_pairs\": 0"));
    assert!(file_json.contains("\"hpda_blocking_pairs\": 0"));
    assert!(file_json.contains("\"couples_blocking_pairs\": 0"));
    assert!(
        file_json.contains("\"mc_stability_pass_rate\": 1\n")
            || file_json.contains("\"mc_stability_pass_rate\": 1,")
    );
}

#[test]
fn cli_parity_passes_all_exact_checks() {
    let tmp = TempDir::new("parity");
    let csv_path = tmp.file("quotas.csv");
    let json_path = tmp.file("parity.json");
    write_empirical_quota_csv(&csv_path);

    let out = Command::new(cli_bin())
        .args([
            "parity",
            "--input",
            csv_path.to_str().unwrap(),
            "--doctors",
            "60",
            "--hospitals",
            "6",
            "--couples",
            "3",
            "--threads",
            "2",
            "--output",
            json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "parity failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let file_json = fs::read_to_string(&json_path).expect("read parity json");
    assert!(file_json.contains("\"dpda_blocking_pairs\": 0"));
    assert!(file_json.contains("\"hpda_blocking_pairs\": 0"));
    assert!(file_json.contains("\"rural_hospitals_invariant_holds\": true"));
    assert!(file_json.contains("\"rothblum_lp_dpda_exact_parity\": true"));
    assert!(file_json.contains("\"rothblum_lp_hpda_exact_parity\": true"));
    assert!(file_json.contains("\"ttc_pareto_efficient\": true"));
    assert!(file_json.contains("\"couples_blocking_pairs\": 0"));
    assert!(file_json.contains("\"roth_1984_cycle_detected\": true"));
    assert!(file_json.contains("\"kidney_ttc_pareto_efficient\": true"));
    assert!(file_json.contains("\"dpda_doctor_match\""));
}

#[test]
fn cli_bench_runs_cold_and_warm_iterations() {
    let tmp = TempDir::new("bench");
    let csv_path = tmp.file("quotas.csv");
    let json_path = tmp.file("bench.json");
    write_empirical_quota_csv(&csv_path);

    let out = Command::new(cli_bin())
        .args([
            "bench",
            "--input",
            csv_path.to_str().unwrap(),
            "--runs",
            "2",
            "--doctors",
            "40",
            "--hospitals",
            "6",
            "--couples",
            "2",
            "--mc-markets",
            "8",
            "--threads",
            "2",
            "--output",
            json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let file_json = fs::read_to_string(&json_path).expect("read bench json");
    assert!(file_json.contains("\"runs\": 2"));
    assert!(file_json.contains("\"threads\": 2"));
    assert!(file_json.contains("\"cold_ms\":"));
    assert!(file_json.contains("\"median_ms\":"));
    assert!(file_json.contains("\"warm_runs_ms\":"));
    assert!(file_json.contains("\"estimates\":"));
}

#[test]
fn cli_scaling_benchmark_measures_multithread_speedup_and_bit_exact_parity() {
    let tmp = TempDir::new("scaling");
    let json_path = tmp.file("scaling.json");

    let out = Command::new(cli_bin())
        .args([
            "scaling",
            "--mc-markets",
            "32",
            "--runs",
            "2",
            "--doctors",
            "60",
            "--hospitals",
            "12",
            "--thread-counts",
            "1,2,4",
            "--output",
            json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "scaling failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let file_json = fs::read_to_string(&json_path).expect("read scaling json");
    assert!(file_json.contains("\"benchmark\": \"monte_carlo_thread_scaling\""));
    assert!(file_json.contains("\"single_thread_median_ms\":"));
    assert!(file_json.contains("\"max_speedup_vs_1t\":"));
    assert!(file_json.contains("\"all_thread_counts_bit_exact\": true"));
    assert!(file_json.contains("\"threads\": 1"));
    assert!(file_json.contains("\"threads\": 2"));
    assert!(file_json.contains("\"threads\": 4"));
}

#[test]
fn cli_auxiliary_subcommands_succeed() {
    for args in [
        &["da", "doctor"][..],
        &["da", "hospital"][..],
        &["couples"][..],
        &["ttc", "kidney"][..],
        &["ttc", "school"][..],
        &["simulate", "--mc-markets", "8", "--threads", "2"][..],
    ] {
        let out = Command::new(cli_bin()).args(args).output().unwrap();
        assert!(
            out.status.success(),
            "subcommand {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.trim_start().starts_with('{'));
    }
}

#[test]
fn cli_invalid_arguments_and_missing_inputs_return_nonzero_exit() {
    let cases: &[&[&str]] = &[
        &["unknown-subcommand"],
        &["estimate"],
        &["parity"],
        &["bench"],
        &["estimate", "--unknown-flag"],
        &["estimate", "--input"],
        &[
            "estimate",
            "--input",
            "/nonexistent/path/does_not_exist.csv",
        ],
        &["estimate", "--threads", "not_a_number"],
        &["bench", "--runs", "0"],
        &["scaling", "--thread-counts", "0"],
        &["simulate", "--seed", "bad_seed"],
    ];

    for args in cases {
        let out = Command::new(cli_bin()).args(*args).output().unwrap();
        assert!(
            !out.status.success(),
            "expected non-zero exit for args {:?}, got {:?}",
            args,
            out.status
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected diagnostic error message on stderr for {:?}, got {:?}",
            args,
            stderr
        );
    }

    // Duplicate agent_id row in explicit market CSV must fail with diagnostic error.
    let tmp = TempDir::new("dup_explicit");
    let dup_csv = tmp.file("dup.csv");
    fs::write(
        &dup_csv,
        "side,agent_id,quota,prefs\ndoctor,0,0,0\ndoctor,0,0,0\nhospital,0,1,0\n",
    )
    .expect("write dup csv");
    let out = Command::new(cli_bin())
        .args(["estimate", "--input", dup_csv.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("duplicate explicit market row"));
}

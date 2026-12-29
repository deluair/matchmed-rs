#!/usr/bin/env python3
"""Parity & speedup comparator between Rust matchmed-cli (--release) and independent Python/NumPy oracle."""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
FLOAT_TOL = 1e-12


def find_rust_bin() -> list[str]:
    target_dir = os.environ.get("CARGO_TARGET_DIR", "").strip()
    candidates = []
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "matchmed-cli")
    candidates.append(REPO_ROOT / "target" / "release" / "matchmed-cli")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return [str(cand)]
    return ["cargo", "run", "--release", "--bin", "matchmed-cli", "--"]


def run_cmd_json(cmd: list[str]) -> tuple[dict[str, Any], float]:
    """Run subprocess, parse stdout JSON, and report child peak RSS in MiB (via /usr/bin/time -l on macOS)."""
    if sys.platform == "darwin" and Path("/usr/bin/time").is_file():
        proc = subprocess.run(
            ["/usr/bin/time", "-l", *cmd],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        rss_mb = float("nan")
        for line in proc.stderr.splitlines():
            if "maximum resident set size" in line:
                parts = line.strip().split()
                if parts and parts[0].isdigit():
                    rss_mb = float(parts[0]) / (1024.0 * 1024.0)
                    break
        return json.loads(proc.stdout), rss_mb

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    usage = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    rss_mb = float(usage) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    return json.loads(proc.stdout), rss_mb


def compare_exact(
    checks: list[dict[str, Any]], label: str, rust_val: Any, py_val: Any
) -> bool:
    ok = rust_val == py_val
    checks.append(
        {"metric": label, "kind": "exact", "rust": rust_val, "python": py_val, "pass": ok}
    )
    return ok


def compare_float(
    checks: list[dict[str, Any]],
    label: str,
    rust_val: float,
    py_val: float,
    tol: float = FLOAT_TOL,
) -> tuple[bool, float]:
    if math.isnan(rust_val) and math.isnan(py_val):
        diff = 0.0
        ok = True
    else:
        diff = abs(float(rust_val) - float(py_val))
        ok = math.isfinite(diff) and diff <= tol
    checks.append(
        {
            "metric": label,
            "kind": "float",
            "rust": rust_val,
            "python": py_val,
            "abs_diff": diff,
            "tol": tol,
            "pass": ok,
        }
    )
    return ok, diff


def compare_vector(
    checks: list[dict[str, Any]], label: str, rust_vec: list[Any], py_vec: list[Any]
) -> bool:
    if len(rust_vec) != len(py_vec):
        checks.append(
            {
                "metric": label,
                "kind": "vector",
                "length_rust": len(rust_vec),
                "length_python": len(py_vec),
                "mismatches": max(len(rust_vec), len(py_vec)),
                "pass": False,
            }
        )
        return False
    mismatches = sum(1 for a, b in zip(rust_vec, py_vec) if a != b)
    ok = mismatches == 0
    checks.append(
        {
            "metric": label,
            "kind": "vector",
            "length": len(rust_vec),
            "mismatches": mismatches,
            "pass": ok,
        }
    )
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Rust matchmed-cli vs Python/NumPy oracle")
    parser.add_argument("--parity-csv", type=Path, default=DATA_DIR / "parity.csv")
    parser.add_argument("--scale-csv", type=Path, default=DATA_DIR / "scale.csv")
    parser.add_argument("--python-json", type=Path, default=REPO_ROOT / "benchmarks" / "python_results.json")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    rust_bin = find_rust_bin()

    # 1. Execute independent Python oracle script fresh so results are always live.
    py_cmd = [
        sys.executable,
        str(REPO_ROOT / "benchmarks" / "bench_python.py"),
        "--parity-csv",
        str(args.parity_csv),
        "--scale-csv",
        str(args.scale_csv),
        "--output",
        str(args.python_json),
        "--runs",
        str(args.runs),
    ]
    subprocess.run(py_cmd, cwd=str(REPO_ROOT), check=True, stdout=subprocess.DEVNULL)
    py_data = json.loads(args.python_json.read_text(encoding="utf-8"))

    # 2. Execute Rust matchmed-cli parity on parity.csv, bench on parity.csv, and bench on scale.csv.
    rust_parity, rust_parity_rss_mb = run_cmd_json(
        [*rust_bin, "parity", "--input", str(args.parity_csv)]
    )
    rust_parity_bench, _ = run_cmd_json(
        [*rust_bin, "bench", "--input", str(args.parity_csv), "--runs", str(args.runs)]
    )
    rust_scale_bench, rust_scale_rss_mb = run_cmd_json(
        [*rust_bin, "bench", "--input", str(args.scale_csv), "--runs", str(args.runs)]
    )

    checks: list[dict[str, Any]] = []
    max_abs_diff = 0.0

    # --- Parity dataset checks (exact matching vectors + scalars + Rust internal checks) ---
    py_par = py_data["parity"]["estimates"]
    for key in (
        "num_doctors",
        "num_hospitals",
        "total_capacity",
        "dpda_matched_doctors",
        "dpda_proposals",
        "hpda_proposals",
        "dpda_blocking_pairs",
        "hpda_blocking_pairs",
        "ttc_rounds",
        "ttc_justified_envy_pairs",
    ):
        compare_exact(checks, f"parity.{key}", rust_parity[key], py_par[key])

    for key in ("rural_hospitals_invariant_holds", "ttc_pareto_efficient"):
        compare_exact(checks, f"parity.{key}", rust_parity[key], py_par[key])
        compare_exact(checks, f"parity.{key}_is_true", rust_parity[key], True)

    compare_exact(checks, "parity.dpda_zero_blocking_pairs", rust_parity["dpda_blocking_pairs"], 0)
    compare_exact(checks, "parity.hpda_zero_blocking_pairs", rust_parity["hpda_blocking_pairs"], 0)

    for key in (
        "dpda_doctor_mean_rank",
        "dpda_hospital_mean_rank",
        "hpda_doctor_mean_rank",
        "hpda_hospital_mean_rank",
        "core_fraction",
        "ttc_doctor_mean_rank",
    ):
        _, diff = compare_float(checks, f"parity.{key}", rust_parity[key], py_par[key])
        max_abs_diff = max(max_abs_diff, diff)

    for vec_key in ("dpda_doctor_match", "hpda_doctor_match", "ttc_doctor_match"):
        compare_vector(checks, f"parity.{vec_key}", rust_parity[vec_key], py_par[vec_key])

    # Cross-check canonical Shapley-Scarf kidney TTC fixture & Rust internal exactness checks.
    py_kid = py_data["kidney_ttc_fixture"]
    compare_exact(checks, "parity.kidney_ttc_total_matched", rust_parity["kidney_ttc_total_matched"], py_kid["total_matched"])
    compare_exact(checks, "parity.kidney_ttc_rounds", rust_parity["kidney_ttc_rounds"], py_kid["rounds"])
    _, diff = compare_float(checks, "parity.kidney_ttc_mean_rank", rust_parity["kidney_ttc_mean_rank"], py_kid["mean_rank"])
    max_abs_diff = max(max_abs_diff, diff)

    for bkey in (
        "rothblum_lp_dpda_exact_parity",
        "rothblum_lp_hpda_exact_parity",
        "roth_1984_cycle_detected",
        "kidney_ttc_pareto_efficient",
    ):
        compare_exact(checks, f"parity.rust_{bkey}", rust_parity[bkey], True)

    # --- Scale dataset checks ---
    rs_sc = rust_scale_bench["estimates"]
    py_sc = py_data["scale"]["estimates"]

    for key in (
        "num_doctors",
        "num_hospitals",
        "total_capacity",
        "dpda_matched_doctors",
        "dpda_proposals",
        "hpda_matched_doctors",
        "hpda_proposals",
        "dpda_blocking_pairs",
        "hpda_blocking_pairs",
        "ttc_rounds",
        "ttc_justified_envy_pairs",
    ):
        compare_exact(checks, f"scale.{key}", rs_sc[key], py_sc[key])

    for key in ("rural_hospitals_invariant_holds", "ttc_pareto_efficient"):
        compare_exact(checks, f"scale.{key}", rs_sc[key], py_sc[key])
        compare_exact(checks, f"scale.{key}_is_true", rs_sc[key], True)

    compare_exact(checks, "scale.dpda_zero_blocking_pairs", rs_sc["dpda_blocking_pairs"], 0)
    compare_exact(checks, "scale.hpda_zero_blocking_pairs", rs_sc["hpda_blocking_pairs"], 0)

    for key in (
        "dpda_doctor_mean_rank",
        "dpda_hospital_mean_rank",
        "hpda_doctor_mean_rank",
        "hpda_hospital_mean_rank",
        "core_fraction",
        "ttc_doctor_mean_rank",
    ):
        _, diff = compare_float(checks, f"scale.{key}", rs_sc[key], py_sc[key])
        max_abs_diff = max(max_abs_diff, diff)

    # --- Optional cross-oracle verification against StataNow & R result artifacts ---
    extra_oracles: dict[str, Any] = {}
    for oracle_name, fname, par_key, scl_key in (
        ("stata", "stata_results.json", "parity_metrics", "scale_key_estimates"),
        ("r", "r_results.json", "parity_metrics", "scale_metrics"),
    ):
        fpath = REPO_ROOT / "benchmarks" / fname
        if not fpath.is_file():
            continue
        odata = json.loads(fpath.read_text(encoding="utf-8"))
        o_par = odata[par_key]
        o_scl = odata[scl_key]
        for key in (
            "num_doctors",
            "num_hospitals",
            "total_capacity",
            "dpda_matched_doctors",
            "dpda_proposals",
            "hpda_matched_doctors",
            "hpda_proposals",
            "dpda_blocking_pairs",
            "hpda_blocking_pairs",
            "ttc_rounds",
            "ttc_justified_envy_pairs",
            "rural_hospitals_invariant_holds",
            "ttc_pareto_efficient",
        ):
            compare_exact(checks, f"{oracle_name}.parity.{key}", rust_parity.get(key, py_par[key]), o_par[key])
        for key in (
            "dpda_doctor_mean_rank",
            "dpda_hospital_mean_rank",
            "hpda_doctor_mean_rank",
            "hpda_hospital_mean_rank",
            "core_fraction",
            "ttc_doctor_mean_rank",
        ):
            _, diff = compare_float(checks, f"{oracle_name}.parity.{key}", rust_parity[key], o_par[key])
            max_abs_diff = max(max_abs_diff, diff)
        for vec_key in ("dpda_doctor_match", "hpda_doctor_match", "ttc_doctor_match"):
            compare_vector(checks, f"{oracle_name}.parity.{vec_key}", rust_parity[vec_key], o_par[vec_key])
        for key in (
            "num_doctors",
            "num_hospitals",
            "total_capacity",
            "dpda_matched_doctors",
            "dpda_proposals",
            "hpda_matched_doctors",
            "hpda_proposals",
            "dpda_blocking_pairs",
            "hpda_blocking_pairs",
            "ttc_rounds",
            "ttc_justified_envy_pairs",
            "rural_hospitals_invariant_holds",
            "ttc_pareto_efficient",
        ):
            compare_exact(checks, f"{oracle_name}.scale.{key}", rs_sc[key], o_scl[key])
        for key in (
            "dpda_doctor_mean_rank",
            "dpda_hospital_mean_rank",
            "hpda_doctor_mean_rank",
            "hpda_hospital_mean_rank",
            "core_fraction",
            "ttc_doctor_mean_rank",
        ):
            _, diff = compare_float(checks, f"{oracle_name}.scale.{key}", rs_sc[key], o_scl[key])
            max_abs_diff = max(max_abs_diff, diff)
        if "kidney_ttc_fixture" in odata:
            o_kid = odata["kidney_ttc_fixture"]
            compare_exact(checks, f"{oracle_name}.kidney.total_matched", rust_parity["kidney_ttc_total_matched"], o_kid["total_matched"])
            compare_exact(checks, f"{oracle_name}.kidney.rounds", rust_parity["kidney_ttc_rounds"], o_kid["rounds"])
            _, diff = compare_float(checks, f"{oracle_name}.kidney.mean_rank", rust_parity["kidney_ttc_mean_rank"], o_kid["mean_rank"])
            max_abs_diff = max(max_abs_diff, diff)
        extra_oracles[oracle_name] = {
            "parity_ms": odata.get("parity_ms"),
            "scale_ms_median": odata.get("scale_ms_median"),
        }

    failed = [c for c in checks if not c["pass"]]
    all_pass = len(failed) == 0

    rust_par_ms = float(rust_parity_bench["median_ms"])
    py_par_ms = float(py_data["parity"]["median_ms"])
    rust_sc_ms = float(rust_scale_bench["median_ms"])
    py_sc_ms = float(py_data["scale"]["median_ms"])

    summary = {
        "parity_pass": all_pass,
        "total_checks": len(checks),
        "failed_checks": len(failed),
        "max_abs_diff": max_abs_diff,
        "float_tolerance": FLOAT_TOL,
        "rust_binary": " ".join(rust_bin),
        "timings_ms": {
            "parity": {
                "rust_cold_ms": rust_parity_bench["cold_ms"],
                "rust_median_ms": rust_par_ms,
                "python_cold_ms": py_data["parity"]["cold_ms"],
                "python_median_ms": py_par_ms,
                "speedup_python_over_rust": (py_par_ms / rust_par_ms) if rust_par_ms > 0 else float("nan"),
                "rust_peak_rss_mb": rust_parity_rss_mb,
            },
            "scale": {
                "rust_cold_ms": rust_scale_bench["cold_ms"],
                "rust_median_ms": rust_sc_ms,
                "rust_min_ms": rust_scale_bench["min_ms"],
                "rust_max_ms": rust_scale_bench["max_ms"],
                "python_cold_ms": py_data["scale"]["cold_ms"],
                "python_median_ms": py_sc_ms,
                "python_min_ms": py_data["scale"]["min_ms"],
                "python_max_ms": py_data["scale"]["max_ms"],
                "speedup_python_over_rust": (py_sc_ms / rust_sc_ms) if rust_sc_ms > 0 else float("nan"),
                "rust_peak_rss_mb": rust_scale_rss_mb,
                "python_peak_rss_mb": py_data["peak_rss_mb"],
                "python_last_breakdown_ms": py_data["scale"]["last_breakdown_ms"],
            },
            "other_oracles": extra_oracles,
        },
        "failed": failed,
        "key_metrics": {
            "parity": {
                "core_fraction": rs_core if (rs_core := rust_parity["core_fraction"]) is not None else None,
                "dpda_doctor_mean_rank": rust_parity["dpda_doctor_mean_rank"],
                "hpda_doctor_mean_rank": rust_parity["hpda_doctor_mean_rank"],
                "ttc_doctor_mean_rank": rust_parity["ttc_doctor_mean_rank"],
                "ttc_rounds": rust_parity["ttc_rounds"],
                "ttc_justified_envy_pairs": rust_parity["ttc_justified_envy_pairs"],
            },
            "scale": {
                "core_fraction": rs_sc["core_fraction"],
                "dpda_matched_doctors": rs_sc["dpda_matched_doctors"],
                "dpda_doctor_mean_rank": rs_sc["dpda_doctor_mean_rank"],
                "hpda_doctor_mean_rank": rs_sc["hpda_doctor_mean_rank"],
                "ttc_doctor_mean_rank": rs_sc["ttc_doctor_mean_rank"],
                "ttc_justified_envy_pairs": rs_sc["ttc_justified_envy_pairs"],
            },
        },
    }

    print(json.dumps(summary, indent=2))
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()

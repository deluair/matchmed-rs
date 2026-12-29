#!/usr/bin/env python3
"""Zero-extra-crate Python wrapper for the pure-Rust ``matchmed-cli`` binary.

Provides automatic CSV/JSON marshaling and NumPy array return types for:
- Gale-Shapley (1962) Doctor-Proposing & Hospital-Proposing Deferred Acceptance
- Core multiplicity bounds & Roth (1986) Rural Hospitals Theorem verification
- Abdulkadiroglu & Sonmez (2003) School-Choice Top Trading Cycles (TTC)
- Roth & Peranson (1999) NRMP Couples Residency Match (empirical quota mode)
- Parallel Monte Carlo market-thickness & strategic-truncation simulation

Only Python's standard library and ``numpy`` are required (zero extra crates,
no PyO3/maturin build step).

Quick doctest examples
----------------------
1. Cyclic 3x3 marriage market with maximal core multiplicity (mu_D != mu_H):

>>> res = solve_market(
...     doctor_prefs=[[0, 1, 2], [1, 2, 0], [2, 0, 1]],
...     hospital_prefs=[[1, 2, 0], [2, 0, 1], [0, 1, 2]],
...     hospital_quotas=[1, 1, 1],
... )
>>> isinstance(res.dpda_doctor_match, np.ndarray)
True
>>> res.dpda_doctor_match.dtype == np.int64
True
>>> res.dpda_doctor_match.tolist()
[0, 1, 2]
>>> res.hpda_doctor_match.tolist()
[2, 0, 1]
>>> res.core_diff_mask.tolist()
[True, True, True]
>>> (res.core_fraction, res.dpda_blocking_pairs, res.hpda_blocking_pairs)
(1.0, 0, 0)
>>> res.rural_hospitals_invariant_holds
True

2. Abdulkadiroglu & Sonmez (2003) efficiency vs. stability trade-off:

>>> as_res = solve_market(
...     doctor_prefs=[[1, 0, 2], [0, 1, 2], [0, 1, 2]],
...     hospital_prefs=[[0, 2, 1], [1, 0, 2], [2, 0, 1]],
...     hospital_quotas=[1, 1, 1],
... )
>>> as_res.dpda_doctor_match.tolist()
[0, 1, 2]
>>> as_res.ttc_doctor_match.tolist()
[1, 0, 2]
>>> (as_res.ttc_pareto_efficient, as_res.ttc_justified_envy_pairs)
(True, 1)

3. Incomplete preference lists with an unmatched doctor (encoded as ``-1``):

>>> inc = solve_market(
...     doctor_prefs=[[0], [0]],
...     hospital_prefs=[[0, 1]],
...     hospital_quotas=[1],
... )
>>> inc.dpda_doctor_match.tolist()
[0, -1]
>>> inc.dpda_matched_doctors
1
"""

from __future__ import annotations

import csv
import doctest
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "MatchmedBench",
    "MatchmedError",
    "MatchmedEstimate",
    "MatchmedParity",
    "MatchmedSimulation",
    "estimate_csv",
    "find_matchmed_binary",
    "info",
    "parity_csv",
    "parity_market",
    "run_bench",
    "run_simulate",
    "solve_market",
    "write_explicit_market_csv",
]

_EXE_NAME = "matchmed-cli.exe" if os.name == "nt" else "matchmed-cli"


class MatchmedError(RuntimeError):
    """Raised when ``matchmed-cli`` exits with a non-zero status code."""

    def __init__(self, message: str, returncode: int, cmd: Sequence[str], stderr: str) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.cmd = list(cmd)
        self.stderr = stderr


@dataclass(frozen=True)
class MatchmedEstimate:
    """Structured result from ``matchmed-cli estimate`` with NumPy arrays."""

    mode: str
    num_doctors: int
    num_hospitals: int
    total_capacity: int
    dpda_matched_doctors: int
    dpda_doctor_mean_rank: float
    dpda_hospital_mean_rank: float
    dpda_proposals: int | None
    hpda_matched_doctors: int | None
    hpda_doctor_mean_rank: float
    hpda_hospital_mean_rank: float
    hpda_proposals: int | None
    core_fraction: float
    rural_hospitals_invariant_holds: bool
    dpda_blocking_pairs: int
    hpda_blocking_pairs: int
    ttc_doctor_mean_rank: float
    ttc_rounds: int | None
    ttc_pareto_efficient: bool
    ttc_justified_envy_pairs: int
    elapsed_ms: float
    dpda_doctor_match: np.ndarray | None
    hpda_doctor_match: np.ndarray | None
    ttc_doctor_match: np.ndarray | None
    core_diff_mask: np.ndarray | None
    couples_doctor_match: np.ndarray | None
    hospital_quotas: np.ndarray | None
    raw: dict[str, Any]

    def summary_array(self) -> np.ndarray:
        """Return headline rank/core metrics as a 1-D ``float64`` NumPy array.

        Order: ``[dpda_doctor_mean_rank, dpda_hospital_mean_rank,
        hpda_doctor_mean_rank, hpda_hospital_mean_rank, core_fraction,
        ttc_doctor_mean_rank]``.
        """
        return np.array(
            [
                self.dpda_doctor_mean_rank,
                self.dpda_hospital_mean_rank,
                self.hpda_doctor_mean_rank,
                self.hpda_hospital_mean_rank,
                self.core_fraction,
                self.ttc_doctor_mean_rank,
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class MatchmedParity:
    """Structured result from ``matchmed-cli parity`` with NumPy arrays."""

    num_doctors: int
    num_hospitals: int
    total_capacity: int
    dpda_matched_doctors: int
    dpda_doctor_mean_rank: float
    dpda_hospital_mean_rank: float
    dpda_proposals: int
    dpda_blocking_pairs: int
    hpda_doctor_mean_rank: float
    hpda_hospital_mean_rank: float
    hpda_proposals: int
    hpda_blocking_pairs: int
    core_fraction: float
    rural_hospitals_invariant_holds: bool
    rothblum_lp_dpda_exact_parity: bool
    rothblum_lp_hpda_exact_parity: bool
    ttc_doctor_mean_rank: float
    ttc_rounds: int
    ttc_pareto_efficient: bool
    ttc_justified_envy_pairs: int
    couples_status: str
    couples_blocking_pairs: int
    couples_doctor_mean_rank: float
    roth_1984_cycle_detected: bool
    kidney_ttc_total_matched: int
    kidney_ttc_rounds: int
    kidney_ttc_mean_rank: float
    kidney_ttc_pareto_efficient: bool
    thickness_core_ols_coefficients: np.ndarray
    thickness_core_ols_hc3_se: np.ndarray
    thickness_core_cr1_se: np.ndarray
    thickness_core_r_squared: float
    thickness_rank_ols_coefficients: np.ndarray
    thickness_rank_ols_hc3_se: np.ndarray
    elapsed_ms: float
    dpda_doctor_match: np.ndarray | None
    hpda_doctor_match: np.ndarray | None
    ttc_doctor_match: np.ndarray | None
    raw: dict[str, Any]


@dataclass(frozen=True)
class MatchmedBench:
    """Structured result from ``matchmed-cli bench`` with NumPy timing vector."""

    input_file: str
    runs: int
    threads: int
    cold_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    warm_runs_ms: np.ndarray
    estimates: dict[str, Any]
    raw: dict[str, Any]


@dataclass(frozen=True)
class MatchmedSimulation:
    """Structured result from ``matchmed-cli simulate`` with NumPy summary table."""

    num_markets: int
    threads_used: int
    imbalance_ratio: float
    wall_clock_ms: float
    metric_names: tuple[str, ...]
    metric_columns: tuple[str, ...]
    summary_matrix: np.ndarray
    raw: dict[str, Any]


def find_matchmed_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``matchmed-cli`` binary.

    Search order:
    1. Explicit ``binary`` argument.
    2. ``MATCHMED_CLI`` / ``MATCHMED_BIN`` environment variables.
    3. ``$CARGO_TARGET_DIR/{release,debug}/matchmed-cli``.
    4. Repository-relative ``target/{release,debug}/matchmed-cli``.
    5. Current working directory ``target/{release,debug}/matchmed-cli``.
    6. ``matchmed-cli`` on ``PATH``.
    """
    if binary is not None:
        explicit = Path(binary).expanduser()
        if explicit.is_file() and os.access(explicit, os.X_OK):
            return explicit.resolve()
        raise FileNotFoundError(f"Specified matchmed-cli binary is not executable: {explicit}")

    candidates: list[Path] = []
    for env_key in ("MATCHMED_CLI", "MATCHMED_BIN"):
        env_val = os.environ.get(env_key)
        if env_val:
            candidates.append(Path(env_val).expanduser())

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        target_root = Path(cargo_target).expanduser()
        candidates.append(target_root / "release" / _EXE_NAME)
        candidates.append(target_root / "debug" / _EXE_NAME)

    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "target" / "release" / _EXE_NAME)
    candidates.append(repo_root / "target" / "debug" / _EXE_NAME)
    candidates.append(Path.cwd() / "target" / "release" / _EXE_NAME)
    candidates.append(Path.cwd() / "target" / "debug" / _EXE_NAME)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    which_hit = shutil.which(_EXE_NAME) or shutil.which("matchmed-cli")
    if which_hit is not None:
        return Path(which_hit).resolve()

    raise FileNotFoundError(
        "Could not locate compiled `matchmed-cli` binary. "
        "Build it with `cargo build --release` in the matchmed-rs repository, "
        "or pass `binary='/path/to/matchmed-cli'` / set `MATCHMED_CLI`."
    )


def _normalize_pref_rows(
    prefs: Sequence[Sequence[int]] | np.ndarray,
    *,
    label: str,
    one_based: bool,
) -> list[list[int]]:
    """Validate and normalize preference lists from Python sequences or 2-D NumPy arrays.

    For 2-D ``np.ndarray`` inputs, negative sentinel entries (e.g. ``-1``) are
    treated as padding and omitted. For ragged Python sequences, negative IDs
    raise ``ValueError``.
    """
    is_2d_array = isinstance(prefs, np.ndarray) and prefs.ndim == 2
    rows: list[list[int]] = []
    for agent_idx, row in enumerate(prefs):
        cleaned: list[int] = []
        for raw_val in row:
            val = int(raw_val)
            if is_2d_array and val < 0:
                continue
            if one_based:
                if val < 1:
                    raise ValueError(
                        f"{label}[{agent_idx}] contains ID {val} < 1 with one_based=True"
                    )
                val -= 1
            elif val < 0:
                raise ValueError(f"{label}[{agent_idx}] contains negative ID {val}")
            cleaned.append(val)
        rows.append(cleaned)
    return rows


def write_explicit_market_csv(
    path: str | os.PathLike[str],
    doctor_prefs: Sequence[Sequence[int]] | np.ndarray,
    hospital_prefs: Sequence[Sequence[int]] | np.ndarray,
    hospital_quotas: Sequence[int] | np.ndarray,
    *,
    one_based: bool = False,
) -> Path:
    """Serialize explicit preferences and hospital quotas to ``matchmed-cli`` CSV format."""
    doc_rows = _normalize_pref_rows(doctor_prefs, label="doctor_prefs", one_based=one_based)
    hosp_rows = _normalize_pref_rows(hospital_prefs, label="hospital_prefs", one_based=one_based)
    quotas = [int(q) for q in hospital_quotas]

    if len(hosp_rows) != len(quotas):
        raise ValueError(
            f"len(hospital_prefs)={len(hosp_rows)} does not match "
            f"len(hospital_quotas)={len(quotas)}"
        )
    for h_idx, q in enumerate(quotas):
        if q < 0:
            raise ValueError(f"hospital_quotas[{h_idx}] must be non-negative, got {q}")

    out_path = Path(path)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["side", "agent_id", "quota", "prefs"])
        for d_idx, prefs in enumerate(doc_rows):
            writer.writerow(["doctor", d_idx, 0, ";".join(str(h) for h in prefs)])
        for h_idx, (q, prefs) in enumerate(zip(quotas, hosp_rows, strict=True)):
            writer.writerow(["hospital", h_idx, q, ";".join(str(d) for d in prefs)])
    return out_path


def _run_cli_json(
    args: list[str],
    *,
    binary: str | os.PathLike[str] | None = None,
    use_output_file: bool = True,
) -> dict[str, Any]:
    """Execute ``matchmed-cli`` and return the parsed JSON object."""
    exe = find_matchmed_binary(binary)
    if use_output_file:
        with tempfile.TemporaryDirectory(prefix="matchmed_py_") as tmpdir:
            out_json = Path(tmpdir) / "result.json"
            cmd = [str(exe), *args, "--output", str(out_json), "--quiet"]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                detail = proc.stderr.strip() or proc.stdout.strip() or "unknown error"
                raise MatchmedError(
                    f"matchmed-cli failed (exit {proc.returncode}): {detail}",
                    returncode=proc.returncode,
                    cmd=cmd,
                    stderr=proc.stderr,
                )
            return json.loads(out_json.read_text(encoding="utf-8"))

    cmd = [str(exe), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "unknown error"
        raise MatchmedError(
            f"matchmed-cli failed (exit {proc.returncode}): {detail}",
            returncode=proc.returncode,
            cmd=cmd,
            stderr=proc.stderr,
        )
    return json.loads(proc.stdout)


def _float_or_nan(val: Any) -> float:
    return float("nan") if val is None else float(val)


def _match_to_ndarray(values: Any, *, one_based: bool = False) -> np.ndarray | None:
    if values is None:
        return None
    offset = 1 if one_based else 0
    return np.array(
        [-1 if v is None else int(v) + offset for v in values],
        dtype=np.int64,
    )


def _float_array(values: Any) -> np.ndarray:
    return np.array(
        [float("nan") if v is None else float(v) for v in values],
        dtype=np.float64,
    )


def _parse_estimate_payload(data: dict[str, Any], *, one_based: bool = False) -> MatchmedEstimate:
    dpda_arr = _match_to_ndarray(data.get("dpda_doctor_match"), one_based=one_based)
    hpda_arr = _match_to_ndarray(data.get("hpda_doctor_match"), one_based=one_based)
    ttc_arr = _match_to_ndarray(data.get("ttc_doctor_match"), one_based=one_based)
    couples_arr = _match_to_ndarray(data.get("couples_doctor_match"), one_based=one_based)
    quotas_raw = data.get("hospital_quotas")
    quotas_arr = np.array(quotas_raw, dtype=np.int64) if quotas_raw is not None else None
    core_diff = (
        np.asarray(dpda_arr != hpda_arr, dtype=np.bool_)
        if dpda_arr is not None and hpda_arr is not None
        else None
    )
    total_cap = data.get("total_capacity", data.get("total_slots", 0))

    return MatchmedEstimate(
        mode=str(data.get("mode", "")),
        num_doctors=int(data["num_doctors"]),
        num_hospitals=int(data["num_hospitals"]),
        total_capacity=int(total_cap),
        dpda_matched_doctors=int(data["dpda_matched_doctors"]),
        dpda_doctor_mean_rank=_float_or_nan(data.get("dpda_doctor_mean_rank")),
        dpda_hospital_mean_rank=_float_or_nan(data.get("dpda_hospital_mean_rank")),
        dpda_proposals=(
            int(data["dpda_proposals"]) if data.get("dpda_proposals") is not None else None
        ),
        hpda_matched_doctors=(
            int(data["hpda_matched_doctors"])
            if data.get("hpda_matched_doctors") is not None
            else None
        ),
        hpda_doctor_mean_rank=_float_or_nan(data.get("hpda_doctor_mean_rank")),
        hpda_hospital_mean_rank=_float_or_nan(data.get("hpda_hospital_mean_rank")),
        hpda_proposals=(
            int(data["hpda_proposals"]) if data.get("hpda_proposals") is not None else None
        ),
        core_fraction=_float_or_nan(data.get("core_fraction")),
        rural_hospitals_invariant_holds=bool(data["rural_hospitals_invariant_holds"]),
        dpda_blocking_pairs=int(data["dpda_blocking_pairs"]),
        hpda_blocking_pairs=int(data["hpda_blocking_pairs"]),
        ttc_doctor_mean_rank=_float_or_nan(data.get("ttc_doctor_mean_rank")),
        ttc_rounds=int(data["ttc_rounds"]) if data.get("ttc_rounds") is not None else None,
        ttc_pareto_efficient=bool(data["ttc_pareto_efficient"]),
        ttc_justified_envy_pairs=int(data["ttc_justified_envy_pairs"]),
        elapsed_ms=_float_or_nan(data.get("elapsed_ms")),
        dpda_doctor_match=dpda_arr,
        hpda_doctor_match=hpda_arr,
        ttc_doctor_match=ttc_arr,
        core_diff_mask=core_diff,
        couples_doctor_match=couples_arr,
        hospital_quotas=quotas_arr,
        raw=data,
    )


def _parse_parity_payload(data: dict[str, Any], *, one_based: bool = False) -> MatchmedParity:
    return MatchmedParity(
        num_doctors=int(data["num_doctors"]),
        num_hospitals=int(data["num_hospitals"]),
        total_capacity=int(data["total_capacity"]),
        dpda_matched_doctors=int(data["dpda_matched_doctors"]),
        dpda_doctor_mean_rank=_float_or_nan(data.get("dpda_doctor_mean_rank")),
        dpda_hospital_mean_rank=_float_or_nan(data.get("dpda_hospital_mean_rank")),
        dpda_proposals=int(data["dpda_proposals"]),
        dpda_blocking_pairs=int(data["dpda_blocking_pairs"]),
        hpda_doctor_mean_rank=_float_or_nan(data.get("hpda_doctor_mean_rank")),
        hpda_hospital_mean_rank=_float_or_nan(data.get("hpda_hospital_mean_rank")),
        hpda_proposals=int(data["hpda_proposals"]),
        hpda_blocking_pairs=int(data["hpda_blocking_pairs"]),
        core_fraction=_float_or_nan(data.get("core_fraction")),
        rural_hospitals_invariant_holds=bool(data["rural_hospitals_invariant_holds"]),
        rothblum_lp_dpda_exact_parity=bool(data["rothblum_lp_dpda_exact_parity"]),
        rothblum_lp_hpda_exact_parity=bool(data["rothblum_lp_hpda_exact_parity"]),
        ttc_doctor_mean_rank=_float_or_nan(data.get("ttc_doctor_mean_rank")),
        ttc_rounds=int(data["ttc_rounds"]),
        ttc_pareto_efficient=bool(data["ttc_pareto_efficient"]),
        ttc_justified_envy_pairs=int(data["ttc_justified_envy_pairs"]),
        couples_status=str(data["couples_status"]),
        couples_blocking_pairs=int(data["couples_blocking_pairs"]),
        couples_doctor_mean_rank=_float_or_nan(data.get("couples_doctor_mean_rank")),
        roth_1984_cycle_detected=bool(data["roth_1984_cycle_detected"]),
        kidney_ttc_total_matched=int(data["kidney_ttc_total_matched"]),
        kidney_ttc_rounds=int(data["kidney_ttc_rounds"]),
        kidney_ttc_mean_rank=_float_or_nan(data.get("kidney_ttc_mean_rank")),
        kidney_ttc_pareto_efficient=bool(data["kidney_ttc_pareto_efficient"]),
        thickness_core_ols_coefficients=_float_array(data["thickness_core_ols_coefficients"]),
        thickness_core_ols_hc3_se=_float_array(data["thickness_core_ols_hc3_se"]),
        thickness_core_cr1_se=_float_array(data["thickness_core_cr1_se"]),
        thickness_core_r_squared=_float_or_nan(data.get("thickness_core_r_squared")),
        thickness_rank_ols_coefficients=_float_array(data["thickness_rank_ols_coefficients"]),
        thickness_rank_ols_hc3_se=_float_array(data["thickness_rank_ols_hc3_se"]),
        elapsed_ms=_float_or_nan(data.get("elapsed_ms")),
        dpda_doctor_match=_match_to_ndarray(data.get("dpda_doctor_match"), one_based=one_based),
        hpda_doctor_match=_match_to_ndarray(data.get("hpda_doctor_match"), one_based=one_based),
        ttc_doctor_match=_match_to_ndarray(data.get("ttc_doctor_match"), one_based=one_based),
        raw=data,
    )


def info(*, binary: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return build metadata and supported algorithms from ``matchmed-cli info``."""
    return _run_cli_json(["info"], binary=binary, use_output_file=False)


def estimate_csv(
    csv_path: str | os.PathLike[str],
    *,
    threads: int = 0,
    doctors: int | None = None,
    hospitals: int | None = None,
    couples: int | None = None,
    mc_markets: int | None = None,
    seed: int | None = None,
    include_assignments: bool = True,
    one_based: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> MatchmedEstimate:
    """Run ``matchmed-cli estimate`` on an explicit market CSV or empirical quota CSV."""
    args = ["estimate", "--input", str(Path(csv_path))]
    if threads > 0:
        args.extend(["--threads", str(int(threads))])
    if doctors is not None:
        args.extend(["--doctors", str(int(doctors))])
    if hospitals is not None:
        args.extend(["--hospitals", str(int(hospitals))])
    if couples is not None:
        args.extend(["--couples", str(int(couples))])
    if mc_markets is not None:
        args.extend(["--mc-markets", str(int(mc_markets))])
    if seed is not None:
        args.extend(["--seed", str(int(seed))])
    if include_assignments:
        args.append("--assignments")

    payload = _run_cli_json(args, binary=binary)
    return _parse_estimate_payload(payload, one_based=one_based)


def solve_market(
    doctor_prefs: Sequence[Sequence[int]] | np.ndarray,
    hospital_prefs: Sequence[Sequence[int]] | np.ndarray,
    hospital_quotas: Sequence[int] | np.ndarray,
    *,
    threads: int = 0,
    include_assignments: bool = True,
    one_based: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> MatchmedEstimate:
    """Solve a many-to-one matching market via ``matchmed-cli`` with NumPy return arrays.

    Automatically marshals ``doctor_prefs``, ``hospital_prefs``, and
    ``hospital_quotas`` to a temporary CSV file, runs the compiled Rust engine
    (DPDA, HPDA, exact stability verification, Rural Hospitals check, and
    Abdulkadiroglu-Sonmez School-Choice TTC), and returns a ``MatchmedEstimate``
    containing ``np.ndarray`` assignments (``-1`` denotes unmatched).
    """
    with tempfile.TemporaryDirectory(prefix="matchmed_mkt_") as tmpdir:
        csv_path = write_explicit_market_csv(
            Path(tmpdir) / "market.csv",
            doctor_prefs,
            hospital_prefs,
            hospital_quotas,
            one_based=one_based,
        )
        return estimate_csv(
            csv_path,
            threads=threads,
            include_assignments=include_assignments,
            one_based=one_based,
            binary=binary,
        )


def parity_csv(
    csv_path: str | os.PathLike[str],
    *,
    threads: int = 0,
    doctors: int | None = None,
    hospitals: int | None = None,
    couples: int | None = None,
    one_based: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> MatchmedParity:
    """Run ``matchmed-cli parity`` (DA, Rothblum LP, couples, kidney TTC, OLS/HC3/CR1)."""
    args = ["parity", "--input", str(Path(csv_path))]
    if threads > 0:
        args.extend(["--threads", str(int(threads))])
    if doctors is not None:
        args.extend(["--doctors", str(int(doctors))])
    if hospitals is not None:
        args.extend(["--hospitals", str(int(hospitals))])
    if couples is not None:
        args.extend(["--couples", str(int(couples))])
    payload = _run_cli_json(args, binary=binary)
    return _parse_parity_payload(payload, one_based=one_based)


def parity_market(
    doctor_prefs: Sequence[Sequence[int]] | np.ndarray,
    hospital_prefs: Sequence[Sequence[int]] | np.ndarray,
    hospital_quotas: Sequence[int] | np.ndarray,
    *,
    threads: int = 0,
    one_based: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> MatchmedParity:
    """Run the full ``matchmed-cli parity`` suite on in-memory preference lists."""
    with tempfile.TemporaryDirectory(prefix="matchmed_par_") as tmpdir:
        csv_path = write_explicit_market_csv(
            Path(tmpdir) / "market.csv",
            doctor_prefs,
            hospital_prefs,
            hospital_quotas,
            one_based=one_based,
        )
        return parity_csv(csv_path, threads=threads, one_based=one_based, binary=binary)


def run_bench(
    csv_path: str | os.PathLike[str],
    *,
    runs: int = 3,
    threads: int = 0,
    doctors: int | None = None,
    hospitals: int | None = None,
    couples: int | None = None,
    mc_markets: int | None = None,
    seed: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> MatchmedBench:
    """Run cold + warm end-to-end timing benchmarks via ``matchmed-cli bench``."""
    args = ["bench", "--input", str(Path(csv_path)), "--runs", str(int(runs))]
    if threads > 0:
        args.extend(["--threads", str(int(threads))])
    if doctors is not None:
        args.extend(["--doctors", str(int(doctors))])
    if hospitals is not None:
        args.extend(["--hospitals", str(int(hospitals))])
    if couples is not None:
        args.extend(["--couples", str(int(couples))])
    if mc_markets is not None:
        args.extend(["--mc-markets", str(int(mc_markets))])
    if seed is not None:
        args.extend(["--seed", str(int(seed))])

    data = _run_cli_json(args, binary=binary)
    return MatchmedBench(
        input_file=str(data["input_file"]),
        runs=int(data["runs"]),
        threads=int(data["threads"]),
        cold_ms=_float_or_nan(data.get("cold_ms")),
        median_ms=_float_or_nan(data.get("median_ms")),
        min_ms=_float_or_nan(data.get("min_ms")),
        max_ms=_float_or_nan(data.get("max_ms")),
        warm_runs_ms=_float_array(data.get("warm_runs_ms", [])),
        estimates=dict(data.get("estimates", {})),
        raw=data,
    )


def run_simulate(
    *,
    mc_markets: int = 200,
    threads: int = 0,
    seed: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> MatchmedSimulation:
    """Run parallel Monte Carlo thickness & strategic-truncation simulation."""
    args = ["simulate", "--mc-markets", str(int(mc_markets))]
    if threads > 0:
        args.extend(["--threads", str(int(threads))])
    if seed is not None:
        args.extend(["--seed", str(int(seed))])

    data = _run_cli_json(args, binary=binary)
    metric_keys = (
        "dpda_doctor_rank",
        "hpda_doctor_rank",
        "dpda_hospital_rank",
        "hpda_hospital_rank",
        "core_fraction",
        "doctor_unmatched_rate",
        "hospital_fill_rate",
    )
    cols = ("mean", "std_dev", "std_error", "ci95_low", "ci95_high", "p50", "p95")
    mat = np.full((len(metric_keys), len(cols)), np.nan, dtype=np.float64)
    for i, mkey in enumerate(metric_keys):
        block = data.get(mkey)
        if isinstance(block, dict):
            for j, ckey in enumerate(cols):
                mat[i, j] = _float_or_nan(block.get(ckey))

    return MatchmedSimulation(
        num_markets=int(data["num_markets"]),
        threads_used=int(data["threads_used"]),
        imbalance_ratio=_float_or_nan(data.get("imbalance_ratio")),
        wall_clock_ms=_float_or_nan(data.get("wall_clock_ms")),
        metric_names=metric_keys,
        metric_columns=cols,
        summary_matrix=mat,
        raw=data,
    )


def _run_example() -> None:
    """Demonstrate end-to-end Python -> Rust ``matchmed-cli`` solving."""
    meta = info()
    print(f"matchmed-cli {meta['version']} (deps={meta['dependencies']}, bin={find_matchmed_binary()})")

    # 1. Multi-seat residency market (4 doctors, 3 hospitals, quotas [1, 2, 1]).
    res = solve_market(
        doctor_prefs=[[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1]],
        hospital_prefs=[[1, 2, 0, 3], [2, 0, 1, 3], [0, 1, 2, 3]],
        hospital_quotas=[1, 2, 1],
    )
    print(
        f"4x3 Residency: DPDA={res.dpda_doctor_match.tolist()} "
        f"HPDA={res.hpda_doctor_match.tolist()} "
        f"mean_doc_rank={res.dpda_doctor_mean_rank:.3f} "
        f"blocking_pairs={res.dpda_blocking_pairs} "
        f"elapsed={res.elapsed_ms:.3f} ms"
    )

    # 2. Abdulkadiroglu & Sonmez (2003) efficiency vs. stability.
    as_res = solve_market(
        doctor_prefs=[[1, 0, 2], [0, 1, 2], [0, 1, 2]],
        hospital_prefs=[[0, 2, 1], [1, 0, 2], [2, 0, 1]],
        hospital_quotas=[1, 1, 1],
    )
    print(
        f"A&S (2003) TTC vs DA: DPDA={as_res.dpda_doctor_match.tolist()} "
        f"(rank={as_res.dpda_doctor_mean_rank:.3f}, envy=0) vs "
        f"TTC={as_res.ttc_doctor_match.tolist()} "
        f"(rank={as_res.ttc_doctor_mean_rank:.3f}, envy={as_res.ttc_justified_envy_pairs})"
    )


if __name__ == "__main__":
    if "--doctest" in sys.argv[1:]:
        failures, attempted = doctest.testmod(verbose=True)
        if failures > 0:
            sys.exit(1)
        print(f"All {attempted} doctests passed.")
    else:
        _run_example()

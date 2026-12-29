#!/usr/bin/env python3
"""Deterministic benchmark & parity dataset generator for matchmed-rs.

Generates two explicit preference-list CSV datasets in `benchmarks/data/` using
fixed seed = 42, matching `crates/matchmed-cli`'s `side,agent_id,quota,prefs`
schema exactly:

1. `parity.csv` — 500 doctors, 50 hospitals, 500 residency slots apportioned
   from the top 50 real CMS FY 2024 provider records in `cms_hrrp_real.csv` via
   Hamilton's largest-remainder method.
2. `scale.csv`  — 20,000 doctors, 1,000 hospitals, 20,000 residency slots
   apportioned from the top 1,000 real CMS FY 2024 provider records in
   `cms_hrrp_real.csv` via Hamilton's largest-remainder method.

Also records exact verified empirical source statistics (including verification
of `cms_nppes_real.csv`) in `benchmarks/data/metadata.json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
DEFAULT_REAL_DATA_DIR = Path("/Volumes/T7/rust-econ-fleet/real_data")
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hamilton_apportion(
    weights: np.ndarray, total_slots: int, min_quota: int = 1
) -> np.ndarray:
    """Hamilton's largest-remainder apportionment matching matchmed-core::hamilton_apportion.

    Guarantees exact sum(quotas) == total_slots, quotas[h] >= min_quota, and
    deterministic tie-breaking by smaller hospital index.
    """
    m = int(weights.shape[0])
    if m == 0:
        raise ValueError("cannot apportion slots across zero hospitals")
    base_needed = m * min_quota
    if total_slots < base_needed:
        raise ValueError(f"total_slots ({total_slots}) < m * min_quota ({base_needed})")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("all weights must be finite and >= 0")
    total_w = float(np.sum(weights, dtype=np.float64))
    if total_w <= 0.0:
        raise ValueError("sum of weights must be > 0")

    residual_slots = total_slots - base_needed
    raw_extra = residual_slots * (weights.astype(np.float64) / total_w)
    floors = np.floor(raw_extra).astype(np.int64)
    remainders = raw_extra - floors
    quotas = np.full(m, min_quota, dtype=np.int64) + floors

    leftover = int(residual_slots - int(np.sum(floors)))
    if leftover > 0:
        # Sort by descending remainder, tie-break by ascending hospital index.
        order = np.lexsort((np.arange(m, dtype=np.int64), -remainders))
        quotas[order[:leftover]] += 1

    if int(np.sum(quotas)) != total_slots:
        raise AssertionError("Hamilton apportionment sum mismatch")
    return quotas


def load_real_cms_sources(real_data_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load verified CMS HRRP provider utilization data and verify CMS NPPES/TiC file."""
    hrrp_path = real_data_dir / "cms_hrrp_real.csv"
    if not hrrp_path.is_file():
        raise FileNotFoundError(f"Required empirical file not found: {hrrp_path}")

    hrrp = pd.read_csv(hrrp_path, dtype={"prvdr_id": str, "state": str})
    prov = hrrp[hrrp["smry_ctgry"] == "PROVIDER"].copy()
    prov["tot_epsd_stay_cnt"] = pd.to_numeric(prov["tot_epsd_stay_cnt"], errors="coerce")
    prov["bene_avg_risk_scre"] = pd.to_numeric(prov["bene_avg_risk_scre"], errors="coerce")
    prov = prov[
        prov["tot_epsd_stay_cnt"].notna() & np.isfinite(prov["tot_epsd_stay_cnt"]) & (prov["tot_epsd_stay_cnt"] > 0)
    ].copy()
    prov["prvdr_id"] = prov["prvdr_id"].fillna("").astype(str)
    prov["state"] = prov["state"].fillna("US").astype(str)

    # Match load_cms_hrrp_quotas in crates/matchmed-core/src/io.rs:
    # descending episode stays, tie-break by ascending prvdr_id.
    prov_sorted = prov.sort_values(
        by=["tot_epsd_stay_cnt", "prvdr_id"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)

    stays_all = prov_sorted["tot_epsd_stay_cnt"].to_numpy(dtype=np.float64)
    source_meta: dict[str, Any] = {
        "real_data_dir": str(real_data_dir),
        "cms_hrrp_real_csv": {
            "path": str(hrrp_path),
            "total_data_rows": len(hrrp),
            "provider_rows_valid": len(prov_sorted),
            "unique_states": int(prov_sorted["state"].nunique()),
            "stays_min": float(np.min(stays_all)),
            "stays_median": float(np.median(stays_all)),
            "stays_p95": float(np.percentile(stays_all, 95)),
            "stays_max": float(np.max(stays_all)),
            "sha256": sha256_file(hrrp_path),
        },
    }

    nppes_path = real_data_dir / "cms_nppes_real.csv"
    if nppes_path.is_file():
        nppes = pd.read_csv(nppes_path, usecols=["payer", "billing_class", "negotiated_rate", "n_provider_refs"])
        rates = pd.to_numeric(nppes["negotiated_rate"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        refs = pd.to_numeric(nppes["n_provider_refs"], errors="coerce").dropna().unique().tolist()
        source_meta["cms_nppes_real_csv"] = {
            "path": str(nppes_path),
            "total_data_rows": len(nppes),
            "n_provider_refs_unique": [int(x) for x in sorted(refs)[:10]],
            "negotiated_rate_min": float(np.min(rates)),
            "negotiated_rate_median": float(np.median(rates)),
            "negotiated_rate_p95": float(np.percentile(rates, 95)),
            "negotiated_rate_max": float(np.max(rates)),
            "sha256": sha256_file(nppes_path),
            "note": (
                "n_provider_refs is constant 1 across all rows in this TiC slice; "
                "hospital slot capacity dispersion uses cms_hrrp_real.csv tot_epsd_stay_cnt."
            ),
        }

    return prov_sorted, source_meta


def zscore(values: np.ndarray) -> np.ndarray:
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std <= 0.0 or not math.isfinite(std):
        return np.zeros_like(values, dtype=np.float64)
    return (values - mean) / std


def generate_explicit_market_csv(
    out_path: Path,
    prov_sorted: pd.DataFrame,
    *,
    num_doctors: int,
    num_hospitals: int,
    total_slots: int,
    doctor_list_len: int,
    alpha_doc: float,
    alpha_hosp: float,
    seed_substream: int,
    hospital_rank_drop_frac: float = 0.0,
) -> dict[str, Any]:
    """Generate a correlated vertical-horizontal random-utility matching market CSV."""
    rng = np.random.default_rng([SEED, seed_substream])

    slice_df = prov_sorted.head(num_hospitals).reset_index(drop=True)
    if len(slice_df) != num_hospitals:
        raise ValueError(f"Expected {num_hospitals} providers, found {len(slice_df)}")

    stays = slice_df["tot_epsd_stay_cnt"].to_numpy(dtype=np.float64)
    quotas = hamilton_apportion(stays, total_slots, min_quota=1)

    # Vertical quality component theta_h calibrated from empirical log episode stays.
    theta_h = zscore(np.log(stays))
    # Latent vertical doctor quality phi_d ~ N(0, 1).
    phi_d = rng.standard_normal(num_doctors)

    k_d = min(doctor_list_len, num_hospitals)
    if k_d <= 0:
        raise ValueError("doctor_list_len must be >= 1")

    doc_scale_idio = math.sqrt(max(0.0, 1.0 - alpha_doc * alpha_doc))
    hosp_scale_idio = math.sqrt(max(0.0, 1.0 - alpha_hosp * alpha_hosp))

    # Generate doctor preferences in chunks to keep memory bounded even at large scale.
    doctor_prefs: list[np.ndarray] = [np.empty(0, dtype=np.int32)] * num_doctors
    applicants_by_hosp: list[list[int]] = [[] for _ in range(num_hospitals)]

    chunk_size = 2000
    theta_scaled = alpha_doc * theta_h
    for start in range(0, num_doctors, chunk_size):
        end = min(num_doctors, start + chunk_size)
        b = end - start
        eps = rng.standard_normal((b, num_hospitals))
        util = theta_scaled[np.newaxis, :] + doc_scale_idio * eps
        # Top-k selection using argpartition, then exact sort with deterministic ID tie-break.
        if k_d < num_hospitals:
            top_idx = np.argpartition(-util, k_d, axis=1)[:, :k_d]
            top_vals = np.take_along_axis(util, top_idx, axis=1)
        else:
            top_idx = np.broadcast_to(np.arange(num_hospitals, dtype=np.int64), (b, num_hospitals)).copy()
            top_vals = util

        for local_i in range(b):
            d = start + local_i
            ids = top_idx[local_i]
            vals = top_vals[local_i]
            order = np.lexsort((ids, -vals))
            ranked = ids[order].astype(np.int32)
            doctor_prefs[d] = ranked
            for h in ranked:
                applicants_by_hosp[int(h)].append(d)

    # Hospitals rank the doctors who applied to them by correlated latent utility V_{h,d}.
    hospital_prefs: list[np.ndarray] = []
    total_hosp_edges = 0
    for h in range(num_hospitals):
        apps = np.array(applicants_by_hosp[h], dtype=np.int64)
        if apps.size == 0:
            hospital_prefs.append(np.empty(0, dtype=np.int32))
            continue
        eta = rng.standard_normal(apps.size)
        v_hd = alpha_hosp * phi_d[apps] + hosp_scale_idio * eta
        order = np.lexsort((apps, -v_hd))
        ranked = apps[order].astype(np.int32)
        if hospital_rank_drop_frac > 0.0 and ranked.size > int(quotas[h]):
            keep = max(int(quotas[h]), math.floor(ranked.size * (1.0 - hospital_rank_drop_frac)))
            ranked = ranked[:keep]
        hospital_prefs.append(ranked)
        total_hosp_edges += int(ranked.size)

    # Write RFC 4180 CSV matching matchmed-cli explicit schema: side,agent_id,quota,prefs.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["side", "agent_id", "quota", "prefs"])
        for d in range(num_doctors):
            pref_str = ";".join(map(str, doctor_prefs[d].tolist()))
            writer.writerow(["doctor", d, 0, pref_str])
        for h in range(num_hospitals):
            pref_str = ";".join(map(str, hospital_prefs[h].tolist()))
            writer.writerow(["hospital", h, int(quotas[h]), pref_str])

    app_counts = [len(a) for a in applicants_by_hosp]
    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "num_doctors": num_doctors,
        "num_hospitals": num_hospitals,
        "total_slots": int(np.sum(quotas)),
        "quota_min": int(np.min(quotas)),
        "quota_median": float(np.median(quotas)),
        "quota_max": int(np.max(quotas)),
        "doctor_list_len": k_d,
        "alpha_doc": alpha_doc,
        "alpha_hosp": alpha_hosp,
        "hospital_rank_drop_frac": hospital_rank_drop_frac,
        "total_doctor_edges": int(num_doctors * k_d),
        "total_hospital_edges": total_hosp_edges,
        "applicants_per_hospital_min": min(app_counts),
        "applicants_per_hospital_median": float(np.median(app_counts)),
        "applicants_per_hospital_max": max(app_counts),
    }


def main() -> None:
    real_dir_env = os.environ.get("REAL_DATA_DIR", "").strip()
    real_data_dir = Path(real_dir_env) if real_dir_env else DEFAULT_REAL_DATA_DIR

    prov_sorted, source_meta = load_real_cms_sources(real_data_dir)

    # (a) Parity instance: 500 doctors, 50 hospitals, 500 slots from top 50 real CMS providers.
    parity_meta = generate_explicit_market_csv(
        DATA_DIR / "parity.csv",
        prov_sorted,
        num_doctors=500,
        num_hospitals=50,
        total_slots=500,
        doctor_list_len=25,
        alpha_doc=0.20,
        alpha_hosp=0.20,
        seed_substream=0,
        hospital_rank_drop_frac=0.0,
    )

    # (b) Scale instance: NRMP-scale 20,000 doctors, 1,000 hospitals, 20,000 slots from top 1,000
    #     real CMS providers.
    scale_meta = generate_explicit_market_csv(
        DATA_DIR / "scale.csv",
        prov_sorted,
        num_doctors=20_000,
        num_hospitals=1_000,
        total_slots=20_000,
        doctor_list_len=20,
        alpha_doc=0.20,
        alpha_hosp=0.20,
        seed_substream=1,
        hospital_rank_drop_frac=0.0,
    )

    metadata = {
        "seed": SEED,
        "schema": "side,agent_id,quota,prefs",
        "sources": source_meta,
        "datasets": {
            "parity": parity_meta,
            "scale": scale_meta,
        },
    }
    meta_path = DATA_DIR / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

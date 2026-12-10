"""Unified multi-source empirical accessors for NHS Talking Therapies, 10-year MHSDS,
UK OHID Fingertips Mental Health Profile 50, and ClinicalTrials.gov PDTx RCTs."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _processed_path(filename: str) -> Path:
    candidates = [
        _repo_root() / "backend" / "data" / "processed" / filename,
        _repo_root() / "data" / "processed" / filename,
        Path.cwd() / "backend" / "data" / "processed" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Processed multi-source artifact missing: {filename}")


@lru_cache(maxsize=1)
def get_multisource_observatory() -> Dict[str, Any]:
    """Return the unified 7-source empirical observatory summary JSON."""
    p = _processed_path("nhs_multisource_observatory.json")
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_mhsds_decade_series() -> List[Dict[str, Any]]:
    """Return 117 continuous months (2016-04 to 2025-12) of England MHSDS contacts & caseload."""
    p = _processed_path("nhs_mhsds_decade_2016_2025.parquet")
    df = pd.read_parquet(p).sort_values("period_date")
    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        ref_val = r.get("referrals_starting")
        rows.append(
            {
                "period_date": str(r["period_date"]),
                "contacts": int(round(float(r["contacts"]))) if pd.notna(r.get("contacts")) else 0,
                "active_caseload": int(round(float(r["active_caseload"]))) if pd.notna(r.get("active_caseload")) else 0,
                "referrals_starting": int(round(float(ref_val))) if pd.notna(ref_val) else None,
                "open_hospital_spells": (
                    int(round(float(r["open_hospital_spells"])))
                    if pd.notna(r.get("open_hospital_spells"))
                    else None
                ),
            }
        )
    return rows


@lru_cache(maxsize=4)
def get_nhs_organizations_312(org_type: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return all 321 NHS organizational profiles (42 ICBs, 108 SubICBs, 164 Providers, 7 Regions)."""
    p = _processed_path("nhs_organizations_312.parquet")
    df = pd.read_parquet(p)
    if org_type:
        df = df[df["orgtype"] == org_type]
    df = df.sort_values("count_referralsreceived", ascending=False)
    clean = df.replace({np.nan: None})
    return clean.to_dict(orient="records")


@lru_cache(maxsize=1)
def get_42_icb_empirical_profiles() -> List[Dict[str, Any]]:
    """Return all 42 valid NHS England ICBs enriched with hidden 2nd-wait & OHID prevalence."""
    return get_nhs_organizations_312(org_type="ICB")

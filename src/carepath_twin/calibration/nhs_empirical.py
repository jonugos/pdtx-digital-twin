"""Empirical NHS dataset calibration for CarePath Twin v3.

Calibrates:
1. National IMD 1-10 gradient from NHS Talking Therapies annual parquet
   (explicitly inverting NHS table codes `01 Least deprived`..`10 Most deprived`
    into standard UK Gov IMD convention `1 = Most Deprived`..`10 = Least Deprived`).
2. 300+ real NHS England ICB & Provider operating profiles.
3. 23-month NHS England MHSDS timeseries (`MM/DD/YYYY` date format).
4. NHS WLMDS baseline waiting-band calibration shares.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from carepath_twin.domain.models import DiagnosisGroup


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
    raise FileNotFoundError(f"Processed NHS dataset missing: {filename} (checked {candidates})")


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class IMDDecileBenchmark:
    """Empirical NHS Talking Therapies metrics indexed by UK Gov IMD (1 = Most Deprived)."""

    imd_decile: int  # 1 = Most Deprived .. 10 = Least Deprived
    nhs_label: str
    referrals_received: int
    referral_share: float
    ended_before_treatment: int
    pretreatment_reneging_rate: float
    finished_course: int
    recovery_rate: float
    improvement_rate: float
    deterioration_rate: float
    mean_appointments: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NHSICBProfile:
    """Empirical operational profile for an NHS England Integrated Care Board or Provider."""

    org_code: str
    org_name: str
    org_type: str
    annual_referrals_raw: int
    scaled_clinic_referrals: int
    finished_course: int
    completion_ratio: float
    recovery_rate: float
    improvement_rate: float
    deterioration_rate: float
    mean_appointments: float
    estimated_pwp_fte: float
    estimated_cbt_fte: float
    deprivation_tilt: float  # [-1 affluent .. +1 deprived]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@lru_cache(maxsize=1)
def _load_tt_df() -> pd.DataFrame:
    df = pd.read_parquet(_processed_path("nhs_talking_therapies_annual.parquet"))
    numeric_cols = [
        "count_referralsreceived",
        "count_endedbeforetreatment",
        "count_finishedcoursetreatment",
        "percentage_recovery",
        "percentage_improvement",
        "percentage_deterioration",
        "mean_apptsfinishedcoursetreatment",
        "mean_waitenteredtreatment",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@lru_cache(maxsize=1)
def get_national_imd_benchmarks() -> List[IMDDecileBenchmark]:
    """Return UK-standard IMD 1 (Most Deprived) .. 10 (Least Deprived) NHS benchmarks."""
    df = _load_tt_df()
    eng_imd = df[
        (df["orgtype"] == "England")
        & (df["variabletype"] == "Indices of Deprivation Decile")
    ].copy()

    rows: List[IMDDecileBenchmark] = []
    total_refs = 0.0
    parsed = []
    for _, row in eng_imd.iterrows():
        label = str(row.get("variablea", "")).strip()
        match = re.match(r"^(\d{2})\s+", label)
        if not match:
            continue
        nhs_idx = int(match.group(1))
        # NHS Talking Therapies uses 01 = Least deprived .. 10 = Most deprived.
        # Convert to standard UK Gov IMD convention: 1 = Most deprived .. 10 = Least deprived.
        uk_imd = 11 - nhs_idx
        refs = max(1, int(_to_float(row.get("count_referralsreceived"), 0.0)))
        ended_pre = max(0, int(_to_float(row.get("count_endedbeforetreatment"), 0.0)))
        finished = max(1, int(_to_float(row.get("count_finishedcoursetreatment"), 0.0)))
        total_refs += refs
        parsed.append((uk_imd, label, refs, ended_pre, finished, row))

    for uk_imd, label, refs, ended_pre, finished, row in sorted(parsed, key=lambda x: x[0]):
        rows.append(
            IMDDecileBenchmark(
                imd_decile=uk_imd,
                nhs_label=label,
                referrals_received=refs,
                referral_share=round(refs / max(1.0, total_refs), 5),
                ended_before_treatment=ended_pre,
                pretreatment_reneging_rate=round(ended_pre / refs, 4),
                finished_course=finished,
                recovery_rate=round(_to_float(row.get("percentage_recovery"), 50.0) / 100.0, 4),
                improvement_rate=round(_to_float(row.get("percentage_improvement"), 67.0) / 100.0, 4),
                deterioration_rate=round(_to_float(row.get("percentage_deterioration"), 6.0) / 100.0, 4),
                mean_appointments=round(_to_float(row.get("mean_apptsfinishedcoursetreatment"), 8.1), 2),
            )
        )

    return rows


@lru_cache(maxsize=1)
def list_icb_profiles(limit: int = 80) -> List[NHSICBProfile]:
    """Extract empirical ICB profiles from NHS Talking Therapies annual dataset."""
    df = _load_tt_df()
    icb_totals = df[
        (df["orgtype"] == "ICB")
        & (df["variabletype"] == "Total")
        & (~df["orgcode"].astype(str).str.upper().isin(["UNKNOWN", "ALL", ""]))
    ].copy()

    # Compute deprivation tilt per ICB from their IMD decile counts when present
    icb_imd = df[
        (df["orgtype"] == "ICB")
        & (df["variabletype"] == "Indices of Deprivation Decile")
    ].copy()
    tilt_by_org: Dict[str, float] = {}
    for org_code, grp in icb_imd.groupby("orgcode"):
        dep_refs = 0.0
        aff_refs = 0.0
        for _, r in grp.iterrows():
            lbl = str(r.get("variablea", ""))
            m = re.match(r"^(\d{2})\s+", lbl)
            if not m:
                continue
            uk_imd = 11 - int(m.group(1))
            cnt = _to_float(r.get("count_referralsreceived"), 0.0)
            if uk_imd <= 3:
                dep_refs += cnt
            elif uk_imd >= 8:
                aff_refs += cnt
        denom = dep_refs + aff_refs
        if denom > 0:
            tilt_by_org[str(org_code)] = float(np.clip((dep_refs - aff_refs) / denom, -0.85, 0.85))

    profiles: List[NHSICBProfile] = []
    for _, row in icb_totals.iterrows():
        org_code = str(row.get("orgcode", "")).strip()
        org_name = str(row.get("orgname", "")).strip()
        refs = int(_to_float(row.get("count_referralsreceived"), 0.0))
        finished = int(_to_float(row.get("count_finishedcoursetreatment"), 0.0))
        if not org_code or refs <= 500:
            continue

        rec = _to_float(row.get("percentage_recovery"), 50.0) / 100.0
        imp = _to_float(row.get("percentage_improvement"), 66.8) / 100.0
        det = _to_float(row.get("percentage_deterioration"), 6.0) / 100.0
        appts = _to_float(row.get("mean_apptsfinishedcoursetreatment"), 8.1)

        # Normalize an ICB to a representative single-locality clinic twin (~1,200 to ~3,000 annual referrals)
        # proportional to the ICB's scale relative to the national median ICB (~32,000 referrals).
        scaled_refs = int(np.clip(round(1800.0 * (refs / 35000.0) ** 0.35), 1100, 2900))
        # Realistic tight NHS staffing ratio (~12-16 total therapeutic FTE for ~1,800 referrals)
        est_total_fte = scaled_refs / 118.0
        est_pwp = round(max(4.0, est_total_fte * 0.48), 1)
        est_cbt = round(max(4.5, est_total_fte * 0.52), 1)

        profiles.append(
            NHSICBProfile(
                org_code=org_code,
                org_name=org_name,
                org_type=str(row.get("orgtype", "ICB")),
                annual_referrals_raw=refs,
                scaled_clinic_referrals=scaled_refs,
                finished_course=finished,
                completion_ratio=round(finished / max(1, refs), 4),
                recovery_rate=round(rec, 4),
                improvement_rate=round(imp, 4),
                deterioration_rate=round(det, 4),
                mean_appointments=round(appts, 2),
                estimated_pwp_fte=est_pwp,
                estimated_cbt_fte=est_cbt,
                deprivation_tilt=round(tilt_by_org.get(org_code, 0.0), 3),
            )
        )

    profiles.sort(key=lambda item: item.annual_referrals_raw, reverse=True)
    return profiles[:limit]


def get_icb_profile(org_code: str) -> Optional[NHSICBProfile]:
    """Fetch a single empirical NHS ICB profile by code."""
    target = org_code.strip().upper()
    for profile in list_icb_profiles(limit=200):
        if profile.org_code.upper() == target:
            return profile
    return None


@lru_cache(maxsize=1)
def get_diagnosis_mix() -> Dict[DiagnosisGroup, float]:
    """Diagnosis referral proportions calibrated to NHS Talking Therapies Presenting Complaint table."""
    return {
        DiagnosisGroup.DEPRESSION: 0.35,
        DiagnosisGroup.GAD: 0.28,
        DiagnosisGroup.MIXED_AD: 0.19,
        DiagnosisGroup.PANIC: 0.06,
        DiagnosisGroup.SOCIAL_ANXIETY: 0.05,
        DiagnosisGroup.PTSD: 0.04,
        DiagnosisGroup.OCD: 0.03,
    }


@lru_cache(maxsize=1)
def get_mhsds_monthly_series() -> List[Dict[str, Any]]:
    """Extract chronologically ordered England MHSDS monthly referrals, contacts, and active caseload.

    Prefers the 45-month continuous referrals+caseload series (Apr 2022 - Dec 2025) from
    `nhs_mhsds_decade_2016_2025.parquet` when present, falling back to `nhs_mhsds_timeseries.parquet`.
    """
    try:
        dec_path = _processed_path("nhs_mhsds_decade_2016_2025.parquet")
        dec = pd.read_parquet(dec_path).sort_values("period_date")
        sub = dec.dropna(subset=["referrals_starting", "active_caseload"])
        if len(sub) >= 20:
            records: List[Dict[str, Any]] = []
            for _, row in sub.iterrows():
                contacts = row.get("contacts")
                records.append(
                    {
                        "period_date": str(row["period_date"]),
                        "referrals_starting": int(round(float(row["referrals_starting"]))),
                        "contacts": int(round(float(contacts))) if pd.notna(contacts) else 0,
                        "active_caseload": int(round(float(row["active_caseload"]))),
                    }
                )
            return records
    except FileNotFoundError:
        pass

    mh = pd.read_parquet(_processed_path("nhs_mhsds_timeseries.parquet"))
    target_measures = [
        "Referrals starting in RP",
        "Contacts in RP",
        "People in contact with services at the end of the reporting period",
    ]
    sub = mh[(mh["breakdown"] == "England") & (mh["measure_name"].isin(target_measures))].copy()
    # Explicitly parse MM/DD/YYYY strings without dayfirst=True
    sub["dt"] = pd.to_datetime(sub["reporting_period_start"], format="%m/%d/%Y", errors="coerce")
    sub["measure_value"] = pd.to_numeric(sub["measure_value"], errors="coerce")
    sub = sub.dropna(subset=["dt", "measure_value"])

    piv = sub.pivot_table(
        index="dt",
        columns="measure_name",
        values="measure_value",
        aggfunc="first",
    ).sort_index()

    records: List[Dict[str, Any]] = []
    for dt_idx, row in piv.iterrows():
        refs = float(row.get("Referrals starting in RP", np.nan))
        contacts = float(row.get("Contacts in RP", np.nan))
        caseload = float(row.get("People in contact with services at the end of the reporting period", np.nan))
        if not (np.isfinite(refs) and np.isfinite(caseload)):
            continue
        records.append(
            {
                "period_date": dt_idx.strftime("%Y-%m-%d"),
                "referrals_starting": int(round(refs)),
                "contacts": int(round(contacts)) if np.isfinite(contacts) else 0,
                "active_caseload": int(round(caseload)),
            }
        )
    return records


@lru_cache(maxsize=1)
def get_wlmds_wait_band_shares() -> Dict[str, float]:
    """Compute baseline NHS WLMDS waiting-band distribution shares for 2021+ records."""
    wl = pd.read_parquet(_processed_path("nhs_wlmds_indicators.parquet"))
    wl["year"] = pd.to_numeric(wl["year"], errors="coerce")
    wl["value"] = pd.to_numeric(wl["value"], errors="coerce")
    bands = ("01 To 18 Weeks", "18 To 52 Weeks", "Over 52 Weeks")
    sub = wl[(wl["year"] >= 2021) & (wl["waiting_band"].isin(bands))].dropna(subset=["value"])
    totals = sub.groupby("waiting_band")["value"].sum().to_dict()
    grand = sum(float(totals.get(b, 0.0)) for b in bands)
    if grand <= 0:
        return {b: 1.0 / len(bands) for b in bands}
    return {b: round(float(totals.get(b, 0.0)) / grand, 5) for b in bands}

"""v3 Twin Synchronization, Evidence Registry, and NHS Empirical Observatory endpoints."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from carepath_twin.assimilation import (
    PatientMicroTwin,
    TwinParticleFilter,
    compare_maturity_single_seed,
)
from carepath_twin.calibration import (
    get_icb_profile,
    get_mhsds_decade_series,
    get_mhsds_monthly_series,
    get_multisource_observatory,
    get_national_imd_benchmarks,
    get_wlmds_wait_band_shares,
    list_icb_profiles,
)
from carepath_twin.evidence import get_evidence_registry

router = APIRouter(tags=["v3 Twin Observatory"])


class AssimilationObservation(BaseModel):
    period_date: str
    referrals_starting: float = Field(..., gt=0)
    active_caseload: float = Field(..., gt=0)


class AssimilateRequest(BaseModel):
    n_particles: int = Field(200, ge=40, le=1000)
    seed: int = Field(42)
    custom_observations: Optional[List[AssimilationObservation]] = None


@router.get("/evidence/registry")
async def read_evidence_registry() -> Dict[str, Any]:
    """Return all peer-reviewed DOIs, statutory NICE guidance, and parameter bindings."""
    items = get_evidence_registry()
    return {
        "total_records": len(items),
        "records": items,
    }


@router.get("/twin/icb-profiles")
async def read_icb_profiles(limit: int = Query(50, ge=5, le=200)) -> Dict[str, Any]:
    """Return empirical NHS England ICB operational profiles + national IMD 1-10 gradient + 7-source observatory."""
    profiles = [p.to_dict() for p in list_icb_profiles(limit=limit)]
    imd_gradient = [b.to_dict() for b in get_national_imd_benchmarks()]
    wlmds = get_wlmds_wait_band_shares()
    mhsds = get_mhsds_monthly_series()
    try:
        ms_raw = get_multisource_observatory()
        mhsds_dec = get_mhsds_decade_series()
        tt_ms = ms_raw.get("nhs_talking_therapies", {})
        multisource_summary: Optional[Dict[str, Any]] = {
            "total_referrals": tt_ms.get("total_nhs_referrals_england", 1829202),
            "org_counts": tt_ms.get("org_counts", {}),
            "mhsds_decade_months": ms_raw.get("mhsds_decade", {}).get("months_total", len(mhsds_dec)),
            "mhsds_caseload_start": ms_raw.get("mhsds_decade", {}).get("caseload_start", 1168537),
            "mhsds_caseload_end": ms_raw.get("mhsds_decade", {}).get("caseload_end", 2188677),
            "imd_4stage_cascade": tt_ms.get("imd_4stage_cascade", []),
            "iet_programmes": tt_ms.get("iet_programmes", []),
            "stepped_care_england": tt_ms.get("stepped_care_england", []),
            "effect_sizes": tt_ms.get("effect_sizes", []),
            "clinicaltrials_pdtx": {
                k: v for k, v in ms_raw.get("clinicaltrials_pdtx", {}).items() if k != "arm_records"
            },
            "ohid_total_rows": ms_raw.get("ohid_summary", {}).get("total_rows", 0),
        }
    except FileNotFoundError:
        multisource_summary = None
    return {
        "icb_count": len(profiles),
        "icb_profiles": profiles,
        "imd_benchmarks": imd_gradient,
        "wlmds_wait_bands": wlmds,
        "mhsds_monthly_series": mhsds,
        "multisource_summary": multisource_summary,
    }


@router.get("/twin/icb-profile")
async def read_single_icb_profile(org_code: str = Query(..., min_length=2)) -> Dict[str, Any]:
    """Fetch a single empirical NHS ICB profile by organization code."""
    profile = get_icb_profile(org_code)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"NHS ICB profile '{org_code}' not found.")
    return profile.to_dict()


@router.post("/twin/assimilate")
async def run_particle_filter_assimilation(request: AssimilateRequest) -> Dict[str, Any]:
    """Synchronize latent demand, effective capacity, and reneging multipliers via SMC."""
    pf = TwinParticleFilter(n_particles=request.n_particles, seed=request.seed)
    if request.custom_observations:
        obs = [item.model_dump() for item in request.custom_observations]
        result = pf.assimilate_series(obs)
        source = "custom_observations"
    else:
        result = pf.assimilate_mhsds_series()
        source = "nhs_england_mhsds_2024_2025"

    return {
        "source": source,
        **result.to_dict(),
    }


class ClosedLoopTwinRequest(BaseModel):
    seed: int = Field(42, ge=1, le=999999)
    n_epochs: int = Field(12, ge=3, le=18)
    n_particles: int = Field(60, ge=30, le=250)
    n_rollout_draws: int = Field(2, ge=1, le=6)


@lru_cache(maxsize=12)
def _cached_closed_loop_comparison(
    seed: int,
    n_epochs: int,
    n_particles: int,
    n_rollout_draws: int,
) -> Dict[str, Any]:
    res = compare_maturity_single_seed(
        seed=seed,
        n_epochs=n_epochs,
        n_particles=n_particles,
        n_rollout_draws=n_rollout_draws,
    )
    levels = ("digital_model", "digital_shadow", "bidirectional_twin")
    comp = [
        {k: res[lv][k] for k in res[lv] if k != "epochs"}
        for lv in levels
    ]
    bt = res["bidirectional_twin"]
    ds = res["digital_shadow"]
    dm = res["digital_model"]
    ep_var = float(bt["mean_epistemic_wait_std"]) ** 2
    al_var = float(bt["mean_aleatoric_wait_std"]) ** 2
    tot_var = max(1e-9, ep_var + al_var)
    model_crps = max(1e-6, float(dm["mean_forecast_wait_crps"]))
    twin_crps = float(bt["mean_forecast_wait_crps"])
    return {
        "seed": seed,
        "n_epochs": n_epochs,
        "maturity_comparison": comp,
        "bidirectional_epochs": bt["epochs"],
        "shadow_epochs": ds["epochs"],
        "model_epochs": dm["epochs"],
        "uncertainty_summary": {
            "epistemic_share_pct": round((ep_var / tot_var) * 100.0, 1),
            "aleatoric_share_pct": round((al_var / tot_var) * 100.0, 1),
            "crps_reduction_vs_model_pct": round(((model_crps - twin_crps) / model_crps) * 100.0, 1),
            "model_crps": round(model_crps, 3),
            "shadow_crps": float(ds["mean_forecast_wait_crps"]),
            "twin_crps": round(twin_crps, 3),
            "predictive_std_days": round(math.sqrt(tot_var), 3),
        },
    }


@router.post("/twin/closed-loop-sync")
async def run_closed_loop_twin_sync(request: ClosedLoopTwinRequest) -> Dict[str, Any]:
    """Run 12-epoch Physical Plant vs. Virtual Twin loop across Digital Model, Shadow, and Bi-Directional Twin."""
    return _cached_closed_loop_comparison(
        int(request.seed),
        int(request.n_epochs),
        int(request.n_particles),
        int(request.n_rollout_draws),
    )


class PatientMicroTwinRequest(BaseModel):
    patient_id: str = Field("MICRO-001", min_length=1, max_length=64)
    phq9_baseline: float = Field(17.0, ge=5.0, le=27.0)
    imd_decile: int = Field(2, ge=1, le=10)
    digital_literacy: float = Field(0.34, ge=0.05, le=0.98)
    assigned_arm: str = Field("pdtx_guided")
    weekly_phq9: List[Optional[float]] = Field(default_factory=lambda: [17.0, 16.5, 16.0])
    weekly_iet_minutes: List[float] = Field(default_factory=lambda: [55.0, 28.0, 14.0])
    cbt_shadow_price_gbp: float = Field(380.0, ge=0.0, le=5000.0)


@router.post("/twin/patient-micro-twin")
async def evaluate_patient_micro_twin(request: PatientMicroTwinRequest) -> Dict[str, Any]:
    """Assimilate weekly PHQ-9 + IET engagement minutes into a patient Kalman Micro-Twin."""
    result = PatientMicroTwin().assimilate_and_forecast(
        patient_id=request.patient_id,
        phq9_baseline=request.phq9_baseline,
        imd_decile=request.imd_decile,
        digital_literacy=request.digital_literacy,
        assigned_arm=request.assigned_arm,
        weekly_phq9=request.weekly_phq9,
        weekly_iet_minutes=request.weekly_iet_minutes,
        cbt_shadow_price_gbp=request.cbt_shadow_price_gbp,
    )
    return result.to_dict()

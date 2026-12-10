"""v3 CE-C3R Per-Patient Counterfactual Router Inspector & GP-MOBO 4D Pareto Optimization."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter
import numpy as np
from pydantic import BaseModel, Field

from carepath_twin.domain.economics import phq9_gad7_to_eq5d3l
from carepath_twin.domain.models import (
    DiagnosisGroup,
    ExogenousPolicyConfig,
    PatientContext,
    RoutingMode,
)
from carepath_twin.optimization import PathwayMOBO
from carepath_twin.simulation.network import QueueStateSnapshot
from routers.v3.state import get_cached_router

router = APIRouter(tags=["v3 Control & Pareto MOBO"])


class RoutePatientRequest(BaseModel):
    phq9_baseline: float = Field(15.0, ge=5.0, le=27.0)
    gad7_baseline: float = Field(13.0, ge=4.0, le=21.0)
    imd_decile: int = Field(2, ge=1, le=10)
    age: int = Field(42, ge=18, le=85)
    diagnosis: DiagnosisGroup = DiagnosisGroup.DEPRESSION
    has_ltc: bool = False
    digital_literacy: float = Field(0.42, ge=0.05, le=0.98)
    cbt_utilization: float = Field(0.88, ge=0.10, le=1.30)
    pwp_utilization: float = Field(0.76, ge=0.10, le=1.30)
    navigator_utilization: float = Field(0.58, ge=0.10, le=1.30)
    equity_mode_enabled: bool = True


class ParetoMOBORequest(BaseModel):
    annual_referrals: int = Field(1800, ge=600, le=4000)
    total_clinical_fte: float = Field(14.0, ge=6.0, le=30.0)
    demand_multiplier: float = Field(1.25, ge=0.70, le=1.80)
    n_init: int = Field(6, ge=4, le=16)
    n_iter: int = Field(4, ge=1, le=12)
    icb_org_code: Optional[str] = None
    seed: int = Field(42, ge=1, le=99999)


@router.post("/control/route-patient")
async def inspect_patient_routing(request: RoutePatientRequest) -> Dict[str, Any]:
    """Explain single-patient CE-C3R routing decision: CATE, conformal mask, step-up load & duals."""
    mode = RoutingMode.CE_C3T_FULL.value if request.equity_mode_enabled else RoutingMode.LYAPUNOV_QUEUE_ONLY.value
    ce_router = get_cached_router(routing_mode=mode)

    patient = PatientContext(
        patient_id="INSPECT-001",
        arrival_day=120.0,
        phq9_baseline=request.phq9_baseline,
        gad7_baseline=request.gad7_baseline,
        imd_decile=request.imd_decile,
        age=request.age,
        diagnosis=request.diagnosis,
        has_ltc=request.has_ltc,
        digital_literacy=request.digital_literacy,
    )

    pwp_cap = ce_router.config.pwp_fte * ce_router.config.pwp_max_caseload_per_fte
    cbt_cap = ce_router.config.cbt_fte * ce_router.config.cbt_max_caseload_per_fte
    nav_cap = ce_router.config.navigator_fte * ce_router.config.navigator_max_caseload_per_fte

    q_snap = QueueStateSnapshot(
        day=120.0,
        pwp_caseload_used=min(pwp_cap, pwp_cap * request.pwp_utilization),
        pwp_caseload_cap=pwp_cap,
        pwp_queue_len=max(0, int((request.pwp_utilization - 0.85) * 80)),
        cbt_caseload_used=min(cbt_cap, cbt_cap * request.cbt_utilization),
        cbt_caseload_cap=cbt_cap,
        cbt_queue_len=max(0, int((request.cbt_utilization - 0.82) * 90)),
        navigator_caseload_used=min(nav_cap, nav_cap * request.navigator_utilization),
        navigator_caseload_cap=nav_cap,
        navigator_queue_len=max(0, int((request.navigator_utilization - 0.88) * 30)),
    )

    # Set shadow prices proportional to requested instantaneous congestion for live inspection
    saved_duals = (ce_router.nu_pwp, ce_router.nu_cbt, ce_router.nu_nav)
    try:
        ce_router.nu_pwp = max(0.0, (request.pwp_utilization - 0.72) * 1400.0)
        ce_router.nu_cbt = max(0.0, (request.cbt_utilization - 0.72) * 2400.0)
        ce_router.nu_nav = max(0.0, (request.navigator_utilization - 0.80) * 1100.0)
        rng = np.random.default_rng(42)
        decision = ce_router.select_arm(patient, q_snap, rng, deterministic_eval=True)
    finally:
        ce_router.nu_pwp, ce_router.nu_cbt, ce_router.nu_nav = saved_duals

    return {
        "patient": patient.to_dict(),
        "baseline_eq5d3l": round(phq9_gad7_to_eq5d3l(patient.phq9_baseline, patient.gad7_baseline, patient.age), 4),
        "queue_snapshot": {
            "pwp_utilization": round(q_snap.pwp_utilization, 3),
            "cbt_utilization": round(q_snap.cbt_utilization, 3),
            "navigator_utilization": round(q_snap.navigator_utilization, 3),
            "cbt_queue_len": q_snap.cbt_queue_len,
        },
        "chosen_arm": decision.arm.value,
        "propensities": decision.propensities,
        "explanation": decision.explanation,
    }


@router.post("/optimize/pareto")
async def run_gp_mobo_optimization(request: ParetoMOBORequest) -> Dict[str, Any]:
    """Run GP-MOBO (qEHVI) over strictly exogenous operational levers (QALYs, CVaR_90, NMB, Equity)."""
    base_cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.CE_C3T_FULL,
        annual_referrals=request.annual_referrals,
        simulation_days=240,
        pwp_fte=round(request.total_clinical_fte * 0.46, 2),
        cbt_fte=round(request.total_clinical_fte * 0.54, 2),
        navigator_fte=2.0,
        demand_multiplier=request.demand_multiplier,
        icb_org_code=request.icb_org_code,
        seed=request.seed,
    )
    mobo = PathwayMOBO(base_config=base_cfg, total_clinical_fte=request.total_clinical_fte)
    result = mobo.optimize(n_init=request.n_init, n_iter=request.n_iter)
    return {
        "base_config": base_cfg.to_dict(),
        **result.to_dict(),
    }

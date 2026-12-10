"""v3 Multi-Tier Caseload-Slot Stepped-Care Simulation endpoint."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from carepath_twin.assimilation import TwinParticleFilter
from carepath_twin.control.primal_dual_router import build_ce_c3t_router
from carepath_twin.domain.models import ExogenousPolicyConfig, RoutingMode
from carepath_twin.simulation.network import (
    GeneralPathwayGraphAdapter,
    SteppedCareTwinSimulator,
    synthesize_warm_state_from_assimilated,
)

router = APIRouter(tags=["v3 Pathway Twin Simulation"])


class SimulationV3Request(BaseModel):
    routing_mode: RoutingMode = RoutingMode.CE_C3T_FULL
    pathway_adapter: str = Field("stepped_care", description="stepped_care | urgent_care | elective_rtt")
    annual_referrals: int = Field(1800, ge=300, le=6000)
    simulation_days: int = Field(365, ge=60, le=730)
    pwp_fte: float = Field(6.5, ge=1.0, le=30.0)
    cbt_fte: float = Field(7.5, ge=1.0, le=30.0)
    navigator_fte: float = Field(2.0, ge=0.2, le=15.0)
    step_up_review_week: int = Field(4, ge=2, le=8)
    step_up_phq9_min_drop: float = Field(3.0, ge=1.0, le=8.0)
    target_utilization: float = Field(0.82, ge=0.60, le=0.95)
    equity_slack_delta: float = Field(0.05, ge=0.01, le=0.25)
    conformal_alpha: float = Field(0.10, ge=0.02, le=0.30)
    demand_multiplier: float = Field(1.0, ge=0.5, le=2.0)
    seasonal_amplitude: float = Field(0.16, ge=0.0, le=0.45)
    pdtx_drift_day: Optional[int] = Field(None, ge=30, le=700)
    pdtx_drift_dropout_bump: float = Field(0.0, ge=0.0, le=0.40)
    enable_clinician_overrides: bool = True
    icb_org_code: Optional[str] = None
    warm_start_from_twin: bool = False
    seed: int = Field(42, ge=1, le=999999)


@router.post("/simulation/run")
async def run_v3_simulation(request: SimulationV3Request) -> Dict[str, Any]:
    """Execute unified Caseload-Slot DES simulation with Step-Up escalation and CRN seeds."""
    cfg = ExogenousPolicyConfig(
        routing_mode=request.routing_mode,
        annual_referrals=request.annual_referrals,
        simulation_days=request.simulation_days,
        pwp_fte=request.pwp_fte,
        cbt_fte=request.cbt_fte,
        navigator_fte=request.navigator_fte,
        step_up_review_week=request.step_up_review_week,
        step_up_phq9_min_drop=request.step_up_phq9_min_drop,
        target_utilization=request.target_utilization,
        equity_slack_delta=request.equity_slack_delta,
        conformal_alpha=request.conformal_alpha,
        demand_multiplier=request.demand_multiplier,
        seasonal_amplitude=request.seasonal_amplitude,
        pdtx_drift_day=request.pdtx_drift_day,
        pdtx_drift_dropout_bump=request.pdtx_drift_dropout_bump,
        enable_clinician_overrides=request.enable_clinician_overrides,
        icb_org_code=request.icb_org_code,
        seed=request.seed,
    )

    adaptive_modes = {
        RoutingMode.LYAPUNOV_QUEUE_ONLY,
        RoutingMode.CE_C3T_UNCORRECTED,
        RoutingMode.CE_C3T_FULL,
    }
    router_obj = build_ce_c3t_router(cfg) if cfg.routing_mode in adaptive_modes else None

    if request.pathway_adapter != "stepped_care":
        adapted = GeneralPathwayGraphAdapter.run_adapter(request.pathway_adapter, cfg, router=router_obj)
        return {
            "config": cfg.to_dict(),
            **adapted,
        }

    initial_state_summary: Optional[Dict[str, Any]] = None
    if request.warm_start_from_twin:
        pf = TwinParticleFilter(n_particles=120, seed=request.seed).assimilate_mhsds_series()
        warm_state = synthesize_warm_state_from_assimilated(
            cfg,
            demand_multiplier=pf.latest_demand_multiplier,
            capacity_factor=pf.latest_capacity_factor,
            reneging_factor=pf.latest_reneging_factor,
            router=router_obj,
            seed=request.seed,
        )
        initial_state_summary = warm_state.summary_counts()
        summary, episodes, term_state = SteppedCareTwinSimulator(cfg).run_with_state(
            router=router_obj,
            initial_state=warm_state,
        )
        term_summary: Optional[Dict[str, Any]] = term_state.summary_counts()
    else:
        summary, episodes = SteppedCareTwinSimulator(cfg).run(router=router_obj)
        term_summary = None

    return {
        "adapter_key": "stepped_care",
        "adapter_label": "NHS Talking Therapies Stepped Care + PDTx",
        "tiers": ["Triage", "PDTx_Guided / PDTx_Navigator / Step2_PWP", "Week-4 Step-Up", "Step3_CBT"],
        "config": cfg.to_dict(),
        "warm_started": bool(request.warm_start_from_twin),
        "initial_clinic_state": initial_state_summary,
        "terminal_clinic_state": term_summary,
        "summary": summary.to_dict(),
        "episodes_count": len(episodes),
        "sample_episodes": [ep.to_dict() for ep in episodes[:25]],
    }

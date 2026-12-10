"""v3 Counterfactual DR-OPE Governance Gate, Anytime-Valid e-Process, Ledger & Publication Benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from carepath_twin.control.primal_dual_router import build_ce_c3t_router
from carepath_twin.domain.models import ExogenousPolicyConfig, RoutingMode
from carepath_twin.governance import ShadowTwinGovernanceGate
from carepath_twin.simulation.network import SteppedCareTwinSimulator
from routers.v3.state import get_policy_registry

router = APIRouter(tags=["v3 Counterfactual Governance"])


class OPEGateRequest(BaseModel):
    candidate_label: str = Field("CE-C3T Full Adaptive Equity Policy")
    candidate_mode: RoutingMode = RoutingMode.CE_C3T_FULL
    annual_referrals: int = Field(1600, ge=400, le=4000)
    pwp_fte: float = Field(6.5, ge=1.0, le=30.0)
    cbt_fte: float = Field(7.5, ge=1.0, le=30.0)
    navigator_fte: float = Field(2.0, ge=0.2, le=15.0)
    alpha_gate: float = Field(0.05, ge=0.005, le=0.20)
    min_imd_parity: float = Field(0.72, ge=0.50, le=0.95)
    max_cvar90_wait_days: float = Field(60.0, ge=15.0, le=180.0)
    demand_multiplier: float = Field(1.15, ge=0.70, le=1.60)
    seed: int = Field(42, ge=1, le=99999)


class PromotePolicyRequest(BaseModel):
    policy_label: str
    routing_mode: RoutingMode = RoutingMode.CE_C3T_FULL
    signed_off_by: str = Field(..., min_length=2)
    e_value: float = Field(..., gt=0.0)
    dr_nmb_gain_gbp: float = 0.0
    pwp_fte: float = 6.5
    cbt_fte: float = 7.5
    navigator_fte: float = 2.0


class RollbackRequest(BaseModel):
    target_version_id: Optional[str] = None
    operator: str = "clinical_safety_officer"


@router.post("/governance/ope-gate")
async def run_ope_governance_gate(request: OPEGateRequest) -> Dict[str, Any]:
    """Evaluate candidate policy using Doubly-Robust OPE + Waudby-Smith & Ramdas e-Process."""
    behav_cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.STATIC_PDTX_40,
        annual_referrals=request.annual_referrals,
        simulation_days=240,
        pwp_fte=request.pwp_fte,
        cbt_fte=request.cbt_fte,
        navigator_fte=request.navigator_fte,
        demand_multiplier=request.demand_multiplier,
        seed=request.seed + 303,
    )
    _, behavior_episodes = SteppedCareTwinSimulator(behav_cfg).run()

    cand_cfg = ExogenousPolicyConfig(
        routing_mode=request.candidate_mode,
        annual_referrals=request.annual_referrals,
        simulation_days=240,
        pwp_fte=request.pwp_fte,
        cbt_fte=request.cbt_fte,
        navigator_fte=request.navigator_fte,
        demand_multiplier=request.demand_multiplier,
        seed=request.seed,
    )
    cand_router = build_ce_c3t_router(cand_cfg, historical_episodes=behavior_episodes[:320])

    base_shadow_cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.TRADITIONAL_STEPPED_CARE,
        annual_referrals=request.annual_referrals,
        simulation_days=240,
        pwp_fte=request.pwp_fte,
        cbt_fte=request.cbt_fte,
        navigator_fte=request.navigator_fte,
        demand_multiplier=request.demand_multiplier,
        seed=request.seed,
    )

    gate = ShadowTwinGovernanceGate(
        alpha_gate=request.alpha_gate,
        min_imd_parity=request.min_imd_parity,
        max_cvar90_wait_days=request.max_cvar90_wait_days,
    )
    eval_res = gate.evaluate_candidate(
        candidate_label=request.candidate_label,
        candidate_config=cand_cfg,
        candidate_router=cand_router,
        behavior_episodes=behavior_episodes[320:],
        learner=cand_router.learner,
        baseline_shadow_config=base_shadow_cfg,
    )
    return {
        "reporting_alignment": {
            "decide_ai_compliant": True,
            "tripod_ai_compliant": True,
            "human_signoff_required": True,
            "intended_use": "Decision-support for healthcare pathway capacity & stepped-care routing; not autonomous clinical diagnosis.",
        },
        **eval_res.to_dict(),
    }


@router.get("/governance/ledger")
async def get_governance_ledger() -> Dict[str, Any]:
    """Return immutable SHA-256 policy version ledger and active deployed policy."""
    registry = get_policy_registry()
    entries = [e.to_dict() for e in registry.list_entries()]
    return {
        "active_policy": registry.active_entry().to_dict(),
        "total_versions": len(entries),
        "entries": entries,
    }


@router.post("/governance/promote")
async def promote_policy_version(request: PromotePolicyRequest) -> Dict[str, Any]:
    """Promote candidate policy after sequential e-Process & human sign-off verification."""
    registry = get_policy_registry()
    cfg = ExogenousPolicyConfig(
        routing_mode=request.routing_mode,
        pwp_fte=request.pwp_fte,
        cbt_fte=request.cbt_fte,
        navigator_fte=request.navigator_fte,
    )
    try:
        promoted = registry.promote(
            policy_label=request.policy_label,
            config=cfg,
            signed_off_by=request.signed_off_by,
            e_value=request.e_value,
            dr_nmb_gain_gbp=request.dr_nmb_gain_gbp,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "promoted",
        "active_policy": promoted.to_dict(),
        "entries": [e.to_dict() for e in registry.list_entries()],
    }


@router.post("/governance/rollback")
async def rollback_policy_version(request: RollbackRequest) -> Dict[str, Any]:
    """Rollback to previous or specified governed policy version."""
    registry = get_policy_registry()
    try:
        restored = registry.rollback(
            target_version_id=request.target_version_id,
            operator=request.operator,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        "status": "rolled_back",
        "active_policy": restored.to_dict(),
        "entries": [e.to_dict() for e in registry.list_entries()],
    }


@router.get("/benchmarks/publication-results")
async def read_publication_benchmark_results() -> Dict[str, Any]:
    """Return archived 7-policy publication benchmark JSON or compute lightweight live summary."""
    repo_root = Path(__file__).resolve().parents[3]
    results_path = repo_root / "docs" / "V3_EXPERIMENTAL_RESULTS.json"
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return {
            "source": "archived_publication_suite",
            "artifact_path": "docs/V3_EXPERIMENTAL_RESULTS.json",
            **data,
        }

    # Live compact 1-rep fallback if publication artifact hasn't been generated yet
    rows = []
    for mode in RoutingMode:
        cfg = ExogenousPolicyConfig(
            routing_mode=mode,
            annual_referrals=1800,
            simulation_days=180,
            pwp_fte=6.5,
            cbt_fte=7.5,
            navigator_fte=2.0,
            demand_multiplier=1.30,
            seed=42,
        )
        r_obj = (
            build_ce_c3t_router(cfg)
            if mode in {RoutingMode.LYAPUNOV_QUEUE_ONLY, RoutingMode.CE_C3T_UNCORRECTED, RoutingMode.CE_C3T_FULL}
            else None
        )
        summary, _ = SteppedCareTwinSimulator(cfg).run(router=r_obj)
        rows.append(
            {
                "regime": "winter_surge_30pct",
                "policy": mode.value,
                "mean_wait_days": summary.mean_wait_days,
                "cvar90_wait_days": summary.cvar90_wait_days,
                "mean_hidden_wait_days": summary.mean_hidden_wait_days,
                "cbt_utilization": summary.cbt_caseload_utilization,
                "recovery_per_referral": summary.recovery_rate_per_referral,
                "imd_deprived_recovery": summary.imd_deprived_recovery_rate,
                "imd_affluent_recovery": summary.imd_affluent_recovery_rate,
                "imd_recovery_parity_ratio": summary.imd_recovery_parity_ratio,
                "total_qalys": summary.total_qalys,
                "net_monetary_benefit_gbp": summary.net_monetary_benefit_gbp,
            }
        )
    return {
        "source": "live_compact_benchmark",
        "replications": 1,
        "regimes": {"winter_surge_30pct": rows},
    }

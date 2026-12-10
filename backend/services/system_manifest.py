"""Clean backend system manifest builder for CarePath Adaptive Digital Twin (CE-C3T v3.5)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import os

from services.etl.config import (
    DATASETS,
    get_dataset_adaptive_role,
    get_dataset_live_update_mode,
    get_public_dataset_keys,
    supports_adaptive_readiness_gate,
    summarize_dataset_roles,
)


def _resolve_backend_port() -> int:
    raw = os.getenv("PORT", os.getenv("BACKEND_PORT", "8010"))
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 8010


def _dataset_surface_summary() -> dict[str, object]:
    enabled_sources = {key: cfg for key, cfg in DATASETS.items() if cfg.get("enabled", True)}
    access_tiers = Counter(str(cfg.get("access_tier", "unknown")) for cfg in enabled_sources.values())
    role_counts = summarize_dataset_roles(require_enabled=True)
    live_update_modes = Counter(get_dataset_live_update_mode(key) for key in enabled_sources)
    public_enabled = get_public_dataset_keys(
        include_synthetic=True,
        require_enabled=True,
        require_runtime_ready=False,
    )
    return {
        "configured_sources": len(DATASETS),
        "enabled_sources": len(enabled_sources),
        "enabled_public_or_synthetic_sources": len(public_enabled),
        "access_tiers": dict(sorted(access_tiers.items())),
        "role_counts": role_counts,
        "live_update_modes": dict(sorted(live_update_modes.items())),
        "readiness_gating_source_keys": sorted(
            key for key in enabled_sources if supports_adaptive_readiness_gate(key)
        ),
        "operational_signal_source_keys": sorted(
            key for key in enabled_sources if get_dataset_adaptive_role(key) == "operational_signal"
        ),
        "validation_source_keys": sorted(
            key for key in enabled_sources if get_dataset_adaptive_role(key) == "validation_benchmark"
        ),
    }


def build_system_manifest() -> dict[str, object]:
    """Return a clean, self-describing runtime contract for CarePath Twin v3.5 (CE-C3T)."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "product": {
            "name": "CarePath Adaptive Digital Twin",
            "version": "3.5.0",
            "architecture": "CE-C3T (Congestion- & Equity-Aware Causal Contextual Digital Twin)",
            "build_focus": "ce_c3t_v3_scientific_cockpit",
        },
        "runtime": {
            "api_prefix": "/api/v3",
            "backend_default_port": _resolve_backend_port(),
            "frontend_default_port": 3000,
            "access_mode": "open_access_research",
        },
        "adaptive_ai": {
            "enabled": True,
            "mode": "doubly_robust_causal_contextual_primal_dual",
            "human_review_required": True,
            "retraining_execution": {
                "status": "online_sherman_morrison_and_ope_e_process_gate",
                "execution_available": True,
                "gate_endpoint": "/api/v3/governance/ope-gate",
                "promote_endpoint": "/api/v3/governance/promote",
                "rollback_endpoint": "/api/v3/governance/rollback",
            },
            "uncertainty_and_robustness": [
                "Counterfactual Propensity-Weighted Mondrian + Live ACI Conformal (CF-W-MCI)",
                "Tan/Dorn-Guo Sharp Marginal Sensitivity Bounds (Gamma*)",
                "Adams & MacKay BOCPD + Power-Prior Covariance Tempering",
                "Coupled Stepped-Care Fluid Equilibrium Queue-Interference OPE",
                "Heteroscedastic Cholesky Matern-5/2 Stochastic Kriging GP-MOBO",
            ],
        },
        "active_routers": [
            {"key": "twin_sync", "prefix": "/api/v3", "description": "Evidence registry, NHS ICB observatory & MHSDS particle filter"},
            {"key": "simulation", "prefix": "/api/v3", "description": "Multi-tier G/G/c+G caseload-slot DES + UEC/RTT pathway adapters"},
            {"key": "causal_learning", "prefix": "/api/v3", "description": "DR-CATE, Gamma sensitivity, CF-W-MCI conformal & BOCPD lab"},
            {"key": "control_mobo", "prefix": "/api/v3", "description": "CE-C3R patient routing inspector & 4D Stochastic Kriging GP-MOBO"},
            {"key": "governance", "prefix": "/api/v3", "description": "Interference-adjusted DR-OPE, betting e-Process, ledger & benchmarks"},
            {"key": "system", "prefix": "/api/v3", "description": "Runtime self-description manifest"},
        ],
        "operator_workflow": [
            {"stage": "observatory", "title": "Observatory & MHSDS SMC Assimilation"},
            {"stage": "pathway", "title": "G/G/c+G Pathway Twin & Step-Up DES"},
            {"stage": "causal", "title": "Causal Debiasing, Gamma* Sensitivity & CF-W-MCI Lab"},
            {"stage": "pareto", "title": "4D Stochastic Kriging Pareto & CE-C3R Inspector"},
            {"stage": "governance", "title": "Interference DR-OPE, e-Process Gate & Policy Ledger"},
        ],
        "data_surface": _dataset_surface_summary(),
    }

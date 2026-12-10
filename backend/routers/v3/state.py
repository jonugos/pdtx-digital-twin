"""Shared stateful runtime store for CarePath Twin v3 services (cleanly isolated for tests)."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict

from carepath_twin.control.primal_dual_router import PrimalDualContextualRouter, build_ce_c3t_router
from carepath_twin.domain.models import ExogenousPolicyConfig, RoutingMode
from carepath_twin.governance.ope_gate import PolicyRegistry

_REGISTRY = PolicyRegistry()
_ROUTER_CACHE: Dict[str, PrimalDualContextualRouter] = {}


def get_policy_registry() -> PolicyRegistry:
    return _REGISTRY


@lru_cache(maxsize=8)
def get_cached_router(
    routing_mode: str = RoutingMode.CE_C3T_FULL.value,
    annual_referrals: int = 1800,
    pwp_fte: float = 6.5,
    cbt_fte: float = 7.5,
    navigator_fte: float = 2.0,
    icb_org_code: str = "",
    seed: int = 42,
) -> PrimalDualContextualRouter:
    cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode(routing_mode),
        annual_referrals=annual_referrals,
        pwp_fte=pwp_fte,
        cbt_fte=cbt_fte,
        navigator_fte=navigator_fte,
        icb_org_code=icb_org_code or None,
        seed=seed,
    )
    return build_ce_c3t_router(cfg)

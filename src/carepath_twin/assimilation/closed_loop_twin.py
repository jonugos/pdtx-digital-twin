"""Closed-loop Bi-Directional Predictive Digital Twin & Digital Maturity Ladder.

Implements explicit Physical Clinic Plant vs. Virtual Twin separation across K consecutive
30-day epochs under unannounced compound operational shocks (demand surges, clinician sickness
absence, and digital adherence decay), comparing the Kritzinger / NASEM maturity hierarchy:
    Level 1: Digital Model      (open-loop cold-started static simulation)
    Level 2: Digital Shadow     (1-way SMC assimilation + warm-started UQ forecasts)
    Level 3: Bi-Directional Twin(closed-loop warm-started posterior MPC + micro-twin rescue)
with Law-of-Total-Variance decomposition into epistemic state vs. aleatoric pathway uncertainty.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
from dataclasses import dataclass
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import wilcoxon

from carepath_twin.assimilation.patient_micro_twin import _gaussian_crps
from carepath_twin.assimilation.particle_filter import TwinParticleFilter
from carepath_twin.control.primal_dual_router import PrimalDualContextualRouter, build_ce_c3t_router
from carepath_twin.domain.models import (
    ExogenousPolicyConfig,
    RoutingMode,
    WarmStartClinicState,
)
from carepath_twin.simulation.network import SteppedCareTwinSimulator

# Unannounced physical plant compound shock schedule across 12 consecutive 30-day epochs
PHYS_DEMAND_SCHEDULE = [1.02, 1.04, 1.24, 1.38, 1.42, 1.28, 1.18, 1.10, 1.06, 1.04, 1.05, 1.04]
PHYS_CBT_CAP_SCHEDULE = [1.00, 1.00, 1.00, 0.96, 0.80, 0.76, 0.78, 0.84, 0.94, 0.98, 1.00, 1.00]
PHYS_PDTX_DRIFT_SCHEDULE = [0.00, 0.00, 0.00, 0.00, 0.04, 0.18, 0.24, 0.24, 0.18, 0.12, 0.04, 0.02]
PHYS_RENEGE_SCHEDULE = [1.00, 1.00, 1.05, 1.10, 1.14, 1.12, 1.08, 1.04, 1.02, 1.00, 1.00, 1.00]


@dataclass(frozen=True)
class MPCPostureSpec:
    """Operational receding-horizon control posture evaluated in posterior twin rollouts."""

    key: str
    label: str
    pwp_fte: float
    cbt_fte: float
    navigator_fte: float
    target_utilization: float
    conformal_alpha: float
    micro_twin_rescue: bool
    flex_surcharge_gbp: float


MPC_POSTURES: Dict[str, MPCPostureSpec] = {
    "nominal": MPCPostureSpec(
        key="nominal",
        label="Nominal Baseline Posture",
        pwp_fte=6.5,
        cbt_fte=7.5,
        navigator_fte=2.0,
        target_utilization=0.82,
        conformal_alpha=0.10,
        micro_twin_rescue=False,
        flex_surcharge_gbp=0.0,
    ),
    "surge_navigator_flex": MPCPostureSpec(
        key="surge_navigator_flex",
        label="Navigator Flex + Micro-Twin Rescue",
        pwp_fte=5.5,
        cbt_fte=7.5,
        navigator_fte=3.4,
        target_utilization=0.79,
        conformal_alpha=0.09,
        micro_twin_rescue=True,
        flex_surcharge_gbp=1650.0,
    ),
    "cbt_sickness_shield": MPCPostureSpec(
        key="cbt_sickness_shield",
        label="Step-3 CBT Sickness Shield + Cover",
        pwp_fte=5.8,
        cbt_fte=9.2,
        navigator_fte=2.8,
        target_utilization=0.73,
        conformal_alpha=0.10,
        micro_twin_rescue=True,
        flex_surcharge_gbp=3200.0,
    ),
    "combined_surge_drift_mpc": MPCPostureSpec(
        key="combined_surge_drift_mpc",
        label="Full Surge + Drift Shield + Locum CBT",
        pwp_fte=5.5,
        cbt_fte=9.4,
        navigator_fte=3.6,
        target_utilization=0.72,
        conformal_alpha=0.07,
        micro_twin_rescue=True,
        flex_surcharge_gbp=4100.0,
    ),
}


def _build_physical_epoch_config(
    *,
    epoch_idx: int,
    epoch_days: int,
    posture: MPCPostureSpec,
    maturity_level: str,
    epoch_seed: int,
) -> ExogenousPolicyConfig:
    """Create exact Physical Plant configuration for epoch `epoch_idx` (0-indexed)."""
    routing_mode = (
        RoutingMode.LYAPUNOV_QUEUE_ONLY
        if maturity_level == "digital_model"
        else RoutingMode.CE_C3T_FULL
    )
    demand_m = PHYS_DEMAND_SCHEDULE[min(epoch_idx, len(PHYS_DEMAND_SCHEDULE) - 1)]
    cbt_cap_f = PHYS_CBT_CAP_SCHEDULE[min(epoch_idx, len(PHYS_CBT_CAP_SCHEDULE) - 1)]
    drift_bump = PHYS_PDTX_DRIFT_SCHEDULE[min(epoch_idx, len(PHYS_PDTX_DRIFT_SCHEDULE) - 1)]
    ren_f = PHYS_RENEGE_SCHEDULE[min(epoch_idx, len(PHYS_RENEGE_SCHEDULE) - 1)]

    return ExogenousPolicyConfig(
        routing_mode=routing_mode,
        annual_referrals=1800,
        simulation_days=epoch_days,
        pwp_fte=posture.pwp_fte,
        cbt_fte=posture.cbt_fte,
        navigator_fte=posture.navigator_fte,
        target_utilization=posture.target_utilization,
        equity_slack_delta=0.05,
        conformal_alpha=posture.conformal_alpha,
        seasonal_amplitude=0.0,
        demand_multiplier=demand_m,
        effective_cbt_capacity_factor=cbt_cap_f,
        effective_pwp_capacity_factor=1.0,
        reneging_hazard_factor=ren_f,
        pdtx_drift_day=(0 if drift_bump > 0 else None),
        pdtx_drift_dropout_bump=drift_bump,
        enable_clinician_overrides=True,
        epoch_start_day=float(epoch_idx * epoch_days),
        micro_twin_rescue_enabled=(posture.micro_twin_rescue and maturity_level == "bidirectional_twin"),
        seed=epoch_seed,
    )


def _clone_router_fast(template: PrimalDualContextualRouter, new_cfg: ExogenousPolicyConfig) -> PrimalDualContextualRouter:
    """Clone online router state cleanly with frozen learning for fast MPC lookahead rollouts."""
    r_copy = copy.copy(template)
    r_copy.config = new_cfg
    r_copy.freeze_online_updates = True
    return r_copy


def _forecast_next_epoch_uq(
    *,
    warm_state: WarmStartClinicState,
    router_template: PrimalDualContextualRouter,
    posterior_particles: List[List[float]],
    posture: MPCPostureSpec,
    next_epoch_idx: int,
    epoch_days: int,
    rollout_seed_base: int,
    n_inner_draws: int = 2,
) -> Dict[str, Any]:
    """Run warm-started posterior ensemble rollouts and decompose epistemic vs. aleatoric variance."""
    per_particle_means: List[float] = []
    within_vars: List[float] = []
    all_waits: List[float] = []
    all_nmbs: List[float] = []
    all_cvars: List[float] = []
    all_parities: List[float] = []

    for m_idx, pt in enumerate(posterior_particles):
        d_mult, c_fac, r_fac, drop_fac = pt[0], pt[1], pt[2], pt[3]
        inner_waits: List[float] = []
        drift_est = max(0.0, (float(drop_fac) - 1.0) * 0.25)

        for r_idx in range(n_inner_draws):
            cfg_v = ExogenousPolicyConfig(
                routing_mode=RoutingMode.CE_C3T_FULL,
                annual_referrals=1800,
                simulation_days=epoch_days,
                pwp_fte=posture.pwp_fte,
                cbt_fte=posture.cbt_fte,
                navigator_fte=posture.navigator_fte,
                target_utilization=posture.target_utilization,
                conformal_alpha=posture.conformal_alpha,
                seasonal_amplitude=0.0,
                demand_multiplier=float(np.clip(d_mult, 0.60, 1.80)),
                effective_cbt_capacity_factor=float(np.clip(c_fac, 0.60, 1.25)),
                effective_pwp_capacity_factor=1.0,
                reneging_hazard_factor=float(np.clip(r_fac, 0.60, 1.65)),
                pdtx_drift_day=(0 if drift_est > 0.02 else None),
                pdtx_drift_dropout_bump=drift_est,
                epoch_start_day=float(next_epoch_idx * epoch_days),
                micro_twin_rescue_enabled=posture.micro_twin_rescue,
                seed=rollout_seed_base + m_idx * 31 + r_idx,
            )
            r_obj = _clone_router_fast(router_template, cfg_v)
            summ, _, _ = SteppedCareTwinSimulator(cfg_v).run_with_state(
                router=r_obj,
                initial_state=warm_state,
                horizon_extension_days=100.0,
            )
            inner_waits.append(float(summ.mean_wait_days))
            all_waits.append(float(summ.mean_wait_days))
            all_nmbs.append(float(summ.net_monetary_benefit_gbp) - posture.flex_surcharge_gbp)
            all_cvars.append(float(summ.cvar90_wait_days))
            all_parities.append(float(summ.imd_recovery_parity_ratio))

        per_particle_means.append(float(np.mean(inner_waits)))
        within_vars.append(float(np.var(inner_waits, ddof=1)) if len(inner_waits) > 1 else 0.0)

    epistemic_var = float(np.var(per_particle_means, ddof=1)) if len(per_particle_means) > 1 else 0.0
    aleatoric_var = float(np.mean(within_vars))
    total_sd = math.sqrt(max(0.25, epistemic_var + aleatoric_var))
    pred_mean = float(np.mean(all_waits))
    q_low, q_high = np.percentile(all_waits, [5, 95]) if len(all_waits) >= 4 else (pred_mean - 1.645 * total_sd, pred_mean + 1.645 * total_sd)
    ci90_lo = min(float(q_low), pred_mean - 1.45 * total_sd)
    ci90_hi = max(float(q_high), pred_mean + 1.45 * total_sd)

    mean_nmb = float(np.mean(all_nmbs))
    mean_cvar = float(np.mean(all_cvars))
    mean_par = float(np.mean(all_parities))
    mpc_score = (
        mean_nmb
        - 4800.0 * max(0.0, mean_cvar - 38.0)
        - 320000.0 * max(0.0, 0.82 - mean_par)
    )

    return {
        "pred_wait_mean": round(pred_mean, 2),
        "pred_wait_ci90_low": round(max(0.5, ci90_lo), 2),
        "pred_wait_ci90_high": round(ci90_hi, 2),
        "epistemic_wait_std": round(math.sqrt(max(0.0, epistemic_var)), 3),
        "aleatoric_wait_std": round(math.sqrt(max(0.0, aleatoric_var)), 3),
        "total_wait_std": round(total_sd, 3),
        "expected_nmb_gbp": round(mean_nmb, 2),
        "expected_cvar90_days": round(mean_cvar, 2),
        "expected_parity": round(mean_par, 4),
        "mpc_objective": round(mpc_score, 2),
    }


def _shared_spinup_state(seed: int) -> Tuple[WarmStartClinicState, float, float]:
    """Generate steady-state 75-day live NHS clinic state at t=0 across all maturity levels."""
    spin_cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.CE_C3T_FULL,
        annual_referrals=1800,
        simulation_days=75,
        pwp_fte=6.5,
        cbt_fte=7.5,
        navigator_fte=2.0,
        seasonal_amplitude=0.0,
        seed=seed * 97 + 13,
    )
    spin_router = build_ce_c3t_router(spin_cfg)
    summ, _, warm_s = SteppedCareTwinSimulator(spin_cfg).run_with_state(
        router=spin_router,
        horizon_extension_days=40.0,
    )
    counts = warm_s.summary_counts()
    base_load = float(max(20.0, counts["active_caseload_count"] + 2.8 * counts["queued_count"]))
    # Normalize 75-day referral count to 30-day epoch referral baseline
    return warm_s, float(max(30.0, summ.total_referrals * (30.0 / 75.0))), base_load


def run_closed_loop_twin_episode(
    maturity_level: str,
    *,
    seed: int = 42,
    n_epochs: int = 12,
    epoch_days: int = 30,
    n_particles: int = 80,
    n_rollout_draws: int = 2,
    _shared_init: Optional[Tuple[WarmStartClinicState, float, float, PrimalDualContextualRouter, PrimalDualContextualRouter]] = None,
) -> Dict[str, Any]:
    """Run an end-to-end 12-epoch Physical Plant + Virtual Twin episode at the requested maturity level."""
    if maturity_level not in {"digital_model", "digital_shadow", "bidirectional_twin"}:
        raise ValueError(f"Unsupported maturity_level: {maturity_level}")

    rng_pf = np.random.default_rng(seed * 131 + 7)
    if _shared_init is not None:
        base_phys_state, base_refs, base_load, ce_tmpl, lyap_tmpl = _shared_init
        phys_state = copy.deepcopy(base_phys_state)
        base_tmpl = lyap_tmpl if maturity_level == "digital_model" else ce_tmpl
        persistent_router = copy.copy(base_tmpl)
        persistent_router.conformal = copy.deepcopy(base_tmpl.conformal)
        persistent_router.bocpd = copy.deepcopy(base_tmpl.bocpd)
        persistent_router._ema_recovery_by_tier = dict(base_tmpl._ema_recovery_by_tier)
        persistent_router._pdtx_batch_outcomes = list(base_tmpl._pdtx_batch_outcomes)
        persistent_router.freeze_online_updates = False
    else:
        phys_state, base_refs, base_load = _shared_spinup_state(seed)
        init_cfg = ExogenousPolicyConfig(
            routing_mode=(RoutingMode.LYAPUNOV_QUEUE_ONLY if maturity_level == "digital_model" else RoutingMode.CE_C3T_FULL),
            annual_referrals=1800,
            simulation_days=epoch_days,
            pwp_fte=6.5,
            cbt_fte=7.5,
            navigator_fte=2.0,
            seed=seed,
        )
        persistent_router = build_ce_c3t_router(init_cfg)

    pf = TwinParticleFilter(n_particles=n_particles, seed=seed * 53 + 11)
    pf_state = pf.create_initial_ensemble(baseline_referrals=base_refs, baseline_caseload=base_load)

    current_posture = MPC_POSTURES["nominal"]
    pending_forecast: Optional[Dict[str, Any]] = None
    epoch_rows: List[Dict[str, Any]] = []
    all_episodes = []
    total_flex_surcharge = 0.0
    forecast_crps_list: List[float] = []
    forecast_cov_hits: List[float] = []
    nis_list: List[float] = []

    for k in range(n_epochs):
        cfg_phys = _build_physical_epoch_config(
            epoch_idx=k,
            epoch_days=epoch_days,
            posture=current_posture,
            maturity_level=maturity_level,
            epoch_seed=seed * 1000 + k + 1,
        )
        # Apply adaptive posture onto persistent router parameters
        persistent_router.config = cfg_phys
        summ_k, eps_k, phys_state = SteppedCareTwinSimulator(cfg_phys).run_with_state(
            router=persistent_router,
            initial_state=phys_state,
            horizon_extension_days=140.0,
        )
        all_episodes.extend(eps_k)
        surcharge_k = current_posture.flex_surcharge_gbp if maturity_level == "bidirectional_twin" else 0.0
        total_flex_surcharge += surcharge_k

        # Score causal forecast issued at k-1 against realized Physical epoch k wait
        realized_wait = float(summ_k.mean_wait_days)
        if pending_forecast is not None:
            sd_f = max(0.5, float(pending_forecast["total_wait_std"]))
            crps_k = _gaussian_crps(float(pending_forecast["pred_wait_mean"]), sd_f, realized_wait)
            in_ci90 = 1.0 if (pending_forecast["pred_wait_ci90_low"] <= realized_wait <= pending_forecast["pred_wait_ci90_high"]) else 0.0
            forecast_crps_list.append(crps_k)
            forecast_cov_hits.append(in_ci90)

        # Measure Physical telemetry for Virtual Twin ingestion
        counts_k = phys_state.summary_counts()
        pdtx_eps = [e for e in eps_k if "pdtx" in e.assigned_arm and not e.reneged_before_tx]
        pdtx_drop_obs = (
            sum(1 for e in pdtx_eps if e.dropped_out) / max(1, len(pdtx_eps))
            if pdtx_eps
            else 0.25
        )
        obs_load_k = float(counts_k["active_caseload_count"] + 2.8 * counts_k["queued_count"])
        obs_payload = {
            "period_date": f"E{k+1:02d}",
            "referrals_starting": float(max(20, summ_k.total_referrals)),
            "active_caseload": obs_load_k,
            "pdtx_dropout_rate": float(pdtx_drop_obs),
            "baseline_pdtx_dropout_rate": 0.25,
        }

        if maturity_level == "digital_model":
            # Open-loop simulation: frozen static prediction, zero state assimilation, zero feedback actuation
            nis_k = 0.0
            assimilated_d, assimilated_c, assimilated_drop = 1.0, 1.0, 1.0
            next_forecast = {
                "pred_wait_mean": 9.8,
                "pred_wait_ci90_low": 6.2,
                "pred_wait_ci90_high": 14.0,
                "epistemic_wait_std": 0.0,
                "aleatoric_wait_std": 2.4,
                "total_wait_std": 2.4,
            }
            next_posture = MPC_POSTURES["nominal"]
        else:
            pf_step = pf.assimilate_one_step(pf_state, obs_payload)
            nis_k = float(pf_step.nis_stat)
            nis_list.append(nis_k)
            assimilated_d = float(pf_step.demand_mult_mean)
            assimilated_c = float(pf_step.capacity_factor_mean)
            assimilated_drop = float(pf_step.pdtx_dropout_factor_mean)

            if k < n_epochs - 1:
                draws = pf.sample_posterior_particles(pf_state, n_rollout_draws, rng_pf)
                if maturity_level == "digital_shadow":
                    next_forecast = _forecast_next_epoch_uq(
                        warm_state=phys_state,
                        router_template=persistent_router,
                        posterior_particles=draws,
                        posture=MPC_POSTURES["nominal"],
                        next_epoch_idx=k + 1,
                        epoch_days=epoch_days,
                        rollout_seed_base=seed * 5000 + k * 200,
                        n_inner_draws=2,
                    )
                    next_posture = MPC_POSTURES["nominal"]
                else:
                    # Bi-Directional Twin: evaluate candidate receding-horizon MPC postures on shared warm state
                    best_posture = MPC_POSTURES["nominal"]
                    best_eval: Optional[Dict[str, Any]] = None
                    if assimilated_d >= 1.10 or assimilated_c <= 0.95 or assimilated_drop >= 1.12:
                        cand_keys = [
                            "nominal",
                            "surge_navigator_flex",
                            "cbt_sickness_shield",
                            "combined_surge_drift_mpc",
                        ]
                    else:
                        cand_keys = ["nominal", "surge_navigator_flex"]

                    for ck in cand_keys:
                        cand = MPC_POSTURES[ck]
                        ev = _forecast_next_epoch_uq(
                            warm_state=phys_state,
                            router_template=persistent_router,
                            posterior_particles=draws,
                            posture=cand,
                            next_epoch_idx=k + 1,
                            epoch_days=epoch_days,
                            rollout_seed_base=seed * 5000 + k * 200,  # CRN across candidate postures
                            n_inner_draws=2,
                        )
                        if best_eval is None or ev["mpc_objective"] > best_eval["mpc_objective"]:
                            best_eval = ev
                            best_posture = cand
                    next_forecast = best_eval  # type: ignore[assignment]
                    next_posture = best_posture
            else:
                next_forecast = None
                next_posture = current_posture

        epoch_rows.append(
            {
                "epoch": k + 1,
                "day_end": (k + 1) * epoch_days,
                "posture_applied": current_posture.key,
                "posture_label": current_posture.label,
                "true_demand_mult": PHYS_DEMAND_SCHEDULE[k],
                "true_cbt_capacity_factor": PHYS_CBT_CAP_SCHEDULE[k],
                "true_pdtx_drift_bump": PHYS_PDTX_DRIFT_SCHEDULE[k],
                "assimilated_demand_mult": round(assimilated_d, 3),
                "assimilated_capacity_factor": round(assimilated_c, 3),
                "assimilated_pdtx_drop_factor": round(assimilated_drop, 3),
                "nis_stat": round(nis_k, 3),
                "realized_mean_wait_days": round(realized_wait, 2),
                "realized_cvar90_wait_days": round(float(summ_k.cvar90_wait_days), 2),
                "realized_parity": round(float(summ_k.imd_recovery_parity_ratio), 4),
                "realized_nmb_gbp": round(float(summ_k.net_monetary_benefit_gbp) - surcharge_k, 2),
                "forecast_from_prev_mean_wait": (pending_forecast["pred_wait_mean"] if pending_forecast else None),
                "forecast_from_prev_ci90_low": (pending_forecast["pred_wait_ci90_low"] if pending_forecast else None),
                "forecast_from_prev_ci90_high": (pending_forecast["pred_wait_ci90_high"] if pending_forecast else None),
                "epistemic_wait_std": (pending_forecast["epistemic_wait_std"] if pending_forecast else 0.0),
                "aleatoric_wait_std": (pending_forecast["aleatoric_wait_std"] if pending_forecast else 0.0),
                "live_active_caseload": counts_k["active_caseload_count"],
                "live_queued_count": counts_k["queued_count"],
            }
        )
        pending_forecast = next_forecast
        current_posture = next_posture

    # Aggregate full 360-day Physical Clinic cohort outcomes
    waits = np.array([e.total_wait_days for e in all_episodes], dtype=float)
    sorted_w = np.sort(waits)
    cvar90 = float(sorted_w[max(0, int(math.floor(0.90 * len(sorted_w)))) :].mean())
    dep = [e for e in all_episodes if e.imd_tier == "deprived_1_3"]
    aff = [e for e in all_episodes if e.imd_tier == "affluent_8_10"]
    dep_rec = sum(1 for e in dep if e.reliable_recovery) / max(1, len(dep))
    aff_rec = sum(1 for e in aff if e.reliable_recovery) / max(1, len(aff))
    parity = dep_rec / max(1e-6, aff_rec)
    total_qalys = sum(e.qaly_gained for e in all_episodes)
    total_cost = sum(e.episode_cost_gbp for e in all_episodes) + total_flex_surcharge
    total_nmb = sum(e.net_monetary_benefit_gbp for e in all_episodes) - total_flex_surcharge

    return {
        "maturity_level": maturity_level,
        "seed": seed,
        "n_epochs": n_epochs,
        "total_referrals": len(all_episodes),
        "mean_wait_days": round(float(waits.mean()), 2),
        "cvar90_wait_days": round(cvar90, 2),
        "breach_6w_rate": round(sum(1 for w in waits if w > 42.0) / max(1, len(waits)), 4),
        "breach_18w_rate": round(sum(1 for w in waits if w > 126.0) / max(1, len(waits)), 4),
        "imd_deprived_recovery": round(dep_rec, 4),
        "imd_affluent_recovery": round(aff_rec, 4),
        "imd_recovery_parity_ratio": round(parity, 4),
        "total_qalys": round(total_qalys, 2),
        "total_cost_gbp": round(total_cost, 2),
        "net_monetary_benefit_gbp": round(total_nmb, 2),
        "flex_surcharge_gbp": round(total_flex_surcharge, 2),
        "mean_forecast_wait_crps": round(float(np.mean(forecast_crps_list)) if forecast_crps_list else 0.0, 3),
        "forecast_coverage_90": round(float(np.mean(forecast_cov_hits)) if forecast_cov_hits else 0.0, 4),
        "mean_nis": round(float(np.mean(nis_list)) if nis_list else 0.0, 3),
        "mean_epistemic_wait_std": round(float(np.mean([r["epistemic_wait_std"] for r in epoch_rows[1:]])), 3),
        "mean_aleatoric_wait_std": round(float(np.mean([r["aleatoric_wait_std"] for r in epoch_rows[1:]])), 3),
        "epochs": epoch_rows,
    }


def _paired_stat(a_vals: List[float], b_vals: List[float]) -> Dict[str, Any]:
    diffs = np.asarray(a_vals, dtype=float) - np.asarray(b_vals, dtype=float)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    dz = mean_d / max(1e-9, sd_d)
    try:
        _, p_raw = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
    except Exception:
        p_raw = 1.0
    se = sd_d / math.sqrt(max(1, len(diffs)))
    return {
        "mean_diff": round(mean_d, 4),
        "ci95_low": round(mean_d - 1.96 * se, 4),
        "ci95_high": round(mean_d + 1.96 * se, 4),
        "cohens_dz": round(dz, 3),
        "p_wilcoxon_raw": round(float(p_raw), 6),
    }


def compare_maturity_single_seed(
    *,
    seed: int = 42,
    n_epochs: int = 12,
    epoch_days: int = 30,
    n_particles: int = 60,
    n_rollout_draws: int = 2,
) -> Dict[str, Dict[str, Any]]:
    """Run all 3 Kritzinger/NASEM maturity levels on a shared seed, spin-up state, and router templates."""
    warm_s, base_refs, base_load = _shared_spinup_state(seed)
    cfg_ce = ExogenousPolicyConfig(
        routing_mode=RoutingMode.CE_C3T_FULL,
        annual_referrals=1800,
        simulation_days=epoch_days,
        pwp_fte=6.5,
        cbt_fte=7.5,
        navigator_fte=2.0,
        seed=seed,
    )
    cfg_lyap = ExogenousPolicyConfig(
        routing_mode=RoutingMode.LYAPUNOV_QUEUE_ONLY,
        annual_referrals=1800,
        simulation_days=epoch_days,
        pwp_fte=6.5,
        cbt_fte=7.5,
        navigator_fte=2.0,
        seed=seed,
    )
    ce_tmpl = build_ce_c3t_router(cfg_ce)
    lyap_tmpl = copy.copy(ce_tmpl)
    lyap_tmpl.config = cfg_lyap
    lyap_tmpl.use_equity_dual = False
    lyap_tmpl.use_conformal_shield = False
    lyap_tmpl.use_dr_online_updates = False
    lyap_tmpl.use_bocpd_tempering = False
    lyap_tmpl.mu_deprived = 0.0
    lyap_tmpl.mu_middle = 0.0

    shared = (warm_s, base_refs, base_load, ce_tmpl, lyap_tmpl)
    return {
        lv: run_closed_loop_twin_episode(
            lv,
            seed=seed,
            n_epochs=n_epochs,
            epoch_days=epoch_days,
            n_particles=n_particles,
            n_rollout_draws=n_rollout_draws,
            _shared_init=shared,
        )
        for lv in ("digital_model", "digital_shadow", "bidirectional_twin")
    }


def _maturity_seed_worker(args: Tuple[int, int, int]) -> Dict[str, Dict[str, Any]]:
    s_i, n_particles, n_rollout_draws = args
    return compare_maturity_single_seed(
        seed=s_i,
        n_particles=n_particles,
        n_rollout_draws=n_rollout_draws,
    )


def run_maturity_ladder_benchmark(
    *,
    replications: int = 20,
    base_seed: int = 2026,
    n_particles: int = 60,
    n_rollout_draws: int = 2,
    shared_template_router: Optional[PrimalDualContextualRouter] = None,
) -> Dict[str, Any]:
    """Compare Level 1 (Digital Model), Level 2 (Digital Shadow), and Level 3 (Bi-Directional Twin)."""
    levels = ("digital_model", "digital_shadow", "bidirectional_twin")
    per_level_runs: Dict[str, List[Dict[str, Any]]] = {lv: [] for lv in levels}
    tasks = [(int(base_seed + r_idx * 17), n_particles, n_rollout_draws) for r_idx in range(replications)]

    max_workers = min(8, os.cpu_count() or 4, max(1, replications))
    if replications > 1 and max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            seed_results = list(pool.map(_maturity_seed_worker, tasks))
    else:
        seed_results = [_maturity_seed_worker(t) for t in tasks]

    for res_dict in seed_results:
        for lv in levels:
            per_level_runs[lv].append(res_dict[lv])

    summary_rows: List[Dict[str, Any]] = []
    for lv in levels:
        runs = per_level_runs[lv]
        summary_rows.append(
            {
                "maturity_level": lv,
                "replications": replications,
                "mean_wait_days": round(float(np.mean([r["mean_wait_days"] for r in runs])), 2),
                "cvar90_wait_days": round(float(np.mean([r["cvar90_wait_days"] for r in runs])), 2),
                "breach_6w_rate": round(float(np.mean([r["breach_6w_rate"] for r in runs])), 4),
                "breach_18w_rate": round(float(np.mean([r["breach_18w_rate"] for r in runs])), 4),
                "imd_deprived_recovery": round(float(np.mean([r["imd_deprived_recovery"] for r in runs])), 4),
                "imd_affluent_recovery": round(float(np.mean([r["imd_affluent_recovery"] for r in runs])), 4),
                "imd_recovery_parity_ratio": round(float(np.mean([r["imd_recovery_parity_ratio"] for r in runs])), 4),
                "total_qalys": round(float(np.mean([r["total_qalys"] for r in runs])), 2),
                "net_monetary_benefit_gbp": round(float(np.mean([r["net_monetary_benefit_gbp"] for r in runs])), 2),
                "mean_forecast_wait_crps": round(float(np.mean([r["mean_forecast_wait_crps"] for r in runs])), 3),
                "forecast_coverage_90": round(float(np.mean([r["forecast_coverage_90"] for r in runs])), 4),
                "mean_epistemic_wait_std": round(float(np.mean([r["mean_epistemic_wait_std"] for r in runs])), 3),
                "mean_aleatoric_wait_std": round(float(np.mean([r["mean_aleatoric_wait_std"] for r in runs])), 3),
            }
        )

    # Paired Wilcoxon comparisons: Level 3 vs Level 1 (Simulation) and Level 3 vs Level 2 (Shadow)
    bt = per_level_runs["bidirectional_twin"]
    dm = per_level_runs["digital_model"]
    ds = per_level_runs["digital_shadow"]

    pairwise = {
        "twin_vs_digital_model": {
            "nmb": _paired_stat([x["net_monetary_benefit_gbp"] for x in bt], [x["net_monetary_benefit_gbp"] for x in dm]),
            "cvar90_wait": _paired_stat([x["cvar90_wait_days"] for x in bt], [x["cvar90_wait_days"] for x in dm]),
            "imd_parity": _paired_stat([x["imd_recovery_parity_ratio"] for x in bt], [x["imd_recovery_parity_ratio"] for x in dm]),
            "wait_crps": _paired_stat([x["mean_forecast_wait_crps"] for x in bt], [x["mean_forecast_wait_crps"] for x in dm]),
        },
        "twin_vs_digital_shadow": {
            "nmb": _paired_stat([x["net_monetary_benefit_gbp"] for x in bt], [x["net_monetary_benefit_gbp"] for x in ds]),
            "cvar90_wait": _paired_stat([x["cvar90_wait_days"] for x in bt], [x["cvar90_wait_days"] for x in ds]),
            "imd_parity": _paired_stat([x["imd_recovery_parity_ratio"] for x in bt], [x["imd_recovery_parity_ratio"] for x in ds]),
        },
    }
    # Holm-Bonferroni correction across the 7 paired tests
    all_tests = [
        ("twin_vs_digital_model", "nmb"),
        ("twin_vs_digital_model", "cvar90_wait"),
        ("twin_vs_digital_model", "imd_parity"),
        ("twin_vs_digital_model", "wait_crps"),
        ("twin_vs_digital_shadow", "nmb"),
        ("twin_vs_digital_shadow", "cvar90_wait"),
        ("twin_vs_digital_shadow", "imd_parity"),
    ]
    sorted_t = sorted(all_tests, key=lambda key: pairwise[key[0]][key[1]]["p_wilcoxon_raw"])
    m_tests = len(sorted_t)
    prev_p = 0.0
    for idx, (grp_k, met_k) in enumerate(sorted_t):
        raw_p = float(pairwise[grp_k][met_k]["p_wilcoxon_raw"])
        adj_p = min(1.0, max(prev_p, raw_p * (m_tests - idx)))
        prev_p = adj_p
        pairwise[grp_k][met_k]["p_wilcoxon_holm"] = round(adj_p, 6)

    # Aggregate 12-epoch trajectory ribbons across seeds for plotting Figure 7c
    epoch_ribbons: Dict[str, List[Dict[str, Any]]] = {}
    for lv in levels:
        rows_lv: List[Dict[str, Any]] = []
        for e_i in range(12):
            waits_e = [r["epochs"][e_i]["realized_mean_wait_days"] for r in per_level_runs[lv]]
            cvar_e = [r["epochs"][e_i]["realized_cvar90_wait_days"] for r in per_level_runs[lv]]
            ep_e = [r["epochs"][e_i]["epistemic_wait_std"] for r in per_level_runs[lv]]
            al_e = [r["epochs"][e_i]["aleatoric_wait_std"] for r in per_level_runs[lv]]
            rows_lv.append(
                {
                    "epoch": e_i + 1,
                    "day_end": (e_i + 1) * 30,
                    "mean_wait_mean": round(float(np.mean(waits_e)), 2),
                    "mean_wait_p10": round(float(np.percentile(waits_e, 10)), 2),
                    "mean_wait_p90": round(float(np.percentile(waits_e, 90)), 2),
                    "cvar90_mean": round(float(np.mean(cvar_e)), 2),
                    "epistemic_wait_std": round(float(np.mean(ep_e)), 3),
                    "aleatoric_wait_std": round(float(np.mean(al_e)), 3),
                }
            )
        epoch_ribbons[lv] = rows_lv

    return {
        "replications": replications,
        "base_seed": base_seed,
        "summary": summary_rows,
        "pairwise_wilcoxon_holm": pairwise,
        "epoch_ribbons": epoch_ribbons,
        "sample_bidirectional_epochs": bt[0]["epochs"],
        "per_seed_records": [
            {
                "seed": r["seed"],
                "maturity_level": r["maturity_level"],
                "mean_wait_days": r["mean_wait_days"],
                "cvar90_wait_days": r["cvar90_wait_days"],
                "imd_recovery_parity_ratio": r["imd_recovery_parity_ratio"],
                "net_monetary_benefit_gbp": r["net_monetary_benefit_gbp"],
                "mean_forecast_wait_crps": r["mean_forecast_wait_crps"],
                "forecast_coverage_90": r["forecast_coverage_90"],
            }
            for lv in levels
            for r in per_level_runs[lv]
        ],
    }

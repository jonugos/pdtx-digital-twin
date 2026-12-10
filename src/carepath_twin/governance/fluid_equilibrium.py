"""Coupled Multi-Tier Fluid Equilibrium & Queue-Interference OPE Correction (Johari 2022 / Farias 2022).

In congested stepped-care queueing networks, switching routing policy changes steady-state wait times
and abandonment across all patients, violating SUTVA in standard Doubly-Robust Off-Policy Evaluation.
This module solves the damped Picard fixed point Q* = T_pi(Q*) over PWP, CBT, and Navigator caseload
pools to decompose counterfactual policy gain into:
    Total Interference-Adjusted Gain = Direct SUTVA DR Gain + Endogenous Queue-Decongestion Spillover.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Dict, Sequence, Tuple

import numpy as np

from carepath_twin.domain.economics import NICE_WTP_PER_QALY_GBP, compute_episode_cost_gbp
from carepath_twin.domain.models import (
    DiagnosisGroup,
    EpisodeOutcomeRecord,
    ExogenousPolicyConfig,
    PatientContext,
    TreatmentArm,
)
from carepath_twin.learning.causal_bayesian import CausalBayesianLearner
from carepath_twin.simulation.network import QueueStateSnapshot
from carepath_twin.simulation.patient_trajectory import compute_pretreatment_renege_probability


@dataclass
class FluidEquilibriumResult:
    converged: bool
    iterations: int
    residual: float
    eq_pwp_utilization: float
    eq_cbt_utilization: float
    eq_nav_utilization: float
    eq_mean_wait_days: float
    eq_cbt_wait_days: float
    eq_reneged_rate: float
    expected_nmb_per_patient_gbp: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _baseline_policy_probs(patient: PatientContext, q: QueueStateSnapshot) -> Dict[str, float]:
    """Deterministic behavior-policy propensity surrogate for STATIC_PDTX_40."""
    if patient.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD} or patient.phq9_baseline >= 19.0:
        return {
            TreatmentArm.STEP3_CBT.value: 0.90,
            TreatmentArm.STEP2_PWP.value: 0.05,
            TreatmentArm.PDTX_GUIDED.value: 0.03,
            TreatmentArm.PDTX_NAVIGATOR.value: 0.02,
        }
    return {
        TreatmentArm.PDTX_GUIDED.value: 0.40,
        TreatmentArm.STEP2_PWP.value: 0.50,
        TreatmentArm.STEP3_CBT.value: 0.07,
        TreatmentArm.PDTX_NAVIGATOR.value: 0.03,
    }


def _evaluate_policy_nmb_under_queue(
    *,
    patients: Sequence[PatientContext],
    learner: CausalBayesianLearner,
    policy_probs_fn: Callable[[PatientContext, QueueStateSnapshot], Dict[str, float]],
    prob_queue: QueueStateSnapshot,
    outcome_queue: QueueStateSnapshot,
) -> float:
    """Compute mean expected per-patient NMB when decisions see prob_queue and waits experience outcome_queue."""
    waits_out = {arm: outcome_queue.estimated_wait_days(arm) for arm in TreatmentArm}
    nmb_sum = 0.0
    for pt in patients:
        props = policy_probs_fn(pt, prob_queue)
        pt_nmb = 0.0
        for arm in TreatmentArm:
            p_a = float(props.get(arm.value, 0.0))
            if p_a <= 1e-6:
                continue
            w_a = waits_out[arm]
            p_renege = compute_pretreatment_renege_probability(pt, w_a)
            q_hat = learner.predict(pt, arm, "qaly").mean
            step_hat = learner.predict(pt, arm, "step_up").mean
            drop_hat = learner.predict(pt, arm, "dropout").mean

            # Treatment start & reneging effects mirror structural DES decay smoothly
            q_realized = (1.0 - p_renege) * max(-0.04, q_hat - 0.00042 * w_a) + p_renege * (-0.015)
            sess_low = int(round((1.0 - 0.6 * drop_hat) * (4 if step_hat > 0.25 else 6))) if arm != TreatmentArm.STEP3_CBT else 0
            sess_hi = int(round(8.8 * (1.0 - 0.6 * drop_hat))) if arm == TreatmentArm.STEP3_CBT else int(round(5.8 * step_hat))
            tx_cost = compute_episode_cost_gbp(
                assigned_arm=arm,
                sessions_low_intensity=sess_low,
                sessions_high_intensity=sess_hi,
                stepped_up=(arm != TreatmentArm.STEP3_CBT and step_hat > 0.25),
                reneged_before_tx=False,
            )
            e_cost = (1.0 - p_renege) * tx_cost + p_renege * 68.0
            pt_nmb += p_a * (NICE_WTP_PER_QALY_GBP * q_realized - e_cost)
        nmb_sum += pt_nmb
    return float(nmb_sum / max(1, len(patients)))


def solve_stepped_care_fluid_equilibrium(
    *,
    config: ExogenousPolicyConfig,
    patients: Sequence[PatientContext],
    learner: CausalBayesianLearner,
    policy_probs_fn: Callable[[PatientContext, QueueStateSnapshot], Dict[str, float]],
    max_iter: int = 85,
    damping: float = 0.22,
    tol: float = 8e-4,
) -> Tuple[FluidEquilibriumResult, QueueStateSnapshot]:
    """Solve damped Picard fixed point Q* = T_pi(Q*) for coupled 3-tier G/G/c+G pools."""
    lambda_day = (float(config.annual_referrals) * float(config.demand_multiplier)) / 365.0
    cap_pwp = max(20.0, config.pwp_fte * config.pwp_max_caseload_per_fte)
    cap_cbt = max(12.0, config.cbt_fte * config.cbt_max_caseload_per_fte)
    cap_nav = max(10.0, config.navigator_fte * config.navigator_max_caseload_per_fte)

    u_pwp, u_cbt, u_nav = 0.55, 0.72, 0.45
    q_pwp_f, q_cbt_f, q_nav_f = 2.0, 4.0, 1.0
    converged = False
    residual = 1.0
    iters_run = 0
    mean_wait = 12.0
    renege_rate = 0.12

    n_pts = max(1, len(patients))
    for it in range(1, max_iter + 1):
        iters_run = it
        q_snap = QueueStateSnapshot(
            day=180.0,
            pwp_caseload_used=u_pwp * cap_pwp,
            pwp_caseload_cap=cap_pwp,
            pwp_queue_len=q_pwp_f,  # continuous Picard backlog avoids discrete rounding limit cycles
            cbt_caseload_used=u_cbt * cap_cbt,
            cbt_caseload_cap=cap_cbt,
            cbt_queue_len=q_cbt_f,
            navigator_caseload_used=u_nav * cap_nav,
            navigator_caseload_cap=cap_nav,
            navigator_queue_len=q_nav_f,
        )

        waits = {arm: q_snap.estimated_wait_days(arm) for arm in TreatmentArm}
        load_pwp = 0.0
        load_cbt = 0.0
        load_nav = 0.0
        w_acc = 0.0
        r_acc = 0.0

        for pt in patients:
            props = policy_probs_fn(pt, q_snap)
            for arm in TreatmentArm:
                p_a = float(props.get(arm.value, 0.0))
                if p_a <= 1e-6:
                    continue
                w_a = waits[arm]
                p_ren = compute_pretreatment_renege_probability(pt, w_a)
                p_stay = 1.0 - p_ren
                w_acc += p_a * w_a
                r_acc += p_a * p_ren

                drop_hat = float(np.clip(learner.predict(pt, arm, "dropout").mean, 0.08, 0.65))
                step_hat = float(np.clip(learner.predict(pt, arm, "step_up").mean, 0.0, 0.55))

                if arm == TreatmentArm.STEP3_CBT:
                    hold = 54.0 * (1.0 - 0.5 * drop_hat)
                    load_cbt += p_a * p_stay * hold
                elif arm == TreatmentArm.PDTX_NAVIGATOR:
                    hold_nav = 42.0 * (1.0 - 0.5 * drop_hat)
                    load_nav += p_a * p_stay * hold_nav
                    load_cbt += p_a * p_stay * (step_hat * (1.0 - drop_hat) * 44.0)
                elif arm == TreatmentArm.PDTX_GUIDED:
                    hold_guided = 40.0 * (1.0 - 0.5 * drop_hat)
                    load_pwp += p_a * p_stay * 0.40 * hold_guided
                    load_cbt += p_a * p_stay * (step_hat * (1.0 - drop_hat) * 44.0)
                else:
                    hold_pwp = 44.0 * (1.0 - 0.5 * drop_hat)
                    load_pwp += p_a * p_stay * 1.00 * hold_pwp
                    load_cbt += p_a * p_stay * (step_hat * (1.0 - drop_hat) * 44.0)

        rho_pwp = (lambda_day * (load_pwp / n_pts)) / cap_pwp
        rho_cbt = (lambda_day * (load_cbt / n_pts)) / cap_cbt
        rho_nav = (lambda_day * (load_nav / n_pts)) / cap_nav

        next_u_pwp = float(np.clip(rho_pwp / (1.0 + 0.10 * max(0.0, rho_pwp - 0.85)), 0.05, 0.995))
        next_u_cbt = float(np.clip(rho_cbt / (1.0 + 0.12 * max(0.0, rho_cbt - 0.85)), 0.05, 0.995))
        next_u_nav = float(np.clip(rho_nav / (1.0 + 0.10 * max(0.0, rho_nav - 0.85)), 0.05, 0.995))

        excess_pwp = max(0.0, rho_pwp - 0.80)
        excess_cbt = max(0.0, rho_cbt - 0.78)
        excess_nav = max(0.0, rho_nav - 0.80)

        next_q_pwp = min(cap_pwp * 1.5, 45.0 * (excess_pwp ** 1.35) + 4.0 * max(0.0, next_u_pwp - 0.72))
        next_q_cbt = min(cap_cbt * 1.8, 70.0 * (excess_cbt ** 1.35) + 8.0 * max(0.0, next_u_cbt - 0.72))
        next_q_nav = min(cap_nav * 1.5, 30.0 * (excess_nav ** 1.35) + 3.0 * max(0.0, next_u_nav - 0.72))

        residual = max(
            abs(next_u_pwp - u_pwp),
            abs(next_u_cbt - u_cbt),
            abs(next_u_nav - u_nav),
            abs(next_q_cbt - q_cbt_f) / max(20.0, cap_cbt),
        )
        u_pwp = (1.0 - damping) * u_pwp + damping * next_u_pwp
        u_cbt = (1.0 - damping) * u_cbt + damping * next_u_cbt
        u_nav = (1.0 - damping) * u_nav + damping * next_u_nav
        q_pwp_f = (1.0 - damping) * q_pwp_f + damping * next_q_pwp
        q_cbt_f = (1.0 - damping) * q_cbt_f + damping * next_q_cbt
        q_nav_f = (1.0 - damping) * q_nav_f + damping * next_q_nav
        mean_wait = w_acc / n_pts
        renege_rate = r_acc / n_pts

        if residual < tol and it >= 6:
            converged = True
            break

    final_q = QueueStateSnapshot(
        day=180.0,
        pwp_caseload_used=u_pwp * cap_pwp,
        pwp_caseload_cap=cap_pwp,
        pwp_queue_len=int(round(q_pwp_f)),
        cbt_caseload_used=u_cbt * cap_cbt,
        cbt_caseload_cap=cap_cbt,
        cbt_queue_len=int(round(q_cbt_f)),
        navigator_caseload_used=u_nav * cap_nav,
        navigator_caseload_cap=cap_nav,
        navigator_queue_len=int(round(q_nav_f)),
    )
    nmb_eq = _evaluate_policy_nmb_under_queue(
        patients=patients,
        learner=learner,
        policy_probs_fn=policy_probs_fn,
        prob_queue=final_q,
        outcome_queue=final_q,
    )

    return (
        FluidEquilibriumResult(
            converged=converged or (residual < 5e-3),
            iterations=iters_run,
            residual=round(residual, 6),
            eq_pwp_utilization=round(u_pwp, 4),
            eq_cbt_utilization=round(u_cbt, 4),
            eq_nav_utilization=round(u_nav, 4),
            eq_mean_wait_days=round(mean_wait, 2),
            eq_cbt_wait_days=round(final_q.estimated_wait_days(TreatmentArm.STEP3_CBT), 2),
            eq_reneged_rate=round(renege_rate, 4),
            expected_nmb_per_patient_gbp=round(nmb_eq, 2),
        ),
        final_q,
    )


def _fit_empirical_behavior_policy_fn(
    behavior_episodes: Sequence[EpisodeOutcomeRecord],
) -> Callable[[PatientContext, QueueStateSnapshot], Dict[str, float]]:
    """Estimate stratified empirical behavior policy E[A=a | severity, IMD] from logged episodes."""
    arms = [a.value for a in TreatmentArm]
    counts: Dict[Tuple[bool, str], Dict[str, float]] = {}
    for ep in behavior_episodes:
        sev = bool(
            ep.phq9_baseline >= 16.0
            or ep.gad7_baseline >= 15.0
            or str(ep.diagnosis) in {DiagnosisGroup.PTSD.value, DiagnosisGroup.OCD.value}
        )
        key = (sev, str(ep.imd_tier))
        bucket = counts.setdefault(key, {a: 0.0 for a in arms})
        if ep.assigned_arm in bucket:
            bucket[ep.assigned_arm] += 1.0

    probs_by_key: Dict[Tuple[bool, str], Dict[str, float]] = {}
    for key, bucket in counts.items():
        tot = sum(bucket.values())
        if tot > 0.0:
            probs_by_key[key] = {a: (bucket[a] + 0.05) / (tot + 0.05 * len(arms)) for a in arms}

    def _fn(patient: PatientContext, q: QueueStateSnapshot) -> Dict[str, float]:
        sev = bool(
            patient.phq9_baseline >= 16.0
            or patient.gad7_baseline >= 15.0
            or patient.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD}
        )
        key = (sev, patient.imd_tier)
        if key in probs_by_key:
            return probs_by_key[key]
        return _baseline_policy_probs(patient, q)

    return _fn


def compute_fluid_interference_spillover(
    *,
    config: ExogenousPolicyConfig,
    behavior_episodes: Sequence[EpisodeOutcomeRecord],
    learner: CausalBayesianLearner,
    candidate_probs_fn: Callable[[PatientContext, QueueStateSnapshot], Dict[str, float]],
    behavior_probs_fn: Optional[Callable[[PatientContext, QueueStateSnapshot], Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Compute congestion-decongestion queue spillover gain V(pi_cand; Q*_cand) - V(pi_cand; Q*_beh)."""
    pts: List[PatientContext] = []
    step = max(1, len(behavior_episodes) // 160)
    for ep in behavior_episodes[::step][:160]:
        dx = next(iter(d for d in DiagnosisGroup if d.value == ep.diagnosis), DiagnosisGroup.DEPRESSION)
        pts.append(
            PatientContext(
                patient_id=ep.patient_id,
                arrival_day=ep.arrival_day,
                phq9_baseline=ep.phq9_baseline,
                gad7_baseline=ep.gad7_baseline,
                imd_decile=ep.imd_decile,
                age=ep.age,
                diagnosis=dx,
                has_ltc=ep.has_ltc,
                digital_literacy=ep.digital_literacy,
            )
        )

    beh_fn = behavior_probs_fn or (
        _fit_empirical_behavior_policy_fn(behavior_episodes) if len(behavior_episodes) >= 20 else _baseline_policy_probs
    )
    beh_eq, q_beh = solve_stepped_care_fluid_equilibrium(
        config=config,
        patients=pts,
        learner=learner,
        policy_probs_fn=beh_fn,
    )
    cand_eq, q_cand = solve_stepped_care_fluid_equilibrium(
        config=config,
        patients=pts,
        learner=learner,
        policy_probs_fn=candidate_probs_fn,
    )

    v_cand_at_cand = cand_eq.expected_nmb_per_patient_gbp
    v_cand_at_beh = _evaluate_policy_nmb_under_queue(
        patients=pts,
        learner=learner,
        policy_probs_fn=candidate_probs_fn,
        prob_queue=q_beh,
        outcome_queue=q_beh,
    )
    spillover_gain = float(v_cand_at_cand - v_cand_at_beh)

    return {
        "converged": bool(beh_eq.converged and cand_eq.converged),
        "spillover_gain_gbp": round(spillover_gain, 2),
        "candidate_eq": cand_eq.to_dict(),
        "behavior_eq": beh_eq.to_dict(),
    }

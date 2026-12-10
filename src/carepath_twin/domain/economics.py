"""Validated health-economic & utility crosswalk functions.

Grounded in:
- Furukawa et al., Evidence-Based Mental Health / BMJ Mental Health (2021),
  DOI: 10.1136/ebmental-2020-300240 (PHQ-9 -> EQ-5D-3L equipercentile linking, N=2,457).
- Mukuria, Franklin & Hinde, Eur J Health Econ (2024),
  DOI: 10.1007/s10198-024-01692-0 (joint PHQ-9, GAD-7, Age mapping).
- Richards, Enrique et al., npj Digital Medicine (2020),
  DOI: 10.1038/s41746-020-0293-8 (£94.63 8-week iCBT delivery cost).
- Radhakrishnan et al. (2013) + PSSRU Unit Costs (£101 Band-5 PWP, £158 Band-7 CBT session).
"""

from __future__ import annotations

import numpy as np

from carepath_twin.domain.models import TreatmentArm

NICE_WTP_PER_QALY_GBP: float = 20000.0

# Equipercentile knots from Furukawa et al. (2021) Table 2 / Fig 1 linking PHQ-9 -> EQ-5D-3L
_PHQ9_KNOTS = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 27.0], dtype=float)
_EQ5D_KNOTS = np.array([0.95, 0.88, 0.78, 0.68, 0.52, 0.15], dtype=float)

# Unit cost constants (GBP, PSSRU / Richards 2020 / NICE HTE8)
PDTX_LICENSE_GBP = 55.0
PDTX_GUIDED_REVIEW_GBP = 25.25   # ~15 min Band-5 PWP asynchronous/phone review
PDTX_NAV_ONBOARD_GBP = 45.0       # Structured onboarding & digital equity check
PDTX_NAV_REVIEW_GBP = 38.0        # ~25 min Digital Navigator + PWP guided check-in
STEP2_PWP_SESSION_GBP = 101.0     # Band-5 PWP session + overheads (Radhakrishnan/PSSRU)
STEP3_CBT_SESSION_GBP = 158.0     # Band-7 High-Intensity CBT session + overheads
TRIAGE_ASSESSMENT_GBP = 68.0      # Initial NHS Talking Therapies assessment


def phq9_gad7_to_eq5d3l(phq9: float, gad7: float, age: int = 38) -> float:
    """Map PHQ-9, GAD-7, and age to EQ-5D-3L health utility index in [0.05, 0.96]."""
    clamped_phq = float(np.clip(phq9, 0.0, 27.0))
    clamped_gad = float(np.clip(gad7, 0.0, 21.0))
    base_utility = float(np.interp(clamped_phq, _PHQ9_KNOTS, _EQ5D_KNOTS))
    # Joint anxiety comorbidity & age-norm adjustments (Mukuria et al. 2024)
    gad_penalty = 0.0065 * max(0.0, clamped_gad - 7.0)
    age_penalty = 0.0012 * max(0.0, float(age) - 45.0)
    return float(np.clip(base_utility - gad_penalty - age_penalty, 0.05, 0.96))


def compute_episode_qaly(
    *,
    phq9_baseline: float,
    gad7_baseline: float,
    phq9_final: float,
    gad7_final: float,
    age: int,
    wait_days: float,
    relapsed: bool = False,
) -> float:
    """Compute 12-month incremental QALYs relative to untreated baseline trajectory.

    Wait days reduce QALY realization linearly over the 365-day accrual horizon,
    and 6-month relapse attenuates sustained utility gain.
    """
    u_baseline = phq9_gad7_to_eq5d3l(phq9_baseline, gad7_baseline, age=age)
    u_final = phq9_gad7_to_eq5d3l(phq9_final, gad7_final, age=age)
    delta_u = u_final - u_baseline

    # Effective duration at final utility over 1-year horizon accounting for treatment start lag
    active_fraction = float(np.clip((365.0 - min(wait_days, 240.0) - 42.0) / 365.0, 0.15, 0.88))
    durability = 0.55 if relapsed else 1.0
    if delta_u >= 0.0:
        return float(round(delta_u * active_fraction * durability, 5))
    # Deterioration penalty applies immediately over wait & post-episode horizon
    return float(round(delta_u * 0.85, 5))


def compute_episode_cost_gbp(
    *,
    assigned_arm: TreatmentArm,
    sessions_low_intensity: int,
    sessions_high_intensity: int,
    stepped_up: bool,
    reneged_before_tx: bool,
    dna_missed_sessions: int = 0,
) -> float:
    """Calculate total NHS service cost (GBP) per referral episode including DNA slot waste."""
    if reneged_before_tx:
        return TRIAGE_ASSESSMENT_GBP

    cost = TRIAGE_ASSESSMENT_GBP
    if assigned_arm == TreatmentArm.PDTX_GUIDED:
        unit_cost = PDTX_GUIDED_REVIEW_GBP
        cost += PDTX_LICENSE_GBP + (max(0, sessions_low_intensity) * unit_cost)
    elif assigned_arm == TreatmentArm.PDTX_NAVIGATOR:
        unit_cost = PDTX_NAV_REVIEW_GBP
        cost += PDTX_LICENSE_GBP + PDTX_NAV_ONBOARD_GBP + (max(0, sessions_low_intensity) * unit_cost)
    elif assigned_arm == TreatmentArm.STEP2_PWP:
        unit_cost = STEP2_PWP_SESSION_GBP
        cost += max(0, sessions_low_intensity) * unit_cost
    else:
        unit_cost = STEP3_CBT_SESSION_GBP
        cost += max(0, sessions_high_intensity) * unit_cost

    if stepped_up and assigned_arm != TreatmentArm.STEP3_CBT:
        cost += max(0, sessions_high_intensity) * STEP3_CBT_SESSION_GBP

    if dna_missed_sessions > 0:
        cost += max(0, dna_missed_sessions) * 0.65 * unit_cost

    return float(round(cost, 2))


def compute_net_monetary_benefit_gbp(
    qaly_gained: float,
    cost_gbp: float,
    wtp_per_qaly: float = NICE_WTP_PER_QALY_GBP,
) -> float:
    """Compute NICE Net Monetary Benefit: NMB = lambda_WTP * QALY - Cost."""
    return float(round((wtp_per_qaly * qaly_gained) - cost_gbp, 2))

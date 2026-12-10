# Data Source: NHS England Talking Therapies Annual Report (84,102 rows, 312 ICBs/Providers), Karyotaki et al. (JAMA Psychiatry 2021, N=9,751), Delgadillo et al. (JAMA Psychiatry 2022, N=951), Forsell et al. (AJP 2019, N=251), Finegan et al. (Depression & Anxiety 2018), Perret & Torous (Lancet Digital Health 2023), Clark et al. (Lancet 2018), Furukawa et al. (BMJ Mental Health 2021, N=2,457), Zeltyn & Mandelbaum (Operations Research 2005).
# Parameter Range:
#   - baseline_phq9: [5, 27] (mean ~15.4, std ~4.2; UK IAPT caseness >= 10)
#   - baseline_gad7: [4, 21] (mean ~13.9, std ~3.8; UK IAPT caseness >= 8)
#   - imd_decile: [1, 10] (UK Gov convention: 1 = Most Deprived, 10 = Least Deprived)
#   - age: [18, 85] (NHS Talking Therapies adult cohort)
#   - pre_treatment_reneging: [0.253, 0.374] across IMD 10..1 under routine queue waits (exact Weibull clock)
#   - recovery_rate_completers: [0.423, 0.561] across IMD 1..10 (national mean 0.500)
#   - dna_rate_per_session: [0.04, 0.25] (Clark et al. 2018 missed-appointment slot loss)
#   - step_up_nonresponder_rescue_or: ~0.33 (Forsell et al. 2019)

"""Structural causal patient generator, Weibull G/G/c+G patience clocks, and two-phase outcomes."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np

from carepath_twin.calibration.nhs_empirical import (
    get_diagnosis_mix,
    get_national_imd_benchmarks,
)
from carepath_twin.domain.economics import (
    compute_episode_cost_gbp,
    compute_episode_qaly,
    compute_net_monetary_benefit_gbp,
)
from carepath_twin.domain.models import (
    DiagnosisGroup,
    EpisodeOutcomeRecord,
    ExogenousPolicyConfig,
    PatientContext,
    TreatmentArm,
)

# 7-point Gauss-Hermite quadrature nodes/weights precomputed for N(0, 1) integration
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(7)
_STD_NORMAL_NODES = _GH_X * math.sqrt(2.0)
_STD_NORMAL_WEIGHTS = _GH_W / math.sqrt(math.pi)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 30.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -30.0))
    return z / (1.0 + z)


def sample_patient_context(
    rng: np.random.Generator,
    *,
    patient_id: str,
    arrival_day: float,
    deprivation_tilt: float = 0.0,
) -> PatientContext:
    """Sample a heterogeneous patient context X_i calibrated to NHS Talking Therapies distributions."""
    imd_benchmarks = get_national_imd_benchmarks()
    imd_weights = np.array([row.referral_share for row in imd_benchmarks], dtype=float)
    if abs(deprivation_tilt) > 1e-6:
        decile_pos = np.linspace(1.0, -1.0, len(imd_weights))
        imd_weights = imd_weights * np.exp(deprivation_tilt * 0.95 * decile_pos)
    imd_weights = imd_weights / imd_weights.sum()
    imd_decile = int(rng.choice(np.arange(1, 11), p=imd_weights))

    age = int(np.clip(round(rng.normal(38.0, 13.8)), 18, 84))

    dep_sev_shift = (5.5 - imd_decile) * 0.22
    dx_mix = get_diagnosis_mix()
    dx_choices = list(dx_mix.keys())
    dx_probs = np.array([dx_mix[d] for d in dx_choices], dtype=float)
    diagnosis = dx_choices[int(rng.choice(len(dx_choices), p=dx_probs))]

    dx_phq_offset = {
        DiagnosisGroup.DEPRESSION: 1.8,
        DiagnosisGroup.GAD: -1.4,
        DiagnosisGroup.MIXED_AD: 0.7,
        DiagnosisGroup.PANIC: -0.8,
        DiagnosisGroup.SOCIAL_ANXIETY: -0.5,
        DiagnosisGroup.PTSD: 2.3,
        DiagnosisGroup.OCD: 1.2,
    }[diagnosis]
    dx_gad_offset = {
        DiagnosisGroup.DEPRESSION: -1.2,
        DiagnosisGroup.GAD: 2.1,
        DiagnosisGroup.MIXED_AD: 1.0,
        DiagnosisGroup.PANIC: 1.8,
        DiagnosisGroup.SOCIAL_ANXIETY: 1.1,
        DiagnosisGroup.PTSD: 1.6,
        DiagnosisGroup.OCD: 1.4,
    }[diagnosis]

    phq9_base = float(np.clip(round(rng.normal(15.2 + dep_sev_shift + dx_phq_offset, 3.9)), 6, 27))
    gad7_base = float(np.clip(round(rng.normal(13.6 + 0.7 * dep_sev_shift + dx_gad_offset, 3.6)), 5, 21))

    ltc_logit = -1.65 + 0.045 * max(0, age - 30) + 0.08 * max(0, 6 - imd_decile)
    has_ltc = bool(rng.random() < _sigmoid(ltc_logit))

    dig_mean = _sigmoid(0.25 + 0.22 * (imd_decile - 5.5) - 0.048 * max(0, age - 42))
    digital_literacy = float(np.clip(rng.normal(dig_mean, 0.14), 0.06, 0.98))

    return PatientContext(
        patient_id=patient_id,
        arrival_day=float(arrival_day),
        phq9_baseline=phq9_base,
        gad7_baseline=gad7_base,
        imd_decile=imd_decile,
        age=age,
        diagnosis=diagnosis,
        has_ltc=has_ltc,
        digital_literacy=round(digital_literacy, 3),
    )


def override_probability_given_arm(
    patient: PatientContext,
    recommended_arm: TreatmentArm,
    latent_instability: float,
) -> float:
    """Exact structural override probability P(override -> STEP3_CBT | X_i, U_i, R_i)."""
    complex_dx = 1.0 if patient.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD} else 0.0
    if recommended_arm in {TreatmentArm.PDTX_GUIDED, TreatmentArm.PDTX_NAVIGATOR}:
        override_logit = (
            -2.15
            + 0.24 * max(0.0, patient.phq9_baseline - 14.0)
            + 1.45 * complex_dx
            + 0.95 * latent_instability
            + (0.65 if recommended_arm == TreatmentArm.PDTX_GUIDED and patient.digital_literacy < 0.38 else 0.0)
        )
        return _sigmoid(override_logit)
    if recommended_arm == TreatmentArm.STEP2_PWP:
        override_logit = (
            -2.65
            + 0.20 * max(0.0, patient.phq9_baseline - 16.0)
            + 0.90 * latent_instability
        )
        return _sigmoid(override_logit)
    return 0.0


def apply_clinician_override(
    patient: PatientContext,
    recommended_arm: TreatmentArm,
    latent_instability: float,
    rng: np.random.Generator,
    *,
    enable_overrides: bool = True,
) -> Tuple[TreatmentArm, bool]:
    """Model confounded clinician overrides driven by unobserved clinical instability U_i."""
    if not enable_overrides or recommended_arm == TreatmentArm.STEP3_CBT:
        return recommended_arm, False

    p_override = override_probability_given_arm(patient, recommended_arm, latent_instability)
    if rng.random() < p_override:
        return TreatmentArm.STEP3_CBT, True
    return recommended_arm, False


def compute_exact_behavior_propensities(
    patient: PatientContext,
    router_propensities: Dict[str, float],
    latent_instability: float,
    *,
    enable_overrides: bool = True,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute exact (observable marginal e_0(a|X), true latent e(a|X,U)) behavior propensities.

    Fixes v3.0 causal flaw where overridden CBT realizations inherited decision.propensity_chosen
    of the pre-override recommendation rather than the marginal CBT behavior probability.
    """
    raw = {arm.value: float(router_propensities.get(arm.value, 0.0)) for arm in TreatmentArm}
    s_raw = sum(raw.values())
    pi_rec = {k: (v / s_raw if s_raw > 0 else 0.25) for k, v in raw.items()}

    if not enable_overrides:
        return dict(pi_rec), dict(pi_rec)

    def _cond_given_u(u_val: float) -> Dict[str, float]:
        out: Dict[str, float] = {}
        cbt_inflow = pi_rec[TreatmentArm.STEP3_CBT.value]
        for arm in (TreatmentArm.PDTX_GUIDED, TreatmentArm.PDTX_NAVIGATOR, TreatmentArm.STEP2_PWP):
            p_r = pi_rec[arm.value]
            p_ovr = override_probability_given_arm(patient, arm, u_val)
            out[arm.value] = p_r * (1.0 - p_ovr)
            cbt_inflow += p_r * p_ovr
        out[TreatmentArm.STEP3_CBT.value] = cbt_inflow
        return out

    # True latent behavior propensity given realized U_i
    latent_props = _cond_given_u(latent_instability)

    # Exact observable marginal propensity e_0(a | X_i, Q_{t_i}) = E_U[P(A=a | X_i, U)]
    marginal_props = {arm.value: 0.0 for arm in TreatmentArm}
    for u_node, w_node in zip(_STD_NORMAL_NODES, _STD_NORMAL_WEIGHTS):
        c_u = _cond_given_u(float(u_node))
        for k in marginal_props:
            marginal_props[k] += float(w_node) * c_u[k]

    # Exact probability normalization safeguard
    tot_m = sum(marginal_props.values())
    tot_l = sum(latent_props.values())
    marginal_props = {k: round(v / max(1e-9, tot_m), 5) for k, v in marginal_props.items()}
    latent_props = {k: round(v / max(1e-9, tot_l), 5) for k, v in latent_props.items()}
    return marginal_props, latent_props


def _weibull_patience_scale(patient: PatientContext) -> Tuple[float, float]:
    imd_factor = 1.0 + 0.058 * (6.0 - patient.imd_decile)
    acuity_factor = 1.0 + 0.018 * max(0.0, patient.phq9_baseline - 14.0)
    scale_days = max(15.0, 112.0 / (imd_factor * acuity_factor))
    shape_k = 1.18
    return scale_days, shape_k


def compute_pretreatment_renege_probability(
    patient: PatientContext,
    wait_days: float,
) -> float:
    """Probability a patient abandons the queue by wait_days (Finegan 2018; NHS IMD data)."""
    triage_drop = 0.015 * (1.4 - 0.05 * patient.imd_decile)
    if wait_days <= 2.0:
        return float(np.clip(triage_drop, 0.005, 0.05))
    scale_days, shape_k = _weibull_patience_scale(patient)
    weibull_cum = 1.0 - math.exp(-((max(0.0, wait_days - 1.5) / scale_days) ** shape_k))
    combined = 1.0 - (1.0 - triage_drop) * (1.0 - weibull_cum)
    return float(np.clip(combined, 0.01, 0.72))


def sample_patience_clock_days(
    patient: PatientContext,
    rng: np.random.Generator,
) -> float:
    """Draw exact waiting-time patience threshold T_pat from the G/G/c+G Weibull law."""
    triage_drop = 0.015 * (1.4 - 0.05 * patient.imd_decile)
    if rng.random() < triage_drop:
        return 0.5  # Immediate triage/engagement loss before wait queue
    scale_days, shape_k = _weibull_patience_scale(patient)
    u = float(np.clip(rng.random(), 1e-8, 0.999999))
    return float(1.5 + scale_days * ((-math.log(u)) ** (1.0 / shape_k)))


def make_reneged_episode(
    *,
    patient: PatientContext,
    recommended_arm: TreatmentArm,
    assigned_arm: TreatmentArm,
    clinician_overridden: bool,
    propensity_assigned: float,
    latent_propensity_assigned: float,
    propensities_all: Dict[str, float],
    wait_assessment_to_tx_days: float,
    latent_instability: float,
    rng: np.random.Generator,
    arr_pwp_utilization: float = 0.0,
    arr_cbt_utilization: float = 0.0,
    arr_nav_utilization: float = 0.0,
    arr_cbt_queue_len: int = 0,
) -> EpisodeOutcomeRecord:
    """Create outcome record for a patient who abandoned mid-queue (G/G/c+G)."""
    wait_drift = min(4.5, 0.024 * wait_assessment_to_tx_days)
    phq9_tx_start = float(np.clip(patient.phq9_baseline + wait_drift + rng.normal(0.0, 0.45), 4.0, 27.0))
    gad7_tx_start = float(np.clip(patient.gad7_baseline + 0.75 * wait_drift + rng.normal(0.0, 0.4), 3.0, 21.0))

    phq9_final = float(np.clip(round(phq9_tx_start + rng.normal(0.6, 1.4)), 0.0, 27.0))
    gad7_final = float(np.clip(round(gad7_tx_start + rng.normal(0.5, 1.2)), 0.0, 21.0))
    cost = compute_episode_cost_gbp(
        assigned_arm=assigned_arm,
        sessions_low_intensity=0,
        sessions_high_intensity=0,
        stepped_up=False,
        reneged_before_tx=True,
    )
    qaly = compute_episode_qaly(
        phq9_baseline=patient.phq9_baseline,
        gad7_baseline=patient.gad7_baseline,
        phq9_final=phq9_final,
        gad7_final=gad7_final,
        age=patient.age,
        wait_days=wait_assessment_to_tx_days,
        relapsed=False,
    )
    nmb = compute_net_monetary_benefit_gbp(qaly, cost)
    return EpisodeOutcomeRecord(
        patient_id=patient.patient_id,
        arrival_day=patient.arrival_day,
        wait_assessment_to_tx_days=round(wait_assessment_to_tx_days, 2),
        hidden_wait_s1_to_s2_days=0.0,
        total_wait_days=round(wait_assessment_to_tx_days, 2),
        reneged_before_tx=True,
        recommended_arm=recommended_arm.value,
        assigned_arm=assigned_arm.value,
        clinician_overridden=clinician_overridden,
        propensity_assigned=round(propensity_assigned, 5),
        propensities_all={k: round(v, 5) for k, v in propensities_all.items()},
        phq9_baseline=patient.phq9_baseline,
        phq9_at_tx_start=round(phq9_tx_start, 2),
        phq9_final=round(phq9_final, 2),
        gad7_baseline=patient.gad7_baseline,
        gad7_final=round(gad7_final, 2),
        imd_decile=patient.imd_decile,
        imd_tier=patient.imd_tier,
        age=patient.age,
        diagnosis=patient.diagnosis.value,
        has_ltc=patient.has_ltc,
        digital_literacy=patient.digital_literacy,
        sessions_low_intensity=0,
        sessions_high_intensity=0,
        stepped_up=False,
        dropped_out=True,
        reliable_improvement=False,
        clinical_recovery=False,
        reliable_recovery=False,
        deteriorated=(phq9_final - patient.phq9_baseline >= 4.0),
        episode_cost_gbp=cost,
        qaly_gained=qaly,
        net_monetary_benefit_gbp=nmb,
        latent_instability=round(latent_instability, 4),
        dna_missed_sessions=0,
        step_up_wait_days=0.0,
        arr_pwp_utilization=round(arr_pwp_utilization, 4),
        arr_cbt_utilization=round(arr_cbt_utilization, 4),
        arr_nav_utilization=round(arr_nav_utilization, 4),
        arr_cbt_queue_len=int(arr_cbt_queue_len),
        latent_propensity_assigned=round(latent_propensity_assigned, 5),
    )


@dataclass
class InitialPhaseTrajectory:
    """Intermediate stepped-care trajectory prior to optional Week-4 Step-Up transfer."""

    patient: PatientContext
    recommended_arm: TreatmentArm
    assigned_arm: TreatmentArm
    clinician_overridden: bool
    propensity_assigned: float
    latent_propensity_assigned: float
    propensities_all: Dict[str, float]
    wait_assessment_to_tx_days: float
    hidden_wait_s1_to_s2_days: float
    latent_instability: float
    phq9_tx_start: float
    gad7_tx_start: float
    latent_full_drop_phq: float
    early_drop: float
    high_sev_gap: float
    complex_dx: float
    dropped_out: bool
    needs_step_up: bool
    sessions_low_intensity: int
    sessions_high_intensity: int
    dna_missed_sessions: int
    hold_days: float
    arr_pwp_utilization: float
    arr_cbt_utilization: float
    arr_nav_utilization: float
    arr_cbt_queue_len: int


def simulate_initial_phase(
    *,
    patient: PatientContext,
    recommended_arm: TreatmentArm,
    assigned_arm: TreatmentArm,
    clinician_overridden: bool,
    propensity_assigned: float,
    latent_propensity_assigned: float,
    propensities_all: Dict[str, float],
    wait_assessment_to_tx_days: float,
    hidden_wait_s1_to_s2_days: float,
    latent_instability: float,
    config: ExogenousPolicyConfig,
    rng: np.random.Generator,
    arr_pwp_utilization: float = 0.0,
    arr_cbt_utilization: float = 0.0,
    arr_nav_utilization: float = 0.0,
    arr_cbt_queue_len: int = 0,
) -> InitialPhaseTrajectory:
    """Execute Phase 1 (service entry through Week-s_rev check or Step-3 CBT completion)."""
    wait_drift = min(4.5, 0.024 * wait_assessment_to_tx_days + 0.015 * hidden_wait_s1_to_s2_days)
    phq9_tx_start = float(np.clip(patient.phq9_baseline + wait_drift + rng.normal(0.0, 0.45), 4.0, 27.0))
    gad7_tx_start = float(np.clip(patient.gad7_baseline + 0.75 * wait_drift + rng.normal(0.0, 0.4), 3.0, 21.0))

    low_dig_deficit = max(0.0, 0.58 - patient.digital_literacy)
    deprivation_gap = max(0.0, 6.0 - patient.imd_decile)
    high_sev_gap = max(0.0, phq9_tx_start - 14.0)
    complex_dx = 1.0 if patient.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD} else 0.0
    drift_active = config.pdtx_drift_day is not None and patient.arrival_day >= float(config.pdtx_drift_day)
    drift_bump = float(config.pdtx_drift_dropout_bump) if drift_active else 0.0

    if assigned_arm == TreatmentArm.PDTX_GUIDED:
        drop_logit = (
            -1.08 + 2.80 * low_dig_deficit + 0.18 * deprivation_gap + 0.07 * high_sev_gap
            + 0.45 * complex_dx + 0.25 * latent_instability + (3.2 * drift_bump)
        )
        dropout_prob = float(np.clip(_sigmoid(drop_logit), 0.12, 0.78))
    elif assigned_arm == TreatmentArm.PDTX_NAVIGATOR:
        drop_logit = (
            -1.55 + 0.45 * low_dig_deficit + 0.035 * deprivation_gap + 0.05 * high_sev_gap
            + 0.38 * complex_dx + 0.20 * latent_instability + (1.2 * drift_bump)
        )
        dropout_prob = float(np.clip(_sigmoid(drop_logit), 0.09, 0.56))
    elif assigned_arm == TreatmentArm.STEP2_PWP:
        drop_logit = (
            -1.25 + 0.075 * deprivation_gap + 0.05 * high_sev_gap
            + 0.35 * complex_dx + 0.22 * latent_instability + 0.010 * hidden_wait_s1_to_s2_days
        )
        dropout_prob = float(np.clip(_sigmoid(drop_logit), 0.10, 0.52))
    else:
        drop_logit = (
            -1.52 + 0.055 * deprivation_gap + 0.20 * latent_instability + 0.011 * hidden_wait_s1_to_s2_days
        )
        dropout_prob = float(np.clip(_sigmoid(drop_logit), 0.08, 0.42))

    base_symptom_drop_mean = (
        8.0 - 0.16 * deprivation_gap - (0.95 if patient.has_ltc else 0.0) - (1.10 * complex_dx)
        - 0.85 * latent_instability - 0.032 * hidden_wait_s1_to_s2_days + 0.18 * (phq9_tx_start - 14.0)
    )

    if assigned_arm == TreatmentArm.PDTX_GUIDED:
        modality_shift = 0.50 + 2.40 * (patient.digital_literacy - 0.50) - 0.18 * deprivation_gap - 0.45 * high_sev_gap - 2.6 * complex_dx - (1.2 if drift_active else 0.0)
    elif assigned_arm == TreatmentArm.PDTX_NAVIGATOR:
        modality_shift = 1.30 + 0.80 * low_dig_deficit + 0.12 * deprivation_gap - 0.22 * high_sev_gap - 1.8 * complex_dx - (0.35 if drift_active else 0.0)
    elif assigned_arm == TreatmentArm.STEP2_PWP:
        modality_shift = 0.75 + 0.05 * deprivation_gap - 0.26 * high_sev_gap - 1.8 * complex_dx
    else:
        modality_shift = 1.85 + 0.24 * high_sev_gap + 0.10 * deprivation_gap + 2.1 * complex_dx + (0.80 if patient.has_ltc else 0.0)

    latent_full_drop_phq = base_symptom_drop_mean + modality_shift + rng.normal(0.0, 3.6)

    # Missed appointments (DNA) waste therapist slot time & slightly attenuate dose (Clark 2018)
    p_dna = float(
        np.clip(
            0.055
            + 0.015 * deprivation_gap
            + 0.008 * high_sev_gap
            + 0.0018 * hidden_wait_s1_to_s2_days
            + (0.015 if patient.has_ltc else 0.0)
            - (0.025 if assigned_arm == TreatmentArm.PDTX_NAVIGATOR else 0.0),
            0.04,
            0.25,
        )
    )

    dropped_out = bool(rng.random() < dropout_prob)
    needs_step_up = False
    sessions_low = 0
    sessions_high = 0
    early_drop = 0.0
    dna_missed = 0

    if assigned_arm == TreatmentArm.STEP3_CBT:
        if dropped_out:
            sessions_high = int(rng.integers(1, 5))
        else:
            sessions_high = int(np.clip(round(rng.normal(8.8 + 0.2 * high_sev_gap + 1.5 * complex_dx, 1.8)), 6, 16))
        dna_missed = int(rng.binomial(max(1, sessions_high), p_dna))
        hold_days = max(7.0, (sessions_high + 0.5 * dna_missed) * (7.0 + hidden_wait_s1_to_s2_days / max(1, sessions_high)))
    else:
        review_week = max(2, int(config.step_up_review_week))
        early_progress_ratio = float(np.clip(0.44 + 0.04 * (review_week - 4) + rng.normal(0.0, 0.10), 0.18, 0.72))
        early_drop = latent_full_drop_phq * early_progress_ratio

        if dropped_out:
            sessions_low = int(rng.integers(1, max(2, review_week)))
        elif early_drop < float(config.step_up_phq9_min_drop):
            needs_step_up = True
            sessions_low = review_week
        else:
            sessions_low = int(np.clip(round(rng.normal(6.1, 1.2)), 4, 9))
        dna_missed = int(rng.binomial(max(1, sessions_low), p_dna))
        hold_days = max(7.0, (sessions_low + 0.45 * dna_missed) * 7.0)

    return InitialPhaseTrajectory(
        patient=patient,
        recommended_arm=recommended_arm,
        assigned_arm=assigned_arm,
        clinician_overridden=clinician_overridden,
        propensity_assigned=propensity_assigned,
        latent_propensity_assigned=latent_propensity_assigned,
        propensities_all=propensities_all,
        wait_assessment_to_tx_days=wait_assessment_to_tx_days,
        hidden_wait_s1_to_s2_days=hidden_wait_s1_to_s2_days,
        latent_instability=latent_instability,
        phq9_tx_start=phq9_tx_start,
        gad7_tx_start=gad7_tx_start,
        latent_full_drop_phq=latent_full_drop_phq,
        early_drop=early_drop,
        high_sev_gap=high_sev_gap,
        complex_dx=complex_dx,
        dropped_out=dropped_out,
        needs_step_up=needs_step_up,
        sessions_low_intensity=sessions_low,
        sessions_high_intensity=sessions_high,
        dna_missed_sessions=dna_missed,
        hold_days=hold_days,
        arr_pwp_utilization=arr_pwp_utilization,
        arr_cbt_utilization=arr_cbt_utilization,
        arr_nav_utilization=arr_nav_utilization,
        arr_cbt_queue_len=arr_cbt_queue_len,
    )


def finalize_episode_outcome(
    phase1: InitialPhaseTrajectory,
    *,
    realized_step_up_wait_days: float,
    rng: np.random.Generator,
    step_up_abandoned: bool = False,
) -> EpisodeOutcomeRecord:
    """Finalize clinical outcome after Phase 1 and optional realized Step-Up CBT wait/care."""
    patient = phase1.patient
    sessions_high = phase1.sessions_high_intensity
    dna_missed = phase1.dna_missed_sessions
    dna_penalty = 0.16 * dna_missed

    if phase1.assigned_arm == TreatmentArm.STEP3_CBT:
        if phase1.dropped_out:
            realized_phq_drop = float(phase1.latent_full_drop_phq * rng.uniform(0.12, 0.38))
        else:
            realized_phq_drop = float(phase1.latent_full_drop_phq - dna_penalty)
        stepped_up = False
        dropped_out = phase1.dropped_out
        step_up_wait_logged = 0.0
    elif phase1.needs_step_up:
        stepped_up = True
        step_up_wait_logged = max(0.0, float(realized_step_up_wait_days))
        if step_up_abandoned:
            dropped_out = True
            sessions_high = 0
            realized_phq_drop = float(phase1.early_drop - dna_penalty)
        else:
            dropped_out = False
            wait_attenuation = min(2.2, 0.025 * step_up_wait_logged)
            cbt_rescue_gain = (
                2.8
                + 0.24 * phase1.high_sev_gap
                + 1.9 * phase1.complex_dx
                - wait_attenuation
                + rng.normal(0.0, 1.8)
            )
            sessions_high = int(np.clip(round(rng.normal(5.8 + 0.15 * phase1.high_sev_gap, 1.5)), 4, 11))
            realized_phq_drop = float(phase1.early_drop + max(0.5, cbt_rescue_gain) - dna_penalty)
    elif phase1.dropped_out:
        stepped_up = False
        dropped_out = True
        step_up_wait_logged = 0.0
        realized_phq_drop = float(phase1.latent_full_drop_phq * rng.uniform(0.08, 0.30))
    else:
        stepped_up = False
        dropped_out = False
        step_up_wait_logged = 0.0
        realized_phq_drop = float(phase1.latent_full_drop_phq - dna_penalty)

    phq9_final = float(np.clip(round(phase1.phq9_tx_start - realized_phq_drop), 0, 27))
    phq_frac = (phase1.phq9_tx_start - phq9_final) / max(1.0, phase1.phq9_tx_start)
    gad_frac = float(np.clip(phq_frac + rng.normal(0.03, 0.14), -0.35, 0.92))
    gad7_final = float(np.clip(round(phase1.gad7_tx_start * (1.0 - gad_frac)), 0, 21))

    net_phq_change = patient.phq9_baseline - phq9_final
    net_gad_change = patient.gad7_baseline - gad7_final

    reliable_improvement = bool(
        (net_phq_change >= 6.0 or net_gad_change >= 4.0)
        and (net_phq_change >= -1.0 and net_gad_change >= -1.0)
    )
    at_caseness = bool(patient.phq9_baseline >= 10.0 or patient.gad7_baseline >= 8.0)
    clinical_recovery = bool(at_caseness and (phq9_final < 10.0 and gad7_final < 8.0))
    reliable_recovery = bool(reliable_improvement and clinical_recovery)
    deteriorated = bool((phq9_final - patient.phq9_baseline >= 6.0) or (gad7_final - patient.gad7_baseline >= 4.0))

    relapse_prob = 0.16 if reliable_recovery else (0.34 if reliable_improvement else 0.50)
    relapsed = bool(rng.random() < relapse_prob)

    total_ep_wait = phase1.wait_assessment_to_tx_days + phase1.hidden_wait_s1_to_s2_days + step_up_wait_logged
    cost = compute_episode_cost_gbp(
        assigned_arm=phase1.assigned_arm,
        sessions_low_intensity=phase1.sessions_low_intensity,
        sessions_high_intensity=sessions_high,
        stepped_up=stepped_up,
        reneged_before_tx=False,
        dna_missed_sessions=dna_missed,
    )
    qaly = compute_episode_qaly(
        phq9_baseline=patient.phq9_baseline,
        gad7_baseline=patient.gad7_baseline,
        phq9_final=phq9_final,
        gad7_final=gad7_final,
        age=patient.age,
        wait_days=total_ep_wait,
        relapsed=relapsed,
    )
    nmb = compute_net_monetary_benefit_gbp(qaly, cost)

    return EpisodeOutcomeRecord(
        patient_id=patient.patient_id,
        arrival_day=patient.arrival_day,
        wait_assessment_to_tx_days=round(phase1.wait_assessment_to_tx_days, 2),
        hidden_wait_s1_to_s2_days=round(phase1.hidden_wait_s1_to_s2_days, 2),
        total_wait_days=round(total_ep_wait, 2),
        reneged_before_tx=False,
        recommended_arm=phase1.recommended_arm.value,
        assigned_arm=phase1.assigned_arm.value,
        clinician_overridden=phase1.clinician_overridden,
        propensity_assigned=round(phase1.propensity_assigned, 5),
        propensities_all={k: round(v, 5) for k, v in phase1.propensities_all.items()},
        phq9_baseline=patient.phq9_baseline,
        phq9_at_tx_start=round(phase1.phq9_tx_start, 2),
        phq9_final=round(phq9_final, 2),
        gad7_baseline=patient.gad7_baseline,
        gad7_final=round(gad7_final, 2),
        imd_decile=patient.imd_decile,
        imd_tier=patient.imd_tier,
        age=patient.age,
        diagnosis=patient.diagnosis.value,
        has_ltc=patient.has_ltc,
        digital_literacy=patient.digital_literacy,
        sessions_low_intensity=phase1.sessions_low_intensity,
        sessions_high_intensity=sessions_high,
        stepped_up=stepped_up,
        dropped_out=dropped_out,
        reliable_improvement=reliable_improvement,
        clinical_recovery=clinical_recovery,
        reliable_recovery=reliable_recovery,
        deteriorated=deteriorated,
        episode_cost_gbp=cost,
        qaly_gained=qaly,
        net_monetary_benefit_gbp=nmb,
        latent_instability=round(phase1.latent_instability, 4),
        dna_missed_sessions=dna_missed,
        step_up_wait_days=round(step_up_wait_logged, 2),
        arr_pwp_utilization=round(phase1.arr_pwp_utilization, 4),
        arr_cbt_utilization=round(phase1.arr_cbt_utilization, 4),
        arr_nav_utilization=round(phase1.arr_nav_utilization, 4),
        arr_cbt_queue_len=int(phase1.arr_cbt_queue_len),
        latent_propensity_assigned=round(phase1.latent_propensity_assigned, 5),
    )


def simulate_treatment_trajectory(
    *,
    patient: PatientContext,
    recommended_arm: TreatmentArm,
    assigned_arm: TreatmentArm,
    clinician_overridden: bool,
    propensity_assigned: float,
    propensities_all: Dict[str, float],
    wait_assessment_to_tx_days: float,
    hidden_wait_s1_to_s2_days: float,
    latent_instability: float,
    config: ExogenousPolicyConfig,
    rng: np.random.Generator,
    step_up_wait_penalty_days: float = 0.0,
    latent_propensity_assigned: float | None = None,
) -> EpisodeOutcomeRecord:
    """Single-call counterfactual trajectory simulator matching G/G/c+G dynamics for probes."""
    l_prop = propensity_assigned if latent_propensity_assigned is None else latent_propensity_assigned
    patience = sample_patience_clock_days(patient, rng)
    if patience < wait_assessment_to_tx_days:
        return make_reneged_episode(
            patient=patient,
            recommended_arm=recommended_arm,
            assigned_arm=assigned_arm,
            clinician_overridden=clinician_overridden,
            propensity_assigned=propensity_assigned,
            latent_propensity_assigned=l_prop,
            propensities_all=propensities_all,
            wait_assessment_to_tx_days=patience,
            latent_instability=latent_instability,
            rng=rng,
        )

    phase1 = simulate_initial_phase(
        patient=patient,
        recommended_arm=recommended_arm,
        assigned_arm=assigned_arm,
        clinician_overridden=clinician_overridden,
        propensity_assigned=propensity_assigned,
        latent_propensity_assigned=l_prop,
        propensities_all=propensities_all,
        wait_assessment_to_tx_days=wait_assessment_to_tx_days,
        hidden_wait_s1_to_s2_days=hidden_wait_s1_to_s2_days,
        latent_instability=latent_instability,
        config=config,
        rng=rng,
    )
    return finalize_episode_outcome(
        phase1,
        realized_step_up_wait_days=step_up_wait_penalty_days if phase1.needs_step_up else 0.0,
        rng=rng,
    )

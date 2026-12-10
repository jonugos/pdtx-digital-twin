"""Canonical clinical, operational, and policy domain types for CarePath Twin v3 (CE-C3T)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class TreatmentArm(str, Enum):
    """Four clinical-operational stepped-care arms."""

    PDTX_GUIDED = "pdtx_guided"
    PDTX_NAVIGATOR = "pdtx_navigator"
    STEP2_PWP = "step2_pwp"
    STEP3_CBT = "step3_cbt"


class RoutingMode(str, Enum):
    """Benchmark and proposed routing policies evaluated under paired CRN simulations."""

    TRADITIONAL_STEPPED_CARE = "traditional_stepped_care"
    STATIC_PDTX_40 = "static_pdtx_40"
    NAIVE_LOAD_THRESHOLD = "naive_load_threshold"
    CAPACITY_BLIND_BANDIT = "capacity_blind_bandit"
    LYAPUNOV_QUEUE_ONLY = "lyapunov_queue_only"
    CE_C3T_UNCORRECTED = "ce_c3t_uncorrected"
    CE_C3T_FULL = "ce_c3t_full"


class DiagnosisGroup(str, Enum):
    """Primary presenting complaints mapped from NHS Talking Therapies dataset."""

    GAD = "GAD"
    DEPRESSION = "Depression"
    MIXED_AD = "Mixed_AD"
    PANIC = "Panic"
    SOCIAL_ANXIETY = "Social_Anxiety"
    OCD = "OCD"
    PTSD = "PTSD"


@dataclass(frozen=True)
class PatientContext:
    """Heterogeneous patient arrival context vector X_i.

    Convention: UK Government IMD Decile 1 = Most Deprived, 10 = Least Deprived.
    """

    patient_id: str
    arrival_day: float
    phq9_baseline: float
    gad7_baseline: float
    imd_decile: int  # 1 (most deprived) .. 10 (least deprived)
    age: int
    diagnosis: DiagnosisGroup
    has_ltc: bool
    digital_literacy: float  # [0, 1]

    @property
    def imd_tier(self) -> str:
        if self.imd_decile <= 3:
            return "deprived_1_3"
        if self.imd_decile <= 7:
            return "middle_4_7"
        return "affluent_8_10"

    @property
    def acuity_tier(self) -> str:
        if self.phq9_baseline >= 16.0 or self.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD}:
            return "high_acuity"
        return "mild_moderate"

    @property
    def mondrian_stratum(self) -> str:
        return f"{self.imd_tier}__{self.acuity_tier}"

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["diagnosis"] = self.diagnosis.value
        payload["imd_tier"] = self.imd_tier
        payload["acuity_tier"] = self.acuity_tier
        payload["mondrian_stratum"] = self.mondrian_stratum
        return payload


@dataclass
class ExogenousPolicyConfig:
    """Strictly exogenous operational, clinical-rule, and control hyperparameters.

    Endogenous outcomes (recovery rates, dropout rates, step-up fractions) are NEVER
    placed here; they emerge solely from patient trajectories and queue congestion.
    """

    routing_mode: RoutingMode = RoutingMode.CE_C3T_FULL
    annual_referrals: int = 1800
    simulation_days: int = 365
    pwp_fte: float = 7.0
    cbt_fte: float = 8.0
    navigator_fte: float = 2.0
    triage_fte: float = 2.5
    pwp_max_caseload_per_fte: int = 42
    cbt_max_caseload_per_fte: int = 24
    navigator_max_caseload_per_fte: int = 48
    step_up_review_week: int = 4
    step_up_phq9_min_drop: float = 3.0
    target_utilization: float = 0.82
    equity_slack_delta: float = 0.05
    conformal_alpha: float = 0.10
    conformal_max_nonresponse_risk: float = 0.62
    dual_step_queue: float = 75.0
    dual_step_equity: float = 480.0
    seasonal_amplitude: float = 0.16
    demand_multiplier: float = 1.0
    pdtx_drift_day: Optional[int] = None
    pdtx_drift_dropout_bump: float = 0.0
    enable_clinician_overrides: bool = True
    seed: int = 42
    icb_org_code: Optional[str] = None
    wait_target_6w_days: float = 42.0
    wait_target_18w_days: float = 126.0
    effective_pwp_capacity_factor: float = 1.0
    effective_cbt_capacity_factor: float = 1.0
    reneging_hazard_factor: float = 1.0
    epoch_start_day: float = 0.0
    micro_twin_rescue_enabled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["routing_mode"] = self.routing_mode.value
        return data


@dataclass
class WarmActiveSlot:
    """In-service clinician caseload slot cloned at epoch boundary for warm-started twin rollouts."""

    arm: str
    units: int
    remaining_hold_days: float
    needs_step_up: bool = False
    imd_decile: int = 5
    phq9_tx_start: float = 15.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WarmQueuedPatient:
    """Queued referral cloned at epoch boundary with residual patience clock."""

    arm: str
    units: int
    elapsed_wait_days: float
    remaining_patience_days: float
    imd_decile: int = 5
    phq9_baseline: float = 15.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WarmStartClinicState:
    """Bi-directional live operational state snapshot synchronizing physical clinic and twin."""

    epoch_day: float = 0.0
    active_slots: List[WarmActiveSlot] = field(default_factory=list)
    queued_patients: List[WarmQueuedPatient] = field(default_factory=list)
    dual_prices: Dict[str, float] = field(
        default_factory=lambda: {"nu_pwp": 0.0, "nu_cbt": 0.0, "nu_nav": 0.0, "mu_deprived": 0.0}
    )

    def summary_counts(self) -> Dict[str, Any]:
        active_by_arm: Dict[str, int] = {}
        queue_by_arm: Dict[str, int] = {}
        for slot in self.active_slots:
            active_by_arm[slot.arm] = active_by_arm.get(slot.arm, 0) + 1
        for q in self.queued_patients:
            queue_by_arm[q.arm] = queue_by_arm.get(q.arm, 0) + 1
        return {
            "epoch_day": round(float(self.epoch_day), 2),
            "active_caseload_count": len(self.active_slots),
            "active_units_total": sum(s.units for s in self.active_slots),
            "queued_count": len(self.queued_patients),
            "active_by_arm": active_by_arm,
            "queue_by_arm": queue_by_arm,
            "dual_prices": {k: round(float(v), 2) for k, v in self.dual_prices.items()},
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch_day": round(float(self.epoch_day), 2),
            "active_slots": [s.to_dict() for s in self.active_slots],
            "queued_patients": [q.to_dict() for q in self.queued_patients],
            "dual_prices": {k: round(float(v), 2) for k, v in self.dual_prices.items()},
            "summary": self.summary_counts(),
        }


@dataclass
class EpisodeOutcomeRecord:
    """Decision-linked longitudinal patient episode record emitted by DES or clinical logs."""

    patient_id: str
    arrival_day: float
    wait_assessment_to_tx_days: float
    hidden_wait_s1_to_s2_days: float
    total_wait_days: float
    reneged_before_tx: bool
    recommended_arm: str
    assigned_arm: str
    clinician_overridden: bool
    propensity_assigned: float
    propensities_all: Dict[str, float]
    phq9_baseline: float
    phq9_at_tx_start: float
    phq9_final: float
    gad7_baseline: float
    gad7_final: float
    imd_decile: int
    imd_tier: str
    age: int
    diagnosis: str
    has_ltc: bool
    digital_literacy: float
    sessions_low_intensity: int
    sessions_high_intensity: int
    stepped_up: bool
    dropped_out: bool
    reliable_improvement: bool
    clinical_recovery: bool
    reliable_recovery: bool
    deteriorated: bool
    episode_cost_gbp: float
    qaly_gained: float
    net_monetary_benefit_gbp: float
    latent_instability: float = 0.0
    dna_missed_sessions: int = 0
    step_up_wait_days: float = 0.0
    arr_pwp_utilization: float = 0.0
    arr_cbt_utilization: float = 0.0
    arr_nav_utilization: float = 0.0
    arr_cbt_queue_len: int = 0
    latent_propensity_assigned: float = 0.25

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SubgroupOutcomeSummary:
    """Equity & calibration breakdown for an IMD or clinical subgroup."""

    group_name: str
    n_referrals: int
    n_treated: int
    reneged_rate: float
    mean_wait_days: float
    p90_wait_days: float
    step_up_rate: float
    dropout_rate: float
    recovery_rate_treated: float
    recovery_rate_per_referral: float
    deterioration_rate: float
    pdtx_guided_share: float
    pdtx_navigator_share: float
    cbt_direct_share: float
    mean_qaly: float
    mean_cost_gbp: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StepUpTransition:
    """Transition edge count for Sankey/workflow flow visualizations."""

    source: str
    target: str
    count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SimulationSummary:
    """Full multi-tier pathway KPIs, equity ratios, and time-series diagnostics."""

    routing_mode: str
    total_referrals: int
    treated_count: int
    reneged_count: int
    completed_count: int
    dropout_count: int
    step_up_count: int
    mean_wait_days: float
    median_wait_days: float
    p90_wait_days: float
    cvar90_wait_days: float
    mean_hidden_wait_days: float
    breach_6w_rate: float
    breach_18w_rate: float
    pwp_caseload_utilization: float
    cbt_caseload_utilization: float
    navigator_caseload_utilization: float
    recovery_rate_completers: float
    recovery_rate_per_referral: float
    reliable_improvement_rate: float
    deterioration_rate: float
    total_cost_gbp: float
    cost_per_treated_gbp: float
    total_qalys: float
    net_monetary_benefit_gbp: float
    imd_deprived_recovery_rate: float
    imd_affluent_recovery_rate: float
    imd_recovery_parity_ratio: float
    imd_pdtx_guided_disparate_impact: float
    imd_any_digital_disparate_impact: float
    mean_dna_rate: float = 0.0
    subgroup_summaries: List[SubgroupOutcomeSummary] = field(default_factory=list)
    step_up_transitions: List[StepUpTransition] = field(default_factory=list)
    daily_series: List[Dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        return payload

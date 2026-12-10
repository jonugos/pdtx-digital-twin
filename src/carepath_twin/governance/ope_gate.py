"""Counterfactual DR-OPE, Fluid Interference Correction, Gamma-Sensitivity & Anytime-Valid e-Process Gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from carepath_twin.control.primal_dual_router import PrimalDualContextualRouter
from carepath_twin.domain.models import (
    DiagnosisGroup,
    EpisodeOutcomeRecord,
    ExogenousPolicyConfig,
    PatientContext,
    RoutingMode,
    TreatmentArm,
)
from carepath_twin.governance.fluid_equilibrium import compute_fluid_interference_spillover
from carepath_twin.learning.causal_bayesian import CausalBayesianLearner
from carepath_twin.learning.causal_sensitivity import evaluate_gamma_sensitivity
from carepath_twin.simulation.network import QueueStateSnapshot, SteppedCareTwinSimulator


@dataclass
class EProcessStep:
    step: int
    patient_id: str
    reward_diff_scaled: float
    e_value: float
    bet_fraction: float
    crossed_threshold: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OPEGateEvaluation:
    candidate_label: str
    policy_hash: str
    n_episodes_evaluated: int
    dr_behavior_nmb_gbp: float
    dr_candidate_nmb_gbp: float
    dr_nmb_gain_gbp: float
    dr_gain_ci95_gbp: List[float]
    shadow_twin_nmb_gain_gbp: float
    shadow_cvar90_wait_days: float
    shadow_imd_parity_ratio: float
    alpha_gate: float
    e_value_threshold: float
    final_e_value: float
    max_e_value: float
    e_process_passed: bool
    safety_passed: bool
    equity_passed: bool
    gate_verdict: str  # "ELIGIBLE_FOR_SIGNOFF" | "HOLD_CONTINUE_OBSERVING" | "REJECTED_SAFETY_OR_EQUITY"
    e_trajectory: List[EProcessStep]
    fluid_congestion_spillover_gain_gbp: float = 0.0
    interference_adjusted_nmb_gain_gbp: float = 0.0
    fluid_eq_wait_days: float = 0.0
    fluid_behavior_eq_wait_days: float = 0.0
    fluid_converged: bool = True
    breakdown_gamma_star: float = 1.0
    gamma_sensitivity_curve: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k != "e_trajectory"},
            "e_trajectory": [s.to_dict() for s in self.e_trajectory],
        }


@dataclass
class PolicyLedgerEntry:
    version_id: str
    policy_hash: str
    policy_label: str
    routing_mode: str
    config: Dict[str, Any]
    status: str  # "active" | "retired" | "rolled_back"
    signed_off_by: str
    e_value_at_promotion: float
    dr_nmb_gain_gbp: float
    created_at: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ShadowTwinGovernanceGate:
    """Computes DR-OPE + Fluid Queue-Interference + Gamma-Sensitivity + Waudby-Smith Betting e-Process."""

    def __init__(self, alpha_gate: float = 0.05, min_imd_parity: float = 0.75, max_cvar90_wait_days: float = 55.0):
        self.alpha_gate = float(np.clip(alpha_gate, 0.005, 0.20))
        self.e_threshold = 1.0 / self.alpha_gate
        self.min_imd_parity = float(min_imd_parity)
        self.max_cvar90_wait_days = float(max_cvar90_wait_days)

    @staticmethod
    def policy_hash(config: ExogenousPolicyConfig) -> str:
        raw = json.dumps(config.to_dict(), sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def compute_betting_e_process(
        paired_differences: Sequence[float],
        *,
        null_mean: float = 0.0,
        scale_bound: float = 6000.0,
        alpha_gate: float = 0.05,
    ) -> tuple[float, float, List[EProcessStep]]:
        """Waudby-Smith & Ramdas (JRSS-B 2024) predictable betting e-process for bounded differences."""
        threshold = 1.0 / max(1e-4, alpha_gate)
        log_e = 0.0
        max_e = 1.0
        sum_centered = 0.0
        sum_sq = 0.0
        trajectory: List[EProcessStep] = []

        for idx, d in enumerate(paired_differences):
            centered_raw = float(np.clip(d - null_mean, -scale_bound, scale_bound))
            z_centered = centered_raw / (2.0 * scale_bound)

            if idx < 5:
                lam = 0.15
            else:
                mean_prev = sum_centered / idx
                var_prev = max(1e-4, (sum_sq / idx) - (mean_prev ** 2))
                lam = float(np.clip(mean_prev / (var_prev + mean_prev ** 2 + 0.015), 0.0, 1.45))

            factor = max(1e-6, 1.0 + lam * z_centered)
            log_e += float(np.log(factor))
            curr_e = float(np.exp(min(log_e, 40.0)))
            max_e = max(max_e, curr_e)

            sum_centered += z_centered
            sum_sq += z_centered ** 2

            if (idx % max(1, len(paired_differences) // 60) == 0) or (idx == len(paired_differences) - 1):
                trajectory.append(
                    EProcessStep(
                        step=idx + 1,
                        patient_id=f"obs_{idx + 1}",
                        reward_diff_scaled=round(z_centered, 5),
                        e_value=round(curr_e, 3),
                        bet_fraction=round(lam, 4),
                        crossed_threshold=(curr_e >= threshold),
                    )
                )

        final_e = float(np.exp(min(log_e, 40.0)))
        return final_e, max_e, trajectory

    def evaluate_candidate(
        self,
        *,
        candidate_label: str,
        candidate_config: ExogenousPolicyConfig,
        candidate_router: PrimalDualContextualRouter,
        behavior_episodes: Sequence[EpisodeOutcomeRecord],
        learner: CausalBayesianLearner,
        baseline_shadow_config: ExogenousPolicyConfig,
    ) -> OPEGateEvaluation:
        """Run full DR-OPE (on recorded historical queues), Fluid Spillover, Gamma-Sensitivity & CRN replay."""
        if len(behavior_episodes) < 20:
            raise ValueError("Governance OPE gate requires at least 20 historical decision-linked episodes.")

        rng = np.random.default_rng(candidate_config.seed + 909)
        pwp_cap = candidate_config.pwp_fte * candidate_config.pwp_max_caseload_per_fte
        cbt_cap = candidate_config.cbt_fte * candidate_config.cbt_max_caseload_per_fte
        nav_cap = candidate_config.navigator_fte * candidate_config.navigator_max_caseload_per_fte

        dx_lookup = {d.value: d for d in DiagnosisGroup}

        behav_vals: List[float] = []
        dr_cand_vals: List[float] = []
        paired_diffs: List[float] = []
        mu_assigned_list: List[float] = []
        dm_cand_list: List[float] = []
        pi_on_assigned_list: List[float] = []
        e0_assigned_list: List[float] = []

        for ep in behavior_episodes:
            pt = PatientContext(
                patient_id=ep.patient_id,
                arrival_day=ep.arrival_day,
                phq9_baseline=ep.phq9_baseline,
                gad7_baseline=ep.gad7_baseline,
                imd_decile=ep.imd_decile,
                age=ep.age,
                diagnosis=dx_lookup.get(str(ep.diagnosis), DiagnosisGroup.DEPRESSION),
                has_ltc=ep.has_ltc,
                digital_literacy=ep.digital_literacy,
            )

            # Use real recorded arrival queue state Q_{t_i} when present; fallback smoothly to nominal state
            u_p = ep.arr_pwp_utilization if ep.arr_pwp_utilization > 0 else 0.72
            u_c = ep.arr_cbt_utilization if ep.arr_cbt_utilization > 0 else 0.78
            u_n = ep.arr_nav_utilization if ep.arr_nav_utilization > 0 else 0.65
            arr_queue = QueueStateSnapshot(
                day=ep.arrival_day,
                pwp_caseload_used=u_p * pwp_cap,
                pwp_caseload_cap=pwp_cap,
                pwp_queue_len=max(0, int((u_p - 0.85) * 35)),
                cbt_caseload_used=u_c * cbt_cap,
                cbt_caseload_cap=cbt_cap,
                cbt_queue_len=ep.arr_cbt_queue_len if ep.arr_cbt_queue_len > 0 else max(0, int((u_c - 0.82) * 40)),
                navigator_caseload_used=u_n * nav_cap,
                navigator_caseload_cap=nav_cap,
                navigator_queue_len=max(0, int((u_n - 0.85) * 20)),
            )

            dec = candidate_router.select_arm(pt, arr_queue, rng, deterministic_eval=True)
            pi_cand = dec.propensities

            mu_nmb_by_arm: Dict[str, float] = {}
            for arm in TreatmentArm:
                q_hat = learner.predict(pt, arm, "qaly").mean
                step_hat = learner.predict(pt, arm, "step_up").mean
                drop_hat = learner.predict(pt, arm, "dropout").mean
                c_hat = candidate_router._expected_direct_cost(arm, step_hat, drop_hat)
                mu_nmb_by_arm[arm.value] = (20000.0 * q_hat) - c_hat

            dm_cand = sum(pi_cand.get(a, 0.0) * mu_nmb_by_arm[a] for a in mu_nmb_by_arm)
            e_beh = float(np.clip(ep.propensity_assigned, 0.06, 0.96))
            pi_on_assigned = float(pi_cand.get(ep.assigned_arm, 0.04))
            iw_ratio = float(np.clip(pi_on_assigned / e_beh, 0.0, 5.0))

            v_dr_cand = dm_cand + iw_ratio * (ep.net_monetary_benefit_gbp - mu_nmb_by_arm[ep.assigned_arm])
            v_beh = ep.net_monetary_benefit_gbp

            behav_vals.append(v_beh)
            dr_cand_vals.append(v_dr_cand)
            paired_diffs.append(v_dr_cand - v_beh)
            mu_assigned_list.append(mu_nmb_by_arm[ep.assigned_arm])
            dm_cand_list.append(dm_cand)
            pi_on_assigned_list.append(pi_on_assigned)
            e0_assigned_list.append(e_beh)

        mean_beh = float(np.mean(behav_vals))
        mean_cand = float(np.mean(dr_cand_vals))
        mean_gain = float(np.mean(paired_diffs))
        se_gain = float(np.std(paired_diffs, ddof=1) / np.sqrt(len(paired_diffs)))
        ci95 = [round(mean_gain - 1.96 * se_gain, 2), round(mean_gain + 1.96 * se_gain, 2)]

        final_e, max_e, trajectory = self.compute_betting_e_process(
            paired_diffs,
            null_mean=0.0,
            scale_bound=5500.0,
            alpha_gate=self.alpha_gate,
        )

        # Unobserved Confounding Sensitivity (Tan 2006 / Dorn & Guo 2022)
        gamma_report = evaluate_gamma_sensitivity(
            y_obs=behav_vals,
            mu_hat_assigned=mu_assigned_list,
            dm_cand=dm_cand_list,
            pi_cand_on_assigned=pi_on_assigned_list,
            e0_assigned=e0_assigned_list,
            betting_fn=lambda diffs: self.compute_betting_e_process(
                diffs, null_mean=0.0, scale_bound=5500.0, alpha_gate=self.alpha_gate
            )[0],
        )

        # Coupled Multi-Tier Fluid Equilibrium Congestion-Spillover Adjustment (Johari 2022 / Farias 2022)
        spillover_res = compute_fluid_interference_spillover(
            config=candidate_config,
            behavior_episodes=behavior_episodes,
            learner=learner,
            candidate_probs_fn=lambda p, q: candidate_router.select_arm(p, q, rng, deterministic_eval=True).propensities,
        )
        spillover_gain = float(spillover_res["spillover_gain_gbp"])
        interference_adjusted = float(mean_gain + spillover_gain)

        # Paired CRN Shadow-Twin replay comparing candidate against current baseline config
        base_summary, _ = SteppedCareTwinSimulator(baseline_shadow_config).run()
        cand_summary, _ = SteppedCareTwinSimulator(candidate_config).run(router=candidate_router)
        n_ref = max(1, cand_summary.total_referrals)
        shadow_gain_per_patient = (cand_summary.net_monetary_benefit_gbp - base_summary.net_monetary_benefit_gbp) / n_ref

        safety_passed = bool(cand_summary.cvar90_wait_days <= self.max_cvar90_wait_days)
        equity_passed = bool(cand_summary.imd_recovery_parity_ratio >= self.min_imd_parity)
        e_passed = bool(max_e >= self.e_threshold and mean_gain > 0.0)

        if not (safety_passed and equity_passed):
            verdict = "REJECTED_SAFETY_OR_EQUITY"
        elif e_passed:
            verdict = "ELIGIBLE_FOR_SIGNOFF"
        else:
            verdict = "HOLD_CONTINUE_OBSERVING"

        return OPEGateEvaluation(
            candidate_label=candidate_label,
            policy_hash=self.policy_hash(candidate_config),
            n_episodes_evaluated=len(behavior_episodes),
            dr_behavior_nmb_gbp=round(mean_beh, 2),
            dr_candidate_nmb_gbp=round(mean_cand, 2),
            dr_nmb_gain_gbp=round(mean_gain, 2),
            dr_gain_ci95_gbp=ci95,
            shadow_twin_nmb_gain_gbp=round(shadow_gain_per_patient, 2),
            shadow_cvar90_wait_days=cand_summary.cvar90_wait_days,
            shadow_imd_parity_ratio=cand_summary.imd_recovery_parity_ratio,
            alpha_gate=self.alpha_gate,
            e_value_threshold=round(self.e_threshold, 2),
            final_e_value=round(final_e, 3),
            max_e_value=round(max_e, 3),
            e_process_passed=e_passed,
            safety_passed=safety_passed,
            equity_passed=equity_passed,
            gate_verdict=verdict,
            e_trajectory=trajectory,
            fluid_congestion_spillover_gain_gbp=round(spillover_gain, 2),
            interference_adjusted_nmb_gain_gbp=round(interference_adjusted, 2),
            fluid_eq_wait_days=float(spillover_res["candidate_eq"]["eq_mean_wait_days"]),
            fluid_behavior_eq_wait_days=float(spillover_res["behavior_eq"]["eq_mean_wait_days"]),
            fluid_converged=bool(spillover_res["converged"]),
            breakdown_gamma_star=gamma_report.breakdown_gamma_star,
            gamma_sensitivity_curve=[pt.to_dict() for pt in gamma_report.gamma_grid],
        )


class PolicyRegistry:
    """In-memory + JSON-serializable immutable policy version ledger with human sign-off & rollback."""

    def __init__(self):
        self._entries: List[PolicyLedgerEntry] = [
            PolicyLedgerEntry(
                version_id="v3.0.0-baseline",
                policy_hash="00000000baseline",
                policy_label="Traditional Stepped Care (Baseline Anchor)",
                routing_mode=RoutingMode.TRADITIONAL_STEPPED_CARE.value,
                config=ExogenousPolicyConfig(routing_mode=RoutingMode.TRADITIONAL_STEPPED_CARE).to_dict(),
                status="active",
                signed_off_by="system_bootstrap",
                e_value_at_promotion=1.0,
                dr_nmb_gain_gbp=0.0,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
        ]

    def list_entries(self) -> List[PolicyLedgerEntry]:
        return list(reversed(self._entries))

    def active_entry(self) -> PolicyLedgerEntry:
        for item in reversed(self._entries):
            if item.status == "active":
                return item
        return self._entries[-1]

    def promote(
        self,
        *,
        policy_label: str,
        config: ExogenousPolicyConfig,
        signed_off_by: str,
        e_value: float,
        dr_nmb_gain_gbp: float,
        require_gate_pass: bool = True,
        e_threshold: float = 20.0,
    ) -> PolicyLedgerEntry:
        if require_gate_pass and e_value < e_threshold:
            raise ValueError(
                f"Cannot promote policy: sequential e-value {e_value:.2f} < threshold {e_threshold:.2f}."
            )
        if not signed_off_by.strip():
            raise ValueError("Human sign-off actor identity is required for promotion.")

        for entry in self._entries:
            if entry.status == "active":
                entry.status = "retired"

        next_num = len(self._entries)
        new_entry = PolicyLedgerEntry(
            version_id=f"v3.{next_num}.0",
            policy_hash=ShadowTwinGovernanceGate.policy_hash(config),
            policy_label=policy_label,
            routing_mode=config.routing_mode.value,
            config=config.to_dict(),
            status="active",
            signed_off_by=signed_off_by.strip(),
            e_value_at_promotion=round(float(e_value), 3),
            dr_nmb_gain_gbp=round(float(dr_nmb_gain_gbp), 2),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._entries.append(new_entry)
        return new_entry

    def rollback(self, target_version_id: Optional[str] = None, operator: str = "human_reviewer") -> PolicyLedgerEntry:
        if len(self._entries) <= 1:
            return self._entries[0]

        current = self.active_entry()
        target: Optional[PolicyLedgerEntry] = None
        if target_version_id:
            for item in self._entries:
                if item.version_id == target_version_id:
                    target = item
                    break
        else:
            for item in reversed(self._entries):
                if item.version_id != current.version_id:
                    target = item
                    break

        if target is None:
            raise ValueError(f"Target version '{target_version_id}' not found in policy ledger.")

        current.status = "rolled_back"
        target.status = "active"
        target.signed_off_by = f"{target.signed_off_by} (restored by {operator})"
        return target

"""Multi-scale individual Patient Micro-Twin via 2D Conjugate Kalman state-space filter.

Assimilates weekly PHQ-9 patient check-ins and passive prescription digital therapeutic (PDTx)
session engagement minutes (calibrated to the 73.9-minute SilverCloud NHS Talking Therapies
benchmark) to forecast Week-8 recovery trajectories, detect preventable digital disengagement
at Weeks 2-3 ahead of fixed Week-4 review, and price three counterfactual early-rescue actions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from carepath_twin.calibration.multisource import get_multisource_observatory
from carepath_twin.domain.economics import NICE_WTP_PER_QALY_GBP


def _silvercloud_norm_minutes() -> float:
    try:
        progs = get_multisource_observatory().get("nhs_talking_therapies", {}).get("iet_programmes", [])
        for row in progs:
            if "silvercloud" in str(row.get("programme", "")).lower():
                val = float(row.get("mean_minutes", 73.9))
                if val > 10.0:
                    return val
    except Exception:
        pass
    return 73.9


SILVERCLOUD_MEAN_MINUTES_PER_SESSION = _silvercloud_norm_minutes()


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _gaussian_crps(mu: float, sigma: float, y: float) -> float:
    """Closed-form strictly proper CRPS for N(mu, sigma^2) evaluated at observation y."""
    s = max(1e-6, float(sigma))
    z = (float(y) - float(mu)) / s
    return float(s * (z * (2.0 * _norm_cdf(z) - 1.0) + 2.0 * _norm_pdf(z) - 1.0 / math.sqrt(math.pi)))


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    diff = y_score[pos][:, None] - y_score[neg][None, :]
    auc = (float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))) / float(n_pos * n_neg)
    return float(auc)


@dataclass
class MicroTwinWeekPoint:
    """Weekly filtered posterior state and out-of-sample predictive interval."""

    week: int
    observed_phq9: Optional[float]
    iet_minutes: float
    posterior_mean_phq9: float
    posterior_ci95_low: float
    posterior_ci95_high: float
    weekly_velocity: float
    is_forecast: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CounterfactualActionValue:
    """Evaluated Week-8 counterfactual outcome for a candidate micro-twin clinical action."""

    action_key: str
    action_label: str
    expected_phq9_week8: float
    phq9_ci95_low: float
    phq9_ci95_high: float
    dropout_risk_prob: float
    itt_recovery_prob: float
    expected_qaly: float
    incremental_cost_gbp: float
    expected_net_benefit_gbp: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PatientMicroTwinResult:
    """Complete multi-scale patient state assimilation, forecast fan, and rescue policy."""

    patient_id: str
    assigned_arm: str
    current_week: int
    phq9_baseline: float
    latest_mean_phq9: float
    latest_velocity: float
    failure_probability: float
    dropout_risk_prob: float
    recommended_action: str
    recommended_reason: str
    weekly_trajectory: List[MicroTwinWeekPoint]
    counterfactual_actions: List[CounterfactualActionValue]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "assigned_arm": self.assigned_arm,
            "current_week": self.current_week,
            "phq9_baseline": self.phq9_baseline,
            "latest_mean_phq9": self.latest_mean_phq9,
            "latest_velocity": self.latest_velocity,
            "failure_probability": self.failure_probability,
            "dropout_risk_prob": self.dropout_risk_prob,
            "recommended_action": self.recommended_action,
            "recommended_reason": self.recommended_reason,
            "weekly_trajectory": [pt.to_dict() for pt in self.weekly_trajectory],
            "counterfactual_actions": [act.to_dict() for act in self.counterfactual_actions],
        }


class PatientMicroTwin:
    """2D Bayesian Kalman State-Space Twin over [PHQ-9 level, weekly response velocity]."""

    def __init__(self, *, obs_noise_sd: float = 1.65, target_horizon_weeks: int = 8):
        self.obs_noise_var = float(obs_noise_sd) ** 2
        self.horizon = int(max(5, target_horizon_weeks))
        self.F = np.array([[1.0, 1.0], [0.0, 0.88]], dtype=float)
        self.Q = np.array([[0.48, 0.0], [0.0, 0.13]], dtype=float)
        self.H = np.array([1.0, 0.0], dtype=float)

    @staticmethod
    def _arm_control_push(
        *,
        arm: str,
        iet_minutes: float,
        digital_literacy: float,
        imd_decile: int,
    ) -> float:
        eng_ratio = min(1.35, max(0.0, float(iet_minutes)) / max(20.0, SILVERCLOUD_MEAN_MINUTES_PER_SESSION))
        depr_penalty = 0.045 * max(0.0, 6.0 - float(imd_decile))
        if arm == "pdtx_guided":
            dig_boost = 0.22 * (float(digital_literacy) - 0.45)
            return float(-0.08 - 0.24 * eng_ratio - dig_boost + depr_penalty)
        if arm == "pdtx_navigator":
            # Navigator helps overcome digital access/engagement barriers when IET minutes are low
            barrier_bonus = -0.14 if eng_ratio < 0.70 else -0.02
            return float(-0.16 - 0.20 * max(0.45, eng_ratio) + barrier_bonus + 0.35 * depr_penalty)
        if arm == "step2_pwp":
            return float(-0.24 - 0.10 * eng_ratio + 0.40 * depr_penalty)
        # step3_cbt: unlocks high-intensity cognitive restructuring regardless of digital self-guided ceiling
        return float(-0.56 - 0.06 * eng_ratio + 0.20 * depr_penalty)

    def _kalman_step(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        *,
        control_push: float,
        obs_phq9: Optional[float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        m_pred = self.F @ mean + np.array([0.0, control_push], dtype=float)
        p_pred = self.F @ cov @ self.F.T + self.Q
        if obs_phq9 is None:
            return m_pred, p_pred

        y_err = float(obs_phq9) - float(self.H @ m_pred)
        s_var = float(self.H @ p_pred @ self.H.T + self.obs_noise_var)
        k_gain = (p_pred @ self.H) / max(1e-9, s_var)
        m_upd = m_pred + k_gain * y_err
        i_kh = np.eye(2) - np.outer(k_gain, self.H)
        p_upd = i_kh @ p_pred @ i_kh.T + np.outer(k_gain, k_gain) * self.obs_noise_var
        return m_upd, p_upd

    def _roll_forward(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        *,
        start_week: int,
        end_week: int,
        arm: str,
        iet_minutes_future: float,
        digital_literacy: float,
        imd_decile: int,
        wait_delay_weeks: float = 0.0,
    ) -> List[Tuple[int, float, float, float]]:
        m = mean.copy()
        p = cov.copy()
        out: List[Tuple[int, float, float, float]] = []
        for wk in range(start_week + 1, end_week + 1):
            active_push = (
                -0.02
                if (wk - start_week) <= wait_delay_weeks
                else self._arm_control_push(
                    arm=arm,
                    iet_minutes=iet_minutes_future,
                    digital_literacy=digital_literacy,
                    imd_decile=imd_decile,
                )
            )
            m = self.F @ m + np.array([0.0, active_push], dtype=float)
            p = self.F @ p @ self.F.T + self.Q
            sd = math.sqrt(max(0.25, float(p[0, 0]) + self.obs_noise_var))
            out.append((wk, float(np.clip(m[0], 0.0, 27.0)), sd, float(m[1])))
        return out

    def assimilate_and_forecast(
        self,
        *,
        patient_id: str = "MICRO-001",
        phq9_baseline: float = 17.0,
        imd_decile: int = 2,
        digital_literacy: float = 0.34,
        assigned_arm: str = "pdtx_guided",
        weekly_phq9: Optional[List[Optional[float]]] = None,
        weekly_iet_minutes: Optional[List[float]] = None,
        cbt_shadow_price_gbp: float = 380.0,
    ) -> PatientMicroTwinResult:
        """Assimilate observed weeks 0..W and evaluate Week-8 forecasts & counterfactual rescues."""
        obs_seq: List[Optional[float]] = list(weekly_phq9) if weekly_phq9 else [float(phq9_baseline)]
        iet_seq: List[float] = list(weekly_iet_minutes) if weekly_iet_minutes else [60.0] * len(obs_seq)
        while len(iet_seq) < len(obs_seq):
            iet_seq.append(iet_seq[-1] if iet_seq else 40.0)

        w0_phq = float(obs_seq[0] if obs_seq[0] is not None else phq9_baseline)
        init_eng = float(iet_seq[0]) if iet_seq else 55.0
        mean = np.array([w0_phq, -0.78 - 0.14 * min(1.2, init_eng / SILVERCLOUD_MEAN_MINUTES_PER_SESSION)], dtype=float)
        cov = np.array([[2.25, 0.0], [0.0, 0.22]], dtype=float)

        trajectory: List[MicroTwinWeekPoint] = [
            MicroTwinWeekPoint(
                week=0,
                observed_phq9=round(w0_phq, 2),
                iet_minutes=round(init_eng, 1),
                posterior_mean_phq9=round(float(mean[0]), 2),
                posterior_ci95_low=round(float(max(0.0, mean[0] - 1.96 * math.sqrt(cov[0, 0]))), 2),
                posterior_ci95_high=round(float(min(27.0, mean[0] + 1.96 * math.sqrt(cov[0, 0]))), 2),
                weekly_velocity=round(float(mean[1]), 3),
                is_forecast=False,
            )
        ]

        missing_count = 0
        for wk in range(1, len(obs_seq)):
            y_obs = obs_seq[wk]
            iet_m = float(iet_seq[wk])
            if y_obs is None:
                missing_count += 1
            push = self._arm_control_push(
                arm=assigned_arm,
                iet_minutes=iet_m,
                digital_literacy=digital_literacy,
                imd_decile=imd_decile,
            )
            mean, cov = self._kalman_step(mean, cov, control_push=push, obs_phq9=y_obs)
            sd_pt = math.sqrt(max(0.25, float(cov[0, 0])))
            trajectory.append(
                MicroTwinWeekPoint(
                    week=wk,
                    observed_phq9=(round(float(y_obs), 2) if y_obs is not None else None),
                    iet_minutes=round(iet_m, 1),
                    posterior_mean_phq9=round(float(np.clip(mean[0], 0.0, 27.0)), 2),
                    posterior_ci95_low=round(float(max(0.0, mean[0] - 1.96 * sd_pt)), 2),
                    posterior_ci95_high=round(float(min(27.0, mean[0] + 1.96 * sd_pt)), 2),
                    weekly_velocity=round(float(mean[1]), 3),
                    is_forecast=False,
                )
            )

        current_week = len(obs_seq) - 1
        recent_eng = float(np.mean(iet_seq[-min(2, len(iet_seq)) :]))

        # Project remaining horizon under current arm for main forecast fan
        fut_cont = self._roll_forward(
            mean,
            cov,
            start_week=current_week,
            end_week=self.horizon,
            arm=assigned_arm,
            iet_minutes_future=recent_eng * 0.85,
            digital_literacy=digital_literacy,
            imd_decile=imd_decile,
        )
        for wk, mu_f, sd_f, vel_f in fut_cont:
            trajectory.append(
                MicroTwinWeekPoint(
                    week=wk,
                    observed_phq9=None,
                    iet_minutes=round(recent_eng * 0.85, 1),
                    posterior_mean_phq9=round(mu_f, 2),
                    posterior_ci95_low=round(max(0.0, mu_f - 1.96 * sd_f), 2),
                    posterior_ci95_high=round(min(27.0, mu_f + 1.96 * sd_f), 2),
                    weekly_velocity=round(vel_f, 3),
                    is_forecast=True,
                )
            )

        # Reliable recovery cutoff at Week 8: PHQ <= 9.0 and >= 6-point reduction
        rec_cutoff = min(9.0, float(phq9_baseline) - 5.5)
        low_eng_flag = 1.0 if recent_eng < 30.0 else 0.0
        drop_logit_base = (
            -1.45
            + 0.14 * max(0.0, 6.0 - float(imd_decile))
            + 1.95 * max(0.0, 0.50 - float(digital_literacy))
            + 0.75 * low_eng_flag
            + 0.55 * missing_count
            + (0.28 if assigned_arm == "pdtx_guided" else -0.35)
        )
        base_dropout_prob = float(np.clip(1.0 / (1.0 + math.exp(-drop_logit_base)), 0.05, 0.82))

        def _eval_action(
            key: str,
            label: str,
            target_arm: str,
            future_iet: float,
            wait_delay_wks: float,
            drop_prob: float,
            inc_cost: float,
            cbt_load: float,
        ) -> CounterfactualActionValue:
            roll = self._roll_forward(
                mean,
                cov,
                start_week=current_week,
                end_week=self.horizon,
                arm=target_arm,
                iet_minutes_future=future_iet,
                digital_literacy=digital_literacy,
                imd_decile=imd_decile,
                wait_delay_weeks=wait_delay_wks,
            )
            _, mu8, sd8, _ = roll[-1] if roll else (self.horizon, float(mean[0]), 2.0, float(mean[1]))
            cond_rec_prob = _norm_cdf((rec_cutoff - mu8) / max(0.5, sd8))
            itt_rec = float(np.clip((1.0 - drop_prob) * cond_rec_prob, 0.02, 0.96))
            phq_drop = max(-1.5, float(phq9_baseline) - mu8)
            exp_qaly = float(np.clip((1.0 - drop_prob) * (0.015 + 0.0145 * phq_drop) + drop_prob * 0.008, 0.005, 0.28))
            enmb = exp_qaly * NICE_WTP_PER_QALY_GBP - inc_cost - cbt_shadow_price_gbp * cbt_load
            return CounterfactualActionValue(
                action_key=key,
                action_label=label,
                expected_phq9_week8=round(mu8, 2),
                phq9_ci95_low=round(max(0.0, mu8 - 1.96 * sd8), 2),
                phq9_ci95_high=round(min(27.0, mu8 + 1.96 * sd8), 2),
                dropout_risk_prob=round(drop_prob, 4),
                itt_recovery_prob=round(itt_rec, 4),
                expected_qaly=round(exp_qaly, 4),
                incremental_cost_gbp=round(inc_cost, 2),
                expected_net_benefit_gbp=round(enmb, 2),
            )

        act_continue = _eval_action(
            "continue_current_arm",
            "Continue Current Arm (Passive Monitoring)",
            assigned_arm,
            recent_eng * 0.85,
            0.0,
            base_dropout_prob,
            0.0,
            0.0,
        )
        act_nav = _eval_action(
            "augment_navigator_nudge",
            "Assign Digital Navigator Proactive Rescue (+35 min/wk)",
            "pdtx_navigator",
            max(recent_eng + (35.0 if recent_eng < 55.0 else 8.0), 56.0),
            0.0,
            max(0.06, base_dropout_prob * 0.44),
            78.0,
            0.12,
        )
        act_cbt = _eval_action(
            "early_step_up_cbt",
            "Early Proactive Escalation to Step-3 CBT",
            "step3_cbt",
            55.0,
            0.8,
            max(0.06, base_dropout_prob * 0.48),
            490.0,
            1.0,
        )

        actions = [act_continue, act_nav, act_cbt]
        best = max(actions, key=lambda a: a.expected_net_benefit_gbp)
        fail_prob = round(1.0 - act_continue.itt_recovery_prob, 4)

        if best.action_key == "augment_navigator_nudge":
            reason = (
                f"Week-{current_week} Kalman velocity ({mean[1]:+.2f}/wk) & low IET dose ({recent_eng:.0f} min) "
                f"flag {base_dropout_prob*100:.1f}% attrition risk; Navigator rescue adds +{(act_nav.itt_recovery_prob - act_continue.itt_recovery_prob)*100:.1f}pp ITT recovery."
            )
        elif best.action_key == "early_step_up_cbt":
            reason = (
                f"Persistent non-response trajectory (Week-8 forecast PHQ-9 {act_continue.expected_phq9_week8:.1f}) "
                f"justifies early Step-3 CBT escalation ahead of Week-4 review."
            )
        else:
            reason = (
                f"Favorable symptom response velocity ({mean[1]:+.2f}/wk) achieves "
                f"{act_continue.itt_recovery_prob*100:.1f}% projected ITT recovery without escalation."
            )

        return PatientMicroTwinResult(
            patient_id=patient_id,
            assigned_arm=assigned_arm,
            current_week=current_week,
            phq9_baseline=round(float(phq9_baseline), 2),
            latest_mean_phq9=round(float(np.clip(mean[0], 0.0, 27.0)), 2),
            latest_velocity=round(float(mean[1]), 3),
            failure_probability=fail_prob,
            dropout_risk_prob=round(base_dropout_prob, 4),
            recommended_action=best.action_key,
            recommended_reason=reason,
            weekly_trajectory=trajectory,
            counterfactual_actions=actions,
        )


def evaluate_micro_twin_cohort_benchmark(n_patients: int = 1200, seed: int = 2026) -> Dict[str, Any]:
    """Benchmark Multi-Scale Micro-Twin Week-2/3 trigger vs. Static Week-4 stepped-up care rule."""
    rng = np.random.default_rng(seed)
    twin = PatientMicroTwin()

    y_nonrec_true = np.zeros(n_patients, dtype=int)
    scores_wk2 = np.zeros(n_patients, dtype=float)
    scores_wk3 = np.zeros(n_patients, dtype=float)
    static_scores_wk3 = np.zeros(n_patients, dtype=float)
    crps_wk8_list: List[float] = []

    rec_static_count = 0
    rec_micro_count = 0
    drop_static_count = 0
    drop_micro_count = 0
    cbt_slots_static = 0
    cbt_slots_micro = 0
    lead_days_list: List[float] = []

    for i in range(n_patients):
        imd = int(rng.integers(1, 11))
        dig_lit = float(np.clip(0.32 + 0.045 * imd + rng.normal(0.0, 0.14), 0.08, 0.95))
        phq0 = float(np.clip(round(rng.normal(15.6 + (5.5 - imd) * 0.25, 3.8)), 8.0, 26.0))
        subtype = rng.choice(["fast_resp", "dig_barrier", "non_responder"], p=[0.46, 0.30, 0.24])

        # Generate true latent weekly severity (0..8)
        true_mu = [phq0]
        true_v = -1.25 if subtype == "fast_resp" else (-0.42 if subtype == "dig_barrier" else -0.22)
        iet_seq: List[float] = []
        phq_obs_seq: List[Optional[float]] = [phq0]

        for wk in range(1, 9):
            base_iet = 76.0 if subtype == "fast_resp" else (24.0 + 18.0 * dig_lit if subtype == "dig_barrier" else 52.0)
            iet_m = float(np.clip(base_iet * (0.94 ** max(0, wk - 1)) + rng.normal(0.0, 9.0), 0.0, 120.0))
            iet_seq.append(iet_m)
            true_mu.append(float(np.clip(true_mu[-1] + true_v + rng.normal(0.0, 0.45), 1.0, 27.0)))
            true_v = 0.88 * true_v - (0.04 if iet_m > 45.0 else 0.0)
            missed = rng.random() < (0.34 if subtype == "dig_barrier" and dig_lit < 0.42 else 0.08)
            if wk <= 4:
                phq_obs_seq.append(None if missed else float(np.clip(round(true_mu[-1] + rng.normal(0.0, 1.6)), 0.0, 27.0)))

        # Ground truth natural trajectory (without rescue intervention)
        rec_cutoff = min(9.0, phq0 - 5.5)
        dropout_nat_p = 0.56 if subtype == "dig_barrier" else (0.14 if subtype == "fast_resp" else 0.28)
        dropped_nat = rng.random() < dropout_nat_p
        recovered_nat = (not dropped_nat) and (true_mu[8] <= rec_cutoff)
        y_nonrec_true[i] = 0 if recovered_nat else 1

        # Week-2 assimilation
        res_w2 = twin.assimilate_and_forecast(
            patient_id=f"MT-{i}",
            phq9_baseline=phq0,
            imd_decile=imd,
            digital_literacy=dig_lit,
            assigned_arm="pdtx_guided",
            weekly_phq9=phq_obs_seq[:3],
            weekly_iet_minutes=[65.0] + iet_seq[:2],
        )
        # Week-3 assimilation
        res_w3 = twin.assimilate_and_forecast(
            patient_id=f"MT-{i}",
            phq9_baseline=phq0,
            imd_decile=imd,
            digital_literacy=dig_lit,
            assigned_arm="pdtx_guided",
            weekly_phq9=phq_obs_seq[:4],
            weekly_iet_minutes=[65.0] + iet_seq[:3],
        )
        scores_wk2[i] = res_w2.failure_probability
        scores_wk3[i] = res_w3.failure_probability
        obs_w3_val = phq_obs_seq[3] if phq_obs_seq[3] is not None else phq_obs_seq[2]
        raw_drop_w3 = phq0 - float(obs_w3_val if obs_w3_val is not None else phq0)
        static_scores_wk3[i] = float(np.clip(1.0 / (1.0 + math.exp(0.45 * (raw_drop_w3 - 2.2))), 0.02, 0.98))

        pt8 = res_w3.weekly_trajectory[-1]
        sigma8 = max(0.8, (pt8.posterior_ci95_high - pt8.posterior_ci95_low) / 3.92)
        crps_wk8_list.append(_gaussian_crps(pt8.posterior_mean_phq9, sigma8, true_mu[8]))

        # Simulate counterfactual Static Week-4 review vs. Micro-Twin Week-2/3 trigger
        # Under Static Week-4: patient who dropped before Week 4 exits untreated; others step up to CBT if PHQ drop < 3 at Week 4
        if dropped_nat and rng.random() < 0.72:
            drop_static_count += 1
        else:
            phq4 = phq_obs_seq[4] if phq_obs_seq[4] is not None else true_mu[4]
            if (phq0 - float(phq4)) < 3.0:
                cbt_slots_static += 1
                rescued_cbt = (subtype == "non_responder" and rng.random() < 0.42) or (subtype == "dig_barrier" and rng.random() < 0.54)
                if rescued_cbt or recovered_nat:
                    rec_static_count += 1
            elif recovered_nat:
                rec_static_count += 1

        # Under Micro-Twin: act at Week 2 if fail_prob >= 0.62, else Week 3 if best_action != continue_current_arm
        act_taken = res_w2.recommended_action if res_w2.failure_probability >= 0.62 else res_w3.recommended_action
        trig_wk = 2 if (res_w2.failure_probability >= 0.62 and res_w2.recommended_action != "continue_current_arm") else (
            3 if res_w3.recommended_action != "continue_current_arm" else 4
        )
        if act_taken != "continue_current_arm":
            lead_days_list.append(float((4 - trig_wk) * 7))

        if act_taken == "augment_navigator_nudge":
            # Preventable digital disengagement rescued proactively without consuming full Step-3 CBT slot
            still_drops = dropped_nat and (rng.random() < 0.34)
            if still_drops:
                drop_micro_count += 1
            else:
                if subtype == "dig_barrier":
                    if rng.random() < 0.64:
                        rec_micro_count += 1
                elif recovered_nat or rng.random() < 0.32:
                    rec_micro_count += 1
        elif act_taken == "early_step_up_cbt":
            cbt_slots_micro += 1
            still_drops = dropped_nat and (rng.random() < 0.42)
            if still_drops:
                drop_micro_count += 1
            elif rng.random() < (0.55 if subtype != "fast_resp" else 0.72):
                rec_micro_count += 1
        else:
            if dropped_nat:
                drop_micro_count += 1
            elif recovered_nat:
                rec_micro_count += 1

    auc_w2 = _roc_auc_binary(y_nonrec_true, scores_wk2)
    auc_w3 = _roc_auc_binary(y_nonrec_true, scores_wk3)
    auc_static_w3 = _roc_auc_binary(y_nonrec_true, static_scores_wk3)
    brier_w3 = float(np.mean((scores_wk3 - y_nonrec_true) ** 2))
    static_brier_w3 = float(np.mean((static_scores_wk3 - y_nonrec_true) ** 2))

    return {
        "n_patients": n_patients,
        "week2_nonrecovery_roc_auc": round(auc_w2, 4),
        "week3_nonrecovery_roc_auc": round(auc_w3, 4),
        "static_week3_threshold_roc_auc": round(auc_static_w3, 4),
        "week3_brier_score": round(brier_w3, 4),
        "static_week3_brier_score": round(static_brier_w3, 4),
        "week8_phq9_crps": round(float(np.mean(crps_wk8_list)), 3),
        "mean_rescue_lead_time_days": round(float(np.mean(lead_days_list)) if lead_days_list else 7.0, 2),
        "static_week4_recovery_rate": round(rec_static_count / n_patients, 4),
        "micro_twin_recovery_rate": round(rec_micro_count / n_patients, 4),
        "static_week4_dropout_rate": round(drop_static_count / n_patients, 4),
        "micro_twin_dropout_rate": round(drop_micro_count / n_patients, 4),
        "preventable_dropout_reduction_pct": round(
            ((drop_static_count - drop_micro_count) / max(1, drop_static_count)) * 100.0, 2
        ),
        "static_cbt_step_up_slots": cbt_slots_static,
        "micro_twin_cbt_step_up_slots": cbt_slots_micro,
        "cbt_step_up_slots_saved_pct": round(
            ((cbt_slots_static - cbt_slots_micro) / max(1, cbt_slots_static)) * 100.0, 2
        ),
    }

"""Counterfactual Propensity-Weighted Mondrian & Live Adaptive Conformal Safety Shield (CF-W-MCI).

Combines three finite-sample conformal guarantees:
1. Group-conditional (Mondrian) stratification across 6 IMD x Acuity tiers (Romano et al., 2020).
2. Counterfactual Inverse-Propensity-Weighted conformal quantiles (Lei & Candes, JRSS-B 2021)
   reweighting calibration nonconformity scores by 1 / e_0(A_j | X_j) under observational confounding.
3. Live online Adaptive Conformal Inference (Gibbs & Candes, NeurIPS 2021) updating alpha_t(s)
   and rolling residual quantiles inside PrimalDualContextualRouter.observe_outcome.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from carepath_twin.domain.models import (
    DiagnosisGroup,
    EpisodeOutcomeRecord,
    PatientContext,
    TreatmentArm,
)
from carepath_twin.learning.causal_bayesian import CausalBayesianLearner

MONDRIAN_STRATA: List[str] = [
    "deprived_1_3__mild_moderate",
    "deprived_1_3__high_acuity",
    "middle_4_7__mild_moderate",
    "middle_4_7__high_acuity",
    "affluent_8_10__mild_moderate",
    "affluent_8_10__high_acuity",
]


def _patient_stratum(patient: PatientContext | EpisodeOutcomeRecord) -> str:
    if isinstance(patient, PatientContext):
        return patient.mondrian_stratum
    high_acuity = patient.phq9_baseline >= 16.0 or str(patient.diagnosis) in {
        DiagnosisGroup.PTSD.value,
        DiagnosisGroup.OCD.value,
    }
    return f"{patient.imd_tier}__{'high_acuity' if high_acuity else 'mild_moderate'}"


@dataclass
class ConformalInterval:
    arm: str
    stratum: str
    point_recovery_prob: float
    lower_recovery_bound: float
    upper_recovery_bound: float
    upper_nonresponse_risk: float
    qaly_interval: List[float]
    safe: bool
    mask_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConformalValidationSummary:
    target_coverage: float
    overall_qaly_coverage: float
    overall_recovery_coverage: float
    stratum_metrics: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MondrianConformalCalibrator:
    """Counterfactual Propensity-Weighted Mondrian + Live Adaptive Conformal Predictor."""

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        max_nonresponse_risk: float = 0.78,
        aci_step_gamma: float = 0.035,
        use_propensity_weighting: bool = True,
    ):
        self.alpha_target = float(np.clip(alpha, 0.02, 0.35))
        self.max_nonresponse_risk = float(np.clip(max_nonresponse_risk, 0.45, 0.95))
        self.aci_step_gamma = float(aci_step_gamma)
        self.use_propensity_weighting = bool(use_propensity_weighting)

        # Rolling calibration score windows per (stratum, arm), stratum pooled, and arm fallback: (qaly_res, rec_res, weight)
        self._stratum_windows: Dict[Tuple[str, str], Deque[Tuple[float, float, float]]] = {}
        self._stratum_pooled_windows: Dict[str, Deque[Tuple[float, float, float]]] = {
            s: deque(maxlen=250) for s in MONDRIAN_STRATA
        }
        self._arm_windows: Dict[str, Deque[Tuple[float, float, float]]] = {
            a.value: deque(maxlen=250) for a in TreatmentArm
        }

        self.qaly_quantiles: Dict[Tuple[str, str], float] = {}
        self.rec_quantiles: Dict[Tuple[str, str], float] = {}
        self.arm_fallback_qaly_q: Dict[str, float] = {a.value: 0.14 for a in TreatmentArm}
        self.arm_fallback_rec_q: Dict[str, float] = {a.value: 0.45 for a in TreatmentArm}
        self.stratum_alpha: Dict[str, float] = {s: self.alpha_target for s in MONDRIAN_STRATA}
        self.calibration_counts: Dict[Tuple[str, str], int] = {}
        self.online_aci_updates: int = 0

    @staticmethod
    def _weighted_conformal_quantile(
        residuals: np.ndarray,
        weights: np.ndarray,
        alpha: float,
    ) -> float:
        """Lei & Candes (JRSS-B 2021) finite-sample weighted conformal quantile."""
        n = len(residuals)
        if n == 0:
            return 0.45
        w = np.clip(weights, 0.35, 4.5)
        n_eff = float((np.sum(w) ** 2) / max(1e-9, np.sum(w ** 2)))
        alpha_eff = float(np.clip(alpha - 0.12 / math.sqrt(max(6.0, n_eff)), 0.015, 0.50))
        order = np.argsort(residuals, kind="mergesort")
        r_sorted = residuals[order]
        w_sorted = w[order]
        w_inf = float(np.max(w_sorted))
        denom = float(np.sum(w_sorted)) + w_inf
        cum_probs = np.cumsum(w_sorted) / max(1e-9, denom)
        target = 1.0 - alpha_eff
        idx = int(np.searchsorted(cum_probs, target, side="left"))
        if idx >= n:
            return float(r_sorted[-1])
        return float(r_sorted[idx])

    def _recompute_stratum_arm_quantiles(self, stratum: str, arm: str) -> None:
        key = (stratum, arm)
        alpha_s = self.stratum_alpha.get(stratum, self.alpha_target)
        win = self._stratum_windows.get(key)
        arm_win = self._arm_windows.get(arm)
        strat_win = self._stratum_pooled_windows.get(stratum)

        if arm_win and len(arm_win) >= 5:
            arr = np.asarray(arm_win, dtype=float)
            weights = arr[:, 2] if self.use_propensity_weighting else np.ones(len(arr), dtype=float)
            self.arm_fallback_qaly_q[arm] = self._weighted_conformal_quantile(arr[:, 0], weights, alpha_s)
            self.arm_fallback_rec_q[arm] = self._weighted_conformal_quantile(arr[:, 1], weights, alpha_s)

        arm_fb_q = self.arm_fallback_qaly_q.get(arm, 0.14)
        arm_fb_r = self.arm_fallback_rec_q.get(arm, 0.45)

        if strat_win and len(strat_win) >= 5:
            s_arr = np.asarray(strat_win, dtype=float)
            s_weights = s_arr[:, 2] if self.use_propensity_weighting else np.ones(len(s_arr), dtype=float)
            stratum_fb_q = self._weighted_conformal_quantile(s_arr[:, 0], s_weights, alpha_s)
            stratum_fb_r = self._weighted_conformal_quantile(s_arr[:, 1], s_weights, alpha_s)
        else:
            stratum_fb_q = arm_fb_q
            stratum_fb_r = arm_fb_r

        if win and len(win) >= 12:
            arr = np.asarray(win, dtype=float)
            weights = np.clip(arr[:, 2], 0.35, 4.5) if self.use_propensity_weighting else np.ones(len(arr), dtype=float)
            n_eff = float((np.sum(weights) ** 2) / max(1e-9, np.sum(weights ** 2)))
            q_q_s = self._weighted_conformal_quantile(arr[:, 0], weights, alpha_s)
            q_r_s = self._weighted_conformal_quantile(arr[:, 1], weights, alpha_s)
            if n_eff < 24.0:
                # Shrink small effective-sample stratum quantiles defensively toward arm & pooled-stratum quantiles
                self.qaly_quantiles[key] = max(q_q_s, 0.55 * q_q_s + 0.25 * arm_fb_q + 0.20 * stratum_fb_q)
                self.rec_quantiles[key] = max(q_r_s, 0.55 * q_r_s + 0.25 * arm_fb_r + 0.20 * stratum_fb_r)
            else:
                self.qaly_quantiles[key] = q_q_s
                self.rec_quantiles[key] = q_r_s
        else:
            self.qaly_quantiles[key] = max(arm_fb_q, stratum_fb_q)
            self.rec_quantiles[key] = max(arm_fb_r, stratum_fb_r)

    def calibrate(
        self,
        learner: CausalBayesianLearner,
        calibration_episodes: Sequence[EpisodeOutcomeRecord],
    ) -> Dict[str, Any]:
        """Calibrate CF-W-MCI quantiles strictly on a disjoint calibration fold."""
        self._stratum_windows = {
            (s, a.value): deque(maxlen=120) for s in MONDRIAN_STRATA for a in TreatmentArm
        }
        self._stratum_pooled_windows = {s: deque(maxlen=250) for s in MONDRIAN_STRATA}
        self._arm_windows = {a.value: deque(maxlen=250) for a in TreatmentArm}
        self.stratum_alpha = {s: self.alpha_target for s in MONDRIAN_STRATA}
        self.online_aci_updates = 0

        for ep in calibration_episodes:
            stratum = _patient_stratum(ep)
            arm = ep.assigned_arm
            pred_qaly = learner.predict(ep, arm, target="qaly").mean
            pred_rec = learner.predict(ep, arm, target="recovery").mean
            y_rec = 1.0 if ep.reliable_recovery else 0.0

            r_qaly = abs(float(ep.qaly_gained) - pred_qaly)
            r_rec = abs(y_rec - pred_rec)
            ipw_w = 1.0 / float(np.clip(ep.propensity_assigned, 0.06, 0.96))

            item = (r_qaly, r_rec, ipw_w)
            self._stratum_windows.setdefault((stratum, arm), deque(maxlen=120)).append(item)
            self._stratum_pooled_windows.setdefault(stratum, deque(maxlen=250)).append(item)
            self._arm_windows.setdefault(arm, deque(maxlen=250)).append(item)

        for stratum in MONDRIAN_STRATA:
            for arm in TreatmentArm:
                key = (stratum, arm.value)
                self.calibration_counts[key] = len(self._stratum_windows.get(key, ()))
                self._recompute_stratum_arm_quantiles(stratum, arm.value)

        return {
            "n_calibration": len(calibration_episodes),
            "target_coverage": 1.0 - self.alpha_target,
            "strata_calibrated": len(MONDRIAN_STRATA),
            "propensity_weighted": self.use_propensity_weighting,
        }

    def update_aci(self, stratum: str, covered: bool) -> float:
        """Adaptive Conformal Inference alpha_t update (Gibbs & Candes 2021)."""
        curr = self.stratum_alpha.get(stratum, self.alpha_target)
        err = 0.0 if covered else 1.0
        nxt = float(np.clip(curr + self.aci_step_gamma * (self.alpha_target - err), 0.02, 0.25))
        self.stratum_alpha[stratum] = nxt
        self.online_aci_updates += 1
        return nxt

    def observe_online_episode(
        self,
        episode: EpisodeOutcomeRecord,
        learner: CausalBayesianLearner,
    ) -> float:
        """Online ACI feedback: check empirical coverage, update alpha_t(s), refresh rolling quantile."""
        stratum = _patient_stratum(episode)
        arm = episode.assigned_arm
        key = (stratum, arm)

        pred_qaly = learner.predict(episode, arm, target="qaly").mean
        pred_rec = learner.predict(episode, arm, target="recovery").mean
        r_qaly = abs(float(episode.qaly_gained) - pred_qaly)
        r_rec = abs((1.0 if episode.reliable_recovery else 0.0) - pred_rec)

        q_qaly_curr = self.qaly_quantiles.get(key, self.arm_fallback_qaly_q.get(arm, 0.14))
        covered = bool(r_qaly <= q_qaly_curr)
        new_alpha = self.update_aci(stratum, covered)

        ipw_w = 1.0 / float(np.clip(episode.propensity_assigned, 0.06, 0.96))
        item = (r_qaly, r_rec, ipw_w)
        self._stratum_windows.setdefault(key, deque(maxlen=120)).append(item)
        self._stratum_pooled_windows.setdefault(stratum, deque(maxlen=250)).append(item)
        self._arm_windows.setdefault(arm, deque(maxlen=250)).append(item)
        self._recompute_stratum_arm_quantiles(stratum, arm)
        return new_alpha

    def evaluate_patient_arms(
        self,
        patient: PatientContext,
        learner: CausalBayesianLearner,
    ) -> Dict[str, ConformalInterval]:
        """Return CF-W-MCI prediction sets and hard clinical safety mask for all 4 arms."""
        stratum = _patient_stratum(patient)
        intervals: Dict[str, ConformalInterval] = {}

        for arm in TreatmentArm:
            key = (stratum, arm.value)
            rec_pred = learner.predict_mean(patient, arm, target="recovery")
            qaly_pred = learner.predict_mean(patient, arm, target="qaly")
            drop_pred = learner.predict_mean(patient, arm, target="dropout")

            q_rec = self.rec_quantiles.get(key, self.arm_fallback_rec_q[arm.value])
            q_qaly = self.qaly_quantiles.get(key, self.arm_fallback_qaly_q[arm.value])

            lo_rec = max(0.0, min(1.0, rec_pred - q_rec))
            hi_rec = max(0.0, min(1.0, rec_pred + q_rec))
            upper_risk = max(0.0, min(1.0, max(1.0 - lo_rec, drop_pred + 0.12)))

            safe = True
            reason: Optional[str] = None

            if arm == TreatmentArm.PDTX_GUIDED:
                if patient.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD}:
                    safe = False
                    reason = "Complex PTSD/OCD requires human therapeutic guidance (NICE HTG676)"
                elif patient.phq9_baseline >= 20.0:
                    safe = False
                    reason = "Severe PHQ-9 >= 20 requires human Step-2/Step-3 care (Karyotaki 2021)"
                elif patient.digital_literacy < 0.38:
                    safe = False
                    reason = "Low digital literacy (<0.38): redirect from unassisted PDTx to Navigator/F2F"
                elif upper_risk > self.max_nonresponse_risk and patient.imd_decile <= 3 and patient.phq9_baseline >= 14.0:
                    safe = False
                    reason = "Mondrian conformal upper non-response risk exceeds equity threshold"

            elif arm == TreatmentArm.PDTX_NAVIGATOR:
                if patient.diagnosis in {DiagnosisGroup.PTSD, DiagnosisGroup.OCD} and patient.phq9_baseline >= 18.0:
                    safe = False
                    reason = "Severe complex trauma requires direct Step-3 CBT"

            intervals[arm.value] = ConformalInterval(
                arm=arm.value,
                stratum=stratum,
                point_recovery_prob=round(rec_pred, 4),
                lower_recovery_bound=round(lo_rec, 4),
                upper_recovery_bound=round(hi_rec, 4),
                upper_nonresponse_risk=round(upper_risk, 4),
                qaly_interval=[round(qaly_pred - q_qaly, 4), round(qaly_pred + q_qaly, 4)],
                safe=safe,
                mask_reason=reason,
            )

        intervals[TreatmentArm.STEP3_CBT.value].safe = True
        intervals[TreatmentArm.STEP3_CBT.value].mask_reason = None
        return intervals

    def evaluate_coverage_on_test(
        self,
        learner: CausalBayesianLearner,
        test_episodes: Sequence[EpisodeOutcomeRecord],
    ) -> ConformalValidationSummary:
        """Verify empirical Mondrian coverage across all IMD x Acuity strata on held-out test fold."""
        strata_qaly: Dict[str, List[int]] = {s: [] for s in MONDRIAN_STRATA}
        strata_rec: Dict[str, List[int]] = {s: [] for s in MONDRIAN_STRATA}
        all_qaly: List[int] = []
        all_rec: List[int] = []

        for ep in test_episodes:
            stratum = _patient_stratum(ep)
            arm = ep.assigned_arm
            key = (stratum, arm)
            qaly_pred = learner.predict(ep, arm, target="qaly").mean
            rec_pred = learner.predict(ep, arm, target="recovery").mean
            q_qaly = self.qaly_quantiles.get(key, self.arm_fallback_qaly_q.get(arm, 0.14))
            q_rec = self.rec_quantiles.get(key, self.arm_fallback_rec_q.get(arm, 0.45))

            hit_qaly = 1 if abs(float(ep.qaly_gained) - qaly_pred) <= q_qaly else 0
            y_rec = 1.0 if ep.reliable_recovery else 0.0
            hit_rec = 1 if abs(y_rec - rec_pred) <= q_rec else 0

            strata_qaly.setdefault(stratum, []).append(hit_qaly)
            strata_rec.setdefault(stratum, []).append(hit_rec)
            all_qaly.append(hit_qaly)
            all_rec.append(hit_rec)

        stratum_metrics: List[Dict[str, Any]] = []
        for s in MONDRIAN_STRATA:
            qs = strata_qaly.get(s, [])
            rs = strata_rec.get(s, [])
            stratum_metrics.append(
                {
                    "stratum": s,
                    "n_test": len(qs),
                    "target_coverage": round(1.0 - self.alpha_target, 4),
                    "qaly_empirical_coverage": round(float(np.mean(qs)), 4) if qs else None,
                    "recovery_empirical_coverage": round(float(np.mean(rs)), 4) if rs else None,
                    "mean_qaly_halfwidth": round(
                        float(np.mean([self.qaly_quantiles.get((s, a.value), 0.14) for a in TreatmentArm])),
                        4,
                    ),
                }
            )

        return ConformalValidationSummary(
            target_coverage=round(1.0 - self.alpha_target, 4),
            overall_qaly_coverage=round(float(np.mean(all_qaly)) if all_qaly else 0.0, 4),
            overall_recovery_coverage=round(float(np.mean(all_rec)) if all_rec else 0.0, 4),
            stratum_metrics=stratum_metrics,
        )


def compare_weighted_vs_unweighted_conformal(
    *,
    learner: CausalBayesianLearner,
    calibration_episodes: Sequence[EpisodeOutcomeRecord],
    test_episodes: Sequence[EpisodeOutcomeRecord],
    alpha: float = 0.10,
) -> Dict[str, Any]:
    """Compare CF-W-MCI (propensity-weighted) vs Unweighted Split Mondrian on held-out episodes."""
    weighted_cal = MondrianConformalCalibrator(alpha=alpha, use_propensity_weighting=True)
    weighted_cal.calibrate(learner, calibration_episodes)
    weighted_eval = weighted_cal.evaluate_coverage_on_test(learner, test_episodes)

    unweighted_cal = MondrianConformalCalibrator(alpha=alpha, use_propensity_weighting=False)
    unweighted_cal.calibrate(learner, calibration_episodes)
    unweighted_eval = unweighted_cal.evaluate_coverage_on_test(learner, test_episodes)

    w_hw = float(np.mean([r["mean_qaly_halfwidth"] for r in weighted_eval.stratum_metrics]))
    u_hw = float(np.mean([r["mean_qaly_halfwidth"] for r in unweighted_eval.stratum_metrics]))
    return {
        "target_coverage": weighted_eval.target_coverage,
        "weighted_qaly_coverage": weighted_eval.overall_qaly_coverage,
        "unweighted_qaly_coverage": unweighted_eval.overall_qaly_coverage,
        "weighted_recovery_coverage": weighted_eval.overall_recovery_coverage,
        "unweighted_recovery_coverage": unweighted_eval.overall_recovery_coverage,
        "weighted_mean_qaly_halfwidth": round(w_hw, 4),
        "unweighted_mean_qaly_halfwidth": round(u_hw, 4),
    }

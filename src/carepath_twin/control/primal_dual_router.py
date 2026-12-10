"""Primal-Dual Lyapunov + Equity Contextual Router (CE-C3R).

Online contextual routing controller that solves Congestion-Induced Digital Inequality:
    a_i* = argmax_{a in A_safe(X_i)} {
        lambda_WTP * QALY_tilde(X_i, a) - E[Cost(X_i, a)] - c_w * W_hat(Q_t, a)
        + mu_{g(X_i)}(t) * R_hat(X_i, a)
        - nu_PWP(t) * r_PWP(X_i, a) - nu_CBT(t) * r_CBT(X_i, a)
    }
where r_CBT(X_i, a) explicitly prices endogenous Week-4 Step-Up spillover load onto
high-intensity CBT clinicians, while mu_g(t) prevents disadvantaged IMD 1-3 patients
from being dumped into unassisted PDTx_Guided under congestion.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from carepath_twin.control.conformal import MondrianConformalCalibrator
from carepath_twin.domain.economics import (
    NICE_WTP_PER_QALY_GBP,
    PDTX_GUIDED_REVIEW_GBP,
    PDTX_LICENSE_GBP,
    PDTX_NAV_ONBOARD_GBP,
    PDTX_NAV_REVIEW_GBP,
    STEP2_PWP_SESSION_GBP,
    STEP3_CBT_SESSION_GBP,
    TRIAGE_ASSESSMENT_GBP,
)
from carepath_twin.domain.models import (
    EpisodeOutcomeRecord,
    ExogenousPolicyConfig,
    PatientContext,
    RoutingMode,
    TreatmentArm,
)
from carepath_twin.learning.causal_bayesian import CausalBayesianLearner
from carepath_twin.learning.drift_bocpd import BayesianChangepointDetector
from carepath_twin.simulation.patient_trajectory import compute_pretreatment_renege_probability
from carepath_twin.simulation.network import (
    QueueStateSnapshot,
    RoutingDecision,
    SteppedCareTwinSimulator,
)


class PrimalDualContextualRouter:
    """CE-C3R: Safe, Queue-Stable, and Deprivation-Equitable Contextual Bandit Router."""

    def __init__(
        self,
        *,
        config: ExogenousPolicyConfig,
        learner: CausalBayesianLearner,
        conformal: MondrianConformalCalibrator,
        bocpd: Optional[BayesianChangepointDetector] = None,
        use_equity_dual: bool = True,
        use_queue_dual: bool = True,
        use_conformal_shield: bool = True,
        use_dr_online_updates: bool = True,
        use_bocpd_tempering: bool = True,
        wait_cost_per_day_gbp: float = 18.0,
    ):
        self.config = config
        self.learner = learner
        self.conformal = conformal
        self.bocpd = bocpd or BayesianChangepointDetector(expected_run_length=35.0, mu0=0.28)
        self.use_equity_dual = use_equity_dual
        self.use_queue_dual = use_queue_dual
        self.use_conformal_shield = use_conformal_shield
        self.use_dr_online_updates = use_dr_online_updates
        self.use_bocpd_tempering = use_bocpd_tempering
        self.wait_cost_per_day_gbp = float(wait_cost_per_day_gbp)

        # Dual multipliers (shadow prices in GBP-equivalent units)
        self.nu_pwp: float = 0.0
        self.nu_cbt: float = 140.0
        self.nu_nav: float = 0.0
        self.mu_deprived: float = 2400.0 if use_equity_dual else 0.0
        self.mu_middle: float = 750.0 if use_equity_dual else 0.0

        # Exponentially weighted rolling recovery rates for equity constraint tracking
        self._ema_recovery_by_tier: Dict[str, float] = {
            "deprived_1_3": 0.30,
            "middle_4_7": 0.35,
            "affluent_8_10": 0.40,
        }
        self._pdtx_batch_outcomes: List[float] = []
        self.decision_count: int = 0
        self.freeze_online_updates: bool = False

    @staticmethod
    def _expected_direct_cost(arm: TreatmentArm, p_stepup: float, p_dropout: float) -> float:
        completion_frac = max(0.35, 1.0 - 0.65 * p_dropout)
        if arm == TreatmentArm.PDTX_GUIDED:
            base = TRIAGE_ASSESSMENT_GBP + PDTX_LICENSE_GBP + (6.0 * completion_frac * PDTX_GUIDED_REVIEW_GBP)
            stepup_cost = p_stepup * (5.8 * STEP3_CBT_SESSION_GBP)
            return base + stepup_cost
        if arm == TreatmentArm.PDTX_NAVIGATOR:
            base = TRIAGE_ASSESSMENT_GBP + PDTX_LICENSE_GBP + PDTX_NAV_ONBOARD_GBP + (6.0 * completion_frac * PDTX_NAV_REVIEW_GBP)
            stepup_cost = p_stepup * (5.8 * STEP3_CBT_SESSION_GBP)
            return base + stepup_cost
        if arm == TreatmentArm.STEP2_PWP:
            base = TRIAGE_ASSESSMENT_GBP + (6.0 * completion_frac * STEP2_PWP_SESSION_GBP)
            stepup_cost = p_stepup * (5.8 * STEP3_CBT_SESSION_GBP)
            return base + stepup_cost
        return TRIAGE_ASSESSMENT_GBP + (8.8 * completion_frac * STEP3_CBT_SESSION_GBP)

    @staticmethod
    def _tier_resource_loads(arm: TreatmentArm, p_stepup: float) -> Dict[str, float]:
        """Expected caseload consumption across PWP, CBT (including endogenous Step-Up!), and Navigator."""
        if arm == TreatmentArm.STEP3_CBT:
            return {"pwp": 0.0, "cbt": 1.00, "nav": 0.0}
        if arm == TreatmentArm.PDTX_NAVIGATOR:
            return {"pwp": 0.15, "cbt": p_stepup * 0.62, "nav": 1.00}
        if arm == TreatmentArm.PDTX_GUIDED:
            return {"pwp": 0.40, "cbt": p_stepup * 0.62, "nav": 0.0}
        return {"pwp": 1.00, "cbt": p_stepup * 0.62, "nav": 0.0}

    def dual_state_dict(self) -> Dict[str, float]:
        """Exposed to simulator daily series for Shadow Price trajectory plotting."""
        return {
            "nu_pwp": round(self.nu_pwp, 2),
            "nu_cbt": round(self.nu_cbt, 2),
            "nu_nav": round(self.nu_nav, 2),
            "mu_deprived": round(self.mu_deprived, 2),
            "mu_middle": round(self.mu_middle, 2),
        }

    def select_arm(
        self,
        patient: PatientContext,
        queue_state: QueueStateSnapshot,
        rng: np.random.Generator,
        *,
        deterministic_eval: bool = False,
    ) -> RoutingDecision:
        """Select optimal arm via CE-C3R primal-dual index over safe conformal actions."""
        if not deterministic_eval:
            self.decision_count += 1

        # 1. Halfin-Whitt effective queue utilization & stateless/online dual shadow prices
        rho_pwp_hw = min(0.92, float(self.config.target_utilization) + 0.05)
        rho_cbt_hw = min(0.92, float(self.config.target_utilization) + 0.06)
        rho_nav_hw = 0.88
        pwp_eff_util = (queue_state.pwp_caseload_used + 0.55 * queue_state.pwp_queue_len) / max(1.0, queue_state.pwp_caseload_cap)
        cbt_eff_util = (queue_state.cbt_caseload_used + 0.65 * queue_state.cbt_queue_len) / max(1.0, queue_state.cbt_caseload_cap)
        nav_eff_util = (queue_state.navigator_caseload_used + 0.55 * queue_state.navigator_queue_len) / max(1.0, queue_state.navigator_caseload_cap)

        if deterministic_eval:
            if self.use_queue_dual:
                target_u = float(self.config.target_utilization)
                eff_nu_pwp = float(np.clip(self.nu_pwp + max(0.0, pwp_eff_util - target_u) * 2000.0, 0.0, 3200.0))
                eff_nu_cbt = float(np.clip(self.nu_cbt + max(0.0, cbt_eff_util - target_u) * 4500.0, 0.0, 5200.0))
                eff_nu_nav = float(np.clip(self.nu_nav + max(0.0, nav_eff_util - target_u) * 1800.0, 0.0, 3200.0))
            else:
                eff_nu_pwp = 0.0
                eff_nu_cbt = 0.0
                eff_nu_nav = 0.0
        else:
            if self.use_queue_dual:
                step_nu = float(self.config.dual_step_queue)
                # Damped leaky integrator + proportional surge feedback prevents flat saturation brick walls
                self.nu_pwp = float(np.clip(0.996 * self.nu_pwp + step_nu * (pwp_eff_util - rho_pwp_hw), 0.0, 3200.0))
                self.nu_cbt = float(np.clip(0.996 * self.nu_cbt + 1.50 * step_nu * (cbt_eff_util - rho_cbt_hw), 0.0, 5200.0))
                self.nu_nav = float(np.clip(0.996 * self.nu_nav + 1.25 * step_nu * (nav_eff_util - rho_nav_hw), 0.0, 3200.0))
                eff_nu_pwp = float(np.clip(self.nu_pwp + max(0.0, pwp_eff_util - 0.92) * 850.0, 0.0, 5200.0))
                eff_nu_cbt = float(np.clip(self.nu_cbt + max(0.0, cbt_eff_util - 0.92) * 1650.0, 0.0, 6000.0))
                eff_nu_nav = float(np.clip(self.nu_nav + max(0.0, nav_eff_util - 0.90) * 750.0, 0.0, 3600.0))
            else:
                eff_nu_pwp, eff_nu_cbt, eff_nu_nav = 0.0, 0.0, 0.0

        # 2. Evaluate Mondrian conformal safety shield
        conformal_map = self.conformal.evaluate_patient_arms(patient, self.learner)
        if self.use_conformal_shield:
            safe_arms = [a for a in TreatmentArm if conformal_map[a.value].safe]
            if not safe_arms:
                safe_arms = [TreatmentArm.STEP3_CBT]
        else:
            safe_arms = list(TreatmentArm)

        # 3. Draw Contextual Thompson Sample (or deterministic posterior mean for inspection)
        if deterministic_eval:
            sampled_outcomes = {
                arm.value: {
                    "recovery": self.learner.predict(patient, arm, "recovery").mean,
                    "dropout": self.learner.predict(patient, arm, "dropout").mean,
                    "step_up": self.learner.predict(patient, arm, "step_up").mean,
                    "qaly": self.learner.predict(patient, arm, "qaly").mean,
                }
                for arm in TreatmentArm
            }
        else:
            sampled_outcomes = self.learner.thompson_sample_arm_outcomes(patient, rng=rng)

        # 4. Compute Primal-Dual index for every arm
        if patient.imd_tier == "deprived_1_3":
            mu_equity = self.mu_deprived if self.use_equity_dual else 0.0
        elif patient.imd_tier == "middle_4_7":
            mu_equity = self.mu_middle if self.use_equity_dual else 0.0
        else:
            mu_equity = 0.0

        arm_details: List[Dict[str, Any]] = []
        scores_by_safe: Dict[str, float] = {}
        all_scores_for_softmax: Dict[str, float] = {}

        for arm in TreatmentArm:
            o = sampled_outcomes[arm.value]
            det_rec = self.learner.predict_mean(patient, arm, "recovery")
            det_drop = self.learner.predict_mean(patient, arm, "dropout")
            det_step = self.learner.predict_mean(patient, arm, "step_up")
            wait_hat = queue_state.estimated_wait_days(arm)
            p_renege_hat = compute_pretreatment_renege_probability(patient, wait_hat)
            eff_rec_per_referral = (1.0 - p_renege_hat) * det_rec

            # Wait-time reneging & deterioration attenuate realized QALY under congestion
            wait_qaly_drag = 0.00038 * wait_hat
            net_qaly = (1.0 - 0.65 * p_renege_hat) * o["qaly"] - wait_qaly_drag
            clinical_nmb = NICE_WTP_PER_QALY_GBP * net_qaly - self._expected_direct_cost(arm, o["step_up"], o["dropout"])
            wait_penalty = self.wait_cost_per_day_gbp * wait_hat

            loads = self._tier_resource_loads(arm, det_step)
            shadow_penalty = (
                eff_nu_pwp * loads["pwp"]
                + eff_nu_cbt * loads["cbt"]
                + eff_nu_nav * loads["nav"]
            )
            if patient.imd_tier == "deprived_1_3" and self.use_equity_dual:
                shadow_penalty *= 0.72
            equity_boost = mu_equity * eff_rec_per_referral * (1.0 - 0.30 * det_drop)

            total_index = clinical_nmb - wait_penalty + equity_boost - shadow_penalty
            all_scores_for_softmax[arm.value] = total_index
            is_safe = arm in safe_arms
            if is_safe:
                scores_by_safe[arm.value] = total_index

            conf = conformal_map[arm.value]
            arm_details.append(
                {
                    "arm": arm.value,
                    "safe": is_safe,
                    "mask_reason": conf.mask_reason,
                    "pred_recovery": round(eff_rec_per_referral, 4),
                    "conformal_recovery_ci": [conf.lower_recovery_bound, conf.upper_recovery_bound],
                    "pred_dropout": round(self.learner.predict(patient, arm, "dropout").mean, 4),
                    "pred_step_up": round(det_step, 4),
                    "pred_qaly": round(self.learner.predict(patient, arm, "qaly").mean, 4),
                    "estimated_wait_days": round(wait_hat, 1),
                    "clinical_nmb_gbp": round(clinical_nmb, 2),
                    "wait_penalty_gbp": round(wait_penalty, 2),
                    "expected_cbt_load_units": round(loads["cbt"], 3),
                    "shadow_price_penalty_gbp": round(shadow_penalty, 2),
                    "equity_dual_boost_gbp": round(equity_boost, 2),
                    "total_ce_c3r_index": round(total_index, 2),
                }
            )

        best_arm_val = max(scores_by_safe, key=lambda k: scores_by_safe[k])
        chosen_arm = TreatmentArm(best_arm_val)

        # Smooth softmax propensity logging (keeps propensities bounded away from 0/1 for DR-OPE)
        temp = 650.0
        safe_keys = [a.value for a in safe_arms]
        logits = np.array([scores_by_safe[k] / temp for k in safe_keys], dtype=float)
        logits -= np.max(logits)
        exp_l = np.exp(logits)
        probs_safe = exp_l / np.sum(exp_l)

        propensities: Dict[str, float] = {a.value: 0.04 for a in TreatmentArm}
        rem = 1.0 - 0.04 * (len(TreatmentArm) - len(safe_keys))
        for k, p in zip(safe_keys, probs_safe):
            propensities[k] = float(max(0.05, min(0.92, p * rem)))
        total_p = sum(propensities.values())
        propensities = {k: round(v / total_p, 5) for k, v in propensities.items()}

        return RoutingDecision(
            arm=chosen_arm,
            propensity_chosen=propensities[chosen_arm.value],
            propensities=propensities,
            explanation={
                "patient_stratum": patient.mondrian_stratum,
                "dual_prices": self.dual_state_dict(),
                "arms": arm_details,
                "chosen_arm": chosen_arm.value,
            },
        )

    def observe_outcome(self, episode: EpisodeOutcomeRecord) -> None:
        """Closed-loop Bayesian + Live ACI Conformal + Equity Dual + BOCPD feedback."""
        if getattr(self, "freeze_online_updates", False):
            return
        # 1. Update Live Adaptive Conformal Inference quantiles before Bayesian residual shifts
        if self.use_conformal_shield and hasattr(self.conformal, "observe_online_episode"):
            self.conformal.observe_online_episode(episode, self.learner)

        # 2. Update Causal Bayesian posteriors
        self.learner.update_online(episode, use_dr=self.use_dr_online_updates)

        # 2. Update rolling recovery tracker & Equity shadow multipliers mu_g(t)
        rec_val = 1.0 if episode.reliable_recovery else 0.0
        tier = episode.imd_tier
        prev_ema = self._ema_recovery_by_tier.get(tier, 0.34)
        self._ema_recovery_by_tier[tier] = 0.965 * prev_ema + 0.035 * rec_val

        if self.use_equity_dual:
            aff_ref = self._ema_recovery_by_tier["affluent_8_10"]
            slack = float(self.config.equity_slack_delta)
            eta_mu = float(self.config.dual_step_equity)
            dep_gap = (1.0 - slack) * aff_ref - self._ema_recovery_by_tier["deprived_1_3"]
            mid_gap = (1.0 - 1.4 * slack) * aff_ref - self._ema_recovery_by_tier["middle_4_7"]
            self.mu_deprived = float(np.clip(0.997 * self.mu_deprived + 0.85 * eta_mu * dep_gap, 0.0, 8800.0))
            self.mu_middle = float(np.clip(0.997 * self.mu_middle + 0.55 * eta_mu * mid_gap, 0.0, 4200.0))

        # 3. Feed digital dropout batch stream to BOCPD -> power-prior covariance tempering on shift
        if self.use_bocpd_tempering and episode.assigned_arm == TreatmentArm.PDTX_GUIDED.value and not episode.reneged_before_tx:
            self._pdtx_batch_outcomes.append(1.0 if episode.dropped_out else 0.0)
            if len(self._pdtx_batch_outcomes) >= 12:
                batch_rate = float(np.mean(self._pdtx_batch_outcomes))
                self._pdtx_batch_outcomes.clear()
                bocpd_step = self.bocpd.update(batch_rate)
                if bocpd_step.alert:
                    self.learner.temper_covariance(bocpd_step.tempering_gamma)


def build_ce_c3t_router(
    config: ExogenousPolicyConfig,
    *,
    historical_episodes: Optional[List[EpisodeOutcomeRecord]] = None,
) -> PrimalDualContextualRouter:
    """Construct, cross-fit, and conformal-calibrate a CE-C3R / ablation router cleanly."""
    if historical_episodes is None:
        # Generate disjoint observational warm-start history with clinician overrides (NO test leakage!)
        hist_cfg = ExogenousPolicyConfig(
            routing_mode=RoutingMode.STATIC_PDTX_40,
            annual_referrals=1400,
            simulation_days=240,
            pwp_fte=config.pwp_fte,
            cbt_fte=config.cbt_fte,
            navigator_fte=config.navigator_fte,
            enable_clinician_overrides=True,
            seed=config.seed + 7919,
            icb_org_code=config.icb_org_code,
        )
        _, historical_episodes = SteppedCareTwinSimulator(hist_cfg).run()

    # Strict disjoint split: first 65% fits CausalBayesianLearner, remaining 35% calibrates Mondrian Conformal!
    split_idx = max(20, int(0.65 * len(historical_episodes)))
    train_eps = historical_episodes[:split_idx]
    cal_eps = historical_episodes[split_idx:]

    mode = config.routing_mode
    use_dr = mode != RoutingMode.CE_C3T_UNCORRECTED
    use_bocpd = mode != RoutingMode.CE_C3T_UNCORRECTED
    use_equity = mode != RoutingMode.LYAPUNOV_QUEUE_ONLY
    use_conformal = mode != RoutingMode.LYAPUNOV_QUEUE_ONLY

    learner = CausalBayesianLearner(seed=config.seed + 101)
    if use_dr:
        learner.fit_crossfitted_doubly_robust(train_eps)
    else:
        for ep in train_eps:
            learner.update_online(ep, use_dr=False)

    conformal = MondrianConformalCalibrator(
        alpha=config.conformal_alpha,
        max_nonresponse_risk=config.conformal_max_nonresponse_risk,
    )
    conformal.calibrate(learner, cal_eps)

    return PrimalDualContextualRouter(
        config=config,
        learner=learner,
        conformal=conformal,
        use_equity_dual=use_equity,
        use_queue_dual=True,
        use_conformal_shield=use_conformal,
        use_dr_online_updates=use_dr,
        use_bocpd_tempering=use_bocpd,
    )

"""v3 Doubly-Robust Causal Learning, BOCPD Drift Detection & Mondrian Conformal Lab endpoints."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter
import numpy as np
from pydantic import BaseModel, Field

from carepath_twin.control.conformal import (
    MondrianConformalCalibrator,
    compare_weighted_vs_unweighted_conformal,
)
from carepath_twin.domain.models import (
    DiagnosisGroup,
    ExogenousPolicyConfig,
    PatientContext,
    RoutingMode,
    TreatmentArm,
)
from carepath_twin.learning import (
    BayesianChangepointDetector,
    CausalBayesianLearner,
    NaiveOutcomeModel,
    evaluate_gamma_sensitivity,
)
from carepath_twin.simulation.network import SteppedCareTwinSimulator
from carepath_twin.simulation.patient_trajectory import simulate_treatment_trajectory

router = APIRouter(tags=["v3 Causal Learning & Safety"])


class CausalLabRequest(BaseModel):
    n_referrals_obs: int = Field(1600, ge=400, le=3500)
    conformal_alpha: float = Field(0.10, ge=0.03, le=0.25)
    drift_jump_magnitude: float = Field(0.22, ge=0.0, le=0.40)
    seed: int = Field(42, ge=1, le=99999)


@router.post("/learning/evaluate")
async def evaluate_causal_bocpd_conformal(request: CausalLabRequest) -> Dict[str, Any]:
    """Run strict chronological Train/Cal/Test experiment proving:
    1. Doubly-Robust CATE debiasing under clinician overrides vs Naive estimator.
    2. BOCPD online changepoint detection under digital attrition drift.
    3. Mondrian Conformal group-conditional coverage across all 6 IMD x Acuity strata.
    """
    # 1. Generate confounded observational episodes with clinician overrides enabled
    obs_cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.STATIC_PDTX_40,
        annual_referrals=request.n_referrals_obs,
        simulation_days=365,
        enable_clinician_overrides=True,
        seed=request.seed,
    )
    _, obs_episodes = SteppedCareTwinSimulator(obs_cfg).run()

    # Chronological 50% Train / 25% Cal / 25% Test split (zero data leakage)
    n = len(obs_episodes)
    n_tr = max(60, int(0.50 * n))
    n_cal = max(40, int(0.25 * n))
    train_eps = obs_episodes[:n_tr]
    cal_eps = obs_episodes[n_tr : n_tr + n_cal]
    test_eps = obs_episodes[n_tr + n_cal :]

    # Fit Naive unadjusted vs Cross-Fitted Doubly-Robust learner
    naive = NaiveOutcomeModel()
    naive.fit(train_eps)

    dr_learner = CausalBayesianLearner(seed=request.seed + 7)
    dr_learner.fit_crossfitted_doubly_robust(train_eps)

    # Generate randomized counterfactual ground-truth probes across test contexts to compute exact CATE RMSE
    probe_rng = np.random.default_rng(request.seed + 999)
    naive_sq_errs: List[float] = []
    dr_sq_errs: List[float] = []
    arm_comparison: List[Dict[str, Any]] = []

    probe_subset = test_eps[: min(160, len(test_eps))]
    for arm in TreatmentArm:
        true_recs: List[float] = []
        naive_preds: List[float] = []
        dr_preds: List[float] = []
        for ep in probe_subset:
            pt = PatientContext(
                patient_id=ep.patient_id,
                arrival_day=ep.arrival_day,
                phq9_baseline=ep.phq9_baseline,
                gad7_baseline=ep.gad7_baseline,
                imd_decile=ep.imd_decile,
                age=ep.age,
                diagnosis=DiagnosisGroup(ep.diagnosis),
                has_ltc=ep.has_ltc,
                digital_literacy=ep.digital_literacy,
            )
            # Average 6 Monte-Carlo draws for true patient-level counterfactual recovery expectation
            mc_recs = []
            for _ in range(6):
                sim_ep = simulate_treatment_trajectory(
                    patient=pt,
                    recommended_arm=arm,
                    assigned_arm=arm,
                    clinician_overridden=False,
                    propensity_assigned=0.25,
                    propensities_all={a.value: 0.25 for a in TreatmentArm},
                    wait_assessment_to_tx_days=8.0,
                    hidden_wait_s1_to_s2_days=4.0,
                    latent_instability=0.0,
                    config=obs_cfg,
                    rng=probe_rng,
                )
                mc_recs.append(1.0 if sim_ep.reliable_recovery else 0.0)
            y_true = float(np.mean(mc_recs))
            p_naive = naive.predict(arm.value, "recovery")
            p_dr = dr_learner.predict(pt, arm, "recovery").mean

            true_recs.append(y_true)
            naive_preds.append(p_naive)
            dr_preds.append(p_dr)
            naive_sq_errs.append((p_naive - y_true) ** 2)
            dr_sq_errs.append((p_dr - y_true) ** 2)

        arm_comparison.append(
            {
                "arm": arm.value,
                "true_mean_recovery": round(float(np.mean(true_recs)), 4),
                "naive_mean_pred": round(float(np.mean(naive_preds)), 4),
                "dr_mean_pred": round(float(np.mean(dr_preds)), 4),
                "naive_rmse": round(float(np.sqrt(np.mean((np.array(naive_preds) - np.array(true_recs)) ** 2))), 4),
                "dr_rmse": round(float(np.sqrt(np.mean((np.array(dr_preds) - np.array(true_recs)) ** 2))), 4),
            }
        )

    naive_rmse = float(np.sqrt(np.mean(naive_sq_errs)))
    dr_rmse = float(np.sqrt(np.mean(dr_sq_errs)))
    reduction_pct = ((naive_rmse - dr_rmse) / max(1e-6, naive_rmse)) * 100.0

    # 2. Counterfactual Propensity-Weighted Mondrian Conformal (CF-W-MCI) vs Unweighted comparison
    conformal = MondrianConformalCalibrator(alpha=request.conformal_alpha, use_propensity_weighting=True)
    conformal.calibrate(dr_learner, cal_eps)
    conformal_eval = conformal.evaluate_coverage_on_test(dr_learner, test_eps)
    cf_conformal_cmp = compare_weighted_vs_unweighted_conformal(
        learner=dr_learner,
        calibration_episodes=cal_eps,
        test_episodes=test_eps,
        alpha=request.conformal_alpha,
    )

    # 3. Sharp Tan/Dorn-Guo Unobserved Confounding Gamma Sensitivity over clinical Step-3 preference shift
    y_test = [ep.net_monetary_benefit_gbp for ep in test_eps]
    mu_a_test = []
    dm_test = []
    pi_a_test = []
    e0_test = []
    for ep in test_eps:
        mu_map = {}
        for arm in TreatmentArm:
            q_hat = dr_learner.predict(ep, arm, "qaly").mean
            step_hat = dr_learner.predict(ep, arm, "step_up").mean
            cost_est = 68.0 + (
                float(step_hat) * 5.8 * 158.0
                if arm != TreatmentArm.STEP3_CBT
                else 8.8 * 158.0
            )
            mu_map[arm.value] = 20000.0 * q_hat - cost_est
        best_arm = max(mu_map, key=lambda k: mu_map[k])
        pi_vec = {a.value: (0.76 if a.value == best_arm else 0.08) for a in TreatmentArm}
        mu_a_test.append(mu_map[ep.assigned_arm])
        dm_test.append(sum(pi_vec[a] * mu_map[a] for a in pi_vec))
        pi_a_test.append(pi_vec[ep.assigned_arm])
        e0_test.append(float(np.clip(ep.propensity_assigned, 0.06, 0.96)))

    gamma_report = evaluate_gamma_sensitivity(
        y_obs=y_test,
        mu_hat_assigned=mu_a_test,
        dm_cand=dm_test,
        pi_cand_on_assigned=pi_a_test,
        e0_assigned=e0_test,
    )

    # 4. BOCPD Drift Detection stream (22 pre-drift weeks at ~0.28 dropout + 22 post-drift weeks)
    bocpd_rng = np.random.default_rng(request.seed + 202)
    pre_stream = np.clip(bocpd_rng.normal(0.28, 0.035, 22), 0.05, 0.90)
    post_stream = np.clip(bocpd_rng.normal(0.28 + request.drift_jump_magnitude, 0.040, 22), 0.05, 0.95)
    stream = list(np.concatenate([pre_stream, post_stream]))
    bocpd_res = BayesianChangepointDetector(expected_run_length=35.0, mu0=0.28).run_stream(stream)

    return {
        "split_counts": {
            "train": len(train_eps),
            "calibration": len(cal_eps),
            "test": len(test_eps),
            "override_rate_train": round(
                sum(1 for e in train_eps if e.clinician_overridden) / max(1, len(train_eps)), 4
            ),
        },
        "causal_debiasing": {
            "naive_rmse": round(naive_rmse, 4),
            "doubly_robust_rmse": round(dr_rmse, 4),
            "rmse_reduction_pct": round(reduction_pct, 2),
            "arm_comparison": arm_comparison,
        },
        "mondrian_conformal": conformal_eval.to_dict(),
        "counterfactual_conformal_comparison": cf_conformal_cmp,
        "gamma_sensitivity": gamma_report.to_dict(),
        "bocpd_drift": {
            "true_changepoint_step": 23,
            **bocpd_res.to_dict(),
        },
    }

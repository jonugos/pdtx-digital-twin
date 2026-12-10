# Data Source: NHS England Talking Therapies Annual Report (84,102 rows, 42 ICBs), NHS England MHSDS Timeseries (829,055 rows), NHS WLMDS Waiting List Minimum Data Set (5,700 rows), Delgadillo et al. (JAMA Psychiatry 2022, N=951), Karyotaki et al. (JAMA Psychiatry 2021, N=9,751), Forsell et al. (AJP 2019, N=251), Richards et al. (npj Digital Medicine 2020, N=361), Finegan et al. (Depression & Anxiety 2018), Perret & Torous (Lancet Digital Health 2023), Furukawa et al. (BMJ Mental Health 2021, N=2,457), PSSRU Unit Costs + NICE HTE8/HTE9.
# Parameter Range:
#   - annual_referrals: [1800, 2340] (baseline vs +30% winter surge; QHL Birmingham & Solihull deprived ICB holdout)
#   - pwp_fte: 6.5 (max active caseload 42/FTE), cbt_fte: 7.5 (max active caseload 24/FTE), navigator_fte: 2.0 (48/FTE)
#   - pdtx_drift_day: 130, pdtx_drift_dropout_bump: 0.25 (mid-year digital attrition shift)
#   - replications: 10 Common-Random-Numbers paired seeds starting at base_seed=2026
#   - nice_wtp_per_qaly_gbp: 20000.0 (NICE Health Technology Evaluation Manual)

"""Reproducible 7-Policy x 4-Regime CE-C3T Publication Benchmark & Ablation Runner."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from carepath_twin.assimilation import TwinParticleFilter
from carepath_twin.calibration import get_icb_profile, get_national_imd_benchmarks
from carepath_twin.control import (
    MondrianConformalCalibrator,
    build_ce_c3t_router,
    compare_weighted_vs_unweighted_conformal,
)
from carepath_twin.domain import DiagnosisGroup, ExogenousPolicyConfig, PatientContext, RoutingMode, TreatmentArm
from carepath_twin.governance import ShadowTwinGovernanceGate
from carepath_twin.learning import (
    BayesianChangepointDetector,
    CausalBayesianLearner,
    NaiveOutcomeModel,
    evaluate_gamma_sensitivity,
)
from carepath_twin.simulation import SteppedCareTwinSimulator
from carepath_twin.simulation.patient_trajectory import simulate_treatment_trajectory


def _mean_ci95(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    if len(arr) <= 1:
        return {"mean": round(mean, 4), "ci95_low": round(mean, 4), "ci95_high": round(mean, 4)}
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    margin = 1.96 * se
    return {
        "mean": round(mean, 4),
        "ci95_low": round(mean - margin, 4),
        "ci95_high": round(mean + margin, 4),
    }


def _run_causal_conformal_bocpd_eval(seed: int = 2026) -> Dict[str, Any]:
    obs_cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.STATIC_PDTX_40,
        annual_referrals=1800,
        simulation_days=365,
        enable_clinician_overrides=True,
        seed=seed,
    )
    _, obs_episodes = SteppedCareTwinSimulator(obs_cfg).run()
    n = len(obs_episodes)
    n_tr = int(0.55 * n)
    n_cal = int(0.25 * n)
    train_eps, cal_eps, test_eps = obs_episodes[:n_tr], obs_episodes[n_tr : n_tr + n_cal], obs_episodes[n_tr + n_cal :]

    naive = NaiveOutcomeModel()
    naive.fit(train_eps)
    dr = CausalBayesianLearner(seed=seed + 7)
    dr.fit_crossfitted_doubly_robust(train_eps)

    probe_rng = np.random.default_rng(seed + 999)
    naive_sq, dr_sq = [], []
    for ep in test_eps[:160]:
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
        for arm in TreatmentArm:
            mc = [
                1.0 if simulate_treatment_trajectory(
                    patient=pt,
                    recommended_arm=arm,
                    assigned_arm=arm,
                    clinician_overridden=False,
                    propensity_assigned=0.25,
                    propensities_all={a.value: 0.25 for a in TreatmentArm},
                    wait_assessment_to_tx_days=8.0,
                    hidden_wait_s1_to_s2_days=3.0,
                    latent_instability=0.0,
                    config=obs_cfg,
                    rng=probe_rng,
                ).reliable_recovery else 0.0
                for _ in range(6)
            ]
            y_true = float(np.mean(mc))
            naive_sq.append((naive.predict(arm.value, "recovery") - y_true) ** 2)
            dr_sq.append((dr.predict(pt, arm, "recovery").mean - y_true) ** 2)

    naive_rmse = float(np.sqrt(np.mean(naive_sq)))
    dr_rmse = float(np.sqrt(np.mean(dr_sq)))

    conformal = MondrianConformalCalibrator(alpha=0.10, use_propensity_weighting=True)
    conformal.calibrate(dr, cal_eps)
    conformal_cov = conformal.evaluate_coverage_on_test(dr, test_eps)
    cf_conformal_cmp = compare_weighted_vs_unweighted_conformal(
        learner=dr,
        calibration_episodes=cal_eps,
        test_episodes=test_eps,
        alpha=0.10,
    )

    y_test = [ep.net_monetary_benefit_gbp for ep in test_eps]
    mu_a_t, dm_t, pi_a_t, e0_t = [], [], [], []
    for ep in test_eps:
        mu_m = {}
        for arm in TreatmentArm:
            q_h = dr.predict(ep, arm, "qaly").mean
            s_h = dr.predict(ep, arm, "step_up").mean
            c_h = 68.0 + (float(s_h) * 5.8 * 158.0 if arm != TreatmentArm.STEP3_CBT else 8.8 * 158.0)
            mu_m[arm.value] = 20000.0 * q_h - c_h
        best_a = max(mu_m, key=lambda k: mu_m[k])
        pi_v = {a.value: (0.76 if a.value == best_a else 0.08) for a in TreatmentArm}
        mu_a_t.append(mu_m[ep.assigned_arm])
        dm_t.append(sum(pi_v[a] * mu_m[a] for a in pi_v))
        pi_a_t.append(pi_v[ep.assigned_arm])
        e0_t.append(float(np.clip(ep.propensity_assigned, 0.06, 0.96)))
    gamma_res = evaluate_gamma_sensitivity(
        y_obs=y_test,
        mu_hat_assigned=mu_a_t,
        dm_cand=dm_t,
        pi_cand_on_assigned=pi_a_t,
        e0_assigned=e0_t,
    )

    bocpd_rng = np.random.default_rng(seed + 202)
    stream = list(
        np.concatenate([
            np.clip(bocpd_rng.normal(0.28, 0.032, 22), 0.05, 0.90),
            np.clip(bocpd_rng.normal(0.53, 0.038, 22), 0.05, 0.95),
        ])
    )
    bocpd_res = BayesianChangepointDetector(expected_run_length=35.0, mu0=0.28).run_stream(stream)

    return {
        "override_rate_train": round(sum(1 for e in train_eps if e.clinician_overridden) / max(1, len(train_eps)), 4),
        "naive_cate_rmse": round(naive_rmse, 4),
        "doubly_robust_cate_rmse": round(dr_rmse, 4),
        "rmse_reduction_pct": round(((naive_rmse - dr_rmse) / max(1e-6, naive_rmse)) * 100.0, 2),
        "mondrian_conformal": conformal_cov.to_dict(),
        "counterfactual_conformal_comparison": cf_conformal_cmp,
        "gamma_sensitivity": gamma_res.to_dict(),
        "bocpd_changepoints": bocpd_res.changepoint_steps,
        "bocpd_max_cp_prob": bocpd_res.max_changepoint_prob,
    }


def _run_governance_gate_eval(seed: int = 2026) -> Dict[str, Any]:
    behav_cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.STATIC_PDTX_40,
        annual_referrals=1800,
        simulation_days=300,
        pwp_fte=6.5,
        cbt_fte=7.5,
        navigator_fte=2.0,
        demand_multiplier=1.15,
        seed=seed + 303,
    )
    _, behav_eps = SteppedCareTwinSimulator(behav_cfg).run()

    cand_cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.CE_C3T_FULL,
        annual_referrals=1800,
        simulation_days=300,
        pwp_fte=6.5,
        cbt_fte=7.5,
        navigator_fte=2.0,
        demand_multiplier=1.15,
        seed=seed,
    )
    cand_router = build_ce_c3t_router(cand_cfg, historical_episodes=behav_eps[:400])
    base_shadow_cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.TRADITIONAL_STEPPED_CARE,
        annual_referrals=1800,
        simulation_days=300,
        pwp_fte=6.5,
        cbt_fte=7.5,
        navigator_fte=2.0,
        demand_multiplier=1.15,
        seed=seed,
    )
    gate = ShadowTwinGovernanceGate(alpha_gate=0.05, min_imd_parity=0.72, max_cvar90_wait_days=55.0)
    ev = gate.evaluate_candidate(
        candidate_label="CE-C3T Full Adaptive Equity Policy",
        candidate_config=cand_cfg,
        candidate_router=cand_router,
        behavior_episodes=behav_eps[400:],
        learner=cand_router.learner,
        baseline_shadow_config=base_shadow_cfg,
    )
    payload = ev.to_dict()
    payload.pop("e_trajectory", None)
    return payload


def run_publication_suite(replications: int = 10, base_seed: int = 2026) -> Dict[str, Any]:
    t_start = time.time()

    # Check empirical QHL profile availability
    qhl = get_icb_profile("QHL")
    holdout_org = qhl.org_code if qhl else None

    regimes_spec = [
        {
            "key": "baseline_nhs_load",
            "label": "1. Baseline NHS Load (1,800 refs/yr)",
            "overrides": {"demand_multiplier": 1.0, "pdtx_drift_day": None, "pdtx_drift_dropout_bump": 0.0, "icb_org_code": None},
        },
        {
            "key": "winter_surge_30pct",
            "label": "2. +30% Winter Demand Surge (2,340 refs/yr)",
            "overrides": {"demand_multiplier": 1.30, "pdtx_drift_day": None, "pdtx_drift_dropout_bump": 0.0, "icb_org_code": None},
        },
        {
            "key": "digital_attrition_drift",
            "label": "3. Mid-Year Digital Attrition Drift (+25pp at Day 130)",
            "overrides": {"demand_multiplier": 1.10, "pdtx_drift_day": 130, "pdtx_drift_dropout_bump": 0.25, "icb_org_code": None},
        },
        {
            "key": "deprived_icb_holdout",
            "label": f"4. High-Deprivation NHS ICB Holdout ({holdout_org or 'Deprived Tilt'} +20% load)",
            "overrides": {"demand_multiplier": 1.20, "pdtx_drift_day": None, "pdtx_drift_dropout_bump": 0.0, "icb_org_code": holdout_org},
        },
    ]

    adaptive_modes = {
        RoutingMode.LYAPUNOV_QUEUE_ONLY,
        RoutingMode.CE_C3T_UNCORRECTED,
        RoutingMode.CE_C3T_FULL,
    }

    regimes_output: Dict[str, List[Dict[str, Any]]] = {}

    for reg in regimes_spec:
        reg_key = reg["key"]
        ov = reg["overrides"]
        print(f"\n=== Regime: {reg['label']} ===")

        # Pre-generate CRN observational warm-start histories once per replication seed
        warm_histories: Dict[int, Any] = {}
        for rep in range(replications):
            rep_seed = base_seed + rep
            hist_cfg = ExogenousPolicyConfig(
                routing_mode=RoutingMode.STATIC_PDTX_40,
                annual_referrals=1500,
                simulation_days=240,
                pwp_fte=6.5,
                cbt_fte=7.5,
                navigator_fte=2.0,
                enable_clinician_overrides=True,
                seed=rep_seed + 7919,
                icb_org_code=ov["icb_org_code"],
            )
            _, warm_histories[rep_seed] = SteppedCareTwinSimulator(hist_cfg).run()

        regime_rows: List[Dict[str, Any]] = []
        for mode in RoutingMode:
            metrics_buf: Dict[str, List[float]] = {
                "mean_wait_days": [],
                "cvar90_wait_days": [],
                "mean_hidden_wait_days": [],
                "breach_6w_rate": [],
                "breach_18w_rate": [],
                "cbt_utilization": [],
                "pwp_utilization": [],
                "step_up_rate": [],
                "recovery_per_referral": [],
                "imd_deprived_recovery": [],
                "imd_affluent_recovery": [],
                "imd_recovery_parity_ratio": [],
                "total_qalys": [],
                "total_cost_gbp": [],
                "net_monetary_benefit_gbp": [],
                "mean_dna_rate": [],
            }
            for rep in range(replications):
                rep_seed = base_seed + rep
                cfg = ExogenousPolicyConfig(
                    routing_mode=mode,
                    annual_referrals=1800,
                    simulation_days=365,
                    pwp_fte=6.5,
                    cbt_fte=7.5,
                    navigator_fte=2.0,
                    demand_multiplier=ov["demand_multiplier"],
                    pdtx_drift_day=ov["pdtx_drift_day"],
                    pdtx_drift_dropout_bump=ov["pdtx_drift_dropout_bump"],
                    icb_org_code=ov["icb_org_code"],
                    seed=rep_seed,
                )
                router_obj = build_ce_c3t_router(cfg, historical_episodes=warm_histories[rep_seed]) if mode in adaptive_modes else None
                summary, _ = SteppedCareTwinSimulator(cfg).run(router=router_obj)

                metrics_buf["mean_wait_days"].append(summary.mean_wait_days)
                metrics_buf["cvar90_wait_days"].append(summary.cvar90_wait_days)
                metrics_buf["mean_hidden_wait_days"].append(summary.mean_hidden_wait_days)
                metrics_buf["breach_6w_rate"].append(summary.breach_6w_rate)
                metrics_buf["breach_18w_rate"].append(summary.breach_18w_rate)
                metrics_buf["cbt_utilization"].append(summary.cbt_caseload_utilization)
                metrics_buf["pwp_utilization"].append(summary.pwp_caseload_utilization)
                metrics_buf["step_up_rate"].append(summary.step_up_count / max(1, summary.treated_count))
                metrics_buf["recovery_per_referral"].append(summary.recovery_rate_per_referral)
                metrics_buf["imd_deprived_recovery"].append(summary.imd_deprived_recovery_rate)
                metrics_buf["imd_affluent_recovery"].append(summary.imd_affluent_recovery_rate)
                metrics_buf["imd_recovery_parity_ratio"].append(summary.imd_recovery_parity_ratio)
                metrics_buf["total_qalys"].append(summary.total_qalys)
                metrics_buf["total_cost_gbp"].append(summary.total_cost_gbp)
                metrics_buf["net_monetary_benefit_gbp"].append(summary.net_monetary_benefit_gbp)
                metrics_buf["mean_dna_rate"].append(summary.mean_dna_rate)

            agg = {k: _mean_ci95(v)["mean"] for k, v in metrics_buf.items()}
            ci95 = {k: _mean_ci95(v) for k, v in metrics_buf.items()}
            row = {
                "regime": reg_key,
                "regime_label": reg["label"],
                "policy": mode.value,
                **agg,
                "ci95": ci95,
            }
            regime_rows.append(row)
            print(
                f"  {mode.value:26s} | wait={agg['mean_wait_days']:5.1f}d | cvar90={agg['cvar90_wait_days']:5.1f}d "
                f"| cbt={agg['cbt_utilization']:.2f} | qaly={agg['total_qalys']:5.1f} "
                f"| nmb=£{agg['net_monetary_benefit_gbp']:9,.0f} | parity={agg['imd_recovery_parity_ratio']:.3f} "
                f"(dep={agg['imd_deprived_recovery']:.3f}, aff={agg['imd_affluent_recovery']:.3f})"
            )

        regimes_output[reg_key] = regime_rows

    print("\nRunning Particle-Filter, Causal/Conformal/BOCPD & DR-OPE Governance evaluations...")
    pf_res = TwinParticleFilter(n_particles=250, seed=base_seed).assimilate_mhsds_series()
    causal_res = _run_causal_conformal_bocpd_eval(seed=base_seed)
    ope_res = _run_governance_gate_eval(seed=base_seed)
    imd_national = [b.to_dict() for b in get_national_imd_benchmarks()]

    elapsed = round(time.time() - t_start, 2)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "CE-C3T_v3_CRN_Ablation_Suite",
        "replications": replications,
        "base_seed": base_seed,
        "elapsed_seconds": elapsed,
        "regimes": regimes_output,
        "particle_filter_mhsds": {
            "n_particles": pf_res.n_particles,
            "latest_demand_multiplier": pf_res.latest_demand_multiplier,
            "latest_capacity_factor": pf_res.latest_capacity_factor,
            "latest_reneging_factor": pf_res.latest_reneging_factor,
            "mean_ess": pf_res.mean_ess,
            "resample_count": pf_res.resample_count,
        },
        "causal_conformal_bocpd": causal_res,
        "governance_dr_ope_gate": ope_res,
        "nhs_national_imd_benchmarks": imd_national,
    }

    out_path = REPO_ROOT / "docs" / "V3_EXPERIMENTAL_RESULTS.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nSaved full experimental artifact to {out_path} in {elapsed}s.")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CE-C3T v3 7-policy publication suite.")
    parser.add_argument("--replications", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    run_publication_suite(replications=args.replications, base_seed=args.seed)

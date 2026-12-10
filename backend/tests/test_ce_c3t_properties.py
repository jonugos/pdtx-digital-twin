"""Mathematical property, theoretical invariant, and FastAPI v3.5 integration tests for CarePath CE-C3T."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

from fastapi.testclient import TestClient
import numpy as np
from sklearn.exceptions import ConvergenceWarning

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
BACKEND_ROOT = REPO_ROOT / "backend"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from carepath_twin.assimilation import (
    PatientMicroTwin,
    TwinParticleFilter,
    compare_maturity_single_seed,
)
from carepath_twin.calibration import get_mhsds_monthly_series, get_national_imd_benchmarks
from carepath_twin.control import (
    MondrianConformalCalibrator,
    build_ce_c3t_router,
    compare_weighted_vs_unweighted_conformal,
)
from carepath_twin.domain import (
    DiagnosisGroup,
    ExogenousPolicyConfig,
    PatientContext,
    RoutingMode,
    TreatmentArm,
    compute_episode_cost_gbp,
    phq9_gad7_to_eq5d3l,
)
from carepath_twin.governance import (
    ShadowTwinGovernanceGate,
    compute_fluid_interference_spillover,
    solve_stepped_care_fluid_equilibrium,
)
from carepath_twin.learning import (
    BayesianChangepointDetector,
    CausalBayesianLearner,
    NaiveOutcomeModel,
    evaluate_gamma_sensitivity,
)
from carepath_twin.optimization import PathwayMOBO
from carepath_twin.simulation import SteppedCareTwinSimulator, compute_exact_behavior_propensities
from carepath_twin.simulation.patient_trajectory import simulate_treatment_trajectory
from main import app


def test_nhs_imd_inversion_and_mhsds_dates():
    imd_rows = get_national_imd_benchmarks()
    assert len(imd_rows) == 10
    most_deprived = imd_rows[0]
    least_deprived = imd_rows[-1]
    assert most_deprived.imd_decile == 1
    assert least_deprived.imd_decile == 10
    assert "Most deprived" in most_deprived.nhs_label
    assert "Least deprived" in least_deprived.nhs_label
    assert most_deprived.recovery_rate < least_deprived.recovery_rate
    assert most_deprived.pretreatment_reneging_rate > least_deprived.pretreatment_reneging_rate

    mhsds = get_mhsds_monthly_series()
    assert len(mhsds) >= 10
    dates = [row["period_date"] for row in mhsds]
    assert dates == sorted(dates)
    assert mhsds[-1]["active_caseload"] > mhsds[0]["active_caseload"]


def test_furukawa_utility_monotonicity_and_pssru_costs():
    u0 = phq9_gad7_to_eq5d3l(0.0, 4.0, age=35)
    u10 = phq9_gad7_to_eq5d3l(10.0, 10.0, age=35)
    u20 = phq9_gad7_to_eq5d3l(20.0, 15.0, age=35)
    u27 = phq9_gad7_to_eq5d3l(27.0, 20.0, age=35)
    assert u0 > u10 > u20 > u27

    cost_pdtx = compute_episode_cost_gbp(
        assigned_arm=TreatmentArm.PDTX_GUIDED,
        sessions_low_intensity=6,
        sessions_high_intensity=0,
        stepped_up=False,
        reneged_before_tx=False,
    )
    cost_dna = compute_episode_cost_gbp(
        assigned_arm=TreatmentArm.PDTX_GUIDED,
        sessions_low_intensity=6,
        sessions_high_intensity=0,
        stepped_up=False,
        reneged_before_tx=False,
        dna_missed_sessions=2,
    )
    cost_step_up = compute_episode_cost_gbp(
        assigned_arm=TreatmentArm.PDTX_GUIDED,
        sessions_low_intensity=4,
        sessions_high_intensity=6,
        stepped_up=True,
        reneged_before_tx=False,
    )
    assert cost_dna > cost_pdtx
    assert cost_step_up > cost_pdtx + 700.0


def test_crn_cohort_identity_and_hidden_waits():
    cfg_trad = ExogenousPolicyConfig(
        routing_mode=RoutingMode.TRADITIONAL_STEPPED_CARE,
        annual_referrals=1500,
        simulation_days=240,
        pwp_fte=5.5,
        cbt_fte=6.0,
        seed=123,
    )
    cfg_static = ExogenousPolicyConfig(
        routing_mode=RoutingMode.STATIC_PDTX_40,
        annual_referrals=1500,
        simulation_days=240,
        pwp_fte=5.5,
        cbt_fte=6.0,
        seed=123,
    )
    s_trad, eps_trad = SteppedCareTwinSimulator(cfg_trad).run()
    s_stat, eps_stat = SteppedCareTwinSimulator(cfg_static).run()

    assert s_trad.total_referrals == s_stat.total_referrals
    assert len(eps_trad) == len(eps_stat)
    assert s_trad.mean_hidden_wait_days > 2.0


def test_ggc_plus_g_midqueue_abandonment_dna_and_exact_propensities():
    pt = PatientContext(
        patient_id="PROP-1",
        arrival_day=50.0,
        phq9_baseline=19.0,
        gad7_baseline=15.0,
        imd_decile=2,
        age=44,
        diagnosis=DiagnosisGroup.PTSD,
        has_ltc=True,
        digital_literacy=0.35,
    )
    router_probs = {
        TreatmentArm.PDTX_GUIDED.value: 0.40,
        TreatmentArm.STEP2_PWP.value: 0.50,
        TreatmentArm.STEP3_CBT.value: 0.07,
        TreatmentArm.PDTX_NAVIGATOR.value: 0.03,
    }
    m_props, l_props = compute_exact_behavior_propensities(
        pt, router_probs, latent_instability=1.5, enable_overrides=True
    )
    assert abs(sum(m_props.values()) - 1.0) < 1e-4
    assert abs(sum(l_props.values()) - 1.0) < 1e-4
    # Exact marginal CBT propensity must exceed raw router CBT weight due to override inflow
    assert m_props[TreatmentArm.STEP3_CBT.value] > router_probs[TreatmentArm.STEP3_CBT.value] + 0.15

    # Run congested G/G/c+G simulator and inspect recorded queue states, DNA & mid-queue reneging
    cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.TRADITIONAL_STEPPED_CARE,
        annual_referrals=1800,
        simulation_days=240,
        pwp_fte=5.0,
        cbt_fte=4.5,
        demand_multiplier=1.30,
        seed=77,
    )
    summary, episodes = SteppedCareTwinSimulator(cfg).run()
    assert summary.reneged_count > 10
    assert summary.mean_dna_rate > 0.03
    assert any(ep.dna_missed_sessions > 0 for ep in episodes if not ep.reneged_before_tx)
    overridden_eps = [ep for ep in episodes if ep.clinician_overridden]
    assert len(overridden_eps) >= 1
    assert all(0.0 < ep.propensity_assigned < 1.0 for ep in episodes)
    assert any(ep.arr_cbt_utilization > 0.5 for ep in episodes[len(episodes) // 3 :])


def test_particle_filter_assimilation():
    pf = TwinParticleFilter(n_particles=180, seed=42)
    res = pf.assimilate_mhsds_series()
    assert len(res.steps) >= 10
    assert 0.5 <= res.latest_demand_multiplier <= 1.8
    assert 0.5 <= res.latest_capacity_factor <= 1.3
    for step in res.steps:
        assert step.demand_mult_ci95[0] <= step.demand_mult_mean <= step.demand_mult_ci95[1]
        assert step.effective_sample_size >= 1.0


def test_doubly_robust_debiasing_and_cf_wmci_conformal():
    obs_cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.STATIC_PDTX_40,
        annual_referrals=1600,
        simulation_days=320,
        enable_clinician_overrides=True,
        seed=77,
    )
    _, episodes = SteppedCareTwinSimulator(obs_cfg).run()
    n = len(episodes)
    n_tr = int(0.55 * n)
    n_cal = int(0.25 * n)
    train_eps = episodes[:n_tr]
    cal_eps = episodes[n_tr : n_tr + n_cal]
    test_eps = episodes[n_tr + n_cal :]

    naive = NaiveOutcomeModel()
    naive.fit(train_eps)

    dr = CausalBayesianLearner(seed=77)
    dr.fit_crossfitted_doubly_robust(train_eps)

    probe_rng = np.random.default_rng(999)
    naive_sq, dr_sq = [], []
    for ep in test_eps[:90]:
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
            mc = []
            for _ in range(5):
                sim_ep = simulate_treatment_trajectory(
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
                )
                mc.append(1.0 if sim_ep.reliable_recovery else 0.0)
            y_true = float(np.mean(mc))
            naive_sq.append((naive.predict(arm.value, "recovery") - y_true) ** 2)
            dr_sq.append((dr.predict(pt, arm, "recovery").mean - y_true) ** 2)

    assert float(np.sqrt(np.mean(dr_sq))) < float(np.sqrt(np.mean(naive_sq)))

    # Counterfactual Propensity-Weighted Mondrian (CF-W-MCI) + live ACI update verification
    conformal = MondrianConformalCalibrator(alpha=0.10, use_propensity_weighting=True)
    conformal.calibrate(dr, cal_eps)
    cov = conformal.evaluate_coverage_on_test(dr, test_eps)
    assert cov.overall_qaly_coverage >= 0.84
    for row in cov.stratum_metrics:
        if row["n_test"] >= 20 and row["qaly_empirical_coverage"] is not None:
            assert row["qaly_empirical_coverage"] >= 0.78

    cmp = compare_weighted_vs_unweighted_conformal(
        learner=dr, calibration_episodes=cal_eps, test_episodes=test_eps, alpha=0.10
    )
    assert cmp["weighted_qaly_coverage"] >= 0.84

    # Verify live online ACI adaptation
    before_updates = conformal.online_aci_updates
    for ep in test_eps[:25]:
        conformal.observe_online_episode(ep, dr)
    assert conformal.online_aci_updates == before_updates + 25


def test_gamma_sensitivity_monotonic_and_breakdown_threshold():
    rng = np.random.default_rng(101)
    n = 300
    e0 = rng.uniform(0.18, 0.75, size=n)
    pi_a = rng.uniform(0.25, 0.85, size=n)
    mu_a = rng.normal(1200.0, 220.0, size=n)
    # Strong genuine effect under behavior -> DR gain solidly positive at Gamma=1
    dm_cand = mu_a + rng.normal(380.0, 90.0, size=n)
    y_obs = mu_a + rng.normal(0.0, 320.0, size=n)

    rep = evaluate_gamma_sensitivity(
        y_obs=y_obs,
        mu_hat_assigned=mu_a,
        dm_cand=dm_cand,
        pi_cand_on_assigned=pi_a,
        e0_assigned=e0,
        gammas=(1.0, 1.25, 1.5, 2.0, 3.0),
    )
    pts = rep.gamma_grid
    assert abs(pts[0].lower_bound_gain_gbp - pts[0].upper_bound_gain_gbp) < 1e-6
    assert abs(pts[0].lower_bound_gain_gbp - rep.nominal_dr_gain_gbp) < 1e-6
    for prev, curr in zip(pts[:-1], pts[1:]):
        assert curr.lower_bound_gain_gbp <= prev.lower_bound_gain_gbp + 1e-6
        assert curr.upper_bound_gain_gbp >= prev.upper_bound_gain_gbp - 1e-6
    assert rep.breakdown_gamma_star > 1.2


def test_bocpd_detects_regime_shift():
    rng = np.random.default_rng(123)
    pre = list(np.clip(rng.normal(0.28, 0.03, 25), 0.05, 0.90))
    post = list(np.clip(rng.normal(0.58, 0.035, 20), 0.05, 0.95))
    detector = BayesianChangepointDetector(expected_run_length=35.0, mu0=0.28)
    res = detector.run_stream(pre + post)
    assert any(24 <= cp <= 36 for cp in res.changepoint_steps), f"Detected CPs: {res.changepoint_steps}"
    assert any(s.tempering_gamma < 1.0 for s in res.steps[23:37])


def test_e_process_type1_error_control_and_power():
    rng = np.random.default_rng(2026)
    false_positives = 0
    trials = 60
    for _ in range(trials):
        null_diffs = rng.normal(0.0, 900.0, size=250)
        _, max_e, _ = ShadowTwinGovernanceGate.compute_betting_e_process(
            null_diffs, null_mean=0.0, scale_bound=5000.0, alpha_gate=0.05
        )
        if max_e >= 20.0:
            false_positives += 1
    assert (false_positives / trials) <= 0.06

    alt_diffs = rng.normal(1250.0, 800.0, size=200)
    final_e, max_e, _ = ShadowTwinGovernanceGate.compute_betting_e_process(
        alt_diffs, null_mean=0.0, scale_bound=5000.0, alpha_gate=0.05
    )
    assert max_e >= 20.0 and final_e >= 20.0


def test_fluid_equilibrium_interference_ope_convergence():
    cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.CE_C3T_FULL,
        annual_referrals=1800,
        simulation_days=180,
        pwp_fte=6.5,
        cbt_fte=7.5,
        navigator_fte=2.0,
        demand_multiplier=1.25,
        seed=55,
    )
    _, eps = SteppedCareTwinSimulator(
        ExogenousPolicyConfig(routing_mode=RoutingMode.TRADITIONAL_STEPPED_CARE, annual_referrals=900, simulation_days=120, seed=55)
    ).run()
    ce_router = build_ce_c3t_router(cfg, historical_episodes=eps[:180])
    pts = [
        PatientContext(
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
        for ep in eps[:100]
    ]
    eval_rng = np.random.default_rng(1)
    eq, _ = solve_stepped_care_fluid_equilibrium(
        config=cfg,
        patients=pts,
        learner=ce_router.learner,
        policy_probs_fn=lambda p, q: ce_router.select_arm(p, q, eval_rng, deterministic_eval=True).propensities,
    )
    assert eq.converged is True
    assert eq.residual < 1e-2

    # Comparing traditional CBT-heavy vs CE-C3T should yield positive congestion-decongestion spillover
    spill = compute_fluid_interference_spillover(
        config=cfg,
        behavior_episodes=eps,
        learner=ce_router.learner,
        candidate_probs_fn=lambda p, q: ce_router.select_arm(p, q, eval_rng, deterministic_eval=True).propensities,
    )
    assert spill["converged"] is True
    assert spill["candidate_eq"]["eq_cbt_wait_days"] < spill["behavior_eq"]["eq_cbt_wait_days"] + 2.0


def test_stochastic_kriging_mobo_zero_warnings():
    cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.CE_C3T_FULL,
        annual_referrals=1000,
        simulation_days=120,
        pwp_fte=5.5,
        cbt_fte=6.0,
        navigator_fte=2.0,
        demand_multiplier=1.15,
        seed=42,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        res = PathwayMOBO(cfg, total_clinical_fte=11.5).optimize(n_init=4, n_iter=2)
    conv_warnings = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    assert len(conv_warnings) == 0
    assert len(res.pareto_frontier) >= 1


def test_ce_c3t_solves_surge_and_congestion_inequality():
    base_kwargs = dict(
        annual_referrals=1800,
        simulation_days=300,
        pwp_fte=6.5,
        cbt_fte=7.5,
        navigator_fte=2.0,
        demand_multiplier=1.30,
        seed=42,
    )
    s_trad, _ = SteppedCareTwinSimulator(ExogenousPolicyConfig(routing_mode=RoutingMode.TRADITIONAL_STEPPED_CARE, **base_kwargs)).run()
    s_naive, _ = SteppedCareTwinSimulator(ExogenousPolicyConfig(routing_mode=RoutingMode.NAIVE_LOAD_THRESHOLD, **base_kwargs)).run()

    cfg_ce = ExogenousPolicyConfig(routing_mode=RoutingMode.CE_C3T_FULL, **base_kwargs)
    ce_router = build_ce_c3t_router(cfg_ce)
    s_ce, _ = SteppedCareTwinSimulator(cfg_ce).run(router=ce_router)

    assert s_ce.cvar90_wait_days < s_trad.cvar90_wait_days * 0.55
    assert s_ce.net_monetary_benefit_gbp > s_trad.net_monetary_benefit_gbp
    assert s_ce.imd_recovery_parity_ratio > s_naive.imd_recovery_parity_ratio + 0.12
    assert s_ce.imd_deprived_recovery_rate > s_naive.imd_deprived_recovery_rate


def test_v3_api_endpoints_end_to_end():
    with TestClient(app) as client:
        r_ev = client.get("/api/v3/evidence/registry")
        assert r_ev.status_code == 200
        assert r_ev.json()["total_records"] >= 31

        r_icb = client.get("/api/v3/twin/icb-profiles?limit=15")
        assert r_icb.status_code == 200
        icbs = r_icb.json()["icb_profiles"]
        assert len(icbs) >= 10

        org_code = icbs[0]["org_code"]
        r_one = client.get(f"/api/v3/twin/icb-profile?org_code={org_code}")
        assert r_one.status_code == 200

        r_pf = client.post("/api/v3/twin/assimilate", json={"n_particles": 80, "seed": 42})
        assert r_pf.status_code == 200
        assert len(r_pf.json()["steps"]) >= 10

        r_sim = client.post(
            "/api/v3/simulation/run",
            json={"routing_mode": "ce_c3t_full", "annual_referrals": 1200, "simulation_days": 120, "seed": 42},
        )
        assert r_sim.status_code == 200
        assert r_sim.json()["summary"]["total_referrals"] > 100

        r_learn = client.post(
            "/api/v3/learning/evaluate",
            json={"n_referrals_obs": 600, "conformal_alpha": 0.10, "seed": 42},
        )
        assert r_learn.status_code == 200
        learn_json = r_learn.json()
        assert learn_json["causal_debiasing"]["rmse_reduction_pct"] > 0.0
        assert learn_json["gamma_sensitivity"]["breakdown_gamma_star"] >= 1.0
        assert "weighted_qaly_coverage" in learn_json["counterfactual_conformal_comparison"]

        r_route = client.post(
            "/api/v3/control/route-patient",
            json={"phq9_baseline": 14, "gad7_baseline": 12, "imd_decile": 1, "digital_literacy": 0.35},
        )
        assert r_route.status_code == 200
        assert "chosen_arm" in r_route.json()

        r_mobo = client.post(
            "/api/v3/optimize/pareto",
            json={"annual_referrals": 1200, "total_clinical_fte": 12.0, "n_init": 4, "n_iter": 2, "seed": 42},
        )
        assert r_mobo.status_code == 200
        assert len(r_mobo.json()["pareto_frontier"]) >= 1

        r_gate = client.post(
            "/api/v3/governance/ope-gate",
            json={"annual_referrals": 1200, "alpha_gate": 0.05, "seed": 42},
        )
        assert r_gate.status_code == 200
        gate_json = r_gate.json()
        assert "e_value_threshold" in gate_json
        assert "interference_adjusted_nmb_gain_gbp" in gate_json
        assert "breakdown_gamma_star" in gate_json

        r_led = client.get("/api/v3/governance/ledger")
        assert r_led.status_code == 200
        assert r_led.json()["active_policy"]["status"] == "active"

        r_bench = client.get("/api/v3/benchmarks/publication-results")
        assert r_bench.status_code == 200


def test_particle_filter_vvuq_and_incremental_step():
    pf = TwinParticleFilter(n_particles=120, seed=42)
    res = pf.assimilate_mhsds_series()
    assert len(res.steps) >= 20
    assert res.one_step_caseload_crps_pct > 0.0
    assert res.mean_nis > 0.0
    assert res.twin_fidelity_grade.startswith("ASME_VV40_")
    for st in res.steps:
        assert st.nis_stat >= 0.0
        assert st.caseload_crps_pct >= 0.0

    # Incremental filter advancement
    state = pf.create_initial_ensemble(baseline_referrals=360_000.0, baseline_caseload=1_800_000.0)
    step1 = pf.assimilate_one_step(
        state,
        {"period_date": "M1", "referrals_starting": 375_000.0, "active_caseload": 1_840_000.0},
    )
    assert step1.step == 1
    assert step1.nis_stat >= 0.0
    assert step1.effective_sample_size > 0.0


def test_warm_start_preserves_crn_when_none_and_clones_state():
    cfg = ExogenousPolicyConfig(
        routing_mode=RoutingMode.CE_C3T_FULL,
        annual_referrals=1400,
        simulation_days=90,
        pwp_fte=5.5,
        cbt_fte=6.5,
        navigator_fte=2.0,
        seed=77,
    )
    s_ref, eps_ref = SteppedCareTwinSimulator(cfg).run()
    s_none, eps_none, warm_state = SteppedCareTwinSimulator(cfg).run_with_state(initial_state=None)

    assert s_ref.total_referrals == s_none.total_referrals
    assert s_ref.mean_wait_days == s_none.mean_wait_days
    assert s_ref.net_monetary_benefit_gbp == s_none.net_monetary_benefit_gbp
    assert len(eps_ref) == len(eps_none)
    assert warm_state.summary_counts()["active_caseload_count"] > 0

    cfg_epoch2 = ExogenousPolicyConfig(
        routing_mode=RoutingMode.CE_C3T_FULL,
        annual_referrals=1400,
        simulation_days=60,
        pwp_fte=5.5,
        cbt_fte=6.5,
        navigator_fte=2.0,
        epoch_start_day=90.0,
        seed=177,
    )
    s_e2, eps_e2, warm_e2 = SteppedCareTwinSimulator(cfg_epoch2).run_with_state(
        initial_state=warm_state,
        horizon_extension_days=120.0,
    )
    assert s_e2.total_referrals > 0
    assert len(eps_e2) == s_e2.total_referrals
    assert warm_e2.epoch_day >= 149.0


def test_closed_loop_twin_separation_and_mpc_response():
    res = compare_maturity_single_seed(seed=42, n_epochs=4, epoch_days=30, n_particles=30, n_rollout_draws=1)
    for lvl in ("digital_model", "digital_shadow", "bidirectional_twin"):
        assert lvl in res
        assert len(res[lvl]["epochs"]) == 4
        assert res[lvl]["mean_epistemic_wait_std"] >= 0.0
        assert res[lvl]["mean_aleatoric_wait_std"] >= 0.0
    postures = {ep["posture_applied"] for ep in res["bidirectional_twin"]["epochs"]}
    assert "nominal" in postures


def test_patient_micro_twin_kalman_counterfactual_rescue():
    micro = PatientMicroTwin()
    non_resp = micro.assimilate_and_forecast(
        patient_id="TEST-NONRESP",
        phq9_baseline=17.0,
        imd_decile=2,
        digital_literacy=0.35,
        assigned_arm="pdtx_guided",
        weekly_phq9=[17.0, 16.5, 16.0],
        weekly_iet_minutes=[55.0, 25.0, 12.0],
    )
    fast_resp = micro.assimilate_and_forecast(
        patient_id="TEST-FASTRESP",
        phq9_baseline=14.0,
        imd_decile=8,
        digital_literacy=0.85,
        assigned_arm="pdtx_guided",
        weekly_phq9=[14.0, 10.0, 6.5],
        weekly_iet_minutes=[85.0, 90.0, 90.0],
    )
    assert non_resp.dropout_risk_prob > fast_resp.dropout_risk_prob
    assert non_resp.failure_probability > fast_resp.failure_probability
    assert non_resp.recommended_action != "continue_current_arm"
    by_key = {a.action_key: a for a in non_resp.counterfactual_actions}
    assert by_key["augment_navigator_nudge"].itt_recovery_prob > by_key["continue_current_arm"].itt_recovery_prob
    assert by_key["augment_navigator_nudge"].expected_net_benefit_gbp > by_key["continue_current_arm"].expected_net_benefit_gbp


def test_api_closed_loop_warm_start_and_micro_twin_endpoints():
    from backend.main import app

    with TestClient(app) as client:
        r_sim_warm = client.post(
            "/api/v3/simulation/run",
            json={
                "routing_mode": "ce_c3t_full",
                "annual_referrals": 1200,
                "simulation_days": 90,
                "warm_start_from_twin": True,
                "seed": 42,
            },
        )
        assert r_sim_warm.status_code == 200
        warm_json = r_sim_warm.json()
        assert warm_json["warm_started"] is True
        assert warm_json["initial_clinic_state"]["active_caseload_count"] > 0

        r_micro = client.post(
            "/api/v3/twin/patient-micro-twin",
            json={
                "patient_id": "API-MICRO-1",
                "phq9_baseline": 17.0,
                "imd_decile": 2,
                "digital_literacy": 0.35,
                "assigned_arm": "pdtx_guided",
                "weekly_phq9": [17.0, 16.5, 16.0],
                "weekly_iet_minutes": [55.0, 28.0, 14.0],
            },
        )
        assert r_micro.status_code == 200
        assert len(r_micro.json()["weekly_trajectory"]) == 9
        assert len(r_micro.json()["counterfactual_actions"]) == 3

        r_cl = client.post("/api/v3/twin/closed-loop-sync", json={"n_epochs": 4, "seed": 42})
        assert r_cl.status_code == 200
        cl_json = r_cl.json()
        assert len(cl_json["maturity_comparison"]) == 3
        assert len(cl_json["bidirectional_epochs"]) == 4
        assert cl_json["uncertainty_summary"]["epistemic_share_pct"] >= 0.0

export type RoutingMode =
    | 'traditional_stepped_care'
    | 'static_pdtx_40'
    | 'naive_load_threshold'
    | 'capacity_blind_bandit'
    | 'lyapunov_queue_only'
    | 'ce_c3t_uncorrected'
    | 'ce_c3t_full';

export type CockpitStageId = 'observatory' | 'pathway' | 'causal' | 'pareto' | 'governance';

export interface EvidenceRecordV3 {
    id: string;
    citation: string;
    year: number;
    domain: string;
    study_type: string;
    sample_size: string;
    key_finding: string;
    bound_parameters: string[];
    doi_or_identifier: string;
    url: string;
}

export interface NHSICBProfileV3 {
    org_code: string;
    org_name: string;
    org_type: string;
    annual_referrals_raw: number;
    scaled_clinic_referrals: number;
    finished_course: number;
    completion_ratio: number;
    recovery_rate: number;
    improvement_rate: number;
    deterioration_rate: number;
    mean_appointments: number;
    estimated_pwp_fte: number;
    estimated_cbt_fte: number;
    deprivation_tilt: number;
}

export interface IMDDecileBenchmarkV3 {
    imd_decile: number;
    nhs_label: string;
    referrals_received: number;
    referral_share: number;
    ended_before_treatment: number;
    pretreatment_reneging_rate: number;
    finished_course: number;
    recovery_rate: number;
    improvement_rate: number;
    deterioration_rate: number;
    mean_appointments: number;
}

export interface MHSDSPointV3 {
    period_date: string;
    referrals_starting: number;
    contacts: number;
    active_caseload: number;
}

export interface MultisourceCascadeRow {
    imd_decile: number;
    nhs_label: string;
    referrals_received: number;
    pretreatment_reneging_rate: number;
    single_session_dropout_rate: number;
    course_completion_per_referral: number;
    itt_reliable_recovery_per_referral: number;
    iet_sessions_per_1k_referrals: number;
}

export interface MultisourceSummary {
    total_referrals: number;
    org_counts: Record<string, number>;
    mhsds_decade_months: number;
    mhsds_caseload_start: number;
    mhsds_caseload_end: number;
    imd_4stage_cascade: MultisourceCascadeRow[];
    iet_programmes: Array<{ programme: string; sessions: number; mean_contact_minutes: number }>;
    stepped_care_england: Array<{ pathway: string; finished_course: number; share_pct: number; mean_appts: number }>;
    effect_sizes: Array<{ measure: string; initial_caseness: string; n_finished: number; mean_start: number; mean_end: number; effect_size: number }>;
    clinicaltrials_pdtx: {
        total_completed_rcts_matching?: number;
        total_completed_with_results?: number;
        attrition_by_category?: Record<string, { n_arms: number; median_attrition_rate: number; mean_attrition_rate: number }>;
    };
    ohid_total_rows: number;
}

export interface ICBProfilesPayload {
    icb_count: number;
    icb_profiles: NHSICBProfileV3[];
    imd_benchmarks: IMDDecileBenchmarkV3[];
    wlmds_wait_bands: Record<string, number>;
    mhsds_monthly_series: MHSDSPointV3[];
    multisource_summary?: MultisourceSummary | null;
}

export interface ParticleFilterStepV3 {
    step: number;
    period_label: string;
    observed_referrals: number;
    observed_caseload: number;
    demand_mult_mean: number;
    demand_mult_ci95: [number, number];
    demand_mult_ci50: [number, number];
    capacity_factor_mean: number;
    capacity_factor_ci95: [number, number];
    reneging_factor_mean: number;
    effective_sample_size: number;
    resampled: boolean;
    pdtx_dropout_factor_mean?: number;
    pred_referrals_mean?: number;
    pred_caseload_mean?: number;
    pred_caseload_ci95?: [number, number];
    nis_stat?: number;
    innovation_alert?: boolean;
    caseload_crps_pct?: number;
}

export interface ParticleFilterResponse {
    source: string;
    n_particles: number;
    steps: ParticleFilterStepV3[];
    latest_demand_multiplier: number;
    latest_capacity_factor: number;
    latest_reneging_factor: number;
    latest_pdtx_dropout_factor?: number;
    mean_ess: number;
    resample_count: number;
    one_step_caseload_mape_pct?: number;
    one_step_caseload_crps_pct?: number;
    one_step_coverage_95?: number;
    mean_nis?: number;
    nis_95_consistency_rate?: number;
    innovation_alert_count?: number;
    twin_fidelity_grade?: string;
}

export interface MaturityComparisonRowV3 {
    maturity_level: string;
    seed?: number;
    n_epochs?: number;
    total_referrals?: number;
    mean_wait_days: number;
    cvar90_wait_days: number;
    breach_6w_rate: number;
    breach_18w_rate?: number;
    imd_deprived_recovery: number;
    imd_affluent_recovery: number;
    imd_recovery_parity_ratio: number;
    total_qalys: number;
    total_cost_gbp?: number;
    net_monetary_benefit_gbp: number;
    flex_surcharge_gbp?: number;
    mean_forecast_wait_crps: number;
    forecast_coverage_90: number;
    mean_nis?: number;
    mean_epistemic_wait_std: number;
    mean_aleatoric_wait_std: number;
}

export interface ClosedLoopEpochRowV3 {
    epoch: number;
    day_end: number;
    posture_applied: string;
    posture_label: string;
    true_demand_mult: number;
    true_cbt_capacity_factor: number;
    true_pdtx_drift_bump: number;
    assimilated_demand_mult: number;
    assimilated_capacity_factor: number;
    assimilated_pdtx_drop_factor: number;
    nis_stat: number;
    realized_mean_wait_days: number;
    realized_cvar90_wait_days: number;
    realized_parity: number;
    realized_nmb_gbp: number;
    forecast_from_prev_mean_wait: number | null;
    forecast_from_prev_ci90_low: number | null;
    forecast_from_prev_ci90_high: number | null;
    epistemic_wait_std: number;
    aleatoric_wait_std: number;
    live_active_caseload: number;
    live_queued_count: number;
}

export interface ClosedLoopTwinResponse {
    seed: number;
    n_epochs: number;
    maturity_comparison: MaturityComparisonRowV3[];
    bidirectional_epochs: ClosedLoopEpochRowV3[];
    shadow_epochs: ClosedLoopEpochRowV3[];
    model_epochs: ClosedLoopEpochRowV3[];
    uncertainty_summary: {
        epistemic_share_pct: number;
        aleatoric_share_pct: number;
        crps_reduction_vs_model_pct: number;
        model_crps: number;
        shadow_crps: number;
        twin_crps: number;
        predictive_std_days: number;
    };
}

export interface MicroTwinWeekPointV3 {
    week: number;
    observed_phq9: number | null;
    iet_minutes: number;
    posterior_mean_phq9: number;
    posterior_ci95_low: number;
    posterior_ci95_high: number;
    weekly_velocity: number;
    is_forecast: boolean;
}

export interface CounterfactualActionValueV3 {
    action_key: string;
    action_label: string;
    expected_phq9_week8: number;
    phq9_ci95_low: number;
    phq9_ci95_high: number;
    dropout_risk_prob: number;
    itt_recovery_prob: number;
    expected_qaly: number;
    incremental_cost_gbp: number;
    expected_net_benefit_gbp: number;
}

export interface PatientMicroTwinResponse {
    patient_id: string;
    assigned_arm: string;
    current_week: number;
    phq9_baseline: number;
    latest_mean_phq9: number;
    latest_velocity: number;
    failure_probability: number;
    dropout_risk_prob: number;
    recommended_action: string;
    recommended_reason: string;
    weekly_trajectory: MicroTwinWeekPointV3[];
    counterfactual_actions: CounterfactualActionValueV3[];
}

export interface SubgroupSummaryV3 {
    group_name: string;
    n_referrals: number;
    n_treated: number;
    reneged_rate: number;
    mean_wait_days: number;
    p90_wait_days: number;
    step_up_rate: number;
    dropout_rate: number;
    recovery_rate_treated: number;
    recovery_rate_per_referral: number;
    deterioration_rate: number;
    pdtx_guided_share: number;
    pdtx_navigator_share: number;
    cbt_direct_share: number;
    mean_qaly: number;
    mean_cost_gbp: number;
}

export interface StepUpTransitionV3 {
    source: string;
    target: string;
    count: number;
}

export interface SimulationSummaryV3 {
    routing_mode: RoutingMode | string;
    total_referrals: number;
    treated_count: number;
    reneged_count: number;
    completed_count: number;
    dropout_count: number;
    step_up_count: number;
    mean_wait_days: number;
    median_wait_days: number;
    p90_wait_days: number;
    cvar90_wait_days: number;
    mean_hidden_wait_days: number;
    breach_6w_rate: number;
    breach_18w_rate: number;
    pwp_caseload_utilization: number;
    cbt_caseload_utilization: number;
    navigator_caseload_utilization: number;
    recovery_rate_completers: number;
    recovery_rate_per_referral: number;
    reliable_improvement_rate: number;
    deterioration_rate: number;
    total_cost_gbp: number;
    cost_per_treated_gbp: number;
    total_qalys: number;
    net_monetary_benefit_gbp: number;
    imd_deprived_recovery_rate: number;
    imd_affluent_recovery_rate: number;
    imd_recovery_parity_ratio: number;
    imd_pdtx_guided_disparate_impact: number;
    imd_any_digital_disparate_impact: number;
    mean_dna_rate?: number;
    subgroup_summaries: SubgroupSummaryV3[];
    step_up_transitions: StepUpTransitionV3[];
    daily_series: Array<Record<string, number>>;
}

export interface ClinicStateSummaryV3 {
    epoch_day: number;
    active_caseload_count: number;
    active_units_total: number;
    queued_count: number;
    active_by_arm: Record<string, number>;
    queue_by_arm: Record<string, number>;
    dual_prices: Record<string, number>;
}

export interface SimulationRunV3Response {
    adapter_key: string;
    adapter_label: string;
    tiers: string[];
    summary: SimulationSummaryV3;
    episodes_count: number;
    warm_started?: boolean;
    initial_clinic_state?: ClinicStateSummaryV3 | null;
    terminal_clinic_state?: ClinicStateSummaryV3 | null;
}

export interface CausalLabResponse {
    split_counts: {
        train: number;
        calibration: number;
        test: number;
        override_rate_train: number;
    };
    causal_debiasing: {
        naive_rmse: number;
        doubly_robust_rmse: number;
        rmse_reduction_pct: number;
        arm_comparison: Array<{
            arm: string;
            true_mean_recovery: number;
            naive_mean_pred: number;
            dr_mean_pred: number;
            naive_rmse: number;
            dr_rmse: number;
        }>;
    };
    mondrian_conformal: {
        target_coverage: number;
        overall_qaly_coverage: number;
        overall_recovery_coverage: number;
        stratum_metrics: Array<{
            stratum: string;
            n_test: number;
            target_coverage: number;
            qaly_empirical_coverage: number | null;
            recovery_empirical_coverage: number | null;
            mean_qaly_halfwidth: number;
        }>;
    };
    bocpd_drift: {
        true_changepoint_step: number;
        changepoint_steps: number[];
        max_changepoint_prob: number;
        final_tempering_gamma: number;
        steps: Array<{
            step: number;
            observation: number;
            map_run_length: number;
            expected_run_length: number;
            changepoint_prob: number;
            tempering_gamma: number;
            alert: boolean;
        }>;
    };
    counterfactual_conformal_comparison?: {
        target_coverage: number;
        weighted_qaly_coverage: number;
        unweighted_qaly_coverage: number;
        weighted_recovery_coverage: number;
        unweighted_recovery_coverage: number;
        weighted_mean_qaly_halfwidth: number;
        unweighted_mean_qaly_halfwidth: number;
    };
    gamma_sensitivity?: {
        breakdown_gamma_star: number;
        nominal_dr_gain_gbp: number;
        gamma_grid: Array<{
            gamma: number;
            lower_bound_gain_gbp: number;
            upper_bound_gain_gbp: number;
            ci95_lower_gbp: number;
            ci95_upper_gbp: number;
            e_value_at_gamma: number;
            certified_positive: boolean;
        }>;
    };
}

export interface PatientRouteExplanationV3 {
    patient: {
        patient_id: string;
        phq9_baseline: number;
        gad7_baseline: number;
        imd_decile: number;
        imd_tier: string;
        acuity_tier: string;
        mondrian_stratum: string;
        age: number;
        diagnosis: string;
        has_ltc: boolean;
        digital_literacy: number;
    };
    baseline_eq5d3l: number;
    chosen_arm: string;
    propensities: Record<string, number>;
    explanation: {
        patient_stratum: string;
        dual_prices: Record<string, number>;
        chosen_arm: string;
        arms: Array<{
            arm: string;
            safe: boolean;
            mask_reason: string | null;
            pred_recovery: number;
            conformal_recovery_ci: [number, number];
            pred_dropout: number;
            pred_step_up: number;
            pred_qaly: number;
            estimated_wait_days: number;
            clinical_nmb_gbp: number;
            wait_penalty_gbp: number;
            expected_cbt_load_units: number;
            shadow_price_penalty_gbp: number;
            equity_dual_boost_gbp: number;
            total_ce_c3r_index: number;
        }>;
    };
}

export interface MOBOEvaluationV3 {
    eval_id: number;
    is_pareto: boolean;
    levers: Record<string, number>;
    net_qalys: number;
    cvar90_wait_days: number;
    net_monetary_benefit_gbp: number;
    imd_recovery_parity_ratio: number;
    mean_wait_days: number;
    cbt_utilization: number;
}

export interface MOBOResponseV3 {
    evaluations: MOBOEvaluationV3[];
    pareto_frontier: MOBOEvaluationV3[];
    hypervolume_trace: number[];
    best_balanced: MOBOEvaluationV3;
    best_equity: MOBOEvaluationV3;
    best_value: MOBOEvaluationV3;
    lever_sensitivity: Array<{
        lever: string;
        corr_net_monetary_benefit: number;
        corr_equity_parity: number;
        corr_cvar90_wait: number;
        importance: number;
    }>;
}

export interface OPEGateResponseV3 {
    candidate_label: string;
    policy_hash: string;
    n_episodes_evaluated: number;
    dr_behavior_nmb_gbp: number;
    dr_candidate_nmb_gbp: number;
    dr_nmb_gain_gbp: number;
    dr_gain_ci95_gbp: [number, number];
    shadow_twin_nmb_gain_gbp: number;
    shadow_cvar90_wait_days: number;
    shadow_imd_parity_ratio: number;
    alpha_gate: number;
    e_value_threshold: number;
    final_e_value: number;
    max_e_value: number;
    e_process_passed: boolean;
    safety_passed: boolean;
    equity_passed: boolean;
    gate_verdict: string;
    e_trajectory: Array<{
        step: number;
        patient_id: string;
        reward_diff_scaled: number;
        e_value: number;
        bet_fraction: number;
        crossed_threshold: boolean;
    }>;
    fluid_congestion_spillover_gain_gbp?: number;
    interference_adjusted_nmb_gain_gbp?: number;
    fluid_eq_wait_days?: number;
    fluid_behavior_eq_wait_days?: number;
    fluid_converged?: boolean;
    breakdown_gamma_star?: number;
    gamma_sensitivity_curve?: Array<{
        gamma: number;
        lower_bound_gain_gbp: number;
        upper_bound_gain_gbp: number;
        ci95_lower_gbp: number;
        ci95_upper_gbp: number;
        e_value_at_gamma: number;
        certified_positive: boolean;
    }>;
}

export interface PolicyLedgerEntryV3 {
    version_id: string;
    policy_hash: string;
    policy_label: string;
    routing_mode: string;
    status: string;
    signed_off_by: string;
    e_value_at_promotion: number;
    dr_nmb_gain_gbp: number;
    created_at: string;
}

export interface GovernanceLedgerResponseV3 {
    active_policy: PolicyLedgerEntryV3;
    total_versions: number;
    entries: PolicyLedgerEntryV3[];
}

export interface PublicationBenchmarkRowV3 {
    regime: string;
    regime_label?: string;
    policy: string;
    mean_wait_days: number;
    cvar90_wait_days: number;
    mean_hidden_wait_days: number;
    cbt_utilization: number;
    recovery_per_referral: number;
    imd_deprived_recovery: number;
    imd_affluent_recovery: number;
    imd_recovery_parity_ratio: number;
    total_qalys: number;
    net_monetary_benefit_gbp: number;
}

export interface PublicationBenchmarksResponseV3 {
    source: string;
    replications?: number;
    regimes: Record<string, PublicationBenchmarkRowV3[]>;
}

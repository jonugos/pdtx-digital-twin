import { useState, useMemo } from 'react';
import {
    Area,
    BarChart,
    Bar,
    ComposedChart,
    Line,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    ResponsiveContainer,
    Legend,
    ReferenceLine,
} from 'recharts';
import { ShieldCheck, Cpu } from 'lucide-react';
import type { CausalLabResponse } from '../types';

interface CausalSafetyStageProps {
    causalLab: CausalLabResponse;
    isLoading: boolean;
    onEvaluate: (params: {
        n_referrals_obs: number;
        conformal_alpha: number;
        drift_jump_magnitude: number;
    }) => void;
}

export function CausalSafetyStage({ causalLab, isLoading, onEvaluate }: CausalSafetyStageProps) {
    const [alpha, setAlpha] = useState<number>(0.10);
    const [driftJump, setDriftJump] = useState<number>(0.22);

    const armComparisonData = useMemo(
        () =>
            causalLab.causal_debiasing.arm_comparison.map((row) => ({
                arm: row.arm.replace('_', ' '),
                truePct: Number((row.true_mean_recovery * 100).toFixed(1)),
                naivePct: Number((row.naive_mean_pred * 100).toFixed(1)),
                drPct: Number((row.dr_mean_pred * 100).toFixed(1)),
            })),
        [causalLab.causal_debiasing.arm_comparison]
    );

    const conformalChartData = useMemo(
        () =>
            causalLab.mondrian_conformal.stratum_metrics.map((row) => ({
                stratum: row.stratum.replace('__', ' / '),
                qalyCovPct: row.qaly_empirical_coverage != null ? Number((row.qaly_empirical_coverage * 100).toFixed(1)) : 0,
                recCovPct: row.recovery_empirical_coverage != null ? Number((row.recovery_empirical_coverage * 100).toFixed(1)) : 0,
                targetPct: Number((row.target_coverage * 100).toFixed(1)),
                nTest: row.n_test,
            })),
        [causalLab.mondrian_conformal.stratum_metrics]
    );

    const bocpdChartData = useMemo(
        () =>
            causalLab.bocpd_drift.steps.map((s) => ({
                step: s.step,
                dropoutObs: Number((s.observation * 100).toFixed(1)),
                cpProbPct: Number((s.changepoint_prob * 100).toFixed(1)),
                gammaPct: Number((s.tempering_gamma * 100).toFixed(1)),
            })),
        [causalLab.bocpd_drift.steps]
    );

    return (
        <div className="space-y-6">
            {/* Header & Experiment Controls */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
                    <div>
                        <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-700">
                            <ShieldCheck className="h-3.5 w-3.5" />
                            Stage 3 · Doubly-Robust Causal Inference, BOCPD &amp; Mondrian Conformal Safety
                        </span>
                        <h2 className="mt-2 text-xl font-bold text-slate-900">
                            Debiasing Clinician Overrides, Detecting Drift &amp; Certifying Subgroup Coverage
                        </h2>
                        <p className="mt-1 text-sm text-slate-600">
                            Strict chronological Train ({causalLab.split_counts.train}) / Calibrate ({causalLab.split_counts.calibration}) / Test ({causalLab.split_counts.test}) evaluation under {(causalLab.split_counts.override_rate_train * 100).toFixed(1)}% confounded clinician overrides.
                        </p>
                    </div>
                    <div className="flex flex-wrap items-center gap-3">
                        <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5">
                            <span className="text-xs font-semibold text-slate-600">Conformal α:</span>
                            <select
                                aria-label="Conformal alpha"
                                value={alpha}
                                onChange={(e) => setAlpha(Number(e.target.value))}
                                className="rounded border border-slate-300 bg-white px-2 py-1 text-xs font-semibold"
                            >
                                <option value={0.05}>0.05 (95% target)</option>
                                <option value={0.10}>0.10 (90% target)</option>
                                <option value={0.15}>0.15 (85% target)</option>
                            </select>
                        </div>
                        <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5">
                            <span className="text-xs font-semibold text-slate-600">Drift Jump:</span>
                            <select
                                aria-label="Drift jump"
                                value={driftJump}
                                onChange={(e) => setDriftJump(Number(e.target.value))}
                                className="rounded border border-slate-300 bg-white px-2 py-1 text-xs font-semibold"
                            >
                                <option value={0.15}>+15pp dropout</option>
                                <option value={0.22}>+22pp dropout</option>
                                <option value={0.30}>+30pp dropout</option>
                            </select>
                        </div>
                        <button
                            type="button"
                            onClick={() =>
                                onEvaluate({
                                    n_referrals_obs: 1600,
                                    conformal_alpha: alpha,
                                    drift_jump_magnitude: driftJump,
                                })
                            }
                            disabled={isLoading}
                            className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-60"
                        >
                            <Cpu className="h-3.5 w-3.5" />
                            {isLoading ? 'Running Split Eval...' : 'Run Causal & Conformal Audit'}
                        </button>
                    </div>
                </div>

                {/* Summary Badges */}
                <div className="mt-5 grid grid-cols-2 gap-3 lg:grid-cols-5">
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                        <p className="text-xs font-medium text-slate-500">Naive Confounded CATE RMSE</p>
                        <p className="mt-1 text-lg font-bold text-rose-700">{causalLab.causal_debiasing.naive_rmse.toFixed(4)}</p>
                        <p className="text-[11px] text-slate-500">Suffers from override Simpson&apos;s paradox</p>
                    </div>
                    <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5">
                        <p className="text-xs font-medium text-emerald-800">Doubly-Robust CATE RMSE</p>
                        <p className="mt-1 text-lg font-bold text-emerald-900">{causalLab.causal_debiasing.doubly_robust_rmse.toFixed(4)}</p>
                        <p className="text-[11px] font-semibold text-emerald-700">
                            {causalLab.causal_debiasing.rmse_reduction_pct.toFixed(1)}% error reduction
                        </p>
                    </div>
                    <div className="rounded-xl border border-sky-200 bg-sky-50/70 p-3.5">
                        <p className="text-xs font-medium text-sky-800">CF-W-MCI Coverage</p>
                        <p className="mt-1 text-lg font-bold text-sky-900">
                            {(causalLab.mondrian_conformal.overall_qaly_coverage * 100).toFixed(1)}%
                        </p>
                        <p className="text-[11px] text-sky-700">
                            IPW vs Unweighted: {((causalLab.counterfactual_conformal_comparison?.weighted_qaly_coverage ?? causalLab.mondrian_conformal.overall_qaly_coverage) * 100).toFixed(1)}% / {((causalLab.counterfactual_conformal_comparison?.unweighted_qaly_coverage ?? causalLab.mondrian_conformal.overall_qaly_coverage) * 100).toFixed(1)}%
                        </p>
                    </div>
                    <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3.5">
                        <p className="text-xs font-medium text-amber-800">BOCPD Changepoint Alert</p>
                        <p className="mt-1 text-lg font-bold text-amber-900">
                            Step {causalLab.bocpd_drift.changepoint_steps[0] ?? 'None'}
                        </p>
                        <p className="text-[11px] text-amber-700">
                            True shift @ step {causalLab.bocpd_drift.true_changepoint_step} (max P={causalLab.bocpd_drift.max_changepoint_prob.toFixed(2)})
                        </p>
                    </div>
                    <div className="rounded-xl border border-indigo-200 bg-indigo-50/70 p-3.5">
                        <p className="text-xs font-medium text-indigo-800">Confounding Breakdown Γ*</p>
                        <p className="mt-1 text-lg font-bold text-indigo-900">
                            Γ* = {(causalLab.gamma_sensitivity?.breakdown_gamma_star ?? 1.0).toFixed(2)}
                        </p>
                        <p className="text-[11px] text-indigo-700">Tan Marginal Sensitivity Model bound</p>
                    </div>
                </div>
            </div>

            {/* Naive vs DR + Mondrian Coverage */}
            <div className="grid gap-6 lg:grid-cols-2">
                <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                    <h3 className="text-base font-bold text-slate-900">
                        Counterfactual Ground Truth vs Naive vs Doubly-Robust Recovery
                    </h3>
                    <p className="text-xs text-slate-500">
                        Naive averaging penalizes Step-3 CBT because clinicians override unstable patients into CBT; Doubly-Robust recovers true efficacy.
                    </p>
                    <div className="mt-4 h-72 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={armComparisonData} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                                <XAxis dataKey="arm" tick={{ fontSize: 11 }} />
                                <YAxis unit="%" tick={{ fontSize: 11 }} />
                                <Tooltip />
                                <Legend wrapperStyle={{ fontSize: '12px' }} />
                                <Bar dataKey="truePct" name="Oracle Counterfactual (%)" fill="#0f172a" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="naivePct" name="Naive Confounded (%)" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="drPct" name="Doubly-Robust Bayesian (%)" fill="#10b981" radius={[4, 4, 0, 0]} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                    <h3 className="text-base font-bold text-slate-900">
                        Mondrian Group-Conditional Conformal Coverage (6 IMD × Acuity Strata)
                    </h3>
                    <p className="text-xs text-slate-500">
                        Held-out test coverage verified independently in every socioeconomic &amp; clinical stratum.
                    </p>
                    <div className="mt-4 h-72 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={conformalChartData} margin={{ top: 10, right: 12, left: -12, bottom: 18 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                                <XAxis dataKey="stratum" tick={{ fontSize: 9 }} angle={-12} textAnchor="end" height={48} />
                                <YAxis domain={[60, 100]} unit="%" tick={{ fontSize: 11 }} />
                                <Tooltip />
                                <Legend wrapperStyle={{ fontSize: '12px' }} />
                                <ReferenceLine y={causalLab.mondrian_conformal.target_coverage * 100} stroke="#0284c7" strokeDasharray="4 4" />
                                <Bar dataKey="qalyCovPct" name="QALY Empirical Coverage (%)" fill="#0284c7" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="recCovPct" name="Recovery Empirical Coverage (%)" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </div>
            </div>

            {/* BOCPD Stream Monitor */}
            <div className="grid gap-6 lg:grid-cols-2">
                <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                    <h3 className="text-base font-bold text-slate-900">
                        Bayesian Online Changepoint Detection (BOCPD) &amp; Power-Prior Tempering
                    </h3>
                    <p className="text-xs text-slate-500">
                        When digital attrition jumps at step {causalLab.bocpd_drift.true_changepoint_step}, changepoint mass P(r_t ≤ 5) spikes and tempers posterior precision γ_t.
                    </p>
                    <div className="mt-4 h-64 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <ComposedChart data={bocpdChartData} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                                <XAxis dataKey="step" tick={{ fontSize: 11 }} />
                                <YAxis domain={[0, 105]} unit="%" tick={{ fontSize: 11 }} />
                                <Tooltip />
                                <Legend wrapperStyle={{ fontSize: '12px' }} />
                                <Line type="monotone" dataKey="dropoutObs" name="Observed PDTx Dropout (%)" stroke="#475569" strokeWidth={2} dot={false} />
                                <Line type="monotone" dataKey="cpProbPct" name="BOCPD Changepoint Prob (%)" stroke="#f59e0b" strokeWidth={2.5} dot={{ r: 2 }} />
                                <Line type="monotone" dataKey="gammaPct" name="Power-Prior Tempering γ_t (%)" stroke="#dc2626" strokeWidth={2} strokeDasharray="4 4" dot={false} />
                            </ComposedChart>
                        </ResponsiveContainer>
                    </div>
                </div>

                {/* Unobserved Confounding Sensitivity Analysis (Tan / Dorn & Guo 2022) */}
                <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                    <h3 className="text-base font-bold text-slate-900">
                        Unobserved Confounding Sensitivity Curve (Tan / Dorn &amp; Guo Γ-Bounds)
                    </h3>
                    <p className="text-xs text-slate-500">
                        Sharp partial-identification bounds under odds-ratio confounding budget Γ ≥ 1.0 (Breakdown Γ* = {(causalLab.gamma_sensitivity?.breakdown_gamma_star ?? 1.0).toFixed(2)}).
                    </p>
                    <div className="mt-4 h-64 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <ComposedChart data={causalLab.gamma_sensitivity?.gamma_grid ?? []} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                                <XAxis dataKey="gamma" tick={{ fontSize: 11 }} />
                                <YAxis tick={{ fontSize: 11 }} />
                                <Tooltip />
                                <Legend wrapperStyle={{ fontSize: '12px' }} />
                                <ReferenceLine y={0} stroke="#dc2626" strokeDasharray="4 4" />
                                <ReferenceLine
                                    x={causalLab.gamma_sensitivity?.breakdown_gamma_star ?? 2.625}
                                    stroke="#0f172a"
                                    strokeDasharray="3 3"
                                    label={{ value: 'Γ*', position: 'insideTopRight', fontSize: 11 }}
                                />
                                <Area type="monotone" dataKey="upper_bound_gain_gbp" name="Sharp Envelope U(Γ)" fill="#bae6fd" fillOpacity={0.35} stroke="#10b981" strokeWidth={2} />
                                <Line type="monotone" dataKey="lower_bound_gain_gbp" name="Sharp Worst-Case Lower (£/pt)" stroke="#6366f1" strokeWidth={2.5} />
                                <Line type="monotone" dataKey="ci95_lower_gbp" name="95% Lower Confidence (£/pt)" stroke="#f59e0b" strokeWidth={1.8} strokeDasharray="3 3" />
                            </ComposedChart>
                        </ResponsiveContainer>
                    </div>
                </div>
            </div>
        </div>
    );
}

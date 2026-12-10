import { useEffect, useState, useMemo } from 'react';
import {
    LineChart,
    Line,
    BarChart,
    Bar,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    ResponsiveContainer,
    Legend,
    ReferenceLine,
} from 'recharts';
import {
    AlertTriangle,
    Award,
    BarChart3,
    CheckCircle2,
    Maximize2,
    RotateCcw,
    ShieldCheck,
    X,
} from 'lucide-react';
import { STATISTICAL_ANALYSIS_SNAPSHOT } from '../statisticalAnalysisSnapshot';
import type {
    GovernanceLedgerResponseV3,
    OPEGateResponseV3,
    PublicationBenchmarksResponseV3,
    RoutingMode,
} from '../types';

type StatRegimeKey = keyof typeof STATISTICAL_ANALYSIS_SNAPSHOT.ceac_by_regime;

interface PublicationFigureCard {
    id: string;
    label: string;
    title: string;
    src: string;
    caption: string;
}

const PUBLICATION_FIGURES: PublicationFigureCard[] = [
    {
        id: 'fig1',
        label: 'Figure 1',
        title: '7-Source NHS Empirical Deprivation & Second-Wait Chasm',
        src: '/figures/fig1_multisource_nhs_chasm.png',
        caption: '4-stage IMD funnel (N=1,814,942), hidden 1st-to-2nd wait (18.4d vs 45.3d/63.5d across 321 NHS orgs), 117-month MHSDS (+87.3% caseload), and ClinicalTrials.gov PDTx attrition (N=421 RCTs).',
    },
    {
        id: 'fig2',
        label: 'Figure 2',
        title: 'Structural Causal DAG, Closed-Loop Architecture & Safety Surface',
        src: '/figures/fig2_architecture_decision_surface.png',
        caption: 'Causal queue-interference pathways, closed-loop 7-source CE-C3T safety pipeline, 2D CF-W-MCI decision surface, and N=633,828 PHQ-9/GAD-7 effect-size concordance.',
    },
    {
        id: 'fig3',
        label: 'Figure 3',
        title: '20-Seed CRN Trilemma Benchmark, Tail-Wait Rainclouds & Wilcoxon Forest',
        src: '/figures/fig3_trilemma_crn_rainclouds.png',
        caption: '20-seed paired CRN evaluation across 4 stress regimes placing CE-C3T in the dominant high-NMB (£3.66M–£4.36M), high-parity (0.813–0.874) quadrant with Holm-adjusted forest plot.',
    },
    {
        id: 'fig4',
        label: 'Figure 4',
        title: 'Congestion Load Ribbons, Leaky Dual Co-Evolution & Interior BOCPD',
        src: '/figures/fig4_nonstationary_control_dynamics.png',
        caption: 'Step-3 CBT effective load ribbons, smooth leaky primal-dual shadow prices ν_CBT(t) and μ_deprived(t), and burn-in-free interior BOCPD shock recovery at Step 23.',
    },
    {
        id: 'fig5',
        label: 'Figure 5',
        title: 'Cross-Fitted DR-CATE, CF-W-MCI Coverage, Γ*-Bounds & 36-Eval SK Pareto',
        src: '/figures/fig5_causal_conformal_pareto.png',
        caption: '-17.49% RMSE reduction (N=3,384, 10.71% overrides), 93.47%/94.19% stratified empirical coverage across 6 strata, Γ* ≥ 3.50, and 36-eval Cholesky SK Pareto frontier.',
    },
    {
        id: 'fig6',
        label: 'Figure 6',
        title: 'NICE CE Plane, Bootstrap CEAC, Fluid Interference OPE & All 42 NHS ICBs',
        src: '/figures/fig6_economics_interference_42icbs.png',
        caption: 'ICER £422–£880/QALY under stress, 2,000-draw CEAC, 13-point Picard spillover curve (+£50.51 to +£123.77/pt) with betting e-process (E=1,062.8), and Huber regression across all 42 ICBs (μ=0.863).',
    },
    {
        id: 'fig7',
        label: 'Figure 7',
        title: '45-Month VVUQ Assimilation, 3-Level Digital Maturity Ladder & Kalman Micro-Twin',
        src: '/figures/fig7_bidirectional_digital_twin_loop.png',
        caption: 'ASME V&V 40 / χ²₂ NIS consistency across 45 MHSDS months, 12-epoch Kapteyn–Willcox Physical Plant vs Bi-Directional Twin uncertainty decomposition, 20-seed maturity ladder, and patient-level Kalman early-rescue trajectory.',
    },
];

interface GovernanceStageProps {
    opeGate: OPEGateResponseV3;
    ledger: GovernanceLedgerResponseV3;
    benchmarks: PublicationBenchmarksResponseV3;
    isEvaluatingGate: boolean;
    isMutatingLedger: boolean;
    onRunGate: (mode: RoutingMode) => void;
    onPromote: (signedOffBy: string, policyLabel: string) => void;
    onRollback: (operator: string) => void;
}

export function GovernanceStage({
    opeGate,
    ledger,
    benchmarks,
    isEvaluatingGate,
    isMutatingLedger,
    onRunGate,
    onPromote,
    onRollback,
}: GovernanceStageProps) {
    const [signedOffBy, setSignedOffBy] = useState<string>('Dr. S. Patel (Clinical Safety Officer)');
    const [policyLabel, setPolicyLabel] = useState<string>('CE-C3T Full Surge-Resilient Policy');
    const [selectedRegime, setSelectedRegime] = useState<string>(() => {
        const keys = Object.keys(benchmarks.regimes);
        return keys.includes('winter_surge_30pct') ? 'winter_surge_30pct' : keys[0] || 'winter_surge_30pct';
    });
    const [activeFigure, setActiveFigure] = useState<PublicationFigureCard | null>(null);

    useEffect(() => {
        if (!activeFigure) return;
        const onKeyDown = (event: KeyboardEvent) => {
            if (event.key === 'Escape') {
                setActiveFigure(null);
            }
        };
        window.addEventListener('keydown', onKeyDown);
        return () => window.removeEventListener('keydown', onKeyDown);
    }, [activeFigure]);

    const statRegimeKey: StatRegimeKey = useMemo(() => {
        if (selectedRegime in STATISTICAL_ANALYSIS_SNAPSHOT.ceac_by_regime) {
            return selectedRegime as StatRegimeKey;
        }
        return 'winter_surge_30pct';
    }, [selectedRegime]);

    const ceacChartData = useMemo(() => {
        const block = STATISTICAL_ANALYSIS_SNAPSHOT.ceac_by_regime[statRegimeKey];
        return block.wtp_grid_gbp.map((wtp, idx) => ({
            wtpK: Math.round(wtp / 1000),
            ceFullPct: Number(((block.probabilities.ce_c3t_full[idx] ?? 0) * 100).toFixed(1)),
            ceUncorrPct: Number(((block.probabilities.ce_c3t_uncorrected[idx] ?? 0) * 100).toFixed(1)),
            lyapunovPct: Number(((block.probabilities.lyapunov_queue_only[idx] ?? 0) * 100).toFixed(1)),
            naivePct: Number(((block.probabilities.naive_load_threshold[idx] ?? 0) * 100).toFixed(1)),
        }));
    }, [statRegimeKey]);

    const pairwiseRows = useMemo(
        () => STATISTICAL_ANALYSIS_SNAPSHOT.pairwise_wilcoxon_holm[statRegimeKey],
        [statRegimeKey]
    );

    const regimeKeys = useMemo(() => Object.keys(benchmarks.regimes), [benchmarks.regimes]);
    const activeRows = useMemo(
        () => benchmarks.regimes[selectedRegime] ?? [],
        [benchmarks.regimes, selectedRegime]
    );

    const eSeries = useMemo(
        () =>
            opeGate.e_trajectory.map((pt) => ({
                step: pt.step,
                eValue: Math.min(pt.e_value, 500),
            })),
        [opeGate.e_trajectory]
    );

    const benchmarkChartData = useMemo(
        () =>
            activeRows.map((row) => ({
                policy: row.policy.replace(/_/g, ' '),
                cvar90Wait: row.cvar90_wait_days,
                parityPct: Number((row.imd_recovery_parity_ratio * 100).toFixed(1)),
                depRecPct: Number((row.imd_deprived_recovery * 100).toFixed(1)),
                nmbM: Number((row.net_monetary_benefit_gbp / 1_000_000).toFixed(2)),
            })),
        [activeRows]
    );

    return (
        <div className="space-y-6">
            {/* DR-OPE & Anytime-Valid e-Process Gate */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
                    <div>
                        <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-800">
                            <ShieldCheck className="h-3.5 w-3.5" />
                            Stage 5 · Counterfactual DR-OPE, Sequential e-Process &amp; Publication Ablations
                        </span>
                        <h2 className="mt-2 text-xl font-bold text-slate-900">
                            Anytime-Valid Statistical Promotion Gate &amp; Versioned Policy Ledger
                        </h2>
                        <p className="mt-1 text-sm text-slate-600">
                            Combines Doubly-Robust Off-Policy Evaluation (Dudík 2014) with Waudby-Smith &amp; Ramdas (2024) sequential betting e-processes (E_t ≥ 1/α = {opeGate.e_value_threshold}).
                        </p>
                    </div>
                    <button
                        type="button"
                        onClick={() => onRunGate('ce_c3t_full')}
                        disabled={isEvaluatingGate}
                        className="rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
                    >
                        {isEvaluatingGate ? 'Evaluating Gate...' : 'Run Shadow-Twin e-Process Gate'}
                    </button>
                </div>

                <div className="mt-5 grid grid-cols-2 gap-3 lg:grid-cols-6">
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                        <p className="text-xs font-medium text-slate-500">DR-OPE Gain (SUTVA)</p>
                        <p className="mt-1 text-lg font-bold text-emerald-700">+£{opeGate.dr_nmb_gain_gbp.toLocaleString()}/pt</p>
                        <p className="text-[11px] text-slate-500">95% CI [{opeGate.dr_gain_ci95_gbp[0]}, {opeGate.dr_gain_ci95_gbp[1]}]</p>
                    </div>
                    <div className="rounded-xl border border-sky-200 bg-sky-50/70 p-3.5">
                        <p className="text-xs font-medium text-sky-800">Interference-Adj. Gain</p>
                        <p className="mt-1 text-lg font-bold text-sky-900">
                            +£{(opeGate.interference_adjusted_nmb_gain_gbp ?? opeGate.dr_nmb_gain_gbp).toLocaleString()}/pt
                        </p>
                        <p className="text-[11px] text-sky-700">
                            Fluid Spillover: +£{(opeGate.fluid_congestion_spillover_gain_gbp ?? 0).toLocaleString()} ({(opeGate.fluid_behavior_eq_wait_days ?? 0).toFixed(1)}d → {(opeGate.fluid_eq_wait_days ?? 0).toFixed(1)}d)
                        </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                        <p className="text-xs font-medium text-slate-500">Sequential e-Value (Max)</p>
                        <p className={`mt-1 text-lg font-bold ${opeGate.e_process_passed ? 'text-emerald-700' : 'text-amber-700'}`}>
                            {opeGate.max_e_value.toLocaleString()}
                        </p>
                        <p className="text-[11px] text-slate-500">Γ* = {(opeGate.breakdown_gamma_star ?? 1.0).toFixed(2)} (α={opeGate.alpha_gate})</p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                        <p className="text-xs font-medium text-slate-500">Shadow CVaR₉₀ Wait</p>
                        <p className="mt-1 text-lg font-bold text-slate-900">{opeGate.shadow_cvar90_wait_days.toFixed(1)}d</p>
                        <p className="text-[11px] text-slate-500">{opeGate.safety_passed ? 'Safety check passed' : 'Tail wait violated'}</p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                        <p className="text-xs font-medium text-slate-500">Shadow IMD Parity</p>
                        <p className="mt-1 text-lg font-bold text-slate-900">{opeGate.shadow_imd_parity_ratio.toFixed(3)}</p>
                        <p className="text-[11px] text-slate-500">{opeGate.equity_passed ? 'Equity guardrail passed' : 'Equity check failed'}</p>
                    </div>
                    <div className={`rounded-xl border p-3.5 ${opeGate.gate_verdict === 'ELIGIBLE_FOR_SIGNOFF' ? 'border-emerald-300 bg-emerald-50' : 'border-amber-300 bg-amber-50'}`}>
                        <p className="text-xs font-medium text-slate-600">Gate Verdict</p>
                        <p className="mt-1 text-sm font-bold text-slate-900">{opeGate.gate_verdict.replace(/_/g, ' ')}</p>
                        <p className="font-mono text-[11px] text-slate-600">SHA256: {opeGate.policy_hash}</p>
                    </div>
                </div>

                <div className="mt-5 grid gap-6 lg:grid-cols-2">
                    <div className="h-64 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={eSeries} margin={{ top: 10, right: 12, left: -8, bottom: 0 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                                <XAxis dataKey="step" tick={{ fontSize: 11 }} />
                                <YAxis tick={{ fontSize: 11 }} />
                                <Tooltip />
                                <Legend wrapperStyle={{ fontSize: '12px' }} />
                                <ReferenceLine y={opeGate.e_value_threshold} stroke="#dc2626" strokeDasharray="4 4" label="1/α = 20" />
                                <Line type="monotone" dataKey="eValue" name="Sequential Betting e-Value (capped @ 500)" stroke="#0284c7" strokeWidth={2.5} />
                            </LineChart>
                        </ResponsiveContainer>
                    </div>

                    {/* Human Sign-Off Promotion & Rollback Box */}
                    <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-slate-50 p-4">
                        <div>
                            <h3 className="text-sm font-bold text-slate-900">Human-in-the-Loop Sign-Off &amp; Policy Rollback</h3>
                            <p className="mt-0.5 text-xs text-slate-600">
                                Active policy: <strong className="text-slate-900">{ledger.active_policy.version_id}</strong> — {ledger.active_policy.policy_label}
                            </p>
                            <div className="mt-3 grid gap-2.5 sm:grid-cols-2">
                                <div>
                                    <label htmlFor="signoff-input" className="block text-[11px] font-semibold text-slate-600">
                                        Clinician / Governance Officer
                                    </label>
                                    <input
                                        id="signoff-input"
                                        type="text"
                                        value={signedOffBy}
                                        onChange={(e) => setSignedOffBy(e.target.value)}
                                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                                    />
                                </div>
                                <div>
                                    <label htmlFor="policy-label-input" className="block text-[11px] font-semibold text-slate-600">
                                        Release Label
                                    </label>
                                    <input
                                        id="policy-label-input"
                                        type="text"
                                        value={policyLabel}
                                        onChange={(e) => setPolicyLabel(e.target.value)}
                                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                                    />
                                </div>
                            </div>
                        </div>

                        <div className="mt-4 flex flex-wrap items-center gap-2.5">
                            <button
                                type="button"
                                onClick={() => onPromote(signedOffBy, policyLabel)}
                                disabled={isMutatingLedger || !opeGate.e_process_passed}
                                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                            >
                                <CheckCircle2 className="h-3.5 w-3.5" />
                                Sign Off &amp; Promote Policy
                            </button>
                            <button
                                type="button"
                                onClick={() => onRollback(signedOffBy)}
                                disabled={isMutatingLedger || ledger.entries.length <= 1}
                                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                            >
                                <RotateCcw className="h-3.5 w-3.5" />
                                1-Click Rollback
                            </button>
                        </div>

                        <div className="mt-3 max-h-24 overflow-y-auto border-t border-slate-200 pt-2 text-[11px] text-slate-600">
                            {ledger.entries.map((entry) => (
                                <div key={`${entry.version_id}-${entry.created_at}`} className="flex items-center justify-between py-0.5">
                                    <span>
                                        <strong className="font-mono text-slate-800">{entry.version_id}</strong> ({entry.status}) — {entry.signed_off_by}
                                    </span>
                                    <span className="font-mono">E={entry.e_value_at_promotion}</span>
                                </div>
                            ))}
                        </div>
                    </div>
                </div>
            </div>

            {/* 7-Policy x 4-Regime Publication Benchmark & Ablation Matrix */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                    <div className="flex items-center gap-2">
                        <Award className="h-5 w-5 text-indigo-600" />
                        <div>
                            <h3 className="text-base font-bold text-slate-900">
                                7-Policy Common-Random-Numbers Benchmark &amp; Ablation Matrix ({benchmarks.replications ?? 20} Reps)
                            </h3>
                            <p className="text-xs text-slate-500">
                                Source: {benchmarks.source} · Demonstrates simultaneous CVaR₉₀ wait stability, economic dominance, and equity protection.
                            </p>
                        </div>
                    </div>
                    <select
                        aria-label="Benchmark regime"
                        value={selectedRegime}
                        onChange={(e) => setSelectedRegime(e.target.value)}
                        className="rounded-xl border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800"
                    >
                        {regimeKeys.map((key) => (
                            <option key={key} value={key}>
                                {key.replace(/_/g, ' ').toUpperCase()}
                            </option>
                        ))}
                    </select>
                </div>

                <div className="mt-4 h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={benchmarkChartData} margin={{ top: 10, right: 12, left: -10, bottom: 16 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis dataKey="policy" tick={{ fontSize: 10 }} angle={-10} textAnchor="end" height={45} />
                            <YAxis tick={{ fontSize: 11 }} />
                            <Tooltip />
                            <Legend wrapperStyle={{ fontSize: '12px' }} />
                            <Bar dataKey="cvar90Wait" name="CVaR₉₀ Wait (Days ↓)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                            <Bar dataKey="parityPct" name="IMD Equity Parity (% ↑)" fill="#10b981" radius={[4, 4, 0, 0]} />
                        </BarChart>
                    </ResponsiveContainer>
                </div>

                <div
                    tabIndex={0}
                    role="region"
                    aria-label="Multi-Regime Benchmark Matrix"
                    className="responsive-table-wrapper mt-4"
                >
                    <table className="min-w-full divide-y divide-slate-200 text-xs">
                        <thead className="bg-slate-50 text-left font-semibold text-slate-600">
                            <tr>
                                <th scope="col" className="px-3 py-2">Policy</th>
                                <th scope="col" className="px-3 py-2">Mean / CVaR₉₀ Wait</th>
                                <th scope="col" className="px-3 py-2">CBT Util</th>
                                <th scope="col" className="px-3 py-2">Deprived Rec</th>
                                <th scope="col" className="px-3 py-2">Affluent Rec</th>
                                <th scope="col" className="px-3 py-2">IMD Parity</th>
                                <th scope="col" className="px-3 py-2">QALYs</th>
                                <th scope="col" className="px-3 py-2">Net Monetary Benefit</th>
                            </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                            {activeRows.map((row) => {
                                const highlight = row.policy === 'ce_c3t_full';
                                const lowParity = row.imd_recovery_parity_ratio < 0.75;
                                return (
                                    <tr key={row.policy} className={highlight ? 'row-highlight bg-sky-50 font-semibold' : ''}>
                                        <th scope="row" className="px-3 py-2 font-mono text-slate-900">{row.policy}</th>
                                        <td data-label="Mean / CVaR₉₀ Wait" className="px-3 py-2">{row.mean_wait_days.toFixed(1)}d / {row.cvar90_wait_days.toFixed(1)}d</td>
                                        <td data-label="CBT Util" className="px-3 py-2">{(row.cbt_utilization * 100).toFixed(1)}%</td>
                                        <td data-label="Deprived Rec" className="px-3 py-2">{(row.imd_deprived_recovery * 100).toFixed(1)}%</td>
                                        <td data-label="Affluent Rec" className="px-3 py-2">{(row.imd_affluent_recovery * 100).toFixed(1)}%</td>
                                        <td data-label="IMD Parity" className="px-3 py-2">
                                            <span
                                                className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono font-bold ${
                                                    lowParity
                                                        ? 'border-rose-300 bg-rose-50 text-rose-700'
                                                        : 'border-emerald-300 bg-emerald-50 text-emerald-700'
                                                }`}
                                            >
                                                {lowParity ? (
                                                    <AlertTriangle className="h-3 w-3" aria-hidden="true" />
                                                ) : (
                                                    <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                                                )}
                                                {row.imd_recovery_parity_ratio.toFixed(3)}
                                            </span>
                                        </td>
                                        <td data-label="QALYs" className="px-3 py-2">{row.total_qalys.toFixed(1)}</td>
                                        <td data-label="Net Monetary Benefit" className="px-3 py-2 font-mono">£{Math.round(row.net_monetary_benefit_gbp).toLocaleString()}</td>
                                    </tr>
                                );
                            })}
                        </tbody>
                    </table>
                </div>
            </div>

            {/* Biostatistical Rigor & NICE Cost-Effectiveness Acceptability */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                    <div className="flex items-center gap-2">
                        <BarChart3 className="h-5 w-5 text-sky-600" />
                        <div>
                            <h3 className="text-base font-bold text-slate-900">
                                Biostatistical Rigor &amp; NICE Cost-Effectiveness Acceptability (20 Paired CRN Seeds, 42 NHS ICBs)
                            </h3>
                            <p className="text-xs text-slate-500">
                                Active regime: <span className="font-mono font-semibold text-slate-700">{statRegimeKey}</span> · 2,000-draw bootstrap CEAC (£0–£50k/QALY) &amp; paired Wilcoxon Holm–Bonferroni inference.
                            </p>
                        </div>
                    </div>
                </div>

                <div className="mt-5 grid gap-6 lg:grid-cols-12">
                    <div className="lg:col-span-5">
                        <h4 className="text-xs font-bold uppercase tracking-wide text-slate-600">
                            NICE Cost-Effectiveness Acceptability Curve (CEAC)
                        </h4>
                        <div className="mt-3 h-64 w-full">
                            <ResponsiveContainer width="100%" height="100%">
                                <LineChart data={ceacChartData} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                                    <XAxis dataKey="wtpK" tick={{ fontSize: 11 }} unit="k" />
                                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                                    <Tooltip formatter={(val: number) => `${val}%`} labelFormatter={(l) => `WTP: £${l}k / QALY`} />
                                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                                    <ReferenceLine x={20} stroke="#475569" strokeDasharray="4 4" label={{ value: '£20k', position: 'insideTopLeft', fontSize: 10 }} />
                                    <ReferenceLine x={30} stroke="#94a3b8" strokeDasharray="2 3" label={{ value: '£30k', position: 'insideTopRight', fontSize: 10 }} />
                                    <Line type="monotone" dataKey="ceFullPct" name="CE-C3T (Proposed)" stroke="#0284c7" strokeWidth={2.6} dot={false} />
                                    <Line type="monotone" dataKey="ceUncorrPct" name="CE-C3T Uncorrected" stroke="#38bdf8" strokeWidth={2} strokeDasharray="4 3" dot={false} />
                                    <Line type="monotone" dataKey="lyapunovPct" name="Lyapunov Queue-Only" stroke="#10b981" strokeWidth={1.8} dot={false} />
                                    <Line type="monotone" dataKey="naivePct" name="Naive Load Thresh." stroke="#f59e0b" strokeWidth={1.6} dot={false} />
                                </LineChart>
                            </ResponsiveContainer>
                        </div>
                    </div>

                    <div className="lg:col-span-7">
                        <h4 className="text-xs font-bold uppercase tracking-wide text-slate-600">
                            Paired Wilcoxon Signed-Rank + Holm–Bonferroni vs. CE-C3T (Proposed)
                        </h4>
                        <div
                            tabIndex={0}
                            role="region"
                            aria-label="Paired Wilcoxon Holm-Bonferroni Comparisons"
                            className="responsive-table-wrapper mt-3"
                        >
                            <table className="min-w-full divide-y divide-slate-200 text-xs">
                                <thead className="bg-slate-50 text-left font-semibold text-slate-600">
                                    <tr>
                                        <th scope="col" className="px-3 py-2">Comparator</th>
                                        <th scope="col" className="px-3 py-2">ΔNMB (£)</th>
                                        <th scope="col" className="px-3 py-2">Cohen&apos;s d_z</th>
                                        <th scope="col" className="px-3 py-2">ΔCVaR₉₀ (d)</th>
                                        <th scope="col" className="px-3 py-2">ΔIMD Parity</th>
                                        <th scope="col" className="px-3 py-2">p_Holm (NMB / Wait)</th>
                                    </tr>
                                </thead>
                                <tbody className="divide-y divide-slate-100">
                                    {pairwiseRows.map((pw) => {
                                        const sigNmb = pw.nmb.p_wilcoxon_holm < 0.05;
                                        const sigWait = pw.cvar90_wait.p_wilcoxon_holm < 0.05;
                                        return (
                                            <tr key={pw.comparator}>
                                                <th scope="row" className="px-3 py-2 text-slate-900">
                                                    {pw.comparator_label}
                                                </th>
                                                <td data-label="ΔNMB (£)" className="px-3 py-2 font-mono font-semibold text-slate-800">
                                                    {pw.nmb.mean_diff >= 0 ? '+' : '-'}£{Math.abs(Math.round(pw.nmb.mean_diff)).toLocaleString()}
                                                </td>
                                                <td data-label="Cohen's d_z" className="px-3 py-2 font-mono">
                                                    {pw.nmb.cohens_dz.toFixed(2)}
                                                </td>
                                                <td data-label="ΔCVaR₉₀ (d)" className="px-3 py-2 font-mono">
                                                    {pw.cvar90_wait.mean_diff >= 0 ? '+' : ''}
                                                    {pw.cvar90_wait.mean_diff.toFixed(2)}d
                                                </td>
                                                <td data-label="ΔIMD Parity" className="px-3 py-2 font-mono font-semibold text-emerald-700">
                                                    {pw.imd_parity.mean_diff >= 0 ? '+' : ''}
                                                    {pw.imd_parity.mean_diff.toFixed(3)}
                                                </td>
                                                <td data-label="p_Holm" className="px-3 py-2 font-mono">
                                                    <span
                                                        className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-semibold ${
                                                            sigNmb || sigWait
                                                                ? 'border-emerald-300 bg-emerald-50 text-emerald-800'
                                                                : 'border-slate-300 bg-slate-50 text-slate-600'
                                                        }`}
                                                    >
                                                        {sigNmb || sigWait ? (
                                                            <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                                                        ) : null}
                                                        {pw.nmb.p_wilcoxon_holm.toFixed(4)} / {pw.cvar90_wait.p_wilcoxon_holm.toFixed(4)}
                                                    </span>
                                                </td>
                                            </tr>
                                        );
                                    })}
                                </tbody>
                            </table>
                        </div>
                    </div>
                </div>
            </div>

            {/* Manuscript Publication Figure Gallery */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
                    <div>
                        <h3 className="text-base font-bold text-slate-900">
                            Publication Figure Gallery (Vector-Backed Multi-Panel Evidence)
                        </h3>
                        <p className="text-xs text-slate-500">
                            Click any panel to inspect high-resolution publication charts exported alongside the Overleaf LaTeX manuscript.
                        </p>
                    </div>
                </div>

                <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                    {PUBLICATION_FIGURES.map((fig) => (
                        <article
                            key={fig.id}
                            className="flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-slate-50/50 transition hover:border-sky-300 hover:shadow-sm"
                        >
                            <div className="aspect-[16/9] w-full overflow-hidden border-b border-slate-200 bg-white p-1.5">
                                <img
                                    src={fig.src}
                                    alt={`${fig.label}: ${fig.title}`}
                                    className="h-full w-full object-contain"
                                    loading="lazy"
                                />
                            </div>
                            <div className="flex flex-1 flex-col justify-between p-3.5">
                                <div>
                                    <span className="inline-block rounded-md bg-sky-100 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wide text-sky-800">
                                        {fig.label}
                                    </span>
                                    <h4 className="mt-1.5 text-xs font-bold text-slate-900">{fig.title}</h4>
                                    <p className="mt-1 text-[11px] leading-relaxed text-slate-600">{fig.caption}</p>
                                </div>
                                <button
                                    type="button"
                                    onClick={() => setActiveFigure(fig)}
                                    className="mt-3 inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                                >
                                    <Maximize2 className="h-3.5 w-3.5" />
                                    Inspect {fig.label}
                                </button>
                            </div>
                        </article>
                    ))}
                </div>
            </div>

            {activeFigure && (
                <div
                    role="dialog"
                    aria-modal="true"
                    aria-labelledby="figure-modal-title"
                    className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/70 p-4 backdrop-blur-sm"
                >
                    <div className="max-h-[90vh] w-full max-w-5xl overflow-auto rounded-2xl border border-slate-200 bg-white p-5 shadow-2xl">
                        <div className="flex items-start justify-between gap-4 border-b border-slate-200 pb-3">
                            <div>
                                <span className="text-xs font-bold uppercase tracking-wide text-sky-700">
                                    {activeFigure.label}
                                </span>
                                <h4 id="figure-modal-title" className="text-base font-bold text-slate-900">
                                    {activeFigure.title}
                                </h4>
                            </div>
                            <button
                                type="button"
                                onClick={() => setActiveFigure(null)}
                                aria-label="Close figure preview"
                                className="rounded-lg border border-slate-300 bg-white p-1.5 text-slate-600 hover:bg-slate-100"
                            >
                                <X className="h-4 w-4" />
                            </button>
                        </div>
                        <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50 p-2">
                            <img
                                src={activeFigure.src}
                                alt={`${activeFigure.label}: ${activeFigure.title}`}
                                className="mx-auto max-h-[65vh] w-full object-contain"
                            />
                        </div>
                        <p className="mt-3 text-xs leading-relaxed text-slate-600">{activeFigure.caption}</p>
                    </div>
                </div>
            )}
        </div>
    );
}

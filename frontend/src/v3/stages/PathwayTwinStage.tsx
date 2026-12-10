import { useState, useMemo } from 'react';
import {
    Area,
    BarChart,
    Bar,
    ComposedChart,
    LineChart,
    Line,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    ResponsiveContainer,
    Legend,
} from 'recharts';
import { Play, GitBranch, Layers, Activity, CheckCircle2, AlertTriangle, RefreshCw } from 'lucide-react';
import { OFFLINE_MICRO_TWIN_SNAPSHOT } from '../fallbackSnapshots';
import type { PatientMicroTwinResponse, RoutingMode, SimulationRunV3Response } from '../types';

interface PathwayTwinStageProps {
    simulation: SimulationRunV3Response;
    isRunning: boolean;
    onRunSimulation: (params: {
        routing_mode: RoutingMode;
        pathway_adapter: string;
        annual_referrals: number;
        pwp_fte: number;
        cbt_fte: number;
        navigator_fte: number;
        demand_multiplier: number;
        pdtx_drift_day: number | null;
        pdtx_drift_dropout_bump: number;
        warm_start_from_twin?: boolean;
    }) => void;
    microTwin?: PatientMicroTwinResponse;
    isLoadingMicroTwin?: boolean;
    onRunMicroTwin?: (payload: {
        patient_id?: string;
        phq9_baseline: number;
        imd_decile: number;
        digital_literacy: number;
        assigned_arm: string;
        weekly_phq9: Array<number | null>;
        weekly_iet_minutes: number[];
    }) => void;
}

const POLICY_OPTIONS: Array<{ value: RoutingMode; label: string; badge: string }> = [
    { value: 'ce_c3t_full', label: 'P7: CE-C3T Full (Causal + Conformal + Equity Dual)', badge: 'Proposed' },
    { value: 'ce_c3t_uncorrected', label: 'P6: CE-C3T Uncorrected (No DR / No BOCPD)', badge: 'Ablation' },
    { value: 'lyapunov_queue_only', label: 'P5: Lyapunov Queue-Only (Equity-Blind)', badge: 'Ablation' },
    { value: 'capacity_blind_bandit', label: 'P4: Capacity-Blind Stratified ML (Delgadillo)', badge: 'Baseline' },
    { value: 'naive_load_threshold', label: 'P3: Naive Load Threshold (Legacy v2)', badge: 'Baseline' },
    { value: 'static_pdtx_40', label: 'P2: Static 40% Digital Triage', badge: 'Baseline' },
    { value: 'traditional_stepped_care', label: 'P1: Traditional Stepped Care (No PDTx)', badge: 'Baseline' },
];

export function PathwayTwinStage({
    simulation,
    isRunning,
    onRunSimulation,
    microTwin = OFFLINE_MICRO_TWIN_SNAPSHOT,
    isLoadingMicroTwin = false,
    onRunMicroTwin,
}: PathwayTwinStageProps) {
    const [routingMode, setRoutingMode] = useState<RoutingMode>('ce_c3t_full');
    const [pathwayAdapter, setPathwayAdapter] = useState<string>('stepped_care');
    const [annualReferrals, setAnnualReferrals] = useState<number>(1800);
    const [pwpFte, setPwpFte] = useState<number>(6.5);
    const [cbtFte, setCbtFte] = useState<number>(7.5);
    const [navigatorFte, setNavigatorFte] = useState<number>(2.0);
    const [demandMultiplier, setDemandMultiplier] = useState<number>(1.30);
    const [enableDriftShock, setEnableDriftShock] = useState<boolean>(false);
    const [warmStartFromTwin, setWarmStartFromTwin] = useState<boolean>(false);
    const [microWeek1Iet, setMicroWeek1Iet] = useState<number>(28);
    const [microWeek2Iet, setMicroWeek2Iet] = useState<number>(14);
    const [microWeek2Phq9, setMicroWeek2Phq9] = useState<number>(16.0);

    const summary = simulation.summary;

    const subgroupChartData = useMemo(
        () =>
            summary.subgroup_summaries.map((s) => ({
                tier: s.group_name.replace('_', ' ').toUpperCase(),
                recoveryPct: Number((s.recovery_rate_per_referral * 100).toFixed(1)),
                pdtxGuidedPct: Number((s.pdtx_guided_share * 100).toFixed(1)),
                navigatorPct: Number((s.pdtx_navigator_share * 100).toFixed(1)),
                cbtPct: Number((s.cbt_direct_share * 100).toFixed(1)),
                waitDays: Number(s.mean_wait_days.toFixed(1)),
            })),
        [summary.subgroup_summaries]
    );

    const dailyChartData = useMemo(
        () =>
            summary.daily_series
                .filter((_, idx) => idx % Math.max(1, Math.floor(summary.daily_series.length / 45)) === 0)
                .map((row) => ({
                    day: Math.round(row.day),
                    cbtPct: Number(((row.cbt_utilization ?? 0) * 100).toFixed(1)),
                    cbtEffLoadPct: Number(((row.cbt_effective_load ?? row.cbt_utilization ?? 0) * 100).toFixed(1)),
                    pwpPct: Number(((row.pwp_utilization ?? 0) * 100).toFixed(1)),
                    navPct: Number(((row.navigator_utilization ?? 0) * 100).toFixed(1)),
                    nuCbt: Math.round(row.nu_cbt ?? 0),
                    nuNav: Math.round(row.nu_nav ?? 0),
                    muDeprived: Math.round(row.mu_deprived ?? 0),
                })),
        [summary.daily_series]
    );

    const triggerRun = () => {
        onRunSimulation({
            routing_mode: routingMode,
            pathway_adapter: pathwayAdapter,
            annual_referrals: annualReferrals,
            pwp_fte: pwpFte,
            cbt_fte: cbtFte,
            navigator_fte: navigatorFte,
            demand_multiplier: demandMultiplier,
            pdtx_drift_day: enableDriftShock ? 130 : null,
            pdtx_drift_dropout_bump: enableDriftShock ? 0.25 : 0.0,
            warm_start_from_twin: warmStartFromTwin,
        });
    };

    const microChartData = useMemo(
        () =>
            microTwin.weekly_trajectory.map((row) => ({
                week: `W${row.week}`,
                observedPhq9: row.observed_phq9,
                posteriorMean: Number(row.posterior_mean_phq9.toFixed(2)),
                ciBase: Number(row.posterior_ci95_low.toFixed(2)),
                ciSpread: Number(Math.max(0, row.posterior_ci95_high - row.posterior_ci95_low).toFixed(2)),
                ietMinutes: Math.round(row.iet_minutes),
            })),
        [microTwin.weekly_trajectory]
    );

    const totalStepUpShare = summary.treated_count > 0 ? ((summary.step_up_count / summary.treated_count) * 100).toFixed(1) : '0.0';

    return (
        <div className="space-y-6">
            {/* Scenario Control Header */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
                    <div>
                        <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700">
                            <GitBranch className="h-3.5 w-3.5" />
                            Stage 2 · Multi-Tier Slot &amp; Caseload Stepped-Care DES
                        </span>
                        <h2 className="mt-2 text-xl font-bold text-slate-900">
                            {simulation.adapter_label}
                        </h2>
                        <p className="mt-1 text-sm text-slate-600">
                            Models active therapist caseload panels, weekly slot hidden waits, Weibull pre-treatment reneging, and Week-4 non-responder Step-Up.
                        </p>
                    </div>
                    <button
                        type="button"
                        onClick={triggerRun}
                        disabled={isRunning}
                        className="inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-60"
                    >
                        <Play className="h-4 w-4" />
                        {isRunning ? 'Simulating SimPy Network...' : 'Run CRN Pathway Simulation'}
                    </button>
                </div>

                {/* Exogenous Parameter Controls */}
                <div className="mt-5 grid gap-4 rounded-xl border border-slate-200 bg-slate-50/80 p-4 sm:grid-cols-2 lg:grid-cols-4">
                    <div>
                        <label htmlFor="routing-mode-select" className="block text-xs font-semibold text-slate-600">
                            Routing Policy
                        </label>
                        <select
                            id="routing-mode-select"
                            value={routingMode}
                            onChange={(e) => setRoutingMode(e.target.value as RoutingMode)}
                            className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-800"
                        >
                            {POLICY_OPTIONS.map((opt) => (
                                <option key={opt.value} value={opt.value}>
                                    {opt.label}
                                </option>
                            ))}
                        </select>
                    </div>

                    <div>
                        <label htmlFor="adapter-select" className="block text-xs font-semibold text-slate-600">
                            Pathway Graph Adapter
                        </label>
                        <select
                            id="adapter-select"
                            value={pathwayAdapter}
                            onChange={(e) => setPathwayAdapter(e.target.value)}
                            className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-800"
                        >
                            <option value="stepped_care">NHS Stepped Care + PDTx (Flagship)</option>
                            <option value="urgent_care">Urgent &amp; Emergency Care (UEC Adapter)</option>
                            <option value="elective_rtt">Elective RTT Surgical (RTT Adapter)</option>
                        </select>
                    </div>

                    <div>
                        <div className="flex justify-between text-xs font-semibold text-slate-600">
                            <span>Demand Surge Multiplier</span>
                            <span className="font-mono text-indigo-700">{demandMultiplier.toFixed(2)}× ({Math.round(annualReferrals * demandMultiplier)}/yr)</span>
                        </div>
                        <input
                            aria-label="Demand multiplier"
                            type="range"
                            min={0.75}
                            max={1.60}
                            step={0.05}
                            value={demandMultiplier}
                            onChange={(e) => setDemandMultiplier(Number(e.target.value))}
                            className="mt-2 w-full accent-indigo-600"
                        />
                    </div>

                    <div>
                        <div className="flex justify-between text-xs font-semibold text-slate-600">
                            <span>Staffing (PWP / CBT / Nav FTE)</span>
                            <span className="font-mono text-slate-800">{pwpFte} / {cbtFte} / {navigatorFte}</span>
                        </div>
                        <div className="mt-2 grid grid-cols-3 gap-1.5">
                            <input
                                aria-label="PWP FTE"
                                type="number"
                                step="0.5"
                                min={2}
                                max={20}
                                value={pwpFte}
                                onChange={(e) => setPwpFte(Number(e.target.value))}
                                className="rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                            />
                            <input
                                aria-label="CBT FTE"
                                type="number"
                                step="0.5"
                                min={2}
                                max={20}
                                value={cbtFte}
                                onChange={(e) => setCbtFte(Number(e.target.value))}
                                className="rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                            />
                            <input
                                aria-label="Navigator FTE"
                                type="number"
                                step="0.5"
                                min={0.5}
                                max={10}
                                value={navigatorFte}
                                onChange={(e) => setNavigatorFte(Number(e.target.value))}
                                className="rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                            />
                        </div>
                        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                            <div className="flex flex-wrap items-center gap-3">
                                <label className="inline-flex items-center gap-1.5 text-slate-700">
                                    <input
                                        type="checkbox"
                                        checked={enableDriftShock}
                                        onChange={(e) => setEnableDriftShock(e.target.checked)}
                                        className="rounded border-slate-300"
                                    />
                                    Mid-year PDTx drift (+25pp dropout)
                                </label>
                                <label className="inline-flex items-center gap-1.5 text-slate-700">
                                    <input
                                        type="checkbox"
                                        checked={warmStartFromTwin}
                                        onChange={(e) => setWarmStartFromTwin(e.target.checked)}
                                        className="rounded border-slate-300"
                                    />
                                    Warm-Start from Synchronized Live Queue State
                                </label>
                            </div>
                            <button
                                type="button"
                                onClick={() => setAnnualReferrals(1800)}
                                className="text-indigo-600 hover:underline"
                            >
                                Reset base
                            </button>
                        </div>
                    </div>
                </div>

                {simulation.warm_started && simulation.initial_clinic_state && (
                    <div className="mt-3 flex flex-wrap items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50/70 px-3.5 py-2 text-xs text-emerald-900">
                        <CheckCircle2 className="h-4 w-4 text-emerald-700" aria-hidden="true" />
                        <span>
                            <strong>Warm-Started from Synchronized Live State</strong> (Day{' '}
                            {Math.round(simulation.initial_clinic_state.epoch_day)}): cloned{' '}
                            <strong>{simulation.initial_clinic_state.active_caseload_count}</strong> active therapist caseloads &amp;{' '}
                            <strong>{simulation.initial_clinic_state.queued_count}</strong> queued referrals across arms.
                        </span>
                    </div>
                )}

                {/* Primary KPI Cards */}
                <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                    <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                        <p className="text-xs font-medium text-slate-500">Mean / CVaR₉₀ Wait</p>
                        <p className="mt-1 text-lg font-bold text-slate-900">
                            {summary.mean_wait_days.toFixed(1)}d / <span className="text-indigo-700">{summary.cvar90_wait_days.toFixed(1)}d</span>
                        </p>
                        <p className="text-[11px] text-slate-500">Hidden 1st→2nd: {summary.mean_hidden_wait_days.toFixed(1)}d</p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                        <p className="text-xs font-medium text-slate-500">CBT Caseload Load</p>
                        <p className={`mt-1 text-lg font-bold ${summary.cbt_caseload_utilization > 0.90 ? 'text-red-600' : 'text-emerald-700'}`}>
                            {(summary.cbt_caseload_utilization * 100).toFixed(1)}%
                        </p>
                        <p className="text-[11px] text-slate-500">PWP: {(summary.pwp_caseload_utilization * 100).toFixed(1)}%</p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                        <p className="text-xs font-medium text-slate-500">Week-4 Step-Up Flow</p>
                        <p className="mt-1 text-lg font-bold text-slate-900">{summary.step_up_count.toLocaleString()}</p>
                        <p className="text-[11px] text-slate-500">{totalStepUpShare}% escalated to CBT</p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                        <p className="text-xs font-medium text-slate-500">Recovery / Referral</p>
                        <p className="mt-1 text-lg font-bold text-emerald-700">{(summary.recovery_rate_per_referral * 100).toFixed(1)}%</p>
                        <p className="text-[11px] text-slate-500">
                            G/G/c+G Reneged: {summary.reneged_count} · DNA: {((summary.mean_dna_rate ?? 0) * 100).toFixed(1)}%
                        </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                        <p className="text-xs font-medium text-slate-500">Net QALYs / NMB</p>
                        <p className="mt-1 text-lg font-bold text-sky-800">{summary.total_qalys.toFixed(1)} QALYs</p>
                        <p className="text-[11px] text-slate-500">NMB: £{(summary.net_monetary_benefit_gbp / 1_000_000).toFixed(2)}M</p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                        <p className="text-xs font-medium text-slate-500">IMD Equity Parity</p>
                        <p className={`mt-1 text-lg font-bold ${summary.imd_recovery_parity_ratio >= 0.72 ? 'text-emerald-700' : 'text-red-600'}`}>
                            {summary.imd_recovery_parity_ratio.toFixed(3)}
                        </p>
                        <p className="text-[11px] text-slate-500">
                            Dep {(summary.imd_deprived_recovery_rate * 100).toFixed(1)}% vs Aff {(summary.imd_affluent_recovery_rate * 100).toFixed(1)}%
                        </p>
                    </div>
                </div>
            </div>

            {/* Interactive SVG Multi-Tier Stepped-Care Topology */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex items-center gap-2">
                    <Layers className="h-5 w-5 text-indigo-600" />
                    <h3 className="text-base font-bold text-slate-900">
                        Multi-Tier Caseload &amp; Dynamic Step-Up Flow Architecture
                    </h3>
                </div>
                <div className="mt-4 overflow-x-auto">
                    <svg viewBox="0 0 920 210" className="w-full min-w-[720px]" aria-label="Stepped-care flow topology">
                        <defs>
                            <marker id="arrowHead" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                                <path d="M0,0 L8,4 L0,8 Z" fill="#64748b" />
                            </marker>
                            <marker id="arrowWarn" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                                <path d="M0,0 L8,4 L0,8 Z" fill="#f59e0b" />
                            </marker>
                        </defs>
                        {/* Nodes */}
                        <rect x="15" y="75" width="140" height="60" rx="12" fill="#eff6ff" stroke="#0284c7" strokeWidth="1.5" />
                        <text x="85" y="100" textAnchor="middle" className="fill-slate-900 text-xs font-bold">Referrals + Triage</text>
                        <text x="85" y="120" textAnchor="middle" className="fill-sky-700 text-[11px] font-semibold">n = {summary.total_referrals}</text>

                        <rect x="220" y="16" width="175" height="48" rx="10" fill="#f0fdf4" stroke="#16a34a" strokeWidth="1.5" />
                        <text x="307" y="37" textAnchor="middle" className="fill-slate-900 text-xs font-bold">PDTx Guided (0.4 PWP)</text>
                        <text x="307" y="54" textAnchor="middle" className="fill-emerald-700 text-[11px]">Low wait · Digitally fluent</text>

                        <rect x="220" y="80" width="175" height="48" rx="10" fill="#ecfeff" stroke="#0891b2" strokeWidth="1.5" />
                        <text x="307" y="101" textAnchor="middle" className="fill-slate-900 text-xs font-bold">PDTx + Digital Navigator</text>
                        <text x="307" y="118" textAnchor="middle" className="fill-cyan-700 text-[11px]">Load: {(summary.navigator_caseload_utilization * 100).toFixed(0)}% · -62% attrition</text>

                        <rect x="220" y="144" width="175" height="48" rx="10" fill="#f8fafc" stroke="#475569" strokeWidth="1.5" />
                        <text x="307" y="165" textAnchor="middle" className="fill-slate-900 text-xs font-bold">Step 2 PWP Guided Self-Help</text>
                        <text x="307" y="182" textAnchor="middle" className="fill-slate-600 text-[11px]">Caseload: {(summary.pwp_caseload_utilization * 100).toFixed(0)}%</text>

                        <rect x="465" y="75" width="160" height="60" rx="12" fill="#fffbeb" stroke="#d97706" strokeWidth="1.5" />
                        <text x="545" y="99" textAnchor="middle" className="fill-slate-900 text-xs font-bold">Week-4 Step-Up Gate</text>
                        <text x="545" y="118" textAnchor="middle" className="fill-amber-800 text-[11px] font-semibold">{summary.step_up_count} escalated ({totalStepUpShare}%)</text>

                        <rect x="695" y="75" width="205" height="60" rx="12" fill="#fef2f2" stroke="#dc2626" strokeWidth="1.5" />
                        <text x="797" y="99" textAnchor="middle" className="fill-slate-900 text-xs font-bold">Step-3 High-Intensity CBT</text>
                        <text x="797" y="118" textAnchor="middle" className="fill-rose-700 text-[11px] font-semibold">
                            Panel {(summary.cbt_caseload_utilization * 100).toFixed(0)}% · Hidden {summary.mean_hidden_wait_days.toFixed(1)}d
                        </text>

                        {/* Edges */}
                        <line x1="155" y1="95" x2="215" y2="42" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#arrowHead)" />
                        <line x1="155" y1="105" x2="215" y2="105" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#arrowHead)" />
                        <line x1="155" y1="115" x2="215" y2="168" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#arrowHead)" />
                        <path d="M85,75 Q410,-15 790,72" fill="none" stroke="#64748b" strokeWidth="1.4" strokeDasharray="4 4" markerEnd="url(#arrowHead)" />
                        <text x="455" y="13" textAnchor="middle" className="fill-slate-500 text-[10px]">Direct High-Acuity / PTSD / OCD + Overrides</text>

                        <line x1="395" y1="45" x2="462" y2="95" stroke="#f59e0b" strokeWidth="1.6" markerEnd="url(#arrowWarn)" />
                        <line x1="395" y1="105" x2="462" y2="105" stroke="#f59e0b" strokeWidth="1.6" markerEnd="url(#arrowWarn)" />
                        <line x1="395" y1="168" x2="462" y2="115" stroke="#f59e0b" strokeWidth="1.6" markerEnd="url(#arrowWarn)" />
                        <line x1="625" y1="105" x2="690" y2="105" stroke="#f59e0b" strokeWidth="2" markerEnd="url(#arrowWarn)" />
                    </svg>
                </div>
            </div>

            {/* Bottom Charts: Caseload Trajectories & IMD Subgroup Breakdown */}
            <div className="grid gap-6 lg:grid-cols-2">
                <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                    <h3 className="text-base font-bold text-slate-900">Daily Caseload Panel Utilization Over 365 Days</h3>
                    <p className="text-xs text-slate-500">Tracks PWP, Step-3 CBT, and Digital Navigator caseload saturation under seasonal demand.</p>
                    <div className="mt-4 h-64 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={dailyChartData} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                                <XAxis dataKey="day" tick={{ fontSize: 11 }} />
                                <YAxis domain={[0, 'auto']} unit="%" tick={{ fontSize: 11 }} />
                                <Tooltip />
                                <Legend wrapperStyle={{ fontSize: '12px' }} />
                                <Line type="monotone" dataKey="cbtEffLoadPct" name="CBT Effective Load (Active+Queue %)" stroke="#991b1b" strokeWidth={2.0} strokeDasharray="4 3" dot={false} />
                                <Line type="monotone" dataKey="cbtPct" name="Step-3 CBT Panel (%)" stroke="#dc2626" strokeWidth={2.2} dot={false} />
                                <Line type="monotone" dataKey="pwpPct" name="Step-2 PWP Panel (%)" stroke="#0284c7" strokeWidth={2} dot={false} />
                                <Line type="monotone" dataKey="navPct" name="Navigator Panel (%)" stroke="#0d9488" strokeWidth={2} dot={false} />
                            </LineChart>
                        </ResponsiveContainer>
                    </div>
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                    <h3 className="text-base font-bold text-slate-900">Modality Routing &amp; Recovery Across IMD Tiers</h3>
                    <p className="text-xs text-slate-500">Verifies how Navigator &amp; CBT allocation protects deprived IMD 1–3 recovery vs affluent IMD 8–10.</p>
                    <div className="mt-4 h-64 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={subgroupChartData} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                                <XAxis dataKey="tier" tick={{ fontSize: 11 }} />
                                <YAxis unit="%" tick={{ fontSize: 11 }} />
                                <Tooltip />
                                <Legend wrapperStyle={{ fontSize: '12px' }} />
                                <Bar dataKey="recoveryPct" name="Recovery / Referral (%)" fill="#10b981" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="navigatorPct" name="PDTx Navigator (%)" fill="#0891b2" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="pdtxGuidedPct" name="PDTx Guided (%)" fill="#6366f1" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="cbtPct" name="Direct CBT (%)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </div>
            </div>

            {/* Online Primal-Dual Shadow Price Co-Evolution */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                        <h3 className="text-base font-bold text-slate-900">
                            Online Primal-Dual Shadow Price Co-Evolution (ν_CBT &amp; μ_deprived)
                        </h3>
                        <p className="text-xs text-slate-500">
                            Tracks Halfin-Whitt queue congestion shadow penalty ν_CBT (£) alongside deprived IMD 1–3 equity multiplier μ_deprived (£).
                        </p>
                    </div>
                </div>
                <div className="mt-4 h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                        <ComposedChart data={dailyChartData} margin={{ top: 10, right: 16, left: -4, bottom: 0 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis dataKey="day" tick={{ fontSize: 11 }} />
                            <YAxis yAxisId="queue" tick={{ fontSize: 11 }} />
                            <YAxis yAxisId="equity" orientation="right" tick={{ fontSize: 11 }} />
                            <Tooltip />
                            <Legend wrapperStyle={{ fontSize: '12px' }} />
                            <Area yAxisId="queue" type="monotone" dataKey="nuCbt" name="CBT Queue Dual ν_CBT (£)" fill="#fed7aa" fillOpacity={0.35} stroke="#d97706" strokeWidth={2.2} />
                            <Line yAxisId="queue" type="monotone" dataKey="nuNav" name="Navigator Dual ν_NAV (£)" stroke="#059669" strokeWidth={1.8} strokeDasharray="4 3" dot={false} />
                            <Line yAxisId="equity" type="monotone" dataKey="muDeprived" name="Deprived Equity Dual μ_deprived (£)" stroke="#0284c7" strokeWidth={2.4} dot={false} />
                        </ComposedChart>
                    </ResponsiveContainer>
                </div>
            </div>

            {/* Multi-Scale Patient Micro-Twin (Weekly Kalman Filter & Early Rescue) */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                        <span className="inline-flex items-center gap-1.5 rounded-full bg-cyan-50 px-3 py-1 text-xs font-semibold text-cyan-800">
                            <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                            Multi-Scale Patient Micro-Twin · Weekly Kalman Trajectory Assimilation
                        </span>
                        <h3 className="mt-2 text-base font-bold text-slate-900">
                            Patient-Level PHQ-9 Velocity &amp; Counterfactual Rescue Simulator ({microTwin.patient_id})
                        </h3>
                        <p className="text-xs text-slate-500">
                            Assimilates weekly PHQ-9 scores &amp; SilverCloud IET exposure minutes (73.9 min clinical norm) before Week-4 burnout occurs.
                        </p>
                    </div>
                    {onRunMicroTwin && (
                        <button
                            type="button"
                            onClick={() =>
                                onRunMicroTwin({
                                    patient_id: microTwin.patient_id,
                                    phq9_baseline: 17.0,
                                    imd_decile: 2,
                                    digital_literacy: 0.35,
                                    assigned_arm: 'pdtx_guided',
                                    weekly_phq9: [17.0, 16.5, microWeek2Phq9],
                                    weekly_iet_minutes: [55.0, microWeek1Iet, microWeek2Iet],
                                })
                            }
                            disabled={isLoadingMicroTwin}
                            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-800 disabled:opacity-60"
                        >
                            <RefreshCw className={`h-3.5 w-3.5 ${isLoadingMicroTwin ? 'animate-spin' : ''}`} />
                            Update Patient Micro-Twin
                        </button>
                    )}
                </div>

                <div className="mt-4 grid gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 sm:grid-cols-3">
                    <div>
                        <label htmlFor="micro-w1-iet" className="block text-xs font-semibold text-slate-700">
                            Week-1 IET Dose: {microWeek1Iet} min
                        </label>
                        <input
                            id="micro-w1-iet"
                            type="range"
                            min={0}
                            max={120}
                            step={5}
                            value={microWeek1Iet}
                            onChange={(e) => setMicroWeek1Iet(Number(e.target.value))}
                            className="mt-1 w-full accent-cyan-700"
                        />
                    </div>
                    <div>
                        <label htmlFor="micro-w2-iet" className="block text-xs font-semibold text-slate-700">
                            Week-2 IET Dose: {microWeek2Iet} min
                        </label>
                        <input
                            id="micro-w2-iet"
                            type="range"
                            min={0}
                            max={120}
                            step={5}
                            value={microWeek2Iet}
                            onChange={(e) => setMicroWeek2Iet(Number(e.target.value))}
                            className="mt-1 w-full accent-cyan-700"
                        />
                    </div>
                    <div>
                        <label htmlFor="micro-w2-phq9" className="block text-xs font-semibold text-slate-700">
                            Week-2 Observed PHQ-9: {microWeek2Phq9.toFixed(1)}
                        </label>
                        <input
                            id="micro-w2-phq9"
                            type="range"
                            min={4}
                            max={24}
                            step={0.5}
                            value={microWeek2Phq9}
                            onChange={(e) => setMicroWeek2Phq9(Number(e.target.value))}
                            className="mt-1 w-full accent-cyan-700"
                        />
                    </div>
                </div>

                <div className="mt-4 flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-800">
                    {microTwin.dropout_risk_prob >= 0.4 ? (
                        <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
                    ) : (
                        <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
                    )}
                    <span>
                        <strong>Kalman Decision ({microTwin.recommended_action.replace(/_/g, ' ')}):</strong>{' '}
                        {microTwin.recommended_reason}
                    </span>
                </div>

                <div className="mt-4 grid gap-6 lg:grid-cols-2">
                    <div className="h-64 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <ComposedChart data={microChartData} margin={{ top: 10, right: 12, left: -8, bottom: 0 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                                <XAxis dataKey="week" tick={{ fontSize: 11 }} />
                                <YAxis domain={[0, 27]} tick={{ fontSize: 11 }} />
                                <Tooltip />
                                <Legend wrapperStyle={{ fontSize: '12px' }} />
                                <Area type="monotone" dataKey="ciBase" stackId="micro" stroke="none" fill="transparent" legendType="none" />
                                <Area type="monotone" dataKey="ciSpread" stackId="micro" stroke="none" fill="#cffafe" fillOpacity={0.65} name="Posterior 95% CI" />
                                <Line type="monotone" dataKey="posteriorMean" name="Kalman Posterior PHQ-9" stroke="#0e7490" strokeWidth={2.5} dot={{ r: 3 }} />
                                <Line type="monotone" dataKey="observedPhq9" name="Observed Weekly PHQ-9" stroke="#0f172a" strokeWidth={2} dot={{ r: 4 }} connectNulls={false} />
                            </ComposedChart>
                        </ResponsiveContainer>
                    </div>

                    <div
                        className="overflow-x-auto rounded-xl border border-slate-200"
                        role="region"
                        tabIndex={0}
                        aria-label="Micro-Twin Counterfactual Actions Table"
                    >
                        <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                            <thead className="bg-slate-50 font-semibold text-slate-600">
                                <tr>
                                    <th className="px-3 py-2">Counterfactual Action</th>
                                    <th className="px-3 py-2">Wk-8 PHQ-9</th>
                                    <th className="px-3 py-2">Dropout Risk</th>
                                    <th className="px-3 py-2">ITT Recovery</th>
                                    <th className="px-3 py-2">Expected ENB</th>
                                </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100 bg-white">
                                {microTwin.counterfactual_actions.map((act) => {
                                    const isRec = act.action_key === microTwin.recommended_action;
                                    return (
                                        <tr key={act.action_key} className={isRec ? 'bg-cyan-50/70 font-semibold' : ''}>
                                            <td className="px-3 py-2 text-slate-900">
                                                <div className="inline-flex items-center gap-1.5">
                                                    {isRec ? (
                                                        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-cyan-700" aria-hidden="true" />
                                                    ) : null}
                                                    <span>{act.action_label}</span>
                                                </div>
                                            </td>
                                            <td className="px-3 py-2">{act.expected_phq9_week8.toFixed(1)}</td>
                                            <td className="px-3 py-2">{(act.dropout_risk_prob * 100).toFixed(1)}%</td>
                                            <td className="px-3 py-2">{(act.itt_recovery_prob * 100).toFixed(1)}%</td>
                                            <td className="px-3 py-2">£{act.expected_net_benefit_gbp.toFixed(0)}</td>
                                        </tr>
                                    );
                                })}
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
        </div>
    );
}

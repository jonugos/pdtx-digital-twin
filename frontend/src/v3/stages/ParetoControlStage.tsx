import { useState, useMemo } from 'react';
import {
    ScatterChart,
    Scatter,
    LineChart,
    Line,
    XAxis,
    YAxis,
    ZAxis,
    CartesianGrid,
    Tooltip,
    ResponsiveContainer,
    Legend,
} from 'recharts';
import { Ban, CheckCircle2, Compass, Sliders, Shield } from 'lucide-react';
import type { MOBOResponseV3, PatientRouteExplanationV3 } from '../types';

interface ParetoControlStageProps {
    mobo: MOBOResponseV3;
    routeInspection: PatientRouteExplanationV3;
    isOptimizing: boolean;
    isRouting: boolean;
    onRunMobo: (params: {
        annual_referrals: number;
        total_clinical_fte: number;
        demand_multiplier: number;
        n_init: number;
        n_iter: number;
    }) => void;
    onInspectPatient: (params: {
        phq9_baseline: number;
        gad7_baseline: number;
        imd_decile: number;
        age: number;
        diagnosis: string;
        has_ltc: boolean;
        digital_literacy: number;
        cbt_utilization: number;
        pwp_utilization: number;
        navigator_utilization: number;
        equity_mode_enabled: boolean;
    }) => void;
}

export function ParetoControlStage({
    mobo,
    routeInspection,
    isOptimizing,
    isRouting,
    onRunMobo,
    onInspectPatient,
}: ParetoControlStageProps) {
    // Per-Patient Sandbox Controls
    const [phq9, setPhq9] = useState<number>(15);
    const [gad7, setGad7] = useState<number>(13);
    const [imdDecile, setImdDecile] = useState<number>(2);
    const [age, setAge] = useState<number>(42);
    const [diagnosis, setDiagnosis] = useState<string>('Depression');
    const [hasLtc, setHasLtc] = useState<boolean>(false);
    const [digitalLiteracy, setDigitalLiteracy] = useState<number>(0.36);
    const [cbtUtil, setCbtUtil] = useState<number>(0.88);
    const [equityEnabled, setEquityEnabled] = useState<boolean>(true);

    // MOBO Controls
    const [totalFte, setTotalFte] = useState<number>(14.0);
    const [demandMult, setDemandMult] = useState<number>(1.25);

    const paretoPoints = useMemo(
        () => mobo.evaluations.filter((e) => e.is_pareto).map((e) => ({
            ...e,
            nmbM: Number((e.net_monetary_benefit_gbp / 1_000_000).toFixed(3)),
            parityPct: Number((e.imd_recovery_parity_ratio * 100).toFixed(1)),
        })),
        [mobo.evaluations]
    );

    const dominatedPoints = useMemo(
        () => mobo.evaluations.filter((e) => !e.is_pareto).map((e) => ({
            ...e,
            nmbM: Number((e.net_monetary_benefit_gbp / 1_000_000).toFixed(3)),
            parityPct: Number((e.imd_recovery_parity_ratio * 100).toFixed(1)),
        })),
        [mobo.evaluations]
    );

    const hvData = useMemo(
        () => mobo.hypervolume_trace.map((hv, idx) => ({ step: idx + 1, hypervolume: hv })),
        [mobo.hypervolume_trace]
    );

    const handleInspect = () => {
        onInspectPatient({
            phq9_baseline: phq9,
            gad7_baseline: gad7,
            imd_decile: imdDecile,
            age,
            diagnosis,
            has_ltc: hasLtc,
            digital_literacy: digitalLiteracy,
            cbt_utilization: cbtUtil,
            pwp_utilization: 0.74,
            navigator_utilization: 0.62,
            equity_mode_enabled: equityEnabled,
        });
    };

    return (
        <div className="space-y-6">
            {/* Interactive CE-C3R Per-Patient Counterfactual Router */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
                    <div>
                        <span className="inline-flex items-center gap-1.5 rounded-full bg-violet-50 px-3 py-1 text-xs font-semibold text-violet-700">
                            <Sliders className="h-3.5 w-3.5" />
                            Stage 4 · Per-Patient CE-C3R Explainability &amp; 4D GP-MOBO Pareto Explorer
                        </span>
                        <h2 className="mt-2 text-xl font-bold text-slate-900">
                            Real-Time Primal-Dual Routing Inspector &amp; Exogenous Pareto Frontier
                        </h2>
                        <p className="mt-1 text-sm text-slate-600">
                            Inspect how Mondrian conformal safety masks, Step-Up CBT spillover load, caseload shadow prices ν_k, and equity multipliers μ_g govern each patient&apos;s allocation.
                        </p>
                    </div>
                    <button
                        type="button"
                        onClick={handleInspect}
                        disabled={isRouting}
                        className="inline-flex items-center gap-2 rounded-xl bg-violet-600 px-4 py-2 text-sm font-semibold text-white hover:bg-violet-700 disabled:opacity-60"
                    >
                        <Shield className="h-4 w-4" />
                        {isRouting ? 'Evaluating...' : 'Evaluate Patient Routing'}
                    </button>
                </div>

                {/* Patient & Congestion Sliders */}
                <div className="mt-5 grid gap-4 rounded-xl border border-slate-200 bg-slate-50 p-4 sm:grid-cols-2 lg:grid-cols-4">
                    <div>
                        <div className="flex justify-between text-xs font-semibold text-slate-600">
                            <span>Baseline PHQ-9 / GAD-7</span>
                            <span className="font-mono text-violet-700">{phq9} / {gad7}</span>
                        </div>
                        <input aria-label="PHQ-9 baseline" type="range" min={5} max={27} value={phq9} onChange={(e) => setPhq9(Number(e.target.value))} className="mt-1.5 w-full accent-violet-600" />
                        <input aria-label="GAD-7 baseline" type="range" min={4} max={21} value={gad7} onChange={(e) => setGad7(Number(e.target.value))} className="mt-1 w-full accent-violet-600" />
                    </div>

                    <div>
                        <div className="flex justify-between text-xs font-semibold text-slate-600">
                            <span>UK IMD Decile (1=Deprived)</span>
                            <span className="font-mono text-violet-700">IMD {imdDecile}</span>
                        </div>
                        <input aria-label="IMD decile" type="range" min={1} max={10} value={imdDecile} onChange={(e) => setImdDecile(Number(e.target.value))} className="mt-1.5 w-full accent-violet-600" />
                        <div className="mt-2 flex justify-between text-xs font-semibold text-slate-600">
                            <span>Digital Literacy</span>
                            <span className="font-mono text-violet-700">{digitalLiteracy.toFixed(2)}</span>
                        </div>
                        <input aria-label="Digital literacy" type="range" min={0.10} max={0.95} step={0.05} value={digitalLiteracy} onChange={(e) => setDigitalLiteracy(Number(e.target.value))} className="mt-1 w-full accent-violet-600" />
                    </div>

                    <div>
                        <label htmlFor="dx-select" className="block text-xs font-semibold text-slate-600">
                            Presenting Complaint &amp; Age ({age}y)
                        </label>
                        <select
                            id="dx-select"
                            value={diagnosis}
                            onChange={(e) => setDiagnosis(e.target.value)}
                            className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium"
                        >
                            {['Depression', 'GAD', 'Mixed_AD', 'Panic', 'Social_Anxiety', 'OCD', 'PTSD'].map((dx) => (
                                <option key={dx} value={dx}>{dx.replace('_', ' ')}</option>
                            ))}
                        </select>
                        <div className="mt-2 flex items-center justify-between text-xs">
                            <label className="inline-flex items-center gap-1.5 font-medium text-slate-700">
                                <input type="checkbox" checked={hasLtc} onChange={(e) => setHasLtc(e.target.checked)} />
                                Long-Term Condition
                            </label>
                            <input aria-label="Patient age" type="number" min={18} max={85} value={age} onChange={(e) => setAge(Number(e.target.value))} className="w-16 rounded border border-slate-300 bg-white px-2 py-0.5 text-xs" />
                        </div>
                    </div>

                    <div>
                        <div className="flex justify-between text-xs font-semibold text-slate-600">
                            <span>Step-3 CBT Congestion</span>
                            <span className="font-mono text-rose-700">{(cbtUtil * 100).toFixed(0)}%</span>
                        </div>
                        <input aria-label="CBT congestion" type="range" min={0.40} max={1.15} step={0.04} value={cbtUtil} onChange={(e) => setCbtUtil(Number(e.target.value))} className="mt-1.5 w-full accent-rose-600" />
                        <label className="mt-2.5 inline-flex items-center gap-1.5 text-xs font-semibold text-slate-700">
                            <input type="checkbox" checked={equityEnabled} onChange={(e) => setEquityEnabled(e.target.checked)} />
                            Enable Equity Dual μ_g(t) &amp; Conformal Shield
                        </label>
                    </div>
                </div>

                {/* Arm Decomposition Table */}
                <div className="mt-5 overflow-x-auto">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-xl bg-violet-50 px-4 py-2.5 text-xs">
                        <div>
                            <span className="font-semibold text-violet-900">Selected Arm:</span>{' '}
                            <span className="rounded bg-violet-700 px-2 py-0.5 font-mono font-bold text-white uppercase">
                                {routeInspection.chosen_arm}
                            </span>
                            <span className="ml-3 text-slate-600">
                                Stratum: <strong className="text-slate-800">{routeInspection.patient.mondrian_stratum}</strong> · Baseline EQ-5D-3L: <strong>{routeInspection.baseline_eq5d3l}</strong>
                            </span>
                        </div>
                        <div className="font-mono text-slate-700">
                            ν_CBT=£{routeInspection.explanation.dual_prices.nu_cbt ?? 0} · μ_deprived=£{routeInspection.explanation.dual_prices.mu_deprived ?? 0}
                        </div>
                    </div>

                    <div
                        tabIndex={0}
                        role="region"
                        aria-label="CE-C3R Per-Arm Index Decomposition"
                        className="responsive-table-wrapper mt-3"
                    >
                        <table className="min-w-full divide-y divide-slate-200 text-xs">
                            <thead className="bg-slate-50 text-left font-semibold text-slate-600">
                                <tr>
                                    <th scope="col" className="px-3 py-2">Modality</th>
                                    <th scope="col" className="px-3 py-2">Conformal Shield</th>
                                    <th scope="col" className="px-3 py-2">Eff. Recovery (90% CI)</th>
                                    <th scope="col" className="px-3 py-2">Step-Up CBT Load</th>
                                    <th scope="col" className="px-3 py-2">Wait Est.</th>
                                    <th scope="col" className="px-3 py-2">Clinical NMB</th>
                                    <th scope="col" className="px-3 py-2">Shadow Penalty</th>
                                    <th scope="col" className="px-3 py-2">Equity Boost</th>
                                    <th scope="col" className="px-3 py-2">CE-C3R Index</th>
                                </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100">
                                {routeInspection.explanation.arms.map((arm) => {
                                    const isWinner = arm.arm === routeInspection.chosen_arm;
                                    const rowClass = isWinner
                                        ? 'row-winner bg-emerald-50/70 font-semibold'
                                        : !arm.safe
                                          ? 'row-masked bg-rose-50/50 text-slate-500'
                                          : '';
                                    return (
                                        <tr key={arm.arm} className={rowClass}>
                                            <th scope="row" className="px-3 py-2.5 font-mono text-slate-900">
                                                {arm.arm}
                                            </th>
                                            <td data-label="Conformal Shield" className="px-3 py-2.5">
                                                {arm.safe ? (
                                                    <span className="inline-flex items-center gap-1 rounded-full border border-emerald-300 bg-emerald-100 px-2 py-0.5 text-[11px] font-semibold text-emerald-800">
                                                        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                                                        SAFE
                                                    </span>
                                                ) : (
                                                    <span
                                                        className="inline-flex items-center gap-1 rounded-full border border-rose-300 bg-rose-100 px-2 py-0.5 text-[11px] font-semibold text-rose-800"
                                                        title={arm.mask_reason || ''}
                                                    >
                                                        <Ban className="h-3 w-3" aria-hidden="true" />
                                                        MASKED
                                                    </span>
                                                )}
                                            </td>
                                            <td data-label="Eff. Recovery (90% CI)" className="px-3 py-2.5">
                                                {(arm.pred_recovery * 100).toFixed(1)}% <span className="text-[11px] text-slate-400">[{arm.conformal_recovery_ci[0].toFixed(2)}, {arm.conformal_recovery_ci[1].toFixed(2)}]</span>
                                            </td>
                                            <td data-label="Step-Up CBT Load" className="px-3 py-2.5 font-mono">{arm.expected_cbt_load_units.toFixed(2)} slots</td>
                                            <td data-label="Wait Est." className="px-3 py-2.5">{arm.estimated_wait_days.toFixed(1)}d</td>
                                            <td data-label="Clinical NMB" className="px-3 py-2.5">£{arm.clinical_nmb_gbp.toLocaleString()}</td>
                                            <td data-label="Shadow Penalty" className="px-3 py-2.5 text-rose-700">-£{arm.shadow_price_penalty_gbp.toLocaleString()}</td>
                                            <td data-label="Equity Boost" className="px-3 py-2.5 text-emerald-700">+£{arm.equity_dual_boost_gbp.toLocaleString()}</td>
                                            <td data-label="CE-C3R Index" className="px-3 py-2.5 font-mono font-bold text-slate-900">{arm.total_ce_c3r_index.toLocaleString()}</td>
                                        </tr>
                                    );
                                })}
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>

            {/* 4D GP-MOBO Pareto Explorer */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
                    <div className="flex items-start gap-2.5">
                        <Compass className="mt-0.5 h-5 w-5 text-sky-600" />
                        <div>
                            <h3 className="text-base font-bold text-slate-900">
                                GP-MOBO (qEHVI) 4-Objective Pareto Frontier Over Exogenous Levers
                            </h3>
                            <p className="text-xs text-slate-500">
                                Optimizes PWP/CBT split, Navigator FTE, review week, target utilization &amp; equity slack without leaking endogenous outcomes as levers.
                            </p>
                        </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-3">
                        <div className="flex items-center gap-2 text-xs">
                            <span className="font-semibold text-slate-600">Total FTE:</span>
                            <input
                                aria-label="Total clinical FTE"
                                type="number"
                                min={8}
                                max={24}
                                step={1}
                                value={totalFte}
                                onChange={(e) => setTotalFte(Number(e.target.value))}
                                className="w-16 rounded-lg border border-slate-300 px-2 py-1 text-xs"
                            />
                        </div>
                        <div className="flex items-center gap-2 text-xs">
                            <span className="font-semibold text-slate-600">Surge:</span>
                            <input
                                aria-label="MOBO demand multiplier"
                                type="number"
                                min={0.9}
                                max={1.6}
                                step={0.05}
                                value={demandMult}
                                onChange={(e) => setDemandMult(Number(e.target.value))}
                                className="w-16 rounded-lg border border-slate-300 px-2 py-1 text-xs"
                            />
                        </div>
                        <button
                            type="button"
                            onClick={() =>
                                onRunMobo({
                                    annual_referrals: 1800,
                                    total_clinical_fte: totalFte,
                                    demand_multiplier: demandMult,
                                    n_init: 6,
                                    n_iter: 4,
                                })
                            }
                            disabled={isOptimizing}
                            className="rounded-xl bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-700 disabled:opacity-60"
                        >
                            {isOptimizing ? 'Running GP-EHVI...' : 'Run GP-MOBO Optimization'}
                        </button>
                    </div>
                </div>

                <div className="mt-5 grid gap-6 lg:grid-cols-2">
                    <div className="h-64 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <ScatterChart margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                                <XAxis type="number" dataKey="cvar90_wait_days" name="CVaR90 Wait" unit="d" tick={{ fontSize: 11 }} />
                                <YAxis type="number" dataKey="parityPct" name="IMD Parity" unit="%" tick={{ fontSize: 11 }} />
                                <ZAxis type="number" dataKey="nmbM" range={[60, 260]} name="NMB (£M)" />
                                <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                                <Legend wrapperStyle={{ fontSize: '12px' }} />
                                <Scatter name="Dominated Candidates" data={dominatedPoints} fill="#94a3b8" />
                                <Scatter name="Non-Dominated Pareto Frontier" data={paretoPoints} fill="#0284c7" />
                            </ScatterChart>
                        </ResponsiveContainer>
                    </div>

                    <div className="h-64 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={hvData} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                                <XAxis dataKey="step" tick={{ fontSize: 11 }} />
                                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                                <Tooltip />
                                <Legend wrapperStyle={{ fontSize: '12px' }} />
                                <Line type="monotone" dataKey="hypervolume" name="Normalized 4D Hypervolume" stroke="#10b981" strokeWidth={2.5} />
                            </LineChart>
                        </ResponsiveContainer>
                    </div>
                </div>

                {/* Recommended Operating Points */}
                <div className="mt-4 grid gap-3 md:grid-cols-3">
                    {[
                        { title: 'Best Balanced Compromise', item: mobo.best_balanced, tone: 'border-sky-200 bg-sky-50/70' },
                        { title: 'Maximum Equity Parity', item: mobo.best_equity, tone: 'border-emerald-200 bg-emerald-50/70' },
                        { title: 'Peak Net Monetary Benefit', item: mobo.best_value, tone: 'border-indigo-200 bg-indigo-50/70' },
                    ].map(({ title, item, tone }) => (
                        <div key={title} className={`rounded-xl border p-3.5 text-xs ${tone}`}>
                            <p className="font-bold text-slate-900">{title}</p>
                            <p className="mt-1 text-slate-700">
                                PWP {item.levers.pwp_fte} FTE · CBT {item.levers.cbt_fte} FTE · Nav {item.levers.navigator_fte} FTE · ρ*={item.levers.target_utilization}
                            </p>
                            <p className="mt-1 font-mono font-semibold text-slate-900">
                                CVaR₉₀ {item.cvar90_wait_days}d · NMB £{(item.net_monetary_benefit_gbp / 1e6).toFixed(2)}M · Parity {(item.imd_recovery_parity_ratio * 100).toFixed(1)}%
                            </p>
                        </div>
                    ))}
                </div>
            </div>
        </div>
    );
}

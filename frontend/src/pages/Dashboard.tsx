import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import {
    Activity,
    AlertTriangle,
    CheckCircle2,
    Compass,
    GitBranch,
    RefreshCw,
    ShieldCheck,
    Wifi,
    WifiOff,
} from 'lucide-react';
import { v3Api } from '../v3/apiClient';
import {
    OFFLINE_BENCHMARKS_SNAPSHOT,
    OFFLINE_CAUSAL_SNAPSHOT,
    OFFLINE_CLOSED_LOOP_SNAPSHOT,
    OFFLINE_EVIDENCE_SAMPLE,
    OFFLINE_ICB_SNAPSHOT,
    OFFLINE_LEDGER_SNAPSHOT,
    OFFLINE_MICRO_TWIN_SNAPSHOT,
    OFFLINE_MOBO_SNAPSHOT,
    OFFLINE_OPE_SNAPSHOT,
    OFFLINE_PF_SNAPSHOT,
    OFFLINE_ROUTE_SNAPSHOT,
    OFFLINE_SIM_SNAPSHOT,
} from '../v3/fallbackSnapshots';
import type {
    CausalLabResponse,
    ClosedLoopTwinResponse,
    CockpitStageId,
    EvidenceRecordV3,
    GovernanceLedgerResponseV3,
    ICBProfilesPayload,
    MOBOResponseV3,
    OPEGateResponseV3,
    ParticleFilterResponse,
    PatientMicroTwinResponse,
    PatientRouteExplanationV3,
    PublicationBenchmarksResponseV3,
    RoutingMode,
    SimulationRunV3Response,
} from '../v3/types';
import { ObservatoryStage } from '../v3/stages/ObservatoryStage';
import { PathwayTwinStage } from '../v3/stages/PathwayTwinStage';
import { CausalSafetyStage } from '../v3/stages/CausalSafetyStage';
import { ParetoControlStage } from '../v3/stages/ParetoControlStage';
import { GovernanceStage } from '../v3/stages/GovernanceStage';

interface StageTabDef {
    id: CockpitStageId;
    stepNum: string;
    label: string;
    shortDesc: string;
    icon: typeof Activity;
}

const COCKPIT_STAGES: StageTabDef[] = [
    {
        id: 'observatory',
        stepNum: '01',
        label: 'Observatory & Calibration',
        shortDesc: 'NHS ICBs, MHSDS Particle Filter & Evidence',
        icon: Activity,
    },
    {
        id: 'pathway',
        stepNum: '02',
        label: 'Pathway Twin (DES)',
        shortDesc: 'Caseload Panels, Hidden Waits & Step-Up',
        icon: GitBranch,
    },
    {
        id: 'causal',
        stepNum: '03',
        label: 'Causal & Safety Lab',
        shortDesc: 'DR Debiasing, Mondrian Conformal & BOCPD',
        icon: ShieldCheck,
    },
    {
        id: 'pareto',
        stepNum: '04',
        label: 'Pareto & CE-C3R Control',
        shortDesc: '4-Obj GP-MOBO & Dual-Priced Patient Router',
        icon: Compass,
    },
    {
        id: 'governance',
        stepNum: '05',
        label: 'OPE & Governance',
        shortDesc: 'Betting e-Process Gate, Ledger & Benchmarks',
        icon: CheckCircle2,
    },
];

const VALID_STAGES = new Set<CockpitStageId>([
    'observatory',
    'pathway',
    'causal',
    'pareto',
    'governance',
]);

function resolveStageFromSearch(search: string, pathname: string): CockpitStageId {
    const params = new URLSearchParams(search);
    const explicitStage = params.get('stage');
    if (explicitStage && VALID_STAGES.has(explicitStage as CockpitStageId)) {
        return explicitStage as CockpitStageId;
    }

    const legacyStep = params.get('step');
    if (legacyStep === 'evidence') return 'observatory';
    if (legacyStep === 'simulate') return 'pathway';
    if (legacyStep === 'results') return 'pareto';
    if (legacyStep === 'decide') return 'governance';

    const legacyTab = params.get('tab');
    if (legacyTab === 'data' || pathname.endsWith('/data')) return 'observatory';
    if (pathname.endsWith('/analytics')) return 'pareto';
    if (pathname.endsWith('/science')) return 'causal';

    return 'observatory';
}

export default function Dashboard() {
    const location = useLocation();
    const navigate = useNavigate();

    const activeStage = useMemo(
        () => resolveStageFromSearch(location.search, location.pathname),
        [location.search, location.pathname]
    );

    const [isLiveConnected, setIsLiveConnected] = useState<boolean>(false);
    const [isInitializing, setIsInitializing] = useState<boolean>(false);
    const [actionError, setActionError] = useState<string | null>(null);

    // Stage 1 state
    const [evidenceRecords, setEvidenceRecords] = useState<EvidenceRecordV3[]>(OFFLINE_EVIDENCE_SAMPLE);
    const [icbData, setIcbData] = useState<ICBProfilesPayload>(OFFLINE_ICB_SNAPSHOT);
    const [selectedIcbCode, setSelectedIcbCode] = useState<string>(
        OFFLINE_ICB_SNAPSHOT.icb_profiles[0]?.org_code ?? 'QOX'
    );
    const [particleFilter, setParticleFilter] = useState<ParticleFilterResponse>(OFFLINE_PF_SNAPSHOT);
    const [isLoadingPf, setIsLoadingPf] = useState<boolean>(false);
    const [closedLoopTwin, setClosedLoopTwin] = useState<ClosedLoopTwinResponse>(
        OFFLINE_CLOSED_LOOP_SNAPSHOT
    );
    const [isLoadingClosedLoop, setIsLoadingClosedLoop] = useState<boolean>(false);

    // Stage 2 state
    const [simulation, setSimulation] = useState<SimulationRunV3Response>(OFFLINE_SIM_SNAPSHOT);
    const [isRunningSim, setIsRunningSim] = useState<boolean>(false);
    const [microTwin, setMicroTwin] = useState<PatientMicroTwinResponse>(
        OFFLINE_MICRO_TWIN_SNAPSHOT
    );
    const [isLoadingMicroTwin, setIsLoadingMicroTwin] = useState<boolean>(false);
    const [lastFteAllocation, setLastFteAllocation] = useState<{
        pwp_fte: number;
        cbt_fte: number;
        navigator_fte: number;
    }>({ pwp_fte: 14, cbt_fte: 10, navigator_fte: 4 });

    // Stage 3 state
    const [causalLab, setCausalLab] = useState<CausalLabResponse>(OFFLINE_CAUSAL_SNAPSHOT);
    const [isLoadingCausal, setIsLoadingCausal] = useState<boolean>(false);

    // Stage 4 state
    const [mobo, setMobo] = useState<MOBOResponseV3>(OFFLINE_MOBO_SNAPSHOT);
    const [routeInspection, setRouteInspection] =
        useState<PatientRouteExplanationV3>(OFFLINE_ROUTE_SNAPSHOT);
    const [isOptimizingMobo, setIsOptimizingMobo] = useState<boolean>(false);
    const [isRoutingPatient, setIsRoutingPatient] = useState<boolean>(false);

    // Stage 5 state
    const [opeGate, setOpeGate] = useState<OPEGateResponseV3>(OFFLINE_OPE_SNAPSHOT);
    const [candidateMode, setCandidateMode] = useState<RoutingMode>('ce_c3t_full');
    const [ledger, setLedger] = useState<GovernanceLedgerResponseV3>(OFFLINE_LEDGER_SNAPSHOT);
    const [benchmarks, setBenchmarks] =
        useState<PublicationBenchmarksResponseV3>(OFFLINE_BENCHMARKS_SNAPSHOT);
    const [isEvaluatingGate, setIsEvaluatingGate] = useState<boolean>(false);
    const [isMutatingLedger, setIsMutatingLedger] = useState<boolean>(false);

    const bootstrapLiveTwin = useCallback(async () => {
        setIsInitializing(true);
        setActionError(null);
        try {
            const [evRes, icbRes, ledgerRes, benchRes, pfRes] = await Promise.all([
                v3Api.getEvidenceRegistry(),
                v3Api.getIcbProfiles(50),
                v3Api.getGovernanceLedger(),
                v3Api.getPublicationBenchmarks(),
                v3Api.runParticleFilter(200, 42),
            ]);

            setEvidenceRecords(evRes.records);
            setIcbData(icbRes);
            if (icbRes.icb_profiles.length > 0) {
                setSelectedIcbCode((prev) =>
                    icbRes.icb_profiles.some((p) => p.org_code === prev) ? prev : icbRes.icb_profiles[0].org_code
                );
            }
            setLedger(ledgerRes);
            setBenchmarks(benchRes);
            setParticleFilter(pfRes);
            setIsLiveConnected(true);
        } catch {
            // Retain validated offline snapshots seamlessly when API is offline
            setIsLiveConnected(false);
        } finally {
            setIsInitializing(false);
        }
    }, []);

    useEffect(() => {
        void bootstrapLiveTwin();
    }, [bootstrapLiveTwin]);

    const tabButtonRefs = useRef<Partial<Record<CockpitStageId, HTMLButtonElement | null>>>({});

    useEffect(() => {
        const activeButton = tabButtonRefs.current[activeStage];
        activeButton?.scrollIntoView?.({ block: 'nearest', inline: 'nearest' });
    }, [activeStage]);

    const handleSelectStage = (stageId: CockpitStageId) => {
        const params = new URLSearchParams(location.search);
        params.delete('step');
        params.delete('tab');
        params.set('stage', stageId);
        navigate({ pathname: '/', search: params.toString() });
    };

    const handleTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, currentIdx: number) => {
        let nextIdx: number | null = null;
        if (event.key === 'ArrowRight') {
            nextIdx = (currentIdx + 1) % COCKPIT_STAGES.length;
        } else if (event.key === 'ArrowLeft') {
            nextIdx = (currentIdx - 1 + COCKPIT_STAGES.length) % COCKPIT_STAGES.length;
        } else if (event.key === 'Home') {
            nextIdx = 0;
        } else if (event.key === 'End') {
            nextIdx = COCKPIT_STAGES.length - 1;
        }
        if (nextIdx !== null) {
            event.preventDefault();
            const target = COCKPIT_STAGES[nextIdx];
            handleSelectStage(target.id);
            tabButtonRefs.current[target.id]?.focus();
        }
    };

    const handleSelectIcb = async (orgCode: string) => {
        setSelectedIcbCode(orgCode);
        if (!isLiveConnected) return;
        try {
            const profile = await v3Api.getIcbProfile(orgCode);
            setIcbData((prev) => ({
                ...prev,
                icb_profiles: prev.icb_profiles.some((p) => p.org_code === profile.org_code)
                    ? prev.icb_profiles.map((p) => (p.org_code === profile.org_code ? profile : p))
                    : [profile, ...prev.icb_profiles],
            }));
        } catch (err) {
            setActionError(err instanceof Error ? err.message : 'Failed to fetch ICB profile.');
        }
    };

    const handleRunParticleFilter = async (nParticles: number) => {
        setIsLoadingPf(true);
        setActionError(null);
        try {
            const res = await v3Api.runParticleFilter(nParticles, 42);
            setParticleFilter(res);
            setIsLiveConnected(true);
        } catch (err) {
            setActionError(
                err instanceof Error
                    ? `Particle filter fallback retained: ${err.message}`
                    : 'Particle filter requires live FastAPI :8010.'
            );
        } finally {
            setIsLoadingPf(false);
        }
    };

    const handleRunClosedLoopTwin = async (nEpochs = 12) => {
        setIsLoadingClosedLoop(true);
        setActionError(null);
        try {
            const res = await v3Api.runClosedLoopTwin({ n_epochs: nEpochs, seed: 42 });
            setClosedLoopTwin(res);
            setIsLiveConnected(true);
        } catch (err) {
            setActionError(
                err instanceof Error
                    ? `Closed-loop twin fallback retained: ${err.message}`
                    : 'Closed-loop twin requires live FastAPI :8010.'
            );
        } finally {
            setIsLoadingClosedLoop(false);
        }
    };

    const handleRunMicroTwin = async (payload: {
        patient_id?: string;
        phq9_baseline: number;
        imd_decile: number;
        digital_literacy: number;
        assigned_arm: string;
        weekly_phq9: Array<number | null>;
        weekly_iet_minutes: number[];
    }) => {
        setIsLoadingMicroTwin(true);
        setActionError(null);
        try {
            const res = await v3Api.runPatientMicroTwin(payload);
            setMicroTwin(res);
            setIsLiveConnected(true);
        } catch (err) {
            setActionError(
                err instanceof Error
                    ? `Micro-twin fallback retained: ${err.message}`
                    : 'Patient micro-twin requires live FastAPI :8010.'
            );
        } finally {
            setIsLoadingMicroTwin(false);
        }
    };

    const handleRunSimulation = async (params: {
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
    }) => {
        setIsRunningSim(true);
        setActionError(null);
        setLastFteAllocation({
            pwp_fte: params.pwp_fte,
            cbt_fte: params.cbt_fte,
            navigator_fte: params.navigator_fte,
        });
        try {
            const res = await v3Api.runSimulation({
                ...params,
                simulation_days: 365,
                icb_org_code: selectedIcbCode,
                seed: 42,
            });
            setSimulation(res);
            setIsLiveConnected(true);
        } catch (err) {
            setActionError(
                err instanceof Error
                    ? `SimPy DES endpoint unreachable (${err.message}); displaying offline snapshot.`
                    : 'SimPy DES endpoint unreachable.'
            );
        } finally {
            setIsRunningSim(false);
        }
    };

    const handleEvaluateCausal = async (params: {
        n_referrals_obs: number;
        conformal_alpha: number;
        drift_jump_magnitude: number;
    }) => {
        setIsLoadingCausal(true);
        setActionError(null);
        try {
            const res = await v3Api.evaluateCausalSafetyLab({
                ...params,
                seed: 42,
            });
            setCausalLab(res);
            setIsLiveConnected(true);
        } catch (err) {
            setActionError(
                err instanceof Error
                    ? `Causal & Safety Lab endpoint unreachable (${err.message}).`
                    : 'Causal & Safety Lab endpoint unreachable.'
            );
        } finally {
            setIsLoadingCausal(false);
        }
    };

    const handleRunMobo = async (params: {
        annual_referrals: number;
        total_clinical_fte: number;
        demand_multiplier: number;
        n_init: number;
        n_iter: number;
    }) => {
        setIsOptimizingMobo(true);
        setActionError(null);
        try {
            const res = await v3Api.runParetoMobo({
                ...params,
                icb_org_code: selectedIcbCode,
            });
            setMobo(res);
            setIsLiveConnected(true);
        } catch (err) {
            setActionError(
                err instanceof Error
                    ? `GP-MOBO endpoint unreachable (${err.message}).`
                    : 'GP-MOBO endpoint unreachable.'
            );
        } finally {
            setIsOptimizingMobo(false);
        }
    };

    const handleInspectPatient = async (params: {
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
    }) => {
        setIsRoutingPatient(true);
        setActionError(null);
        try {
            const res = await v3Api.inspectPatientRouting(params);
            setRouteInspection(res);
            setIsLiveConnected(true);
        } catch (err) {
            setActionError(
                err instanceof Error
                    ? `CE-C3R inspection unreachable (${err.message}).`
                    : 'CE-C3R inspection unreachable.'
            );
        } finally {
            setIsRoutingPatient(false);
        }
    };

    const handleRunGate = async (mode: RoutingMode) => {
        setIsEvaluatingGate(true);
        setActionError(null);
        setCandidateMode(mode);
        try {
            const res = await v3Api.runOpeGate({
                candidate_label: mode === 'ce_c3t_full' ? 'CE-C3T Full Policy' : mode,
                candidate_mode: mode,
                annual_referrals: 2000,
                pwp_fte: lastFteAllocation.pwp_fte,
                cbt_fte: lastFteAllocation.cbt_fte,
                navigator_fte: lastFteAllocation.navigator_fte,
                alpha_gate: 0.05,
                min_imd_parity: 0.8,
                max_cvar90_wait_days: 70,
                demand_multiplier: 1.0,
            });
            setOpeGate(res);
            setIsLiveConnected(true);
        } catch (err) {
            setActionError(
                err instanceof Error
                    ? `OPE e-Process gate unreachable (${err.message}).`
                    : 'OPE e-Process gate unreachable.'
            );
        } finally {
            setIsEvaluatingGate(false);
        }
    };

    const handlePromote = async (signedOffBy: string, policyLabel: string) => {
        setIsMutatingLedger(true);
        setActionError(null);
        try {
            const res = await v3Api.promotePolicy({
                policy_label: policyLabel,
                routing_mode: candidateMode,
                signed_off_by: signedOffBy,
                e_value: opeGate.final_e_value,
                dr_nmb_gain_gbp: opeGate.dr_nmb_gain_gbp,
                pwp_fte: lastFteAllocation.pwp_fte,
                cbt_fte: lastFteAllocation.cbt_fte,
                navigator_fte: lastFteAllocation.navigator_fte,
            });
            setLedger((prev) => ({
                ...prev,
                active_policy: res.active_policy,
                total_versions: res.entries.length,
                entries: res.entries,
            }));
            setIsLiveConnected(true);
        } catch (err) {
            setActionError(
                err instanceof Error ? `Promotion failed: ${err.message}` : 'Promotion failed.'
            );
        } finally {
            setIsMutatingLedger(false);
        }
    };

    const handleRollback = async (operator: string) => {
        setIsMutatingLedger(true);
        setActionError(null);
        try {
            const res = await v3Api.rollbackPolicy({ operator });
            setLedger((prev) => ({
                ...prev,
                active_policy: res.active_policy,
                total_versions: res.entries.length,
                entries: res.entries,
            }));
            setIsLiveConnected(true);
        } catch (err) {
            setActionError(
                err instanceof Error ? `Rollback failed: ${err.message}` : 'Rollback failed.'
            );
        } finally {
            setIsMutatingLedger(false);
        }
    };

    const activeStageMeta =
        COCKPIT_STAGES.find((stage) => stage.id === activeStage) ?? COCKPIT_STAGES[0];
    const selectedIcb =
        icbData.icb_profiles.find((p) => p.org_code === selectedIcbCode) ?? icbData.icb_profiles[0];

    return (
        <div className="min-h-screen bg-slate-50 text-slate-900">
            {/* Executive Scientific Header */}
            <header className="border-b border-slate-200 bg-white">
                <div className="mx-auto max-w-7xl px-4 py-4 sm:px-6 lg:px-8">
                    <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
                        <div>
                            <div className="flex flex-wrap items-center gap-2">
                                <span className="rounded-lg bg-slate-900 px-2.5 py-1 text-xs font-bold tracking-wide text-white">
                                    CE-C3T · Twin
                                </span>
                                <h1 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl">
                                    CarePath Adaptive Digital Twin
                                </h1>
                                {isLiveConnected ? (
                                    <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-700 ring-1 ring-emerald-200">
                                        <Wifi className="h-3.5 w-3.5" />
                                        Live FastAPI + SimPy Twin (:8010)
                                    </span>
                                ) : (
                                    <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-800 ring-1 ring-amber-200">
                                        <WifiOff className="h-3.5 w-3.5" />
                                        Offline Snapshot Preview — Start FastAPI :8010 for Live Execution
                                    </span>
                                )}
                            </div>
                            <p className="mt-1 text-sm text-slate-600">
                                Congestion- &amp; Equity-Aware Causal Contextual Digital Twin for NHS Stepped-Care &amp; Multi-Tier Operations
                            </p>
                        </div>

                        <div className="flex flex-wrap items-center gap-3">
                            <div className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs">
                                <span className="block text-[11px] font-medium text-slate-500">
                                    Active Policy
                                </span>
                                <span className="font-semibold text-slate-900">
                                    {ledger.active_policy.policy_label}
                                </span>
                            </div>
                            {selectedIcb && (
                                <div className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs">
                                    <span className="block text-[11px] font-medium text-slate-500">
                                        Calibrated ICB
                                    </span>
                                    <span className="font-semibold text-slate-900">
                                        {selectedIcb.org_code} · {(selectedIcb.recovery_rate * 100).toFixed(1)}% Rec
                                    </span>
                                </div>
                            )}
                            <button
                                type="button"
                                onClick={() => void bootstrapLiveTwin()}
                                disabled={isInitializing}
                                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 shadow-sm hover:bg-slate-50 disabled:opacity-60"
                            >
                                <RefreshCw className={`h-3.5 w-3.5 ${isInitializing ? 'animate-spin' : ''}`} />
                                {isLiveConnected ? 'Sync Live State' : 'Reconnect Live Twin'}
                            </button>
                        </div>
                    </div>

                    {/* 5-Stage Single-Row Scrollable Navigation Bar */}
                    <nav
                        aria-label="CE-C3T Cockpit Stages"
                        role="tablist"
                        className="stage-tablist mt-4"
                    >
                        {COCKPIT_STAGES.map((stage, idx) => {
                            const Icon = stage.icon;
                            const isActive = stage.id === activeStage;
                            return (
                                <button
                                    key={stage.id}
                                    id={`stage-tab-${stage.id}`}
                                    ref={(el) => {
                                        tabButtonRefs.current[stage.id] = el;
                                    }}
                                    type="button"
                                    role="tab"
                                    aria-selected={isActive}
                                    aria-controls={`stage-panel-${stage.id}`}
                                    onClick={() => handleSelectStage(stage.id)}
                                    onKeyDown={(e) => handleTabKeyDown(e, idx)}
                                    className={`flex items-start gap-2.5 rounded-xl border p-3 text-left transition ${
                                        isActive
                                            ? 'border-slate-900 bg-slate-900 text-white shadow-sm'
                                            : 'border-slate-200 bg-slate-50/70 text-slate-700 hover:border-slate-300 hover:bg-white'
                                    }`}
                                >
                                    <Icon
                                        className={`mt-0.5 h-4 w-4 shrink-0 ${
                                            isActive ? 'text-emerald-400' : 'text-slate-500'
                                        }`}
                                    />
                                    <div className="min-w-0">
                                        <div className="flex items-center gap-1.5 text-xs font-bold">
                                            <span className={isActive ? 'text-emerald-300' : 'text-slate-400'}>
                                                {stage.stepNum}
                                            </span>
                                            <span className="truncate">{stage.label}</span>
                                        </div>
                                        <p
                                            className={`mt-0.5 truncate text-[11px] ${
                                                isActive ? 'text-slate-300' : 'text-slate-500'
                                            }`}
                                        >
                                            {stage.shortDesc}
                                        </p>
                                    </div>
                                </button>
                            );
                        })}
                    </nav>
                </div>
            </header>

            {/* Main Stage Viewport */}
            <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
                {actionError && (
                    <div
                        role="alert"
                        className="mb-4 flex items-center justify-between gap-3 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs font-medium text-amber-900"
                    >
                        <div className="flex items-center gap-2">
                            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-700" />
                            <span>{actionError}</span>
                        </div>
                        <button
                            type="button"
                            onClick={() => setActionError(null)}
                            className="font-semibold text-amber-900 underline"
                        >
                            Dismiss
                        </button>
                    </div>
                )}

                <div className="mb-4 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                    <span>
                        Active Stage: <strong className="text-slate-800">{activeStageMeta.label}</strong>
                    </span>
                    <span>
                        Twin Snapshot · CVaR₉₀ Wait: <strong>{simulation.summary.cvar90_wait_days.toFixed(1)}d</strong> · IMD Parity:{' '}
                        <strong>{simulation.summary.imd_recovery_parity_ratio.toFixed(3)}</strong> · NMB:{' '}
                        <strong>£{(simulation.summary.net_monetary_benefit_gbp / 1_000_000).toFixed(2)}M</strong> · Confounding Γ*:{' '}
                        <strong>{(causalLab.gamma_sensitivity?.breakdown_gamma_star ?? opeGate.breakdown_gamma_star ?? 2.63).toFixed(2)}</strong>
                    </span>
                </div>

                <div
                    id={`stage-panel-${activeStage}`}
                    role="tabpanel"
                    aria-labelledby={`stage-tab-${activeStage}`}
                    tabIndex={0}
                >
                    {activeStage === 'observatory' && (
                        <ObservatoryStage
                            icbData={icbData}
                            selectedIcbCode={selectedIcbCode}
                            onSelectIcb={(code) => void handleSelectIcb(code)}
                            particleFilter={particleFilter}
                            closedLoopTwin={closedLoopTwin}
                            evidenceRecords={evidenceRecords}
                            onRunParticleFilter={(n) => void handleRunParticleFilter(n)}
                            onRunClosedLoopTwin={(epochs) => void handleRunClosedLoopTwin(epochs)}
                            isLoadingPf={isLoadingPf}
                            isLoadingClosedLoop={isLoadingClosedLoop}
                        />
                    )}

                    {activeStage === 'pathway' && (
                        <PathwayTwinStage
                            simulation={simulation}
                            isRunning={isRunningSim}
                            onRunSimulation={(params) => void handleRunSimulation(params)}
                            microTwin={microTwin}
                            isLoadingMicroTwin={isLoadingMicroTwin}
                            onRunMicroTwin={(payload) => void handleRunMicroTwin(payload)}
                        />
                    )}

                    {activeStage === 'causal' && (
                        <CausalSafetyStage
                            causalLab={causalLab}
                            isLoading={isLoadingCausal}
                            onEvaluate={(params) => void handleEvaluateCausal(params)}
                        />
                    )}

                    {activeStage === 'pareto' && (
                        <ParetoControlStage
                            mobo={mobo}
                            routeInspection={routeInspection}
                            isOptimizing={isOptimizingMobo}
                            isRouting={isRoutingPatient}
                            onRunMobo={(params) => void handleRunMobo(params)}
                            onInspectPatient={(params) => void handleInspectPatient(params)}
                        />
                    )}

                    {activeStage === 'governance' && (
                        <GovernanceStage
                            opeGate={opeGate}
                            ledger={ledger}
                            benchmarks={benchmarks}
                            isEvaluatingGate={isEvaluatingGate}
                            isMutatingLedger={isMutatingLedger}
                            onRunGate={(mode) => void handleRunGate(mode)}
                            onPromote={(by, label) => void handlePromote(by, label)}
                            onRollback={(op) => void handleRollback(op)}
                        />
                    )}
                </div>
            </main>

            <footer className="border-t border-slate-200 bg-white/80 py-4 text-center text-xs text-slate-500">
                CarePath Adaptive Digital Twin (CE-C3T) · NHS Talking Therapies (42 ICBs) · MHSDS Particle Assimilation · DR-CATE + Mondrian Conformal + BOCPD · Primal-Dual Lyapunov Routing · Betting e-Process Gate
            </footer>
        </div>
    );
}

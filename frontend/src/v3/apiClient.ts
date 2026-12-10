import type {
    CausalLabResponse,
    ClosedLoopTwinResponse,
    EvidenceRecordV3,
    GovernanceLedgerResponseV3,
    ICBProfilesPayload,
    MOBOResponseV3,
    NHSICBProfileV3,
    OPEGateResponseV3,
    ParticleFilterResponse,
    PatientMicroTwinResponse,
    PatientRouteExplanationV3,
    PublicationBenchmarksResponseV3,
    RoutingMode,
    SimulationRunV3Response,
} from './types';

function resolveApiBase(): string {
    const configured = import.meta.env?.VITE_API_URL || '';
    return configured.replace(/\/+$/, '');
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
    const base = resolveApiBase();
    const res = await fetch(`${base}${path}`, {
        headers: {
            'Content-Type': 'application/json',
            ...(init?.headers ?? {}),
        },
        ...init,
    });
    if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
            const errJson = await res.json();
            if (errJson?.detail) detail = String(errJson.detail);
        } catch {
            // keep status string
        }
        throw new Error(detail);
    }
    return res.json() as Promise<T>;
}

export const v3Api = {
    getEvidenceRegistry(): Promise<{ total_records: number; records: EvidenceRecordV3[] }> {
        return requestJson('/api/v3/evidence/registry');
    },

    getIcbProfiles(limit = 50): Promise<ICBProfilesPayload> {
        const path = '/api/v3/twin/icb-profiles';
        const params = new URLSearchParams({ limit: String(limit) });
        return requestJson(`${path}?${params.toString()}`);
    },

    getIcbProfile(orgCode: string): Promise<NHSICBProfileV3> {
        const path = '/api/v3/twin/icb-profile';
        const params = new URLSearchParams({ org_code: orgCode });
        return requestJson(`${path}?${params.toString()}`);
    },

    runParticleFilter(nParticles = 200, seed = 42): Promise<ParticleFilterResponse> {
        return requestJson('/api/v3/twin/assimilate', {
            method: 'POST',
            body: JSON.stringify({ n_particles: nParticles, seed }),
        });
    },

    runClosedLoopTwin(payload: {
        seed?: number;
        n_epochs?: number;
        n_particles?: number;
        n_rollout_draws?: number;
    } = {}): Promise<ClosedLoopTwinResponse> {
        return requestJson('/api/v3/twin/closed-loop-sync', {
            method: 'POST',
            body: JSON.stringify({
                seed: payload.seed ?? 42,
                n_epochs: payload.n_epochs ?? 12,
                n_particles: payload.n_particles ?? 60,
                n_rollout_draws: payload.n_rollout_draws ?? 2,
            }),
        });
    },

    runPatientMicroTwin(payload: {
        patient_id?: string;
        phq9_baseline: number;
        imd_decile: number;
        digital_literacy: number;
        assigned_arm: string;
        weekly_phq9: Array<number | null>;
        weekly_iet_minutes: number[];
    }): Promise<PatientMicroTwinResponse> {
        return requestJson('/api/v3/twin/patient-micro-twin', {
            method: 'POST',
            body: JSON.stringify(payload),
        });
    },

    runSimulation(payload: {
        routing_mode: RoutingMode;
        pathway_adapter?: string;
        annual_referrals?: number;
        simulation_days?: number;
        pwp_fte?: number;
        cbt_fte?: number;
        navigator_fte?: number;
        demand_multiplier?: number;
        pdtx_drift_day?: number | null;
        pdtx_drift_dropout_bump?: number;
        icb_org_code?: string | null;
        warm_start_from_twin?: boolean;
        seed?: number;
    }): Promise<SimulationRunV3Response> {
        return requestJson('/api/v3/simulation/run', {
            method: 'POST',
            body: JSON.stringify(payload),
        });
    },

    evaluateCausalSafetyLab(payload: {
        n_referrals_obs?: number;
        conformal_alpha?: number;
        drift_jump_magnitude?: number;
        seed?: number;
    }): Promise<CausalLabResponse> {
        return requestJson('/api/v3/learning/evaluate', {
            method: 'POST',
            body: JSON.stringify(payload),
        });
    },

    inspectPatientRouting(payload: {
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
    }): Promise<PatientRouteExplanationV3> {
        return requestJson('/api/v3/control/route-patient', {
            method: 'POST',
            body: JSON.stringify(payload),
        });
    },

    runParetoMobo(payload: {
        annual_referrals: number;
        total_clinical_fte: number;
        demand_multiplier: number;
        n_init?: number;
        n_iter?: number;
        icb_org_code?: string | null;
    }): Promise<MOBOResponseV3> {
        return requestJson('/api/v3/optimize/pareto', {
            method: 'POST',
            body: JSON.stringify(payload),
        });
    },

    runOpeGate(payload: {
        candidate_label: string;
        candidate_mode: RoutingMode;
        annual_referrals?: number;
        pwp_fte?: number;
        cbt_fte?: number;
        navigator_fte?: number;
        alpha_gate?: number;
        min_imd_parity?: number;
        max_cvar90_wait_days?: number;
        demand_multiplier?: number;
    }): Promise<OPEGateResponseV3> {
        return requestJson('/api/v3/governance/ope-gate', {
            method: 'POST',
            body: JSON.stringify(payload),
        });
    },

    getGovernanceLedger(): Promise<GovernanceLedgerResponseV3> {
        return requestJson('/api/v3/governance/ledger');
    },

    promotePolicy(payload: {
        policy_label: string;
        routing_mode: RoutingMode;
        signed_off_by: string;
        e_value: number;
        dr_nmb_gain_gbp: number;
        pwp_fte: number;
        cbt_fte: number;
        navigator_fte: number;
    }): Promise<{ status: string; active_policy: GovernanceLedgerResponseV3['active_policy']; entries: GovernanceLedgerResponseV3['entries'] }> {
        return requestJson('/api/v3/governance/promote', {
            method: 'POST',
            body: JSON.stringify(payload),
        });
    },

    rollbackPolicy(payload: { target_version_id?: string; operator: string }): Promise<{
        status: string;
        active_policy: GovernanceLedgerResponseV3['active_policy'];
        entries: GovernanceLedgerResponseV3['entries'];
    }> {
        return requestJson('/api/v3/governance/rollback', {
            method: 'POST',
            body: JSON.stringify(payload),
        });
    },

    getPublicationBenchmarks(): Promise<PublicationBenchmarksResponseV3> {
        return requestJson('/api/v3/benchmarks/publication-results');
    },
};

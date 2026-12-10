import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';

import Dashboard from '../pages/Dashboard';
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

function renderCockpit(initialPath = '/') {
    return render(
        <MemoryRouter
            initialEntries={[initialPath]}
            future={{ v7_startTransition: true, v7_relativeSplatPath: true }}
        >
            <Routes>
                <Route path="/" element={<Dashboard />} />
            </Routes>
        </MemoryRouter>
    );
}

describe('CE-C3T Scientific Cockpit API integration tests', () => {
    beforeEach(() => {
        vi.spyOn(v3Api, 'getEvidenceRegistry').mockResolvedValue({
            total_records: OFFLINE_EVIDENCE_SAMPLE.length,
            records: OFFLINE_EVIDENCE_SAMPLE,
        });
        vi.spyOn(v3Api, 'getIcbProfiles').mockResolvedValue(OFFLINE_ICB_SNAPSHOT);
        vi.spyOn(v3Api, 'getGovernanceLedger').mockResolvedValue(OFFLINE_LEDGER_SNAPSHOT);
        vi.spyOn(v3Api, 'getPublicationBenchmarks').mockResolvedValue(OFFLINE_BENCHMARKS_SNAPSHOT);
        vi.spyOn(v3Api, 'runParticleFilter').mockResolvedValue(OFFLINE_PF_SNAPSHOT);
        vi.spyOn(v3Api, 'runClosedLoopTwin').mockResolvedValue(OFFLINE_CLOSED_LOOP_SNAPSHOT);
        vi.spyOn(v3Api, 'runPatientMicroTwin').mockResolvedValue(OFFLINE_MICRO_TWIN_SNAPSHOT);
        vi.spyOn(v3Api, 'runSimulation').mockResolvedValue(OFFLINE_SIM_SNAPSHOT);
        vi.spyOn(v3Api, 'evaluateCausalSafetyLab').mockResolvedValue(OFFLINE_CAUSAL_SNAPSHOT);
        vi.spyOn(v3Api, 'inspectPatientRouting').mockResolvedValue(OFFLINE_ROUTE_SNAPSHOT);
        vi.spyOn(v3Api, 'runParetoMobo').mockResolvedValue(OFFLINE_MOBO_SNAPSHOT);
        vi.spyOn(v3Api, 'runOpeGate').mockResolvedValue(OFFLINE_OPE_SNAPSHOT);
        vi.spyOn(v3Api, 'promotePolicy').mockResolvedValue({
            status: 'promoted',
            active_policy: {
                ...OFFLINE_LEDGER_SNAPSHOT.active_policy,
                version_id: 'v-promoted-test',
                policy_label: 'CE-C3T Full Surge-Resilient Policy',
                status: 'ACTIVE',
            },
            entries: [
                ...OFFLINE_LEDGER_SNAPSHOT.entries,
                {
                    ...OFFLINE_LEDGER_SNAPSHOT.active_policy,
                    version_id: 'v-promoted-test',
                    policy_label: 'CE-C3T Full Surge-Resilient Policy',
                    status: 'ACTIVE',
                },
            ],
        });
        vi.spyOn(v3Api, 'rollbackPolicy').mockResolvedValue({
            status: 'rolled_back',
            active_policy: OFFLINE_LEDGER_SNAPSHOT.active_policy,
            entries: OFFLINE_LEDGER_SNAPSHOT.entries,
        });
    });

    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('connects to live v3 endpoints on mount and transitions live status badge', async () => {
        renderCockpit('/');

        expect(await screen.findByText(/Live FastAPI \+ SimPy Twin \(:8010\)/i)).toBeInTheDocument();
        expect(v3Api.getEvidenceRegistry).toHaveBeenCalledTimes(1);
        expect(v3Api.getIcbProfiles).toHaveBeenCalledTimes(1);
        expect(v3Api.runParticleFilter).toHaveBeenCalledTimes(1);
    });

    it('invokes live SimPy DES simulation and Causal Safety Lab endpoints on user trigger', async () => {
        renderCockpit('/?stage=pathway');

        const simBtn = await screen.findByRole('button', { name: /Run CRN Pathway Simulation/i });
        fireEvent.click(simBtn);

        await waitFor(() => {
            expect(v3Api.runSimulation).toHaveBeenCalledTimes(1);
        });

        fireEvent.click(screen.getByRole('tab', { name: /Causal & Safety Lab/i }));
        const causalBtn = await screen.findByRole('button', { name: /Run|Evaluate|Re-evaluate/i });
        fireEvent.click(causalBtn);

        await waitFor(() => {
            expect(v3Api.evaluateCausalSafetyLab).toHaveBeenCalledTimes(1);
        });
    });

    it('invokes CE-C3R patient inspection, OPE gate evaluation, and policy promotion', async () => {
        renderCockpit('/?stage=pareto');

        const routeBtn = await screen.findByRole('button', { name: /Evaluate Patient Routing/i });
        fireEvent.click(routeBtn);

        await waitFor(() => {
            expect(v3Api.inspectPatientRouting).toHaveBeenCalledTimes(1);
        });

        fireEvent.click(screen.getByRole('tab', { name: /OPE & Governance/i }));
        const gateBtn = await screen.findByRole('button', { name: /Run Shadow-Twin e-Process Gate/i });
        fireEvent.click(gateBtn);

        await waitFor(() => {
            expect(v3Api.runOpeGate).toHaveBeenCalledWith(
                expect.objectContaining({ candidate_mode: 'ce_c3t_full' })
            );
        });

        const promoteBtn = await screen.findByRole('button', { name: /Sign Off & Promote Policy/i });
        fireEvent.click(promoteBtn);

        await waitFor(() => {
            expect(v3Api.promotePolicy).toHaveBeenCalledTimes(1);
            expect(screen.getAllByText(/v-promoted-test/i).length).toBeGreaterThanOrEqual(1);
        });

        const rollbackBtn = await screen.findByRole('button', { name: /1-Click Rollback/i });
        fireEvent.click(rollbackBtn);

        await waitFor(() => {
            expect(v3Api.rollbackPolicy).toHaveBeenCalledTimes(1);
        });
    });

    it('renders accessible tabpanel, responsive region tables, CEAC/Holm stats, and publication gallery modal', async () => {
        renderCockpit('/?stage=pareto');

        const tabPanel = await screen.findByRole('tabpanel');
        expect(tabPanel).toHaveAttribute('aria-labelledby', 'stage-tab-pareto');
        expect(
            screen.getByRole('region', { name: /CE-C3R Per-Arm Index Decomposition/i })
        ).toHaveAttribute('tabindex', '0');

        const paretoTab = screen.getByRole('tab', { name: /Pareto & CE-C3R Control/i });
        fireEvent.keyDown(paretoTab, { key: 'ArrowRight' });

        await waitFor(() => {
            expect(screen.getByRole('tabpanel')).toHaveAttribute('aria-labelledby', 'stage-tab-governance');
        });

        expect(
            screen.getByRole('region', { name: /Multi-Regime Benchmark Matrix/i })
        ).toBeInTheDocument();
        expect(
            screen.getByRole('region', { name: /Paired Wilcoxon Holm-Bonferroni Comparisons/i })
        ).toBeInTheDocument();
        expect(
            screen.getByText(/NICE Cost-Effectiveness Acceptability Curve \(CEAC\)/i)
        ).toBeInTheDocument();

        const inspectBtn = screen.getByRole('button', { name: /Inspect Figure 2/i });
        fireEvent.click(inspectBtn);

        const dialog = await screen.findByRole('dialog');
        expect(dialog).toHaveTextContent(/Structural Causal DAG|Safety Surface/i);

        fireEvent.click(screen.getByRole('button', { name: /Close figure preview/i }));
        await waitFor(() => {
            expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
        });
        expect(screen.getByRole('button', { name: /Inspect Figure 7/i })).toBeInTheDocument();
    });

    it('invokes closed-loop twin maturity sync, warm-start simulation, and patient micro-twin endpoints', async () => {
        renderCockpit('/?stage=observatory');

        expect(await screen.findByText(/ASME_VV40_HIGH/i)).toBeInTheDocument();
        const clBtn = screen.getByRole('button', { name: /Run 12-Epoch Closed-Loop Twin/i });
        fireEvent.click(clBtn);
        await waitFor(() => {
            expect(v3Api.runClosedLoopTwin).toHaveBeenCalledTimes(1);
        });
        expect(
            screen.getByRole('region', { name: /Digital Twin Maturity Comparison Table/i })
        ).toHaveAttribute('tabindex', '0');

        fireEvent.click(screen.getByRole('tab', { name: /Pathway Twin \(DES\)/i }));
        const warmCheckbox = await screen.findByLabelText(/Warm-Start from Synchronized Live Queue State/i);
        fireEvent.click(warmCheckbox);
        fireEvent.click(screen.getByRole('button', { name: /Run CRN Pathway Simulation/i }));
        await waitFor(() => {
            expect(v3Api.runSimulation).toHaveBeenCalledWith(
                expect.objectContaining({ warm_start_from_twin: true })
            );
        });

        const microBtn = screen.getByRole('button', { name: /Update Patient Micro-Twin/i });
        fireEvent.click(microBtn);
        await waitFor(() => {
            expect(v3Api.runPatientMicroTwin).toHaveBeenCalledTimes(1);
        });
        expect(
            screen.getByRole('region', { name: /Micro-Twin Counterfactual Actions Table/i })
        ).toHaveAttribute('tabindex', '0');
    });
});

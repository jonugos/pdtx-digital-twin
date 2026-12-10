import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';

import Dashboard from '../pages/Dashboard';
import { v3Api } from '../v3/apiClient';

function LocationProbe() {
    const location = useLocation();
    return <div data-testid="location">{`${location.pathname}${location.search}`}</div>;
}

function renderDashboard(initialPath: string = '/') {
    return render(
        <MemoryRouter
            initialEntries={[initialPath]}
            future={{ v7_startTransition: true, v7_relativeSplatPath: true }}
        >
            <Routes>
                <Route
                    path="/"
                    element={
                        <>
                            <Dashboard />
                            <LocationProbe />
                        </>
                    }
                />
            </Routes>
        </MemoryRouter>
    );
}

describe('CE-C3T Cockpit 5-Stage User Journeys', () => {
    beforeEach(() => {
        window.localStorage.clear();
        vi.spyOn(v3Api, 'getEvidenceRegistry').mockRejectedValue(new Error('offline'));
        vi.spyOn(v3Api, 'getIcbProfiles').mockRejectedValue(new Error('offline'));
        vi.spyOn(v3Api, 'getGovernanceLedger').mockRejectedValue(new Error('offline'));
        vi.spyOn(v3Api, 'getPublicationBenchmarks').mockRejectedValue(new Error('offline'));
        vi.spyOn(v3Api, 'runParticleFilter').mockRejectedValue(new Error('offline'));
    });

    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('navigates sequentially across all 5 cockpit stages and updates ?stage URL state', async () => {
        renderDashboard('/');

        expect(
            await screen.findByText(/Stage 1 · NHS England Empirical Observatory & SMC Assimilation/i)
        ).toBeInTheDocument();

        fireEvent.click(screen.getByRole('tab', { name: /Pathway Twin \(DES\)/i }));
        await waitFor(() => {
            expect(screen.getByTestId('location')).toHaveTextContent('stage=pathway');
        });
        expect(
            await screen.findByText(/Stage 2 · Multi-Tier Slot & Caseload Stepped-Care DES/i)
        ).toBeInTheDocument();

        fireEvent.click(screen.getByRole('tab', { name: /Causal & Safety Lab/i }));
        await waitFor(() => {
            expect(screen.getByTestId('location')).toHaveTextContent('stage=causal');
        });
        expect(
            await screen.findByText(/Stage 3 · Doubly-Robust Causal Inference, BOCPD & Mondrian Conformal Safety/i)
        ).toBeInTheDocument();

        fireEvent.click(screen.getByRole('tab', { name: /Pareto & CE-C3R Control/i }));
        await waitFor(() => {
            expect(screen.getByTestId('location')).toHaveTextContent('stage=pareto');
        });
        expect(
            await screen.findByText(/Stage 4 · Per-Patient CE-C3R Explainability & 4D GP-MOBO Pareto Explorer/i)
        ).toBeInTheDocument();

        fireEvent.click(screen.getByRole('tab', { name: /OPE & Governance/i }));
        await waitFor(() => {
            expect(screen.getByTestId('location')).toHaveTextContent('stage=governance');
        });
        expect(
            await screen.findByText(/Stage 5 · Counterfactual DR-OPE, Sequential e-Process & Publication Ablations/i)
        ).toBeInTheDocument();
    });

    it('supports direct deep-linking via ?stage=causal and ?stage=pareto', async () => {
        const causalRender = renderDashboard('/?stage=causal');
        expect(
            await screen.findByRole('heading', {
                name: /Debiasing Clinician Overrides, Detecting Drift & Certifying Subgroup Coverage/i,
            })
        ).toBeInTheDocument();
        causalRender.unmount();

        renderDashboard('/?stage=pareto');
        expect(
            await screen.findByRole('heading', {
                name: /Real-Time Primal-Dual Routing Inspector & Exogenous Pareto Frontier/i,
            })
        ).toBeInTheDocument();
    });
});

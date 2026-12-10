import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';

import Dashboard from '../pages/Dashboard';
import { v3Api } from '../v3/apiClient';

function LocationProbe() {
    const location = useLocation();
    return <div data-testid="location">{`${location.pathname}${location.search}`}</div>;
}

function renderDashboard(initialPath: string) {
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

describe('Dashboard v3 compatibility and route mapping smoke tests', () => {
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

    it('renders the CE-C3T Observatory stage by default and falls back cleanly offline', async () => {
        renderDashboard('/');

        expect(
            await screen.findByRole('heading', { name: /CarePath Adaptive Digital Twin/i, level: 1 })
        ).toBeInTheDocument();
        expect(
            await screen.findByText(/Stage 1 · NHS England Empirical Observatory & SMC Assimilation/i)
        ).toBeInTheDocument();
        expect(
            await screen.findByText(/7-Source Empirical Triangulation/i)
        ).toBeInTheDocument();
        expect(
            await screen.findByText(/Offline Snapshot Preview — Start FastAPI :8010/i)
        ).toBeInTheDocument();
    });

    it('maps legacy ?tab=data and ?step=evidence to Observatory stage while preserving location', async () => {
        renderDashboard('/?tab=data');

        expect(
            await screen.findByText(/Calibrated ICB Demand, Deprivation Chasm & Particle-Filter Twin Synchronization/i)
        ).toBeInTheDocument();
        await waitFor(() => {
            expect(screen.getByTestId('location')).toHaveTextContent('/?tab=data');
        });
    });

    it('maps legacy ?step=simulate, ?step=results, and ?step=decide to corresponding v3 stages', async () => {
        const simRender = renderDashboard('/?step=simulate');
        expect(
            await screen.findByText(/Stage 2 · Multi-Tier Slot & Caseload Stepped-Care DES/i)
        ).toBeInTheDocument();
        simRender.unmount();

        const resRender = renderDashboard('/?step=results');
        expect(
            await screen.findByText(/Stage 4 · Per-Patient CE-C3R Explainability & 4D GP-MOBO Pareto Explorer/i)
        ).toBeInTheDocument();
        resRender.unmount();

        renderDashboard('/?step=decide');
        expect(
            await screen.findByText(/Stage 5 · Counterfactual DR-OPE, Sequential e-Process & Publication Ablations/i)
        ).toBeInTheDocument();
    });
});

import { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { BRANDING } from './config/branding';

const Dashboard = lazy(() => import('./pages/Dashboard'));

import './index.css';

function PageFallback() {
    return (
        <div className="flex min-h-screen w-full items-center justify-center bg-slate-950 p-6 text-white">
            <div className="w-full max-w-xl rounded-3xl border border-white/10 bg-white/5 p-8 shadow-2xl">
                <p className="text-xs font-semibold uppercase tracking-[0.22em] text-emerald-300">
                    {BRANDING.versionLabel}
                </p>
                <h1 className="mt-2 text-2xl font-bold text-white">{BRANDING.appName}</h1>
                <p className="mt-2 text-sm text-slate-300">
                    Loading MHSDS particle filter, SimPy G/G/c+G network, causal debiasing &amp; OPE governance workbench...
                </p>
                <div className="mt-6 h-2 overflow-hidden rounded-full bg-white/10">
                    <div className="h-full w-2/3 animate-pulse rounded-full bg-gradient-to-r from-emerald-400 to-sky-400" />
                </div>
            </div>
        </div>
    );
}

function DataRouteCompatRedirect() {
    const location = useLocation();
    const currentParams = new URLSearchParams(location.search);
    const tab = currentParams.get('tab') || 'evidence';
    const nextParams = new URLSearchParams();
    if (tab === 'realdata' || tab === 'learning') {
        nextParams.set('stage', 'causal');
    } else {
        nextParams.set('stage', 'observatory');
    }
    return <Navigate replace to={`/?${nextParams.toString()}`} />;
}

function App() {
    return (
        <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
            <Suspense fallback={<PageFallback />}>
                <Routes>
                    <Route path="/" element={<Dashboard />} />
                    <Route path="/dashboard" element={<Dashboard />} />
                    <Route path="/data" element={<DataRouteCompatRedirect />} />
                    <Route path="/analytics" element={<Navigate replace to="/?stage=pareto" />} />
                    <Route path="/science" element={<Navigate replace to="/?stage=causal" />} />
                    <Route path="*" element={<Navigate replace to="/" />} />
                </Routes>
            </Suspense>
        </BrowserRouter>
    );
}

export default App;

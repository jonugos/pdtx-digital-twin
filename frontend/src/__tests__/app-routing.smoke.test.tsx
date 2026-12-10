import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';

vi.mock('../pages/Dashboard', () => ({
    default: () => <div>Dashboard Page</div>
}));

import App from '../App';

describe('App routing smoke tests', () => {
    beforeEach(() => {
        window.localStorage.clear();
        window.history.pushState({}, '', '/');
    });

    it('renders dashboard on root route', async () => {
        render(<App />);
        expect(await screen.findByText('Dashboard Page')).toBeInTheDocument();
    });

    it('redirects /data to dashboard route compatibility path', async () => {
        window.history.pushState({}, '', '/data');
        render(<App />);
        expect(await screen.findByText('Dashboard Page')).toBeInTheDocument();
    });

    it('redirects /analytics into the unified dashboard shell', async () => {
        window.history.pushState({}, '', '/analytics');
        render(<App />);
        expect(await screen.findByText('Dashboard Page')).toBeInTheDocument();
    });
});

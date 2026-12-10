import '@testing-library/jest-dom';

if (typeof window !== 'undefined' && typeof window.ResizeObserver === 'undefined') {
    class MockResizeObserver {
        observe() {}
        unobserve() {}
        disconnect() {}
    }
    window.ResizeObserver = MockResizeObserver as unknown as typeof ResizeObserver;
}


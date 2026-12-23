import "@testing-library/jest-dom";

// Polyfill ResizeObserver for Recharts under jsdom
class ResizeObserverMock {
  observe() {}
  unobserve() {}
  disconnect() {}
}
(globalThis as any).ResizeObserver = ResizeObserverMock;

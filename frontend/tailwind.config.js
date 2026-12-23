/** @type {import('tailwindcss').Config} */
export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Inter"', "ui-sans-serif", "system-ui", "-apple-system", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        canvas: "rgb(var(--mw-canvas) / <alpha-value>)",
        surface: "rgb(var(--mw-surface) / <alpha-value>)",
        elevated: "rgb(var(--mw-elevated) / <alpha-value>)",
        border: "rgb(var(--mw-border) / <alpha-value>)",
        "border-strong": "rgb(var(--mw-border-strong) / <alpha-value>)",
        foreground: "rgb(var(--mw-fg) / <alpha-value>)",
        muted: "rgb(var(--mw-muted) / <alpha-value>)",
        accent: {
          DEFAULT: "rgb(var(--mw-accent) / <alpha-value>)",
          soft: "rgb(var(--mw-accent-soft) / <alpha-value>)",
        },
        healthy: "#10B981",
        warning: "#F59E0B",
        critical: "#EF4444",
        info: "#38BDF8",
      },
      borderRadius: {
        lg: "10px",
        md: "8px",
        sm: "6px",
      },
    },
  },
  plugins: [],
};

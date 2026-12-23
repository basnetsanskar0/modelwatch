/** @type {import('tailwindcss').Config} */
export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Geist"', '"Inter"', "-apple-system", "BlinkMacSystemFont", '"SF Pro Display"', "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
        display: ['"Geist"', '"Inter"', "-apple-system", "BlinkMacSystemFont", '"SF Pro Display"', "sans-serif"],
      },
      colors: {
        canvas: "rgb(var(--mw-canvas) / <alpha-value>)",
        surface: "rgb(var(--mw-surface) / <alpha-value>)",
        elevated: "rgb(var(--mw-elevated) / <alpha-value>)",
        border: "rgb(var(--mw-border) / <alpha-value>)",
        "border-strong": "rgb(var(--mw-border-strong) / <alpha-value>)",
        foreground: "rgb(var(--mw-fg) / <alpha-value>)",
        muted: "rgb(var(--mw-muted) / <alpha-value>)",
        "on-accent": "rgb(var(--mw-on-accent) / <alpha-value>)",
        accent: {
          DEFAULT: "rgb(var(--mw-accent) / <alpha-value>)",
          soft: "rgb(var(--mw-accent-soft) / <alpha-value>)",
        },
        // Softer, hand-tuned status tones replace Tailwind's stock palette app-wide
        emerald: { 200: "#BDF4DA", 300: "#8DEBC2", 400: "#5EE0A8", 500: "#34C98C", 600: "#22A673" },
        amber: { 200: "#FAE0AE", 300: "#F7CF83", 400: "#F2B84B", 500: "#E39E26", 600: "#C1801A" },
        rose: { 200: "#FFCBC4", 300: "#FFA79C", 400: "#FF7A6B", 500: "#F2594A", 600: "#D3412F" },
        indigo: { 200: "#D6D0FF", 300: "#BCB2FD", 400: "#9B8AFB", 500: "#7F6BF2", 600: "#6650E0" },
        sky: { 300: "#A6D9F7", 400: "#7CC7F2", 500: "#4FAFE6" },
        healthy: "#5EE0A8",
        warning: "#F2B84B",
        critical: "#FF7A6B",
        info: "#7CC7F2",
      },
      borderRadius: {
        lg: "9px",
        md: "7px",
        sm: "5px",
      },
    },
  },
  plugins: [],
};

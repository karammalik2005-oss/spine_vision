/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: {
          950: "rgb(var(--ink-950) / <alpha-value>)",
          900: "rgb(var(--ink-900) / <alpha-value>)",
          850: "rgb(var(--ink-850) / <alpha-value>)",
          800: "rgb(var(--ink-800) / <alpha-value>)",
          700: "rgb(var(--ink-700) / <alpha-value>)",
          600: "rgb(var(--ink-600) / <alpha-value>)",
          500: "rgb(var(--ink-500) / <alpha-value>)",
        },
        ash: {
          500: "rgb(var(--ash-500) / <alpha-value>)",
          400: "rgb(var(--ash-400) / <alpha-value>)",
          300: "rgb(var(--ash-300) / <alpha-value>)",
          200: "rgb(var(--ash-200) / <alpha-value>)",
          100: "rgb(var(--ash-100) / <alpha-value>)",
        },
        contrast: "rgb(var(--contrast) / <alpha-value>)",
        strong: "rgb(var(--strong) / <alpha-value>)",
        accent: {
          DEFAULT: "#9ca3af",
          soft: "#4b5563",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
        mono: ["JetBrains Mono", "SFMono-Regular", "Menlo", "monospace"],
      },
      keyframes: {
        "pulse-ring": {
          "0%": { boxShadow: "0 0 0 0 rgba(163,163,163,0.35)" },
          "70%": { boxShadow: "0 0 0 10px rgba(163,163,163,0)" },
          "100%": { boxShadow: "0 0 0 0 rgba(163,163,163,0)" },
        },
        "fade-up": {
          from: { opacity: 0, transform: "translateY(8px)" },
          to: { opacity: 1, transform: "translateY(0)" },
        },
        shimmer: {
          "100%": { transform: "translateX(100%)" },
        },
        drift: {
          "0%, 100%": { transform: "scale(1)" },
          "50%": { transform: "scale(1.06)" },
        },
      },
      animation: {
        "pulse-ring": "pulse-ring 2s infinite",
        "fade-up": "fade-up 0.35s ease-out both",
        shimmer: "shimmer 1.8s infinite",
        drift: "drift 18s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};

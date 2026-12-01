/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        // Bohemian Brand Palette Core
        sand: {
          50: "#FAF6F0",
          100: "#F3E5D0", // Warm Sand Core
          200: "#EAD6BD",
          300: "#DEC2A4",
          400: "#CCA480",
          500: "#B88A62",
          800: "#241D17",
          900: "#16120F",
          950: "#0D0A08",
        },
        earth: {
          50: "#F7F5F4",
          100: "#ECE7E5",
          200: "#DCD3CF",
          300: "#C4B5AE",
          400: "#9A7E73",
          500: "#755447",
          600: "#5A3A2E", // Deep Earth Core
          700: "#442B22",
          800: "#2E1C16",
          850: "#221410",
          900: "#180E0B",
          950: "#0F0806",
        },
        terracotta: {
          light: "#E37E59",
          DEFAULT: "#C8633F", // Terracotta Core
          dark: "#A54724",
          glow: "rgba(200, 99, 63, 0.25)",
        },
        olive: {
          light: "#A4B772",
          DEFAULT: "#8A9A5B", // Olive Core
          dark: "#687640",
          glow: "rgba(138, 154, 91, 0.25)",
        },
        mustard: {
          light: "#EABF73",
          DEFAULT: "#E0A84E", // Mustard Core
          dark: "#B8822B",
          glow: "rgba(224, 168, 78, 0.25)",
        },
        // Strict Semantic Status System
        status: {
          inDist: "#8A9A5B",    // Olive (In-Distribution / Verified)
          uncertain: "#E0A84E", // Mustard (Borderline / Acoustic Warning)
          ood: "#C8633F",       // Terracotta (Out-of-Distribution / Suppressed)
          error: "#D34B4B",     // Physical Error / Duration Exceeded
          info: "#6888A8",      // Technical Metadata
        },
      },
      fontFamily: {
        sans: ["'Plus Jakarta Sans'", "system-ui", "-apple-system", "sans-serif"],
        mono: ["'JetBrains Mono'", "monospace"],
      },
      fontSize: {
        "2xs": ["0.65rem", { lineHeight: "0.85rem" }],
        "data-lg": ["2.25rem", { lineHeight: "2.5rem", letterSpacing: "-0.03em" }],
        "data-xl": ["3.25rem", { lineHeight: "3.5rem", letterSpacing: "-0.04em" }],
      },
      boxShadow: {
        "swiss-sm": "0 1px 2px 0 rgba(0, 0, 0, 0.35)",
        "swiss-md": "0 4px 12px 0 rgba(0, 0, 0, 0.45)",
        "swiss-glow": "0 0 24px -4px rgba(200, 99, 63, 0.2)",
      },
    },
  },
  plugins: [],
};

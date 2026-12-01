# Inspira UI Reference Index for VYRA

**Reference Repository:** `references/inspira-ui/` (Vue/Nuxt)  
**Target Architecture:** React 19 + TypeScript + Tailwind CSS (Native translation)  
**Date:** 2026-11-30  

---

## 1. Selected Components & Interaction Mapping

| Inspira UI Component | Original Path | Key Visual & Interaction Pattern | VYRA Application & React Translation |
| :--- | :--- | :--- | :--- |
| **Bento Grid** | `references/inspira-ui/app/components/inspira/ui/bento-grid/` | Asymmetric, modular grid container with disciplined cell hierarchy | Primary structural layout for Model Intelligence and System Overview views. Translates to pure CSS Grid with Swiss mathematical ratios. |
| **Border Beam** | `references/inspira-ui/app/components/inspira/ui/border-beam/` | Smooth, animated gradient beam traveling along container border | Subtle highlighting for active inference processing, OOD boundary alerts, and primary classification focus card. |
| **Aurora Background** | `references/inspira-ui/app/components/inspira/ui/aurora-background/` | Flowing organic atmospheric color waves | Integrated into the Bohemian WebGL/CSS shader background for Hero and Empty states using Warm Sand, Terracotta, and Olive. |
| **Animated Circular Progressbar** | `references/inspira-ui/app/components/inspira/ui/animated-circular-progressbar/` | Smooth SVG gauge with counter transition | Cosine OOD distance gauge and Normalized Entropy indicator in the Audio Intelligence workspace. |
| **Blur Reveal / Breathing Text**| `references/inspira-ui/app/components/inspira/ui/blur-reveal/` | Elegant text entrance with subtle filter blur | Model decision and confidence tier reveal after inference execution. |
| **Card Spotlight** | `references/inspira-ui/app/components/inspira/ui/card-spotlight/` | Cursor-following radial light highlight | Interactive hover feedback on analytical metric panels without overwhelming the Swiss aesthetic. |

---

## 2. Framework Porting Rules

1. **Zero Vue Dependencies:** Never import `.vue` files or Nuxt composables (`useColorMode`, `ref`, `computed`).
2. **Native React Hooks:** Translate Vue reactive state into `useState`, `useRef`, `useMemo`, and `useEffect`.
3. **Tailwind-First:** Retain the exact utility classes while replacing Vue template directives (`v-if`, `v-for`) with standard JSX mapping.
4. **Bohemian Color Token Enforcement:** Replace default Inspira violet/blue gradients with VYRA Bohemian tokens (`#C8633F` Terracotta, `#8A9A5B` Olive, `#E0A84E` Mustard, `#5A3A2E` Deep Earth, `#F3E5D0` Warm Sand).

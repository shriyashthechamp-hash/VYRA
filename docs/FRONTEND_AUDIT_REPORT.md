# VYRA — Frontend Architecture & Compatibility Audit Report

**Date:** 2026-11-30  
**Phase:** Stage 0 — Complete Frontend Audit  
**Auditor:** Principal Product Designer & Senior Frontend Architect  
**Design Identity:** Swiss Design (International Typographic Style) × Bohemian Palette  

---

## 1. Existing Stack Analysis

| Component | Current Implementation | Status / Notes |
| :--- | :--- | :--- |
| **Runtime Environment** | Node.js v26.13.1, npm 11.20.0, pnpm 11.21.0 | Available on macOS arm64 |
| **Frontend Server** | Python `ThreadingHTTPServer` (`src/server/frontend_server.py`) on port 5174 | Serves directory `web/` statically with CORS headers |
| **Backend API Server**| Python `src/server/app.py` on port 8008 | REST API (`/health`, `/predict`, `/model-info`, `/samples`, `/history`) |
| **Frontend Codebase** | Vanilla HTML5 (`web/index.html`), Vanilla CSS (`web/styles.css`), Vanilla JS (`web/app.js`) | No package manager or bundler in `web/` currently |
| **Styling Architecture**| Single 22 KB `styles.css` file using custom CSS variables (dark neon cyberpunk palette) | Needs complete overhaul to Swiss × Bohemian design system |
| **Audio Visualizer** | Raw 2D HTML5 Canvas drawing waveform slices via Web Audio API `AudioContext` | Functional but basic; lacks playback scrub, time ruler, region markers |
| **Typography** | Google Fonts CDN: JetBrains Mono + Plus Jakarta Sans | High quality sans & mono foundation; aligns well with Swiss typography |

---

## 2. Existing Frontend Architecture & Flow

- **Layout Structure:** Single-page dashboard containing:
  - Header: System telemetry pill indicators (Backend status, Model layer, Benchmark UAR).
  - Paralinguistic context banner (HOW vs WHAT acoustic affect distinction).
  - Main Grid (2 columns):
    - Left Column: Audio input dropzone, 8 RAVDESS benchmark quick-buttons, HTML5 canvas waveform, playback controls, predict button.
    - Right Column: Classification results, confidence tier pill, eligibility pill, probability distribution bar chart, latency breakdown, audio quality diagnostics, and OOD assessment.
  - History Table: Previous inference queries stored in browser memory with clear history action.
- **Backend Communication:**
  - `API_BASE`: Defaults to `http://localhost:8008` (or relative if served from port 8008).
  - Payload handling: Uploads WAV files as `multipart/form-data` with `file` boundary or raw binary.
  - Responses handled: Detailed JSON containing `prediction`, `ood_diagnostics`, `distribution_assessment`, `audio`, `status`.
  - Client-side error handling: Validates audio duration ($0.50\text{s} - 10.00\text{s}$) before sending, displays duration warning banner.

---

## 3. Existing Design & Styling Evaluation

- **Color Scheme:** Dark cyberpunk scheme (`#0A0D14` background, `#00E5FF` cyan accent, `#7928CA` purple).
- **Shortcomings against Directive:**
  - Lacks the warm, grounded **Bohemian identity** (Warm Sand `#F3E5D0`, Terracotta `#C8633F`, Olive `#8A9A5B`, Mustard `#E0A84E`, Deep Earth `#5A3A2E`).
  - Lacks the rigorous **Swiss Design** discipline (rigid 12-column modular grid, mathematical spacing, flush-left typography, asymmetric balance, editorial clarity).
  - Single-view layout cramps deep analytical inspection, model evaluation, and cross-corpus intelligence into a single crowded page.

---

## 4. Missing Dependencies for Advanced Scientific UI

To satisfy the five approved design resources and modern UX requirements:
1. **Bundler & Framework:** Vite + React 19 + TypeScript + Tailwind CSS.
2. **Resource 01 (UI/UX Pro Max):** Installed and operational in `~/.gemini/config/skills/ui-ux-pro-max/`.
3. **Resource 02 (Inspira UI):** Cloned to `references/inspira-ui/` as a Vue/Nuxt visual and interaction reference (Bento Grid, Neural/Aurora shaders, Border Beam, Animated Progress).
4. **Resource 03 (shadcn/ui):** Accessible React primitives (Buttons, Cards, Badges, Tabs, Tooltips, Sliders, Dropdowns).
5. **Resource 04 (WaveSurfer.js):** `wavesurfer.js` and `@wavesurfer/react` for interactive waveform scrub, time markers, and audio playback.
6. **Resource 05 (Recharts):** `recharts` for time-series affect trajectories, probability distributions, confidence intervals, and confusion matrices.
7. **Reference B (WebGL Shader):** Custom GLSL WebGL background canvas using Bohemian color fields.

---

## 5. Compatibility & Integration Risks

1. **Inspira UI Framework Boundary:** Inspira UI is Vue/Nuxt. Must NEVER be installed directly into React; all concepts must be ported into clean React/TypeScript.
2. **Backend API Contract Invariance:** The existing backend at `http://localhost:8008` must remain 100% frozen. The frontend must seamlessly consume existing endpoints (`/health`, `/predict`, `/model-info`, `/samples`, `/history`) without any server modifications.
3. **Local Disk Space Discipline:** Available disk space is $\sim 2.4 - 4.5\text{ GiB}$. Installing lean production dependencies via npm/pnpm must avoid bloated transient artifacts.
4. **Zero Downtime Migration:** Back up existing `web/` assets (`index.html`, `app.js`, `styles.css`) to `web/legacy_backup/` so that the legacy dashboard remains preserved and reversible at all times.

---

## 6. Proposed Frontend Architecture

```
web/
├── legacy_backup/                # Preserved original working vanilla dashboard
├── public/                       # Static public assets, audio samples, favicon
├── src/
│   ├── api/                      # Typed API clients for VYRA backend (port 8008)
│   ├── assets/                   # Static icons and branding marks
│   ├── components/
│   │   ├── audio/                # WaveSurfer player, time ruler, region selector
│   │   ├── charts/               # Recharts trajectories, probability distributions, OOD gauge
│   │   ├── layout/               # Swiss grid workspace, navigation rail, header telemetry
│   │   ├── shader/               # WebGL Bohemian shader canvas (Reference B)
│   │   └── ui/                   # Swiss x Bohemian styled primitives (shadcn-compatible)
│   ├── design-system/            # Bohemian color tokens, Swiss typography, spacing scales
│   ├── types/                    # Strict TypeScript interfaces for inference payloads
│   ├── views/
│   │   ├── OverviewView.tsx      # High-level system telemetry & quick launchpad
│   │   ├── AudioIntelligence.tsx # Core analytical workspace (WaveSurfer + Recharts)
│   │   ├── LiveAnalysisView.tsx  # Streaming microphone paralinguistic monitor
│   │   ├── ModelIntelligence.tsx # Frozen WavLM Layer 5 metrics, confusion matrix, OOD
│   │   ├── ExperimentsView.tsx   # Cross-corpus registry (RAVDESS, CREMA-D, MSP access)
│   │   └── SettingsView.tsx      # System diagnostics, device info, API configuration
│   ├── App.tsx                   # Main workspace router and state store
│   ├── index.css                 # Tailwind CSS directives + Swiss design tokens
│   └── main.tsx                  # React DOM root mounting
├── index.html                    # Root HTML document with Swiss typography links
├── package.json                  # React, TypeScript, Tailwind, WaveSurfer, Recharts
├── tsconfig.json                 # TypeScript strict configuration
└── vite.config.ts                # Vite build and proxy configuration
```

---

## 7. Implementation Sequence

1. **Stage 1 — Resources & Dependency Configuration:**
   - Archive existing vanilla files to `web/legacy_backup/`.
   - Initialize Vite + React + TypeScript + Tailwind in `web/`.
   - Install `wavesurfer.js`, `@wavesurfer/react`, `recharts`, `lucide-react`, `clsx`, `tailwind-merge`.
   - Generate `references/inspira_reference_index.md`.
2. **Stage 2 — Design System & Tokens:**
   - Configure Tailwind with Bohemian color palette and Swiss spacing scale.
   - Define semantic status colors (Success, Info, Warning, Error, Uncertain, OOD).
3. **Stage 3 — Product Shell & WebGL Shader:**
   - Build responsive Swiss navigation rail, top header with live backend telemetry, and WebGL Bohemian shader background with reduced-motion support.
4. **Stage 4 — Audio Intelligence Workspace:**
   - Integrate WaveSurfer audio player with scrub, time markers, and duration gating.
   - Integrate Recharts continuous affect trajectory & probability distribution.
   - Connect live `/predict` and `/samples` endpoints.
5. **Stage 5 — Multi-View Workspace Implementation:**
   - Build Overview, Live Analysis, Model Intelligence, Experiments & Datasets, and Settings views.
6. **Stage 6 & 7 — Visual Polish, Build & Verification:**
   - Execute production build (`npm run build`).
   - Verify responsiveness, accessibility, and live backend communication.

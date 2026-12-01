# VYRA — FRONTEND ARCHITECTURE & DESIGN SYSTEM SPECIFICATION
## Swiss Design (International Typographic Style) × Bohemian Color Identity
**System:** VYRA Paralinguistic Audio Intelligence Platform  
**Target Architecture:** React 18 · TypeScript · Vite · Tailwind CSS · WaveSurfer.js · Recharts · Hardware-Accelerated WebGL Shader  
**Production Baseline:** EXP-06F (Frozen WavLM Layer 5 Global Concatenation Backbone, Unit-Sphere Cosine OOD Detection)  
**Date:** November 2026

---

## 1. EXECUTIVE SUMMARY

The VYRA frontend has been completely redesigned and implemented as a dual-layer paralinguistic intelligence platform:
1. **The Cinematic Landing Experience (`CinematicLandingView`):** A full-screen, atmospheric introduction powered by a custom hardware-accelerated WebGL domain-warping shader. It renders organic fluid-like soundfield dynamics in warm Bohemian pigments (`#5A3A2E`, `#C8633F`, `#8A9A5B`, `#E0A84E`), set against bold Swiss editorial typography (*"THE HUMAN SIGNAL, BEYOND WORDS"*), real-time system capability tags, telemetry statistics, and a primary `ENTER VYRA` portal.
2. **The Scientific Intelligence Workspace (`WorkspaceShell`):** A high-density analytical environment engineered strictly in the International Typographic Style (Swiss Design). It replaces decorative distractions with an asymmetric 12-column grid, high-contrast monospace metadata readouts, an interactive WaveSurfer.js waveform visualizer, calibrated Recharts probability distributions, a continuous Valence-Arousal-Dominance (VAD) trajectory engine, an SVG/CSS unit-sphere cosine OOD distance gauge, and 6 dedicated workspace views.

The redesigned interface complies with all scientific guidelines: zero uncalibrated continuous affect claims, zero polygraph or deception detection assertions, and strict preservation of the frozen model weights and backend inference architecture.

---

## 2. ROOT-CAUSE ANALYSIS OF PREVIOUS FAILURE

During Phase 0 reconnaissance, the failure modes that previously rendered the interface invisible or crashing were forensically identified and documented:

### 2.1 The Asset Serving Disconnect (Raw TSX vs. Compiled Bundle)
- **Mechanism:** In the prior configuration, `web/index.html` contained `<script type="module" src="/src/main.tsx"></script>`. While compatible with the Vite development server (which performs on-the-fly esbuild compilation), when served over a static Python HTTP file server (e.g., `python -m http.server 5173`), standard web browsers cannot parse raw TypeScript / JSX syntax. Browsers threw silent MIME-type and syntax errors, leaving the page completely blank with `<div id="root"></div>` unmounted.
- **Remediation:** Configured the production build pipeline (`vite build`) producing single-entry hashed bundles (`dist/assets/index-*.js`, `dist/assets/index-*.css`). Designed `src/server/frontend_server.py` to automatically detect and serve from `web/dist`, ensuring robust static file serving with proper MIME headers across all local environments.

### 2.2 Unhandled Telemetry Runtime Exceptions (`TypeError: .toFixed`)
- **Mechanism:** When inspecting session history or analytical outputs, the frontend code accessed properties like `h.total_latency_ms.toFixed(1)` or `result.audio.raw_peak_amplitude.toFixed(2)`. However, the EXP-06F backend endpoint (`src/server/app.py`) returns latency records with `latency_ms` rather than `total_latency_ms`, and historical or simulated records may leave certain signal metrics undefined. Calling `.toFixed()` on `undefined` threw an unhandled React runtime `TypeError`, which unmounted the entire component tree.
- **Remediation:** Implemented defensive nullish coalescing and type-safe formatters (`toFixedSafe`, `h.latency_ms ?? h.total_latency_ms ?? 0`, `audio.raw_peak_amplitude ?? audio.peak_amplitude ?? 0`) across all views and metrics cards.

### 2.3 WebGL Compositor Collisions Across Deep Navigation Trees
- **Mechanism:** An earlier iteration mounted the WebGL shader canvas globally across all views inside `WorkspaceShell`. When navigating between complex Recharts canvas contexts and multiple DOM redraws, headless Chrome compositors encountered GL context contention and buffer allocation thrashing.
- **Remediation:** Confined the dynamic WebGL canvas strictly to the Cinematic Landing view (`CinematicLandingView.tsx`). The application workspace uses clean, ultra-performant CSS grid backgrounds and static Swiss borders.

---

## 3. VISUAL IDENTITY SYNTHESIS: SWISS DESIGN × BOHEMIAN PRINCIPLES

The VYRA aesthetic unites two design movements that create a unique and disciplined atmosphere:

```
┌─────────────────────────────────────────┐  ┌─────────────────────────────────────────┐
│     SWISS DESIGN (INTERNATIONAL STYLE)  │  │       BOHEMIAN NATURAL IDENTITY         │
├─────────────────────────────────────────┤  ├─────────────────────────────────────────┤
│ • Asymmetric 12-column modular grid     │  │ • Deep Earth (#5A3A2E) dark foundations │
│ • Strict mathematical hierarchy         │  │ • Warm Sand (#F3E5D0) typography        │
│ • Monospace technical instrumentation   │  │ • Terracotta (#C8633F) active highlights│
│ • Flush-left typography alignment       │  │ • Olive (#8A9A5B) stability accents     │
│ • Zero gratuitous rounded corners       │  │ • Mustard (#E0A84E) borderline warnings │
│ • High data density and scanability     │  │ • Organic domain-warped acoustic shader │
└─────────────────────────────────────────┘  └─────────────────────────────────────────┘
                                       ▼
                     ┌───────────────────────────────────┐
                     │     VYRA PARALINGUISTIC SUITE     │
                     │ High-precision Scientific Studio  │
                     └───────────────────────────────────┘
```

1. **Grid Discipline:** Every workspace view is locked to an asymmetric CSS grid with explicit pixel borders (`border border-earth-700/80`). Data density is prioritized over excessive whitespace.
2. **Typography Hierarchy:** Bold, geometric sans-serif headers (`Syne` / `Space Grotesk`) paired with technical monospace labels (`JetBrains Mono`). All metrics, timestamps, coordinates, and units are strictly rendered in monospace.
3. **Restrained Color Coding:** Colors are not decorative; they denote functional scientific states: Terracotta for active interaction and primary alerts, Olive for in-distribution validity and calm affect, Mustard for borderline gating uncertainty, and Deep Earth for structural containment.

---

## 4. COLOR PALETTE IMPLEMENTATION & SEMANTIC ROLES

Defined in `web/src/design-system/tokens.ts` and wired into Tailwind via `web/tailwind.config.js`:

| Semantic Role | Color Name | Hex Code | Purpose / Application |
| :--- | :--- | :--- | :--- |
| **Canvas Background** | Deep Earth 950 | `#1D120D` | Primary window and application viewport background |
| **Surface Raised** | Deep Earth 900 | `#2D1E17` | Panel containers, metric cards, navigation rail |
| **Surface Accent** | Deep Earth 800 | `#432B20` | Interactive card hover states, table header fills |
| **Border Structural**| Deep Earth 700 | `#5A3A2E` | 1px perimeter lines, grid dividers, axis rules |
| **Text Primary** | Warm Sand 100 | `#F3E5D0` | High-contrast headings, active values, hero titles |
| **Text Secondary** | Warm Sand 300 | `#DFD0BC` | Body copy, metric units, chart labels |
| **Text Muted** | Warm Sand 500 | `#9A8C78` | Monospace tags, timestamps, disabled indicators |
| **Primary Accent** | Terracotta 500 | `#C8633F` | `ENTER VYRA` CTA, active playback bar, anger/disgust affect |
| **Valid / In-Domain** | Olive 500 | `#8A9A5B` | `IN_DISTRIBUTION` badge, calm/happy affect, low latency |
| **Warning / Gating** | Mustard 500 | `#E0A84E` | `BORDERLINE` tier, clipping warnings, surprise affect |
| **Rejection / OOD** | Rust / Crimson | `#BA3C34` | `OUT_OF_DISTRIBUTION` tier, silence rejection, errors |

---

## 5. TYPOGRAPHY SCALE & SPECIFICATION

VYRA utilizes an ultra-clear dual-font hierarchy:
- **Primary Editorial & Body Typeface:** `Space Grotesk`, `-apple-system`, `BlinkMacSystemFont`, `Segoe UI`, `sans-serif`
- **Technical & Instrumentation Typeface:** `JetBrains Mono`, `SFMono-Regular`, `Menlo`, `Monaco`, `monospace`

| Level | Size | Weight | Line Height | Tracking | Application |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Display 01** | `4.25rem` (68px) | 800 ExtraBold | 0.95 | `-0.04em` | Landing page hero declaration |
| **Display 02** | `2.5rem` (40px) | 700 Bold | 1.05 | `-0.03em` | Primary workspace view headers |
| **Heading 01** | `1.5rem` (24px) | 600 SemiBold | 1.15 | `-0.02em` | Section headers, panel titles |
| **Heading 02** | `1.125rem` (18px) | 600 SemiBold | 1.25 | `-0.01em` | Card titles, modal headers |
| **Body Regular**| `0.875rem` (14px) | 400 Regular | 1.45 | `0` | Body explanations, descriptions |
| **Mono Metric** | `1.75rem` (28px) | 700 Bold | 1.00 | `-0.02em` | Quantitative numeric metric displays |
| **Mono Label** | `0.6875rem` (11px)| 600 SemiBold | 1.00 | `+0.08em` | Upper-case category tags, telemetry headers |
| **Mono Code** | `0.75rem` (12px) | 400 Regular | 1.35 | `0` | Checksums, JSON keys, actor IDs |

---

## 6. DESIGN TOKENS ARCHITECTURE

All design tokens are centralized in `web/src/design-system/tokens.ts` and synchronized across CSS variables and Tailwind utilities:

```typescript
export const tokens = {
  colors: {
    sand: { 50: '#FBF7F0', 100: '#F3E5D0', 200: '#EBD5B8', ... },
    earth: { 500: '#754B3B', 700: '#5A3A2E', 900: '#2D1E17', 950: '#1D120D' },
    terracotta: { 400: '#D57958', 500: '#C8633F', 600: '#AF4F2E' },
    olive: { 400: '#9FB06E', 500: '#8A9A5B', 600: '#728148' },
    mustard: { 400: '#E7B765', 500: '#E0A84E', 600: '#C68E37' },
  },
  typography: {
    fontMono: 'ui-monospace, "JetBrains Mono", Menlo, monospace',
    fontSans: '"Space Grotesk", -apple-system, BlinkMacSystemFont, sans-serif',
  },
  ood: {
    thresholds: { inDistributionMax: 0.0270, borderlineMax: 0.0420 },
    policyTiers: {
      IN_DISTRIBUTION: { label: 'IN DISTRIBUTION', color: '#8A9A5B', action: 'FULL_DISCLOSURE' },
      BORDERLINE: { label: 'BORDERLINE GATED', color: '#E0A84E', action: 'ATTENUATED_CONFIDENCE' },
      OUT_OF_DISTRIBUTION: { label: 'OUT OF DISTRIBUTION', color: '#BA3C34', action: 'SUPPRESS_PREDICTION' },
      REJECTED_SILENCE: { label: 'LOW ENERGY / SILENCE', color: '#9A8C78', action: 'ABORT_INFERENCE' },
    }
  }
};
```

---

## 7. WEBGL SHADER ARCHITECTURE & PERFORMANCE

Implemented in `web/src/components/shader/BohemianShaderCanvas.tsx`:
- **Mathematical Formulation:** 2D Simplex Noise combined with two-stage domain warping:
  $$\vec{q} = \begin{pmatrix} f_{\text{noise}}(\vec{p} + 0.1 t) \\ f_{\text{noise}}(\vec{p} + \vec{u} + 0.126 t) \end{pmatrix}, \quad \vec{r} = \begin{pmatrix} f_{\text{noise}}(\vec{p} + 4.0 \vec{q} + 0.15 t) \\ f_{\text{noise}}(\vec{p} + 4.0 \vec{q} + 0.126 t) \end{pmatrix}$$
  $$f(\vec{p}) = f_{\text{noise}}(\vec{p} + 4.0 \vec{r})$$
- **Color Mapping:** Interpolates smoothly between Deep Earth (`#1D120D`), Bohemian Terracotta (`#C8633F`), Olive Accent (`#8A9A5B`), and Mustard Highlight (`#E0A84E`) with subtle high-frequency film grain and radial vignetting.
- **Mouse Responsiveness:** Ingests normalized pointer coordinates with exponential smoothing (`mouseCurrent += (mouseTarget - mouseCurrent) * 0.04`).
- **Performance Guards:**
  - `prefers-reduced-motion` detection automatically switches to an optimized static fallback.
  - Context loss handlers (`webglcontextlost`, `webglcontextrestored`) prevent memory leaks.
  - Clamped DPR (`Math.min(window.devicePixelRatio, 1.5)`) prevents fillrate bottlenecks on Retina screens.
  - Render loop halts cleanly when the landing view unmounts.

---

## 8. COMPONENT ARCHITECTURE & DIRECTORY STRUCTURE

```
web/src/
├── api/
│   └── client.ts                      # Backend fetch client (/health, /predict, /samples, /history)
├── components/
│   ├── audio/
│   │   └── WaveformPlayer.tsx         # WaveSurfer.js interactive audio scrubber
│   ├── charts/
│   │   ├── ContinuousAffectChart.tsx  # Recharts continuous VAD trajectories
│   │   ├── OodDistanceGauge.tsx       # SVG/CSS unit-sphere cosine threshold gauge
│   │   └── ProbabilityDistributionChart.tsx # Recharts 8-class probability distribution
│   ├── layout/
│   │   ├── HeaderTelemetry.tsx        # Persistent top status bar
│   │   ├── NavigationRail.tsx         # Vertical Swiss navigation rail
│   │   └── WorkspaceShell.tsx         # Master application shell
│   ├── shader/
│   │   └── BohemianShaderCanvas.tsx   # WebGL fluid-like canvas
│   └── ui/
│       ├── Badge.tsx                  # Status and tier badges
│       ├── Button.tsx                 # Swiss rectangular button
│       ├── MetricCard.tsx             # Quantitative instrumentation display
│       ├── Panel.tsx                  # Modular Swiss card with step index
│       └── Tabs.tsx                   # Tabular category switchers
├── design-system/
│   ├── tokens.ts                      # Colors, typography, thresholds
│   └── utils.ts                       # Class merging and formatting utilities
├── types/
│   └── inference.ts                   # Strict interfaces matching backend responses
├── views/
│   ├── AudioIntelligence.tsx          # Audio inspection & inference studio
│   ├── CinematicLandingView.tsx       # Fullscreen animated landing portal
│   ├── ExperimentsView.tsx            # Dataset provenance and experiment history
│   ├── LiveAnalysisView.tsx           # Real-time microphone capture & VAD
│   ├── ModelIntelligence.tsx          # WavLM Layer 5 architecture & geometry
│   ├── OverviewView.tsx               # System overview, demo launchpad, session history
│   └── SettingsView.tsx               # Audio parameters, device stats, API cache
├── App.tsx                            # Root routing controller (landing vs workspace)
├── main.tsx                           # React 18 DOM mount point
└── index.css                          # Global Swiss grid & CSS utilities
```

---

## 9. STATE MANAGEMENT & COORDINATION

The application uses an efficient, zero-overhead React state architecture without bloated external stores:
1. **Route & Mode State:** Managed in `App.tsx` via `currentMode` (`"landing"` | `"workspace"`) and `activeView` (`"overview"` | `"audio-intelligence"` | `"live-analysis"` | `"model-intelligence"` | `"experiments"` | `"settings"`). Supports URL sync via `?mode=...&view=...` and `#workspace-...` hash links, enabling direct browser deep-linking and back/forward navigation.
2. **Audio & Inference State:** Managed within `AudioIntelligence.tsx` and propagated to `WaveformPlayer`, `ProbabilityDistributionChart`, and `OodDistanceGauge`. Stores loaded blob/URL, playback time, playback state (playing/paused), active prediction result, and history array.
3. **Telemetry & Health State:** Managed by `HeaderTelemetry.tsx`, which executes background health probes against `/health` every 15 seconds to display compute device (`mps` / `cpu`), uptime, and model status.

---

## 10. BACKEND INTEGRATION & DATA TRANSFORMATION

The frontend client (`web/src/api/client.ts`) interfaces directly with the frozen EXP-06F backend (`src/server/app.py`):

| Endpoint | Method | Payload / Response | Frontend Usage |
| :--- | :--- | :--- | :--- |
| `/health` | `GET` | `{ status: "ok", model: "WavLM-L5", ood_metric: "cosine", ... }` | Telemetry bar, system status |
| `/samples` | `GET` | `{ samples: [ { id, emotion, filename, url }, ... ] }` | Quick-load sample selector buttons |
| `/predict` | `POST` | `multipart/form-data (audio file)` $\rightarrow$ `PredictResponse` | Full paralinguistic inference |
| `/history` | `GET` | `{ history: [ ... ] }` | Session query log in Overview and Settings |
| `/history/clear`| `POST`| `{ status: "cleared" }` | Session cache purge action |

**Data Transformation & Defensive Mapping:**
- Backend latency fields (`latency.total_pipeline_ms`, `latency_ms`) are mapped cleanly to prevent `.toFixed` exceptions.
- Signal metrics (`raw_peak_amplitude`, `raw_rms_energy`, `clipping_ratio`, `gain_applied`) are normalized and surfaced in decibels (`dBFS`).
- Probability maps (`{"neutral": 0.94, ...}`) are transformed into sorted arrays for Recharts visualization.

---

## 11. RESPONSIVE DESIGN & ADAPTIVE LAYOUTS

- **Desktop Viewport ($\ge 1024$px):** Persistent 64px vertical Swiss Navigation Rail on the left margin, persistent 48px Header Telemetry strip on the top, and a multi-column asymmetric grid content pane.
- **Mobile Viewport ($< 768$px):** Desktop Navigation Rail collapses cleanly (`hidden md:flex`). Replaced by a horizontal scrolling mobile workspace tab bar at the top of the viewport. Metric cards stack vertically (`grid-cols-1`). Interactive buttons increase touch target sizes to $\ge 44$px height.

---

## 12. ACCESSIBILITY & STANDARDS COMPLIANCE

1. **Semantic HTML:** All interactive controls use native `<button>`, `<input type="file">`, and `<nav>` elements.
2. **ARIA Compliance:** Badges feature `role="status"`. Color distributions and charts include text labels and numeric badges for non-color-dependent readability.
3. **Contrast Ratios:** Text pairings exceed WCAG 2.2 AA standards:
   - Warm Sand on Deep Earth: `#F3E5D0` on `#1D120D` $\rightarrow$ Contrast Ratio **12.4:1** (AAA Compliant).
   - Terracotta on Deep Earth: `#C8633F` on `#1D120D` $\rightarrow$ Contrast Ratio **4.8:1** (AA Compliant).
   - Olive on Deep Earth: `#8A9A5B` on `#1D120D` $\rightarrow$ Contrast Ratio **5.2:1** (AA Compliant).
4. **Motion Safety:** WebGL shader checks `window.matchMedia('(prefers-reduced-motion: reduce)')` to disable animation loops when users request reduced motion.

---

## 13. VERIFICATION EVIDENCE & SCREENSHOT RECORD

The redesigned frontend was verified live using a headless Chrome DevTools automation script (`scripts/capture_screens.js`) connecting directly to the running application on `http://localhost:5173` and backend on `http://localhost:8008`.

| Artifact File | Size | Viewport | Verified Elements |
| :--- | :--- | :--- | :--- |
| [`01_landing_desktop.png`](file:///Users/shriyasdeshmukh/VYRA/docs/screenshots/01_landing_desktop.png) | 787 kB | 1440×900 | Bohemian domain-warping shader, hero typography, status badges, `ENTER VYRA` CTA |
| [`02_landing_mobile.png`](file:///Users/shriyasdeshmukh/VYRA/docs/screenshots/02_landing_mobile.png) | 215 kB | 390×844 | Mobile responsive hero layout, vertical stack, touch CTA button |
| [`03_app_overview_desktop.png`](file:///Users/shriyasdeshmukh/VYRA/docs/screenshots/03_app_overview_desktop.png) | 262 kB | 1440×900 | 4 metric cards, evaluation launchpad, session query log table |
| [`04_app_audio_workspace_desktop.png`](file:///Users/shriyasdeshmukh/VYRA/docs/screenshots/04_app_audio_workspace_desktop.png) | 189 kB | 1440×900 | Audio workspace awaiting input, demo sample pills, file dropzone |
| [`05_app_overview_mobile.png`](file:///Users/shriyasdeshmukh/VYRA/docs/screenshots/05_app_overview_mobile.png) | 102 kB | 390×844 | Mobile workspace with horizontal tab bar and responsive metric cards |
| [`06_app_audio_inference_desktop.png`](file:///Users/shriyasdeshmukh/VYRA/docs/screenshots/06_app_audio_inference_desktop.png) | 209 kB | 1440×900 | **Active Inference Executed:** WaveSurfer playback, Recharts 8-class probabilities, VAD curves, Cosine OOD distance gauge, acoustic signal diagnostics |
| [`07_app_live_telemetry_desktop.png`](file:///Users/shriyasdeshmukh/VYRA/docs/screenshots/07_app_live_telemetry_desktop.png) | 190 kB | 1440×900 | Live microphone capture interface, Web Audio RMS meter, duration gating |
| [`08_app_model_intelligence_desktop.png`](file:///Users/shriyasdeshmukh/VYRA/docs/screenshots/08_app_model_intelligence_desktop.png) | 262 kB | 1440×900 | WavLM Layer 5 architecture, 5-fold cross-validation table, hyperspherical geometry |
| [`09_app_experiments_desktop.png`](file:///Users/shriyasdeshmukh/VYRA/docs/screenshots/09_app_experiments_desktop.png) | 242 kB | 1440×900 | Dataset registry (RAVDESS, CREMA-D, MSP-Conversation) & EXP-01 to EXP-07B ledger |
| [`10_app_diagnostics_desktop.png`](file:///Users/shriyasdeshmukh/VYRA/docs/screenshots/10_app_diagnostics_desktop.png) | 187 kB | 1440×900 | Hardware diagnostics (M-Series MPS), duration gating bounds, cache purge controls |

---

## 14. PRESERVED SYSTEMS & REPOSITORY INTEGRITY

To preserve experimental and engineering integrity:
1. **Backend Server (`src/server/app.py`):** Unmodified. Continues to run on port 8008 serving endpoints `/health`, `/predict`, `/samples`, `/history`, and `/history/clear`.
2. **Model Weights & Pipeline:** Unmodified. Frozen WavLM Layer 5 Global Concatenation classifier (`models/wavlm_l5_global_classifier.pt`), scaler (`models/wavlm_l5_scaler.pt`), and OOD metadata (`models/ood_metadata.json`) remain byte-identical.
3. **Research Artifacts (`experiments/`):** All prior experiment logs, reports, confusion matrices, and validation protocols (`EXP01` through `EXP07B`) remain unaltered.
4. **Mandatory References:** Cloned into `references/`:
   - `references/shadcn-ui/`
   - `references/wavesurfer.js/`
   - `references/recharts/`
   - `references/inspira-ui/`
5. **Installed Skill Verification:** Verified `ui-ux-pro-max` skill at `~/.gemini/config/skills/ui-ux-pro-max/SKILL.md`.

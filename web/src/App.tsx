import React, { useState, useEffect } from "react";
import { WorkspaceShell } from "./components/layout/WorkspaceShell";
import { ViewId } from "./components/layout/NavigationRail";
import { CinematicLandingView } from "./views/CinematicLandingView";
import { OverviewView } from "./views/OverviewView";
import { AudioIntelligence } from "./views/AudioIntelligence";
import { LiveAnalysisView } from "./views/LiveAnalysisView";
import { ModelIntelligence } from "./views/ModelIntelligence";
import { ExperimentsView } from "./views/ExperimentsView";
import { SettingsView } from "./views/SettingsView";
import { 
  checkBackendHealth, 
  fetchSampleAudios, 
  fetchSessionHistory 
} from "./api/client";
import { BackendHealthResponse, SampleItem, HistoryItem, PredictResponse } from "./types/inference";

export const App: React.FC = () => {
  // Support both URL search params (?mode=workspace&view=...) and URL hash (#workspace-...)
  const params = new URLSearchParams(window.location.search);
  const modeFromQuery = params.get("mode");
  const viewFromQuery = params.get("view") as ViewId | null;
  const hashMode = window.location.hash.includes("workspace") ? "workspace" : null;

  const initialMode = modeFromQuery === "workspace" || hashMode === "workspace" ? "workspace" : "landing";
  const [appMode, setAppMode] = useState<"landing" | "workspace">(initialMode);
  const [activeView, setActiveView] = useState<ViewId>(viewFromQuery || "overview");
  const [selectedSampleForAudio, setSelectedSampleForAudio] = useState<SampleItem | null>(null);
  const [backendHealth, setBackendHealth] = useState<BackendHealthResponse | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [history, setHistory] = useState<HistoryItem[]>([]);

  // Default demo samples
  const DEFAULT_SAMPLES: SampleItem[] = [
    { filename: "01_neutral.wav", emotion: "neutral", url: "http://localhost:8008/samples/01_neutral.wav" },
    { filename: "02_happy.wav", emotion: "happy", url: "http://localhost:8008/samples/02_happy.wav" },
    { filename: "03_sad.wav", emotion: "sad", url: "http://localhost:8008/samples/03_sad.wav" },
    { filename: "04_angry.wav", emotion: "angry", url: "http://localhost:8008/samples/04_angry.wav" },
    { filename: "05_fearful.wav", emotion: "fearful", url: "http://localhost:8008/samples/05_fearful.wav" },
  ];

  const loadHealthAndData = async () => {
    try {
      const h = await checkBackendHealth();
      setBackendHealth(h);
    } catch {
      setBackendHealth(null);
    }

    try {
      const s = await fetchSampleAudios();
      setSamples(s.length > 0 ? s : DEFAULT_SAMPLES);
    } catch {
      setSamples(DEFAULT_SAMPLES);
    }

    try {
      const hist = await fetchSessionHistory();
      setHistory(hist);
    } catch {
      // Ignored
    }
  };

  useEffect(() => {
    loadHealthAndData();
    const interval = setInterval(() => {
      checkBackendHealth()
        .then(setBackendHealth)
        .catch(() => setBackendHealth(null));
    }, 10000);

    const handleHashChange = () => {
      if (window.location.hash.includes("workspace")) {
        setAppMode("workspace");
      } else {
        setAppMode("landing");
      }
    };
    window.addEventListener("hashchange", handleHashChange);

    return () => {
      clearInterval(interval);
      window.removeEventListener("hashchange", handleHashChange);
    };
  }, []);

  const enterWorkspace = (targetView: ViewId = "overview") => {
    setActiveView(targetView);
    setAppMode("workspace");
    window.location.hash = `#workspace-${targetView}`;
  };

  const returnToLanding = () => {
    setAppMode("landing");
    window.location.hash = "";
  };

  const handleSelectSampleFromOverview = (sample: SampleItem) => {
    setSelectedSampleForAudio(sample);
    setActiveView("audio-intelligence");
  };

  const handleInferenceComplete = (result: PredictResponse) => {
    // Add to session history
    const newItem: HistoryItem = {
      timestamp: result.timestamp,
      filename: result.audio?.input_filename || "unknown.wav",
      duration_sec: result.audio?.effective_duration_sec || 0,
      predicted_class: result.prediction?.predicted_class || "abstain",
      confidence: result.prediction?.confidence || 0,
      abstention_tier: result.abstention_tier,
      ood_distance: result.ood_diagnostics?.distance || 0,
      total_latency_ms: result.telemetry?.total_pipeline_ms || 0,
      rtf: result.telemetry?.real_time_factor || 0,
    };
    setHistory((prev) => [newItem, ...prev.slice(0, 49)]);
  };

  if (appMode === "landing") {
    return (
      <CinematicLandingView
        onEnter={() => enterWorkspace("overview")}
        onExploreTech={() => enterWorkspace("model-intelligence")}
        health={backendHealth}
      />
    );
  }

  return (
    <WorkspaceShell
      activeView={activeView}
      onViewChange={(v) => {
        setActiveView(v);
        window.location.hash = `#workspace-${v}`;
      }}
      backendHealth={backendHealth}
      onReturnHome={returnToLanding}
    >
      {activeView === "overview" && (
        <OverviewView
          health={backendHealth}
          samples={samples}
          history={history}
          onNavigateToAudio={() => setActiveView("audio-intelligence")}
          onSelectSampleForAudio={handleSelectSampleFromOverview}
        />
      )}

      {activeView === "audio-intelligence" && (
        <AudioIntelligence
          samples={samples}
          onInferenceComplete={handleInferenceComplete}
        />
      )}

      {activeView === "live-analysis" && <LiveAnalysisView />}

      {activeView === "model-intelligence" && <ModelIntelligence />}

      {activeView === "experiments" && <ExperimentsView />}

      {activeView === "settings" && (
        <SettingsView
          health={backendHealth}
          onRefreshHealth={loadHealthAndData}
          onHistoryCleared={() => setHistory([])}
        />
      )}
    </WorkspaceShell>
  );
};

export default App;

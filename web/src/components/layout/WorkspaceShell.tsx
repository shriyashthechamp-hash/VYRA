import React from "react";
import { NavigationRail, ViewId } from "./NavigationRail";
import { HeaderTelemetry } from "./HeaderTelemetry";
import { BohemianShaderCanvas } from "../shader/BohemianShaderCanvas";
import { BackendHealthResponse } from "../../types/inference";
import { cn } from "../../design-system/utils";

export interface WorkspaceShellProps {
  activeView: ViewId;
  onViewChange: (view: ViewId) => void;
  backendHealth: BackendHealthResponse | null;
  onReturnHome?: () => void;
  children: React.ReactNode;
}

const VIEW_TITLES: Record<ViewId, string> = {
  overview: "Scientific Intelligence Overview",
  "audio-intelligence": "Audio Intelligence Workspace",
  "live-analysis": "Live Telemetry & Ingestion",
  "model-intelligence": "Model Architecture & Evaluation",
  experiments: "Datasets, Splits & Provenance",
  settings: "System Diagnostics & Hardware",
};

const MOBILE_NAV: { id: ViewId; label: string; code: string }[] = [
  { id: "overview", label: "Overview", code: "01" },
  { id: "audio-intelligence", label: "Audio", code: "02" },
  { id: "live-analysis", label: "Live", code: "03" },
  { id: "model-intelligence", label: "Model", code: "04" },
  { id: "experiments", label: "Data", code: "05" },
  { id: "settings", label: "System", code: "06" },
];

export const WorkspaceShell: React.FC<WorkspaceShellProps> = ({
  activeView,
  onViewChange,
  backendHealth,
  onReturnHome,
  children,
}) => {
  return (
    <div className="flex min-h-screen w-full bg-earth-950 font-sans text-sand-100 select-none relative">
      {/* Background Ambience: Swiss Grid with subtle Bohemian ambient warmth */}
      <div className="fixed inset-0 swiss-grid-pattern pointer-events-none opacity-40 z-0" />
      <div 
        className="fixed inset-0 pointer-events-none opacity-20 z-0"
        style={{
          background: "radial-gradient(circle at 80% 20%, rgba(200, 99, 63, 0.12) 0%, transparent 60%), radial-gradient(circle at 20% 80%, rgba(138, 154, 91, 0.08) 0%, transparent 50%)"
        }}
      />

      {/* Navigation Rail (Desktop) */}
      <NavigationRail
        activeView={activeView}
        onViewChange={onViewChange}
        backendHealthy={Boolean(backendHealth?.status === "HEALTHY")}
        onReturnHome={onReturnHome}
      />

      {/* Main Workspace Frame */}
      <div className="flex-1 flex flex-col min-h-screen relative z-10 w-full overflow-x-hidden">
        <HeaderTelemetry
          health={backendHealth}
          activeViewTitle={VIEW_TITLES[activeView]}
        />

        {/* Mobile Horizontal Workspace Switcher */}
        <div className="md:hidden flex items-center overflow-x-auto border-b border-earth-700/80 bg-earth-900/95 px-3 py-2 gap-1.5 shrink-0">
          <button
            onClick={onReturnHome}
            className="px-2 py-1 bg-terracotta text-sand-50 font-mono text-3xs font-bold uppercase shrink-0"
          >
            VYRA
          </button>
          {MOBILE_NAV.map((item) => (
            <button
              key={item.id}
              onClick={() => onViewChange(item.id)}
              className={cn(
                "px-2.5 py-1 font-mono text-3xs uppercase tracking-wider whitespace-nowrap shrink-0 border transition-all cursor-pointer",
                activeView === item.id
                  ? "bg-earth-850 text-sand-50 border-terracotta font-bold"
                  : "text-sand-400 border-transparent hover:text-sand-200"
              )}
            >
              <span className="text-terracotta mr-1 font-bold">{item.code}</span>
              {item.label}
            </button>
          ))}
        </div>

        {/* Viewport View Content */}
        <main className="flex-1 p-4 md:p-8 space-y-6 overflow-y-auto">
          {children}
        </main>
      </div>
    </div>
  );
};

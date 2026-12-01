import React from "react";
import { BackendHealthResponse } from "../../types/inference";
import { cn } from "../../design-system/utils";
import { Cpu, Clock, Radio, Layers } from "lucide-react";

export interface HeaderTelemetryProps {
  health: BackendHealthResponse | null;
  activeViewTitle: string;
}

export const HeaderTelemetry: React.FC<HeaderTelemetryProps> = ({ health, activeViewTitle }) => {
  return (
    <header className="h-16 px-6 bg-earth-950/90 backdrop-blur-md border-b border-earth-700/80 flex items-center justify-between shrink-0 z-10">
      {/* Current Workspace Breadcrumb */}
      <div className="flex items-center gap-3">
        <span className="font-mono text-2xs uppercase tracking-widest text-sand-500 font-medium">WORKSPACE</span>
        <span className="text-earth-600">/</span>
        <h1 className="font-mono text-xs font-bold uppercase tracking-wider text-sand-50">
          {activeViewTitle}
        </h1>
      </div>

      {/* System Telemetry Badges */}
      <div className="flex items-center gap-2.5 overflow-x-auto">
        {/* Model Backbone */}
        <div className="flex items-center gap-2 px-3 py-1 bg-earth-900 border border-earth-700 font-mono text-2xs">
          <Layers className="w-3.5 h-3.5 text-terracotta" />
          <span className="text-sand-400">LAYER:</span>
          <span className="text-sand-100 font-bold">WAVLM L5 (1536D)</span>
        </div>

        {/* Compute Device */}
        <div className="flex items-center gap-2 px-3 py-1 bg-earth-900 border border-earth-700 font-mono text-2xs">
          <Cpu className="w-3.5 h-3.5 text-olive" />
          <span className="text-sand-400">DEVICE:</span>
          <span className="text-olive-light font-bold uppercase">{health?.device || "INITIALIZING"}</span>
        </div>

        {/* Guardrail Metric */}
        <div className="flex items-center gap-2 px-3 py-1 bg-earth-900 border border-earth-700 font-mono text-2xs">
          <Radio className="w-3.5 h-3.5 text-mustard" />
          <span className="text-sand-400">OOD GUARD:</span>
          <span className="text-mustard-light font-bold uppercase">{health?.ood_metric || "COSINE"}</span>
        </div>

        {/* Duration Limits */}
        <div className="hidden sm:flex items-center gap-2 px-3 py-1 bg-earth-900 border border-earth-700 font-mono text-2xs">
          <Clock className="w-3.5 h-3.5 text-sand-400" />
          <span className="text-sand-400">GATING:</span>
          <span className="text-sand-200 font-bold">0.5s – 10.0s</span>
        </div>
      </div>
    </header>
  );
};

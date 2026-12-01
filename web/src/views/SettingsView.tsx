import React, { useState } from "react";
import { Settings, Server, Cpu, HardDrive, Trash2, CheckCircle2, RefreshCw } from "lucide-react";
import { Panel } from "../components/ui/Panel";
import { Button } from "../components/ui/Button";
import { Badge } from "../components/ui/Badge";
import { BackendHealthResponse } from "../types/inference";
import { clearSessionHistory } from "../api/client";

export interface SettingsViewProps {
  health: BackendHealthResponse | null;
  onRefreshHealth: () => void;
  onHistoryCleared?: () => void;
}

export const SettingsView: React.FC<SettingsViewProps> = ({
  health,
  onRefreshHealth,
  onHistoryCleared,
}) => {
  const [clearing, setClearing] = useState(false);
  const [clearedNotice, setClearedNotice] = useState(false);

  const handleClear = async () => {
    setClearing(true);
    try {
      await clearSessionHistory();
      setClearedNotice(true);
      if (onHistoryCleared) onHistoryCleared();
      setTimeout(() => setClearedNotice(false), 3000);
    } finally {
      setClearing(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Backend Host & Diagnostics */}
        <Panel
          stepIndex="01"
          title="Inference Service Diagnostics"
          subtitle="Connection telemetry with local Python backend"
          headerRight={
            <Button size="sm" variant="ghost" onClick={onRefreshHealth} icon={<RefreshCw className="w-3.5 h-3.5" />}>
              Refresh
            </Button>
          }
        >
          <div className="space-y-3 font-mono text-2xs">
            <div className="flex items-center justify-between py-2 border-b border-earth-800">
              <span className="text-sand-400">Endpoint URL</span>
              <span className="text-sand-100 font-bold">http://localhost:8008</span>
            </div>
            <div className="flex items-center justify-between py-2 border-b border-earth-800">
              <span className="text-sand-400">Health State</span>
              <Badge variant={health?.status === "HEALTHY" ? "success" : "warning"}>
                {health?.status || "DISCONNECTED"}
              </Badge>
            </div>
            <div className="flex items-center justify-between py-2 border-b border-earth-800">
              <span className="text-sand-400">Engine Uptime</span>
              <span className="text-sand-100">{health ? `${Math.round(health.uptime_sec)} seconds` : "N/A"}</span>
            </div>
            <div className="flex items-center justify-between py-2 border-b border-earth-800">
              <span className="text-sand-400">Compute Backend</span>
              <span className="text-sand-100 font-bold uppercase">{health?.device || "CPU"}</span>
            </div>
            <div className="flex items-center justify-between py-2 border-b border-earth-800">
              <span className="text-sand-400">OOD Metric Guard</span>
              <span className="text-sand-100 uppercase">{health?.ood_metric || "COSINE"}</span>
            </div>
          </div>
        </Panel>

        {/* Audio Processing Invariants */}
        <Panel
          stepIndex="02"
          title="Acoustic Pipeline Constraints"
          subtitle="Hard physical boundaries enforced by backend pre-gate"
        >
          <div className="space-y-3 font-mono text-2xs">
            <div className="flex items-center justify-between py-2 border-b border-earth-800">
              <span className="text-sand-400">Target Sample Rate</span>
              <span className="text-sand-100 font-bold">16,000 Hz (Mono)</span>
            </div>
            <div className="flex items-center justify-between py-2 border-b border-earth-800">
              <span className="text-sand-400">Duration Range</span>
              <span className="text-sand-100 font-bold">0.50s – 10.00s</span>
            </div>
            <div className="flex items-center justify-between py-2 border-b border-earth-800">
              <span className="text-sand-400">Digital Gain Bounding</span>
              <span className="text-sand-100 font-bold">Capped at +18.0 dB (8.0x)</span>
            </div>
            <div className="flex items-center justify-between py-2 border-b border-earth-800">
              <span className="text-sand-400">Energy Thresholds</span>
              <span className="text-sand-100 font-bold">Peak ≥ 0.005, RMS ≥ 0.0005</span>
            </div>
            <div className="flex items-center justify-between py-2 border-b border-earth-800">
              <span className="text-sand-400">Max Upload Size</span>
              <span className="text-sand-100 font-bold">25 MB</span>
            </div>
          </div>
        </Panel>
      </div>

      {/* Session Management */}
      <Panel
        stepIndex="03"
        title="Session Memory & Privacy"
        subtitle="Manage client-side inference history and cached samples"
      >
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 font-mono text-2xs">
          <p className="text-sand-400 max-w-lg leading-relaxed">
            Inference predictions and telemetry records are held in-memory for the current browser session. You can purge the session history buffer on the backend and in browser memory.
          </p>
          <div className="flex items-center gap-3">
            {clearedNotice && (
              <span className="text-olive-light flex items-center gap-1 font-semibold">
                <CheckCircle2 className="w-3.5 h-3.5" /> Cleared
              </span>
            )}
            <Button
              variant="outline"
              size="sm"
              onClick={handleClear}
              disabled={clearing}
              icon={<Trash2 className="w-3.5 h-3.5" />}
            >
              Clear Session Log
            </Button>
          </div>
        </div>
      </Panel>
    </div>
  );
};

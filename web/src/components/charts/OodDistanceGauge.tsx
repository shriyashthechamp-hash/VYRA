import React from "react";
import { OODDiagnostics, AbstentionTier } from "../../types/inference";
import { Badge } from "../ui/Badge";
import { formatOodDistance } from "../../design-system/utils";

export interface OodDistanceGaugeProps {
  diagnostics: OODDiagnostics | null;
  abstentionTier?: AbstentionTier;
}

export const OodDistanceGauge: React.FC<OodDistanceGaugeProps> = ({
  diagnostics,
  abstentionTier = "IN_DISTRIBUTION",
}) => {
  const distance = diagnostics?.distance ?? 0;
  const tauIn = diagnostics?.threshold_in ?? 0.0357;
  const tauOut = diagnostics?.threshold_out ?? 0.042;

  // Max display range for the linear gauge
  const maxScale = Math.max(0.08, distance * 1.25);
  const currentPct = Math.min(100, Math.max(0, (distance / maxScale) * 100));
  const tauInPct = (tauIn / maxScale) * 100;
  const tauOutPct = (tauOut / maxScale) * 100;

  return (
    <div className="bg-earth-850/60 border border-earth-700/70 p-4 space-y-3">
      <div className="flex items-center justify-between">
        <div>
          <span className="font-mono text-2xs uppercase tracking-wider text-sand-400 font-semibold block">
            Cosine Distance Guardrail
          </span>
          <span className="font-mono text-3xs text-sand-500">Unit-Sphere Centroid Separation</span>
        </div>
        <Badge variant={abstentionTier}>{abstentionTier}</Badge>
      </div>

      {/* Numerical Distance Readout */}
      <div className="flex items-baseline gap-2">
        <span className="font-mono text-2xl font-bold text-sand-50">
          {formatOodDistance(distance)}
        </span>
        <span className="font-mono text-3xs text-sand-400">
          (metric: {diagnostics?.distance_metric || "cosine"})
        </span>
      </div>

      {/* Visual Linear Scale */}
      <div className="space-y-1.5 pt-1">
        <div className="relative h-3 w-full bg-earth-950 border border-earth-700 overflow-hidden">
          {/* Green zone (In distribution) */}
          <div
            className="absolute top-0 bottom-0 left-0 bg-olive/25 border-r border-olive/60"
            style={{ width: `${tauInPct}%` }}
          />
          {/* Yellow zone (Uncertain) */}
          <div
            className="absolute top-0 bottom-0 bg-mustard/25 border-r border-mustard/60"
            style={{ left: `${tauInPct}%`, width: `${tauOutPct - tauInPct}%` }}
          />
          {/* Red zone (OOD) */}
          <div
            className="absolute top-0 bottom-0 right-0 bg-terracotta/20"
            style={{ left: `${tauOutPct}%` }}
          />

          {/* Current sample marker needle */}
          <div
            className="absolute top-0 bottom-0 w-1 bg-sand-50 shadow-sm z-10 transition-all duration-300"
            style={{ left: `calc(${currentPct}% - 2px)` }}
          />
        </div>

        {/* Scale labels */}
        <div className="flex justify-between font-mono text-3xs text-sand-400 pt-0.5">
          <span>0.0000</span>
          <span className="text-olive font-semibold">τ_in: {tauIn.toFixed(4)}</span>
          <span className="text-mustard font-semibold">τ_out: {tauOut.toFixed(4)}</span>
          <span>{maxScale.toFixed(4)}</span>
        </div>
      </div>
    </div>
  );
};

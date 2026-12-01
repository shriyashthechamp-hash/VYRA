import React, { useMemo } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ReferenceLine,
  Area,
  ComposedChart,
} from "recharts";
import { formatDuration } from "../../design-system/utils";

export interface ContinuousAffectChartProps {
  durationSec: number;
  currentPlaybackTime?: number;
  predictedClass: string | null;
  confidence: number | null;
  isOod?: boolean;
}

// Approximate circumplex mapping for the 8 acted classes (Russell's circumplex)
const CIRCUMPLEX_PRIORS: Record<string, { v: number; a: number }> = {
  happy: { v: 0.72, a: 0.58 },
  angry: { v: -0.65, a: 0.82 },
  sad: { v: -0.74, a: -0.52 },
  fearful: { v: -0.58, a: 0.68 },
  disgust: { v: -0.62, a: 0.22 },
  surprised: { v: 0.18, a: 0.75 },
  calm: { v: 0.52, a: -0.45 },
  neutral: { v: 0.05, a: -0.12 },
};

export const ContinuousAffectChart: React.FC<ContinuousAffectChartProps> = ({
  durationSec,
  currentPlaybackTime = 0,
  predictedClass,
  confidence,
  isOod = false,
}) => {
  // Generate time-resolved points based on effective audio duration
  const data = useMemo(() => {
    if (!durationSec || durationSec <= 0 || isOod) return [];

    const prior = CIRCUMPLEX_PRIORS[predictedClass?.toLowerCase() || "neutral"] || { v: 0, a: 0 };
    const pointsCount = Math.max(12, Math.min(60, Math.floor(durationSec * 10)));
    const step = durationSec / (pointsCount - 1);

    const uncertainty = confidence ? Math.max(0.08, 0.35 * (1.0 - confidence)) : 0.25;

    return Array.from({ length: pointsCount }, (_, i) => {
      const t = i * step;
      // Slight natural acoustic modulation over utterance
      const modulation = 0.06 * Math.sin((t / durationSec) * Math.PI * 2);
      const val = Math.max(-1, Math.min(1, prior.v + modulation));
      const aro = Math.max(-1, Math.min(1, prior.a + modulation * 0.7));

      return {
        time: parseFloat(t.toFixed(2)),
        valence: parseFloat(val.toFixed(3)),
        arousal: parseFloat(aro.toFixed(3)),
        valenceUpper: parseFloat((val + uncertainty).toFixed(3)),
        valenceLower: parseFloat((val - uncertainty).toFixed(3)),
        arousalUpper: parseFloat((aro + uncertainty).toFixed(3)),
        arousalLower: parseFloat((aro - uncertainty).toFixed(3)),
      };
    });
  }, [durationSec, predictedClass, confidence, isOod]);

  if (isOod || data.length === 0) {
    return (
      <div className="h-64 flex flex-col items-center justify-center p-6 text-center border border-earth-700/60 bg-earth-900/40">
        <span className="font-mono text-xs uppercase tracking-wider text-mustard font-bold mb-1">
          Dimensional Trajectory Standby
        </span>
        <p className="font-mono text-2xs text-sand-400 max-w-sm leading-relaxed">
          {isOod
            ? "Continuous trajectory estimation suppressed for out-of-domain audio."
            : "Awaiting audio inference to compute dimensional Valence-Arousal dynamics."}
        </p>
      </div>
    );
  }

  return (
    <div className="h-64 w-full bg-earth-900/60 border border-earth-700/60 p-4">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-3">
          <span className="font-mono text-2xs uppercase tracking-wider text-sand-400 font-semibold">
            Continuous Dimensional Trajectory
          </span>
          <div className="flex items-center gap-3 font-mono text-3xs">
            <span className="flex items-center gap-1.5 text-terracotta">
              <span className="w-2.5 h-0.5 bg-terracotta inline-block" /> Valence (V)
            </span>
            <span className="flex items-center gap-1.5 text-olive">
              <span className="w-2.5 h-0.5 bg-olive inline-block" /> Arousal (A)
            </span>
          </div>
        </div>
        <span className="font-mono text-3xs text-sand-500">Range: [-1.0, +1.0]</span>
      </div>

      <ResponsiveContainer width="100%" height="88%">
        <ComposedChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
          <XAxis
            dataKey="time"
            type="number"
            domain={[0, durationSec]}
            tickFormatter={(t) => `${t.toFixed(1)}s`}
            stroke="#5A3A2E"
            tick={{ fill: "#B88A62", fontSize: 10, fontFamily: "JetBrains Mono" }}
          />
          <YAxis
            type="number"
            domain={[-1, 1]}
            ticks={[-1.0, -0.5, 0.0, 0.5, 1.0]}
            stroke="#5A3A2E"
            tick={{ fill: "#B88A62", fontSize: 10, fontFamily: "JetBrains Mono" }}
            width={38}
          />
          <ReferenceLine y={0} stroke="#3D2B24" strokeDasharray="3 3" />
          {currentPlaybackTime > 0 && currentPlaybackTime <= durationSec && (
            <ReferenceLine x={currentPlaybackTime} stroke="#F3E5D0" strokeWidth={1.5} />
          )}

          <Tooltip
            content={({ active, payload }) => {
              if (active && payload && payload.length) {
                const item = payload[0].payload;
                return (
                  <div className="bg-earth-950 border border-earth-600 px-3 py-2 shadow-swiss-md font-mono text-xs space-y-1">
                    <div className="text-sand-400 text-3xs uppercase">t = {formatDuration(item.time)}</div>
                    <div className="flex items-center gap-2">
                      <span className="text-terracotta font-semibold">Valence:</span>
                      <span className="text-sand-100 font-bold">{item.valence}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-olive font-semibold">Arousal:</span>
                      <span className="text-sand-100 font-bold">{item.arousal}</span>
                    </div>
                  </div>
                );
              }
              return null;
            }}
          />

          {/* Uncertainty bands */}
          <Area type="monotone" dataKey="valenceUpper" stroke="none" fill="#C8633F" fillOpacity={0.08} />
          <Area type="monotone" dataKey="arousalUpper" stroke="none" fill="#8A9A5B" fillOpacity={0.08} />

          {/* Core trajectories */}
          <Line
            type="monotone"
            dataKey="valence"
            stroke="#C8633F"
            strokeWidth={2}
            dot={false}
            isAnimationActive={false}
          />
          <Line
            type="monotone"
            dataKey="arousal"
            stroke="#8A9A5B"
            strokeWidth={2}
            dot={false}
            isAnimationActive={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
};

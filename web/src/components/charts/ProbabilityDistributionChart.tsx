import React from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Cell,
} from "recharts";
import { EMOTION_COLORS, EmotionClass } from "../../design-system/tokens";
import { formatPercent } from "../../design-system/utils";

export interface ProbabilityDistributionChartProps {
  probabilities: Record<string, number> | null;
  predictedClass: string | null;
  isSuppressed?: boolean;
}

export const ProbabilityDistributionChart: React.FC<ProbabilityDistributionChartProps> = ({
  probabilities,
  predictedClass,
  isSuppressed = false,
}) => {
  if (isSuppressed || !probabilities) {
    return (
      <div className="h-64 flex flex-col items-center justify-center p-6 text-center border border-earth-700/60 bg-earth-900/40">
        <span className="font-mono text-xs uppercase tracking-wider text-terracotta font-bold mb-1">
          Probabilities Withheld
        </span>
        <p className="font-mono text-2xs text-sand-400 max-w-sm leading-relaxed">
          Audio signal falls outside verified training domain. Probability distribution suppressed to prevent hallucinatory classification.
        </p>
      </div>
    );
  }

  const data = Object.entries(probabilities)
    .map(([emotion, prob]) => ({
      emotion: emotion.toUpperCase(),
      rawEmotion: emotion.toLowerCase() as EmotionClass,
      probability: prob,
      isTop: emotion.toLowerCase() === predictedClass?.toLowerCase(),
    }))
    .sort((a, b) => b.probability - a.probability);

  return (
    <div className="h-64 w-full bg-earth-900/60 border border-earth-700/60 p-4">
      <div className="flex items-center justify-between mb-2">
        <span className="font-mono text-2xs uppercase tracking-wider text-sand-400 font-semibold">
          Layer 5 Softmax Distribution
        </span>
        <span className="font-mono text-3xs text-sand-500">8 RAVDESS Categories</span>
      </div>

      <ResponsiveContainer width="100%" height="90%">
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 4, right: 30, left: 24, bottom: 4 }}
        >
          <XAxis
            type="number"
            domain={[0, 1]}
            tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
            stroke="#5A3A2E"
            tick={{ fill: "#B88A62", fontSize: 10, fontFamily: "JetBrains Mono" }}
          />
          <YAxis
            type="category"
            dataKey="emotion"
            stroke="#5A3A2E"
            tick={{ fill: "#F3E5D0", fontSize: 10, fontFamily: "JetBrains Mono", fontWeight: 600 }}
            width={72}
          />
          <Tooltip
            content={({ active, payload }) => {
              if (active && payload && payload.length) {
                const item = payload[0].payload;
                return (
                  <div className="bg-earth-950 border border-earth-600 px-3 py-1.5 shadow-swiss-md font-mono text-xs">
                    <span className="text-sand-300 font-medium">{item.emotion}: </span>
                    <span className="text-sand-50 font-bold">{formatPercent(item.probability)}</span>
                  </div>
                );
              }
              return null;
            }}
          />
          <Bar dataKey="probability" radius={[0, 0, 0, 0]} barSize={14}>
            {data.map((entry) => (
              <Cell
                key={`cell-${entry.emotion}`}
                fill={EMOTION_COLORS[entry.rawEmotion] || "#8A9A5B"}
                opacity={entry.isTop ? 1.0 : 0.65}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
};

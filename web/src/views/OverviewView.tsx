import React from "react";
import { 
  Activity, 
  Layers, 
  Cpu, 
  ShieldCheck, 
  ArrowRight,
  TrendingUp,
  Clock,
  Radio,
  FileAudio
} from "lucide-react";
import { Panel } from "../components/ui/Panel";
import { MetricCard } from "../components/ui/MetricCard";
import { Button } from "../components/ui/Button";
import { Badge } from "../components/ui/Badge";
import { BackendHealthResponse, SampleItem, HistoryItem } from "../types/inference";
import { formatDuration, formatPercent } from "../design-system/utils";

export interface OverviewViewProps {
  health: BackendHealthResponse | null;
  samples: SampleItem[];
  history: HistoryItem[];
  onNavigateToAudio: () => void;
  onSelectSampleForAudio: (sample: SampleItem) => void;
}

export const OverviewView: React.FC<OverviewViewProps> = ({
  health,
  samples,
  history,
  onNavigateToAudio,
  onSelectSampleForAudio,
}) => {
  return (
    <div className="space-y-6">
      {/* Top Telemetry Metric Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Engine Status"
          value={health?.status || "CHECKING"}
          badge={<Badge variant={health?.status === "HEALTHY" ? "success" : "warning"}>{health?.status || "WAITING"}</Badge>}
          subtext={`Uptime: ${health ? Math.round(health.uptime_sec) : 0}s · Localhost :8008`}
          highlight={health?.status === "HEALTHY"}
        />

        <MetricCard
          label="Backbone Architecture"
          value="Layer 5"
          unit="(1536D)"
          badge={<Badge variant="info">FROZEN</Badge>}
          subtext="microsoft/wavlm-base-plus (Mean+Std)"
        />

        <MetricCard
          label="Speaker-Disjoint UAR"
          value="76.89%"
          badge={<Badge variant="success">CONFIRMED</Badge>}
          subtext="5-Fold Cross-Validation on RAVDESS"
        />

        <MetricCard
          label="OOD Distance Guard"
          value={health?.ood_metric ? health.ood_metric.toUpperCase() : "COSINE"}
          badge={<Badge variant="inDistribution">ACTIVE</Badge>}
          subtext="τ_in: 0.0357 · τ_out: 0.0420"
        />
      </div>

      {/* Two Column Layout: Launchpad & System Integrity */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Quick Evaluation Launchpad (7 cols) */}
        <div className="lg:col-span-7 space-y-6">
          <Panel
            stepIndex="01"
            title="Instant Paralinguistic Evaluation Launchpad"
            subtitle="Pre-loaded reference WAV recordings across the 8-class RAVDESS taxonomy"
            headerRight={
              <Button size="sm" variant="ghost" onClick={onNavigateToAudio} icon={<ArrowRight className="w-3.5 h-3.5" />}>
                Go to Workspace
              </Button>
            }
          >
            <div className="space-y-4">
              <p className="font-mono text-2xs text-sand-400 leading-relaxed">
                Click any benchmark recording to load it immediately into the Audio Intelligence workspace for WaveSurfer acoustic inspection, WavLM Layer 5 feature extraction, and Cosine OOD evaluation.
              </p>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                {samples.slice(0, 8).map((sample) => (
                  <button
                    key={sample.filename}
                    onClick={() => {
                      onSelectSampleForAudio(sample);
                      onNavigateToAudio();
                    }}
                    className="p-3 bg-earth-850 hover:bg-earth-800 border border-earth-700/80 transition-all duration-150 text-left group cursor-pointer"
                  >
                    <div className="flex items-center justify-between mb-2">
                      <span className="font-mono text-3xs uppercase tracking-wider text-sand-500 group-hover:text-terracotta transition-colors font-bold">
                        {sample.emotion}
                      </span>
                      <FileAudio className="w-3.5 h-3.5 text-sand-500 group-hover:text-sand-200" />
                    </div>
                    <span className="font-mono text-2xs font-semibold text-sand-200 group-hover:text-sand-50 block truncate">
                      {sample.filename}
                    </span>
                  </button>
                ))}
              </div>

              <div className="p-3 bg-earth-850 border border-earth-700/60 flex items-center justify-between">
                <span className="font-mono text-3xs text-sand-400">
                  Custom WAV recordings accepted via drag-and-drop (0.50s - 10.00s)
                </span>
                <Button size="sm" variant="outline" onClick={onNavigateToAudio}>
                  Upload Custom Audio
                </Button>
              </div>
            </div>
          </Panel>

          {/* Recent Analytical Query Stream */}
          <Panel
            stepIndex="02"
            title="Session Inference Telemetry History"
            subtitle="Cached in-memory audit log of recent paralinguistic predictions"
          >
            {history.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-2xs">
                  <thead>
                    <tr className="border-b border-earth-700 text-sand-500 uppercase tracking-wider">
                      <th className="pb-2">Timestamp</th>
                      <th className="pb-2">File</th>
                      <th className="pb-2">Class</th>
                      <th className="pb-2">Conf</th>
                      <th className="pb-2">OOD Tier</th>
                      <th className="pb-2">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-earth-800">
                    {history.slice(0, 5).map((h, idx) => {
                      const latencyVal = h.total_latency_ms ?? (h as any).latency_ms;
                      const confVal = h.confidence ?? (h as any).raw_probability;
                      const tierVal = h.abstention_tier || (h as any).ood_status || "IN_DISTRIBUTION";
                      return (
                        <tr key={idx} className="hover:bg-earth-850/40">
                          <td className="py-2.5 text-sand-400">{h.timestamp}</td>
                          <td className="py-2.5 text-sand-200 font-semibold truncate max-w-[140px]">{h.filename}</td>
                          <td className="py-2.5 text-sand-100 uppercase font-bold">{h.predicted_class || "SUPPRESSED"}</td>
                          <td className="py-2.5 text-terracotta">{confVal ? formatPercent(confVal) : "N/A"}</td>
                          <td className="py-2.5">
                            <Badge variant={tierVal}>{tierVal}</Badge>
                          </td>
                          <td className="py-2.5 text-sand-300">
                            {latencyVal != null ? Number(latencyVal).toFixed(1) + " ms" : "—"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="py-8 text-center text-sand-500 font-mono text-2xs">
                No session inferences executed yet. Run an analysis in the Audio Intelligence workspace to generate telemetry records.
              </div>
            )}
          </Panel>
        </div>

        {/* Right Column: Scientific Invariants & System Status (5 cols) */}
        <div className="lg:col-span-5 space-y-6">
          <Panel
            title="Scientific Integrity & Safety Boundary"
            subtitle="Mandatory non-negotiable operational boundaries"
          >
            <div className="space-y-3 font-mono text-2xs leading-relaxed text-sand-300">
              <div className="p-3 bg-earth-850 border border-earth-700/70 space-y-1">
                <strong className="text-sand-100 uppercase block text-3xs tracking-wider">1. No Deception or Honesty Detection</strong>
                <p className="text-sand-400">
                  Acoustic paralinguistics can never establish honesty, dishonesty, or the credibility of a payment commitment. Using vocal strain to infer deceit violates ethical and legal standards.
                </p>
              </div>

              <div className="p-3 bg-earth-850 border border-earth-700/70 space-y-1">
                <strong className="text-sand-100 uppercase block text-3xs tracking-wider">2. Acted Speech Limitations</strong>
                <p className="text-sand-400">
                  The model was trained on acted RAVDESS utterances. Discrete emotion classification in laboratory actors does not establish general conversational performance.
                </p>
              </div>

              <div className="p-3 bg-earth-850 border border-earth-700/70 space-y-1">
                <strong className="text-sand-100 uppercase block text-3xs tracking-wider">3. Out-of-Distribution Rejection</strong>
                <p className="text-sand-400">
                  Audio with cosine distance &gt; 0.0420 is flagged as OUT OF DISTRIBUTION. Class probabilities are withheld to prevent hallucinatory classifications.
                </p>
              </div>
            </div>
          </Panel>

          <Panel
            title="Hardware & Inference Engine Profile"
            subtitle="Real-time execution telemetry on Apple Silicon"
          >
            <div className="space-y-3 font-mono text-2xs">
              <div className="flex items-center justify-between py-1.5 border-b border-earth-800">
                <span className="text-sand-400">Compute Device</span>
                <span className="text-sand-100 font-bold uppercase">{health?.device || "Apple Silicon MPS"}</span>
              </div>
              <div className="flex items-center justify-between py-1.5 border-b border-earth-800">
                <span className="text-sand-400">Backbone Weights</span>
                <span className="text-sand-100 font-bold">WavLM Base Plus (94.7M params)</span>
              </div>
              <div className="flex items-center justify-between py-1.5 border-b border-earth-800">
                <span className="text-sand-400">Feature Extraction</span>
                <span className="text-sand-100 font-bold">12 Transformer Layers (Layer 5 Peak)</span>
              </div>
              <div className="flex items-center justify-between py-1.5 border-b border-earth-800">
                <span className="text-sand-400">Typical Warm Latency</span>
                <span className="text-olive-light font-bold">~39.4 ms (RTF: 0.012x)</span>
              </div>
              <div className="flex items-center justify-between py-1.5 border-b border-earth-800">
                <span className="text-sand-400">Duration Constraint</span>
                <span className="text-sand-100 font-bold">0.50s – 10.00s</span>
              </div>
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
};

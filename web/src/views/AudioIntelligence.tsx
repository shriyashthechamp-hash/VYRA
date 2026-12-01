import React, { useState } from "react";
import { 
  Upload, 
  Play, 
  AlertTriangle, 
  ShieldCheck, 
  Zap, 
  FileAudio,
  CheckCircle2,
  Info
} from "lucide-react";
import { Panel } from "../components/ui/Panel";
import { Button } from "../components/ui/Button";
import { Badge } from "../components/ui/Badge";
import { MetricCard } from "../components/ui/MetricCard";
import { WaveformPlayer } from "../components/audio/WaveformPlayer";
import { ProbabilityDistributionChart } from "../components/charts/ProbabilityDistributionChart";
import { ContinuousAffectChart } from "../components/charts/ContinuousAffectChart";
import { OodDistanceGauge } from "../components/charts/OodDistanceGauge";
import { runInference } from "../api/client";
import { PredictResponse, SampleItem } from "../types/inference";
import { 
  formatDuration, 
  formatFrequency, 
  formatPercent, 
  formatOodDistance 
} from "../design-system/utils";
import { INFERENCE_BOUNDS } from "../design-system/tokens";

export interface AudioIntelligenceProps {
  samples: SampleItem[];
  onInferenceComplete?: (result: PredictResponse) => void;
}

export const AudioIntelligence: React.FC<AudioIntelligenceProps> = ({
  samples,
  onInferenceComplete,
}) => {
  const [currentFile, setCurrentFile] = useState<File | null>(null);
  const [currentBlob, setCurrentBlob] = useState<Blob | null>(null);
  const [currentFileName, setCurrentFileName] = useState<string>("sample_audio.wav");
  const [currentDuration, setCurrentDuration] = useState<number>(0);
  const [currentPlaybackTime, setCurrentPlaybackTime] = useState<number>(0);
  
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Audio duration validity [0.50s, 10.00s]
  const isDurationValid = currentDuration === 0 || (
    currentDuration >= INFERENCE_BOUNDS.minDurationSec && 
    currentDuration <= INFERENCE_BOUNDS.maxDurationSec
  );

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    setCurrentFile(file);
    setCurrentBlob(file);
    setCurrentFileName(file.name);
  };

  const handleSelectSample = async (sample: SampleItem) => {
    try {
      setErrorMsg(null);
      setCurrentFileName(sample.filename);
      const res = await fetch(sample.url);
      const blob = await res.blob();
      setCurrentBlob(blob);
      setCurrentFile(null);
    } catch (err: any) {
      setErrorMsg(`Failed to load sample audio: ${err.message}`);
    }
  };

  const handleExecuteInference = async () => {
    const audioPayload = currentFile || currentBlob;
    if (!audioPayload) {
      setErrorMsg("Please upload or select an audio file first.");
      return;
    }

    setIsLoading(true);
    setErrorMsg(null);

    try {
      const res = await runInference(audioPayload, currentFileName);
      setResult(res);
      if (onInferenceComplete) onInferenceComplete(res);
    } catch (err: any) {
      setErrorMsg(err.message || "Inference execution failed");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Context Notice */}
      <div className="bg-earth-900/60 border border-earth-700/80 p-4 flex items-start gap-3">
        <Info className="w-4 h-4 text-mustard shrink-0 mt-0.5" />
        <div className="space-y-1">
          <h4 className="font-mono text-2xs uppercase tracking-wider text-sand-200 font-bold">
            Acoustic Paralinguistic Intelligence (HOW) vs. NLP Sentiment (WHAT)
          </h4>
          <p className="font-mono text-2xs text-sand-400 leading-relaxed">
            VYRA processes vocal tract resonances, harmonic-to-noise ratio, glottal excitation dynamics, and Layer 5 WavLM frame representations directly from voice acoustics, completely independent of spoken words or text sentiment.
          </p>
        </div>
      </div>

      {/* Main Grid: 2 Columns */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Signal Input & Player (5 cols) */}
        <div className="lg:col-span-5 space-y-6">
          <Panel
            stepIndex="01"
            title="Acoustic Input & Signal Inspection"
            subtitle="PCM WAV · Mono · 16 kHz – 48 kHz"
            headerRight={
              <Badge variant={result ? result.abstention_tier : "neutral"}>
                {result ? result.abstention_tier : "AWAITING AUDIO"}
              </Badge>
            }
          >
            <div className="space-y-4">
              {/* Quick Sample Selector */}
              <div>
                <label className="font-mono text-3xs uppercase tracking-wider text-sand-400 block mb-2 font-semibold">
                  Test Benchmark Audio (RAVDESS Speech):
                </label>
                <div className="grid grid-cols-4 gap-1.5">
                  {samples.slice(0, 8).map((s) => (
                    <button
                      key={s.filename}
                      onClick={() => handleSelectSample(s)}
                      className="px-2 py-1.5 bg-earth-850 hover:bg-earth-800 border border-earth-700/80 font-mono text-3xs uppercase tracking-wider text-sand-300 hover:text-sand-100 transition-colors text-center cursor-pointer truncate"
                    >
                      {s.emotion}
                    </button>
                  ))}
                </div>
              </div>

              {/* Upload Dropzone */}
              <label className="relative border-2 border-dashed border-earth-700 hover:border-sand-400 bg-earth-950/60 p-6 flex flex-col items-center justify-center gap-2 cursor-pointer transition-colors group">
                <input
                  type="file"
                  accept=".wav,audio/wav"
                  onChange={handleFileUpload}
                  className="hidden"
                />
                <Upload className="w-6 h-6 text-terracotta group-hover:scale-105 transition-transform" />
                <span className="font-mono text-xs uppercase tracking-wider text-sand-200 font-semibold text-center">
                  Drop WAV File or Browse
                </span>
                <span className="font-mono text-3xs text-sand-400 text-center">
                  Supported: 0.50s – 10.00s Duration Window
                </span>
              </label>

              {/* Selected File Details */}
              <div className="flex items-center justify-between px-3 py-2 bg-earth-850 border border-earth-700/70 font-mono text-2xs">
                <div className="flex items-center gap-2 truncate">
                  <FileAudio className="w-3.5 h-3.5 text-terracotta shrink-0" />
                  <span className="text-sand-200 truncate">{currentFileName}</span>
                </div>
                <span className="text-sand-400 shrink-0 font-medium">
                  {formatDuration(currentDuration)}
                </span>
              </div>

              {/* WaveSurfer Player */}
              <WaveformPlayer
                audioBlob={currentBlob}
                onTimeUpdate={(cur, dur) => {
                  setCurrentPlaybackTime(cur);
                  setCurrentDuration(dur);
                }}
              />

              {/* Duration Gating Warning */}
              {!isDurationValid && currentDuration > 0 && (
                <div className="p-3 bg-status-error/10 border border-status-error/40 flex items-start gap-2.5">
                  <AlertTriangle className="w-4 h-4 text-status-error shrink-0 mt-0.5" />
                  <p className="font-mono text-2xs text-red-300">
                    Audio duration ({formatDuration(currentDuration)}) is outside the verified 0.5s–10.0s window. Inference will be rejected by backend.
                  </p>
                </div>
              )}

              {/* Error Message */}
              {errorMsg && (
                <div className="p-3 bg-red-950/50 border border-red-700/80 font-mono text-2xs text-red-200">
                  {errorMsg}
                </div>
              )}

              {/* Predict Trigger Button */}
              <Button
                variant="primary"
                size="lg"
                onClick={handleExecuteInference}
                disabled={isLoading || !currentBlob || !isDurationValid}
                className="w-full"
                icon={<Zap className="w-4 h-4" />}
              >
                {isLoading ? "Running WavLM Layer 5 Inference..." : "Run Paralinguistic Inference"}
              </Button>
            </div>
          </Panel>

          {/* OOD Distance Meter */}
          {result && (
            <OodDistanceGauge
              diagnostics={result.ood_diagnostics}
              abstentionTier={result.abstention_tier}
            />
          )}
        </div>

        {/* Right Column: Analytical Results & Visualizations (7 cols) */}
        <div className="lg:col-span-7 space-y-6">
          <Panel
            stepIndex="02"
            title="Paralinguistic Inference & Acoustic Affect"
            subtitle="Frozen WavLM Layer 5 Global Concatenation (1536D)"
          >
            {result ? (
              <div className="space-y-6">
                {/* Primary Decision Banner */}
                <div className="p-5 bg-earth-850/80 border border-earth-700 flex flex-col md:flex-row md:items-center justify-between gap-4">
                  <div>
                    <span className="font-mono text-3xs uppercase tracking-wider text-sand-400 block mb-1">
                      Predicted Paralinguistic Affect
                    </span>
                    <div className="flex items-center gap-3">
                      <span className="font-mono text-3xl font-extrabold uppercase tracking-tight text-sand-50">
                        {result.prediction.predicted_class || "SUPPRESSED (OUT OF DOMAIN)"}
                      </span>
                      {result.prediction.predicted_class && (
                        <span className="font-mono text-lg font-bold text-terracotta">
                          {formatPercent(result.prediction.raw_probability || 0)}
                        </span>
                      )}
                    </div>
                    <p className="font-mono text-3xs text-sand-400 mt-1 max-w-md">
                      {result.prediction.confidence_disclaimer}
                    </p>
                  </div>

                  {/* Confidence Tier Pill */}
                  <div className="flex flex-col md:items-end gap-1.5 shrink-0">
                    <span className="font-mono text-3xs uppercase text-sand-500">Confidence Tier</span>
                    <Badge variant={result.abstention_tier}>
                      {result.prediction.confidence_tier}
                    </Badge>
                    <span className="font-mono text-3xs text-sand-400">
                      Entropy: {result.prediction.normalized_entropy.toFixed(3)}
                    </span>
                  </div>
                </div>

                {/* Analytical Charts Grid */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <ProbabilityDistributionChart
                    probabilities={result.prediction.probabilities}
                    predictedClass={result.prediction.predicted_class}
                    isSuppressed={result.prediction.suppressed}
                  />

                  <ContinuousAffectChart
                    durationSec={result.audio.effective_duration_sec ?? result.audio.duration_seconds ?? 0}
                    currentPlaybackTime={currentPlaybackTime}
                    predictedClass={result.prediction.predicted_class}
                    confidence={result.prediction.confidence}
                    isOod={result.prediction.suppressed}
                  />
                </div>

                {/* Acoustic Signal Quality Diagnostics */}
                <div className="border border-earth-700/80 bg-earth-900/60 p-4">
                  <div className="flex items-center justify-between mb-3">
                    <span className="font-mono text-2xs uppercase tracking-wider text-sand-300 font-bold">
                      Acoustic Signal Diagnostics
                    </span>
                    <Badge variant={(result.audio.vad_passed ?? ((result.audio.vad_speech_fraction ?? 0) > 0.1)) ? "success" : "warning"}>
                      VAD: {(result.audio.vad_passed ?? ((result.audio.vad_speech_fraction ?? 0) > 0.1)) ? "SPEECH DETECTED" : "LOW SPEECH FRACTION"}
                    </Badge>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-2 text-center">
                    <div className="bg-earth-850 p-2 border border-earth-700/50">
                      <span className="font-mono text-3xs text-sand-500 block">Peak</span>
                      <span className="font-mono text-xs font-semibold text-sand-100">
                        {(result.audio.raw_peak_amplitude ?? result.audio.peak_amplitude ?? 0).toFixed(3)}
                      </span>
                    </div>
                    <div className="bg-earth-850 p-2 border border-earth-700/50">
                      <span className="font-mono text-3xs text-sand-500 block">RMS</span>
                      <span className="font-mono text-xs font-semibold text-sand-100">
                        {(result.audio.raw_rms_energy ?? result.audio.rms_energy ?? 0).toFixed(4)}
                      </span>
                    </div>
                    <div className="bg-earth-850 p-2 border border-earth-700/50">
                      <span className="font-mono text-3xs text-sand-500 block">Crest</span>
                      <span className="font-mono text-xs font-semibold text-sand-100">
                        {(result.audio.crest_factor ?? 0).toFixed(2)}
                      </span>
                    </div>
                    <div className="bg-earth-850 p-2 border border-earth-700/50">
                      <span className="font-mono text-3xs text-sand-500 block">Clipping</span>
                      <span className="font-mono text-xs font-semibold text-sand-100">
                        {(result.audio.clipping_ratio != null ? result.audio.clipping_ratio * 100 : (result.audio.clipping_percentage ?? 0)).toFixed(2)}%
                      </span>
                    </div>
                    <div className="bg-earth-850 p-2 border border-earth-700/50">
                      <span className="font-mono text-3xs text-sand-500 block">Gain</span>
                      <span className="font-mono text-xs font-semibold text-sand-100">
                        +{(result.audio.gain_applied ?? result.audio.digital_gain_applied_db ?? 0).toFixed(1)} dB
                      </span>
                    </div>
                    <div className="bg-earth-850 p-2 border border-earth-700/50">
                      <span className="font-mono text-3xs text-sand-500 block">Var</span>
                      <span className="font-mono text-xs font-semibold text-sand-100">
                        {Math.round(result.audio.spectral_variance ?? (result.audio as any).crest_factor ?? 0)}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Pipeline Latency Telemetry */}
                {(() => {
                  const lat = result.latency || result.telemetry || {};
                  return (
                    <div className="border border-earth-700/80 bg-earth-900/60 p-4">
                      <div className="flex items-center justify-between mb-3">
                        <span className="font-mono text-2xs uppercase tracking-wider text-sand-300 font-bold">
                          Inference Latency Breakdown
                        </span>
                        <span className="font-mono text-3xs text-olive-light font-bold">
                          RTF: {(lat.real_time_factor ?? 0).toFixed(4)}x (Real-Time Factor)
                        </span>
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-center">
                        <div className="bg-earth-850 p-2 border border-earth-700/50">
                          <span className="font-mono text-3xs text-sand-500 block">Preprocess</span>
                          <span className="font-mono text-xs font-semibold text-sand-100">
                            {(lat.preprocess_ms ?? 0).toFixed(1)} ms
                          </span>
                        </div>
                        <div className="bg-earth-850 p-2 border border-earth-700/50">
                          <span className="font-mono text-3xs text-sand-500 block">WavLM Backbone</span>
                          <span className="font-mono text-xs font-semibold text-sand-100">
                            {(lat.feature_extraction_ms ?? 0).toFixed(1)} ms
                          </span>
                        </div>
                        <div className="bg-earth-850 p-2 border border-earth-700/50">
                          <span className="font-mono text-3xs text-sand-500 block">Head (LogReg)</span>
                          <span className="font-mono text-xs font-semibold text-sand-100">
                            {(lat.classifier_head_ms ?? 0).toFixed(2)} ms
                          </span>
                        </div>
                        <div className="bg-earth-850 p-2 border border-earth-700/50">
                          <span className="font-mono text-3xs text-sand-500 block">OOD Distance</span>
                          <span className="font-mono text-xs font-semibold text-sand-100">
                            {(lat.ood_evaluation_ms ?? lat.ood_detector_ms ?? 0).toFixed(2)} ms
                          </span>
                        </div>
                        <div className="bg-earth-850 p-2 border border-terracotta/40">
                          <span className="font-mono text-3xs text-terracotta block">Total Pipeline</span>
                          <span className="font-mono text-xs font-bold text-terracotta-light">
                            {(lat.total_pipeline_ms ?? 0).toFixed(1)} ms
                          </span>
                        </div>
                      </div>
                    </div>
                  );
                })()}
              </div>
            ) : (
              <div className="h-96 flex flex-col items-center justify-center border border-dashed border-earth-700 p-8 text-center bg-earth-950/40">
                <FileAudio className="w-10 h-10 text-earth-600 mb-3" />
                <h3 className="font-mono text-xs uppercase tracking-wider text-sand-300 font-bold mb-1">
                  Awaiting Acoustic Execution
                </h3>
                <p className="font-mono text-2xs text-sand-500 max-w-sm leading-relaxed">
                  Select a benchmark sample or upload a valid audio recording, then click "Run Paralinguistic Inference" to view the 1536-dimensional WavLM Layer 5 classification.
                </p>
              </div>
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
};

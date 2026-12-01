import React, { useState, useRef, useEffect } from "react";
import { Mic, MicOff, Radio, AlertCircle, Info, ShieldAlert } from "lucide-react";
import { Panel } from "../components/ui/Panel";
import { Button } from "../components/ui/Button";
import { Badge } from "../components/ui/Badge";
import { MetricCard } from "../components/ui/MetricCard";
import { runInference } from "../api/client";
import { PredictResponse } from "../types/inference";
import { formatPercent } from "../design-system/utils";

export const LiveAnalysisView: React.FC = () => {
  const [isRecording, setIsRecording] = useState(false);
  const [rmsLevel, setRmsLevel] = useState(0);
  const [liveDuration, setLiveDuration] = useState(0);
  const [latestResult, setLatestResult] = useState<PredictResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const timerRef = useRef<number | null>(null);
  const animFrameRef = useRef<number | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    return () => {
      stopRecording();
    };
  }, []);

  const startRecording = async () => {
    try {
      setErrorMsg(null);
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const audioCtx = new (window.AudioContext || (window as any).webkitAudioContext)();
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);

      audioContextRef.current = audioCtx;
      analyserRef.current = analyser;

      const recorder = new MediaRecorder(stream);
      audioChunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) {
          audioChunksRef.current.push(e.data);
        }
      };

      recorder.onstop = async () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: "audio/wav" });
        if (audioBlob.size > 0) {
          try {
            const res = await runInference(audioBlob, "live_mic_capture.wav");
            setLatestResult(res);
          } catch (err: any) {
            setErrorMsg(err.message || "Live segment inference failed");
          }
        }
        stream.getTracks().forEach((track) => track.stop());
        if (audioCtx.state !== "closed") {
          audioCtx.close();
        }
      };

      recorder.start(500); // 500ms chunks
      mediaRecorderRef.current = recorder;
      setIsRecording(true);
      setLiveDuration(0);

      // Start duration counter
      const startT = performance.now();
      timerRef.current = window.setInterval(() => {
        setLiveDuration((performance.now() - startT) / 1000);
      }, 100);

      // Start RMS monitoring loop
      const buffer = new Uint8Array(analyser.frequencyBinCount);
      const checkRms = () => {
        if (!analyserRef.current) return;
        analyserRef.current.getByteTimeDomainData(buffer);
        let sum = 0;
        for (let i = 0; i < buffer.length; i++) {
          const norm = (buffer[i] - 128) / 128;
          sum += norm * norm;
        }
        const rms = Math.sqrt(sum / buffer.length);
        setRmsLevel(rms);
        animFrameRef.current = requestAnimationFrame(checkRms);
      };
      checkRms();
    } catch (err: any) {
      setErrorMsg(`Microphone access denied: ${err.message}`);
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (animFrameRef.current) {
      cancelAnimationFrame(animFrameRef.current);
      animFrameRef.current = null;
    }
  };

  return (
    <div className="space-y-6">
      {/* Scientific Invariant Notice */}
      <div className="bg-earth-900/70 border border-earth-700/80 p-4 flex items-start gap-3">
        <Info className="w-4 h-4 text-mustard shrink-0 mt-0.5" />
        <div className="space-y-1 font-mono text-2xs">
          <strong className="text-sand-200 uppercase tracking-wider block">
            Scientific Protocol: Segment-Gated Live Ingestion
          </strong>
          <p className="text-sand-400 leading-relaxed">
            Live paralinguistic analysis operates via discrete acoustic windowing (0.50s - 10.00s). VYRA strictly rejects uncalibrated millisecond-by-millisecond affective hallucination. Valid speech segments are captured and processed through the verified frozen Layer 5 WavLM backbone.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Live Audio Capture Panel (5 cols) */}
        <div className="lg:col-span-5 space-y-6">
          <Panel
            stepIndex="01"
            title="Real-Time Audio Ingestion"
            subtitle="Browser MediaStream API · Segment Window Capture"
            headerRight={
              <Badge variant={isRecording ? "warning" : "neutral"} pulse={isRecording}>
                {isRecording ? "RECORDING" : "IDLE"}
              </Badge>
            }
          >
            <div className="space-y-5">
              {/* Central Mic Button */}
              <div className="flex flex-col items-center justify-center p-8 bg-earth-950/80 border border-earth-800 space-y-4">
                <button
                  onClick={isRecording ? stopRecording : startRecording}
                  className={`w-20 h-20 rounded-full flex items-center justify-center transition-all duration-200 cursor-pointer ${
                    isRecording
                      ? "bg-status-error text-white shadow-[0_0_24px_rgba(211,75,75,0.4)] animate-pulse"
                      : "bg-terracotta text-sand-50 hover:bg-terracotta-light shadow-swiss-md"
                  }`}
                >
                  {isRecording ? <MicOff className="w-8 h-8" /> : <Mic className="w-8 h-8" />}
                </button>

                <div className="text-center font-mono">
                  <span className="text-xs uppercase tracking-wider text-sand-200 font-bold block">
                    {isRecording ? "Capture Active — Speak Clearly" : "Click to Record Segment"}
                  </span>
                  <span className="text-3xs text-sand-400">
                    Window duration: {liveDuration.toFixed(1)}s (Target: 1.0s – 5.0s)
                  </span>
                </div>
              </div>

              {/* RMS Energy Activity Meter */}
              <div className="space-y-1.5 font-mono text-2xs">
                <div className="flex items-center justify-between text-sand-400">
                  <span>RMS Acoustic Level</span>
                  <span className="text-sand-100 font-bold">{(rmsLevel * 100).toFixed(1)}%</span>
                </div>
                <div className="h-2 w-full bg-earth-950 border border-earth-700 overflow-hidden">
                  <div
                    className="h-full bg-olive transition-all duration-75"
                    style={{ width: `${Math.min(100, rmsLevel * 400)}%` }}
                  />
                </div>
              </div>

              {errorMsg && (
                <div className="p-3 bg-red-950/60 border border-red-700 font-mono text-2xs text-red-200">
                  {errorMsg}
                </div>
              )}
            </div>
          </Panel>
        </div>

        {/* Right Column: Live Ingestion Results (7 cols) */}
        <div className="lg:col-span-7 space-y-6">
          <Panel
            stepIndex="02"
            title="Segment Paralinguistic Output"
            subtitle="Most recent evaluated acoustic window"
          >
            {latestResult ? (
              <div className="space-y-4 font-mono">
                <div className="p-4 bg-earth-850 border border-earth-700 flex items-center justify-between">
                  <div>
                    <span className="text-3xs uppercase text-sand-400 block mb-0.5">Estimated Class</span>
                    <span className="text-2xl font-bold uppercase text-sand-50">
                      {latestResult.prediction.predicted_class || "SUPPRESSED"}
                    </span>
                  </div>
                  <div className="text-right">
                    <span className="text-3xs uppercase text-sand-400 block mb-0.5">Confidence</span>
                    <span className="text-xl font-bold text-terracotta">
                      {latestResult.prediction.raw_probability ? formatPercent(latestResult.prediction.raw_probability) : "N/A"}
                    </span>
                  </div>
                </div>

                <div className="p-3 bg-earth-850 border border-earth-700/60 flex items-center justify-between text-2xs">
                  <span className="text-sand-400">OOD Assessment:</span>
                  <Badge variant={latestResult.abstention_tier}>
                    {latestResult.abstention_tier}
                  </Badge>
                </div>
              </div>
            ) : (
              <div className="h-64 flex flex-col items-center justify-center border border-dashed border-earth-700 p-6 text-center text-sand-500 font-mono text-2xs">
                Awaiting microphone audio segment to trigger inference pipeline.
              </div>
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
};

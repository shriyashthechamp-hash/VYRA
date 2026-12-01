import React, { useState } from "react";
import { BohemianShaderCanvas } from "../components/shader/BohemianShaderCanvas";
import { ArrowRight, Cpu, Radio, ShieldCheck, Sparkles, Activity } from "lucide-react";
import { BackendHealthResponse } from "../types/inference";

export interface CinematicLandingViewProps {
  onEnter: () => void;
  onExploreTech: () => void;
  health: BackendHealthResponse | null;
}

export const CinematicLandingView: React.FC<CinematicLandingViewProps> = ({
  onEnter,
  onExploreTech,
  health,
}) => {
  const [isHoveringEnter, setIsHoveringEnter] = useState(false);

  return (
    <div className="relative min-h-screen w-full bg-[#0D0A08] text-[#F3E5D0] overflow-hidden flex flex-col justify-between selection:bg-[#C8633F] selection:text-[#F3E5D0]">
      {/* Full-Screen Hardware-Accelerated Cinematic WebGL Shader Canvas */}
      <BohemianShaderCanvas mode="landing" className="opacity-90" />

      {/* Atmospheric Bohemian Ambient Depth (Guarantees Rich Color on all GPUs & Headless) */}
      <div 
        className="absolute inset-0 pointer-events-none opacity-60 mix-blend-screen"
        style={{
          background: `radial-gradient(circle at 75% 25%, rgba(200, 99, 63, 0.35) 0%, transparent 55%),
                       radial-gradient(circle at 20% 75%, rgba(138, 154, 91, 0.28) 0%, transparent 50%),
                       radial-gradient(circle at 60% 85%, rgba(224, 168, 78, 0.25) 0%, transparent 45%),
                       radial-gradient(circle at 40% 40%, rgba(90, 58, 46, 0.50) 0%, transparent 60%)`
        }}
      />

      {/* Subtle Swiss Grid Overlay with Grain */}
      <div 
        className="absolute inset-0 pointer-events-none opacity-20"
        style={{
          backgroundImage: `linear-gradient(to right, rgba(243, 229, 208, 0.05) 1px, transparent 1px),
                            linear-gradient(to bottom, rgba(243, 229, 208, 0.05) 1px, transparent 1px)`,
          backgroundSize: "64px 64px",
        }}
      />

      {/* Top Navigation Bar */}
      <header className="relative z-20 w-full max-w-7xl mx-auto px-6 lg:px-12 py-8 flex items-center justify-between">
        {/* Brand Lockup */}
        <div className="flex items-center space-x-6">
          <div className="flex items-baseline space-x-2">
            <span className="font-sans font-black tracking-tighter text-3xl text-sand-50">VYRA</span>
            <span className="w-1.5 h-1.5 bg-terracotta rounded-none inline-block"></span>
          </div>
          <div className="hidden md:flex flex-col border-l border-earth-700/80 pl-4 py-0.5">
            <span className="font-mono text-3xs uppercase tracking-widest text-sand-300 font-semibold">
              Acoustic Affect Intelligence
            </span>
            <span className="font-mono text-3xs text-sand-500">
              EXP-06F Frozen Baseline
            </span>
          </div>
        </div>

        {/* System Telemetry & Direct Enter Action */}
        <div className="flex items-center space-x-4">
          <div className="hidden sm:inline-flex items-center space-x-2 px-3 py-1 bg-earth-900/80 backdrop-blur-md border border-earth-700/70 font-mono text-3xs text-sand-300">
            <span className="w-1.5 h-1.5 rounded-full bg-olive animate-pulse" />
            <span className="text-sand-400">ENGINE:</span>
            <span className="text-olive-light font-bold uppercase">{health?.status || "ONLINE"}</span>
            <span className="text-earth-600">/</span>
            <span className="text-sand-300 uppercase">{health?.device || "MPS"}</span>
          </div>

          <button
            onClick={onEnter}
            className="group inline-flex items-center space-x-2 px-4 py-1.5 bg-earth-900/60 hover:bg-earth-850/90 border border-earth-700 hover:border-terracotta/70 font-mono text-2xs uppercase tracking-wider text-sand-200 hover:text-sand-50 transition-all duration-200 cursor-pointer"
          >
            <span>Launch App</span>
            <ArrowRight className="w-3.5 h-3.5 text-terracotta transition-transform duration-200 group-hover:translate-x-1" />
          </button>
        </div>
      </header>

      {/* Main Hero Stage */}
      <main className="relative z-20 w-full max-w-7xl mx-auto px-6 lg:px-12 py-12 lg:py-20 flex flex-col justify-center my-auto">
        {/* Micro-label Tag */}
        <div className="inline-flex items-center space-x-3 mb-6">
          <div className="w-8 h-[2px] bg-terracotta" />
          <span className="font-mono text-2xs uppercase tracking-[0.25em] text-sand-300 font-bold">
            Paralinguistic Acoustic Intelligence
          </span>
        </div>

        {/* Massive Editorial Headline */}
        <h1 className="font-sans font-black text-5xl sm:text-7xl lg:text-8xl tracking-tight leading-[0.92] text-sand-50 max-w-5xl">
          THE HUMAN SIGNAL,<br />
          <span className="text-transparent bg-clip-text bg-gradient-to-r from-sand-100 via-sand-200 to-terracotta-light">
            BEYOND WORDS.
          </span>
        </h1>

        {/* Supporting Typography */}
        <p className="mt-8 font-sans text-base sm:text-xl text-sand-300 max-w-2xl leading-relaxed font-normal">
          An audio-only intelligence system exploring the acoustic dimensions of vocal affect. 
          Decoding emotion and psychological valence directly from raw acoustic waveform representations — independent of spoken linguistic transcript.
        </p>

        {/* Primary Interactive CTA Suite */}
        <div className="mt-12 flex flex-col sm:flex-row items-stretch sm:items-center space-y-4 sm:space-y-0 sm:space-x-6">
          <button
            onClick={onEnter}
            onMouseEnter={() => setIsHoveringEnter(true)}
            onMouseLeave={() => setIsHoveringEnter(false)}
            className="group relative inline-flex items-center justify-between sm:justify-center space-x-4 px-8 py-5 bg-terracotta hover:bg-terracotta-light text-sand-50 font-mono text-sm uppercase tracking-widest font-bold transition-all duration-300 shadow-2xl hover:shadow-[0_0_35px_rgba(200,99,63,0.45)] cursor-pointer"
          >
            <span>ENTER VYRA WORKSPACE</span>
            <ArrowRight className="w-5 h-5 transition-transform duration-300 group-hover:translate-x-1.5" />
          </button>

          <button
            onClick={onExploreTech}
            className="inline-flex items-center justify-center space-x-3 px-8 py-5 bg-earth-900/80 hover:bg-earth-800/90 border border-earth-700 hover:border-sand-400/50 text-sand-200 hover:text-sand-50 font-mono text-sm uppercase tracking-wider transition-all duration-200 cursor-pointer"
          >
            <Cpu className="w-4 h-4 text-mustard" />
            <span>Architecture & Specs</span>
          </button>
        </div>

        {/* Acoustic Backbone Telemetry Bar */}
        <div className="mt-16 pt-8 border-t border-earth-800/90 grid grid-cols-2 md:grid-cols-4 gap-6 font-mono">
          <div className="space-y-1">
            <span className="text-3xs uppercase tracking-widest text-sand-500 block">Acoustic Backbone</span>
            <span className="text-xs font-bold text-sand-100 uppercase">WavLM Layer 5 (1536D)</span>
          </div>

          <div className="space-y-1">
            <span className="text-3xs uppercase tracking-widest text-sand-500 block">Out-of-Distribution Gating</span>
            <span className="text-xs font-bold text-olive-light uppercase">Unit-Sphere Cosine</span>
          </div>

          <div className="space-y-1">
            <span className="text-3xs uppercase tracking-widest text-sand-500 block">Sample Rate & Format</span>
            <span className="text-xs font-bold text-sand-100 uppercase">16,000 Hz Mono PCM</span>
          </div>

          <div className="space-y-1">
            <span className="text-3xs uppercase tracking-widest text-sand-500 block">Inference Boundary</span>
            <span className="text-xs font-bold text-mustard-light uppercase">0.50s — 10.00s Window</span>
          </div>
        </div>
      </main>

      {/* Cinematic Editorial Footer */}
      <footer className="relative z-20 w-full max-w-7xl mx-auto px-6 lg:px-12 py-8 flex flex-col sm:flex-row items-center justify-between text-3xs font-mono text-sand-500 border-t border-earth-800/60">
        <div className="flex items-center space-x-3 mb-4 sm:mb-0">
          <span className="w-1.5 h-1.5 bg-terracotta inline-block" />
          <span>Strict Ethical Guardrail: Vocal Affect Research. No Lie Detection / Polygraph Claims.</span>
        </div>

        <div className="flex items-center space-x-6">
          <span>RAVDESS · CREMA-D · MSP-CONVERSATION READY</span>
          <span className="text-earth-600">|</span>
          <span className="text-sand-400">VYRA RESEARCH 2026</span>
        </div>
      </footer>
    </div>
  );
};

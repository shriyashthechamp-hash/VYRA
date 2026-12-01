import React, { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import { Play, Pause, RotateCcw, Volume2, Clock } from "lucide-react";
import { Button } from "../ui/Button";
import { formatDuration } from "../../design-system/utils";

export interface WaveformPlayerProps {
  audioBlob: Blob | null;
  audioUrl?: string;
  onTimeUpdate?: (currentTime: number, duration: number) => void;
  className?: string;
}

export const WaveformPlayer: React.FC<WaveformPlayerProps> = ({
  audioBlob,
  audioUrl,
  onTimeUpdate,
  className,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const wavesurferRef = useRef<WaveSurfer | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [isReady, setIsReady] = useState(false);

  useEffect(() => {
    if (!containerRef.current) return;

    // Destroy existing instance
    if (wavesurferRef.current) {
      wavesurferRef.current.destroy();
    }

    const ws = WaveSurfer.create({
      container: containerRef.current,
      waveColor: "#442B22",         // Earth-700
      progressColor: "#C8633F",     // Terracotta
      cursorColor: "#F3E5D0",       // Warm Sand
      cursorWidth: 2,
      height: 72,
      barWidth: 2,
      barGap: 1,
      barRadius: 0,                 // Swiss strict rectangular geometry
      normalize: true,
      fillParent: true,
    });

    ws.on("ready", () => {
      setIsReady(true);
      const d = ws.getDuration();
      setDuration(d);
      if (onTimeUpdate) onTimeUpdate(0, d);
    });

    ws.on("timeupdate", (time) => {
      setCurrentTime(time);
      if (onTimeUpdate) onTimeUpdate(time, ws.getDuration());
    });

    ws.on("play", () => setIsPlaying(true));
    ws.on("pause", () => setIsPlaying(false));
    ws.on("finish", () => {
      setIsPlaying(false);
      setCurrentTime(0);
    });

    wavesurferRef.current = ws;

    if (audioBlob) {
      ws.loadBlob(audioBlob);
    } else if (audioUrl) {
      ws.load(audioUrl);
    }

    return () => {
      ws.destroy();
    };
  }, [audioBlob, audioUrl]);

  const togglePlay = () => {
    if (wavesurferRef.current && isReady) {
      wavesurferRef.current.playPause();
    }
  };

  const resetPlay = () => {
    if (wavesurferRef.current && isReady) {
      wavesurferRef.current.seekTo(0);
      setCurrentTime(0);
    }
  };

  return (
    <div className={`bg-earth-900 border border-earth-700/80 p-4 ${className || ""}`}>
      {/* WaveSurfer Canvas Mount */}
      <div className="relative w-full h-[72px] bg-earth-950/80 border border-earth-800 mb-3">
        <div ref={containerRef} className="w-full h-full" />
        {!isReady && (
          <div className="absolute inset-0 flex items-center justify-center font-mono text-2xs text-sand-500 uppercase tracking-wider">
            Loading Acoustic Signal...
          </div>
        )}
      </div>

      {/* Playback Controls & Time Readout */}
      <div className="flex items-center justify-between font-mono text-xs">
        <div className="flex items-center gap-2">
          <Button
            size="sm"
            variant={isPlaying ? "secondary" : "primary"}
            onClick={togglePlay}
            disabled={!isReady}
            icon={isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          >
            {isPlaying ? "Pause" : "Play"}
          </Button>

          <Button
            size="sm"
            variant="ghost"
            onClick={resetPlay}
            disabled={!isReady}
            icon={<RotateCcw className="w-3.5 h-3.5" />}
          >
            Reset
          </Button>
        </div>

        <div className="flex items-center gap-2 text-sand-300">
          <Clock className="w-3.5 h-3.5 text-sand-400" />
          <span className="tabular-nums font-bold text-sand-100">{formatDuration(currentTime)}</span>
          <span className="text-sand-600">/</span>
          <span className="tabular-nums text-sand-400">{formatDuration(duration)}</span>
        </div>
      </div>
    </div>
  );
};

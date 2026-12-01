/**
 * VYRA Design System — Core Tokens
 * Swiss Design (International Typographic Style) × Bohemian Palette
 */

export const BOHEMIAN_PALETTE = {
  warmSand: "#F3E5D0",
  terracotta: "#C8633F",
  olive: "#8A9A5B",
  mustard: "#E0A84E",
  deepEarth: "#5A3A2E",
} as const;

export const SEMANTIC_STATUS = {
  inDistribution: {
    label: "IN DISTRIBUTION",
    color: "#8A9A5B", // Olive
    bg: "rgba(138, 154, 91, 0.12)",
    border: "rgba(138, 154, 91, 0.4)",
    description: "Acoustically within verified RAVDESS/speech domain. Nominal confidence.",
  },
  uncertain: {
    label: "UNCERTAIN / BORDERLINE",
    color: "#E0A84E", // Mustard
    bg: "rgba(224, 168, 78, 0.12)",
    border: "rgba(224, 168, 78, 0.4)",
    description: "Borderline channel degradation or prosodic mismatch. Exploratory only.",
  },
  outOfDistribution: {
    label: "OUT OF DISTRIBUTION",
    color: "#C8633F", // Terracotta
    bg: "rgba(200, 99, 63, 0.12)",
    border: "rgba(200, 99, 63, 0.5)",
    description: "Unverified acoustic domain. Classification suppressed to prevent hallucination.",
  },
  error: {
    label: "ACOUSTIC REJECTION",
    color: "#D34B4B",
    bg: "rgba(211, 75, 75, 0.12)",
    border: "rgba(211, 75, 75, 0.5)",
    description: "Duration exceeded, digital silence, or corrupt audio stream.",
  },
} as const;

export const INFERENCE_BOUNDS = {
  minDurationSec: 0.50,
  maxDurationSec: 10.00,
  targetSampleRate: 16000,
  targetChannels: 1,
  oodThresholdIn: 0.0357,   // EXP-06E Cosine unit-sphere threshold
  oodThresholdOut: 0.0420,  // EXP-06E Cosine OOD cutoff
} as const;

export const EMOTION_CLASSES = [
  "neutral",
  "calm",
  "happy",
  "sad",
  "angry",
  "fearful",
  "disgust",
  "surprised",
] as const;

export type EmotionClass = (typeof EMOTION_CLASSES)[number];

export const EMOTION_COLORS: Record<EmotionClass, string> = {
  neutral: "#9A7E73",
  calm: "#8A9A5B",
  happy: "#E0A84E",
  sad: "#6A829D",
  angry: "#C8633F",
  fearful: "#8C6A8D",
  disgust: "#7E8C5A",
  surprised: "#D48B54",
};

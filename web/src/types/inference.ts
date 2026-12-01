/**
 * Type definitions matching VYRA Backend API contracts (src/server/app.py)
 */

export type AbstentionTier = "IN_DISTRIBUTION" | "UNCERTAIN" | "OUT_OF_DISTRIBUTION" | "INVALID_AUDIO" | "NO_SPEECH_DETECTED";

export interface RankedProbability {
  emotion: string;
  probability: number;
}

export interface AudioMetadata {
  input_filename?: string;
  filename?: string;
  original_sample_rate?: number;
  original_sample_rate_hz?: number;
  original_channels?: number;
  original_duration_sec?: number;
  effective_duration_sec?: number;
  duration_seconds?: number;
  effective_frames?: number;
  peak_amplitude?: number;
  raw_peak_amplitude?: number;
  rms_energy?: number;
  raw_rms_energy?: number;
  crest_factor?: number;
  clipping_percentage?: number;
  clipping_ratio?: number;
  digital_gain_applied_db?: number;
  gain_applied?: number;
  vad_passed?: boolean;
  vad_speech_fraction?: number;
  vad_speech_duration_sec?: number;
  spectral_variance?: number;
  waveform_envelope?: number[];
  diagnostics?: Record<string, any>;
}

export interface PredictionPayload {
  predicted_class: string | null;
  raw_probability: number | null;
  confidence: number | null;
  confidence_tier: string;
  abstention_tier: AbstentionTier;
  suppressed: boolean;
  normalized_entropy: number;
  eligible_for_interpretation: boolean;
  probabilities: Record<string, number> | null;
  ranked_probabilities: RankedProbability[];
  confidence_disclaimer: string;
}

export interface OODDiagnostics {
  status: AbstentionTier;
  distance: number;
  min_distance: number;
  mean_distance: number;
  distance_metric: string;
  nearest_class: string;
  threshold_in: number;
  threshold_out: number;
  distance_distribution?: Record<string, number>;
  abstention_tier: AbstentionTier;
}

export interface DistributionAssessment {
  status: AbstentionTier;
  abstention_tier: AbstentionTier;
  decision_rule: string;
  notes: string[];
}

export interface LatencyTelemetry {
  preprocess_ms?: number;
  feature_extraction_ms?: number;
  classifier_head_ms?: number;
  ood_detector_ms?: number;
  ood_evaluation_ms?: number;
  total_pipeline_ms?: number;
  real_time_factor?: number;
}

export interface PredictResponse {
  status: "SUCCESS" | "ERROR";
  timestamp: string;
  abstention_tier: AbstentionTier;
  tier?: AbstentionTier;
  audio: AudioMetadata;
  prediction: PredictionPayload;
  ood_diagnostics: OODDiagnostics;
  distribution_assessment?: DistributionAssessment;
  telemetry?: LatencyTelemetry;
  latency?: LatencyTelemetry;
  error?: string;
  error_type?: string;
  error_code?: string;
  message?: string;
}

export interface BackendHealthResponse {
  status: string;
  service: string;
  model_loaded: boolean;
  device: string;
  min_duration_sec: number;
  max_duration_sec: number;
  ood_metric: string;
  uptime_sec: number;
}

export interface SampleItem {
  filename: string;
  emotion: string;
  url: string;
}

export interface HistoryItem {
  timestamp: string;
  filename: string;
  duration_sec: number;
  predicted_class: string | null;
  confidence: number | null;
  abstention_tier: AbstentionTier;
  ood_distance: number;
  total_latency_ms: number;
  rtf: number;
}

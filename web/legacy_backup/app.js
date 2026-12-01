/**
 * VYRA — Interactive Acoustic Paralinguistic Intelligence Dashboard
 * Client Application Logic (Production Hardened, Safe Validation & Zero-Crash Architecture)
 */

// Determine API base URL: if served directly from backend (port 8008 or 8000), use relative origin; else connect to port 8008
const API_BASE = (window.location.port === "8008" || window.location.port === "8000")
  ? "" 
  : "http://localhost:8008";

// Supported Duration Invariants [0.50s, 10.00s]
const MIN_SUPPORTED_DURATION_SEC = 0.50;
const MAX_SUPPORTED_DURATION_SEC = 10.00;

// State
let currentAudioBlob = null;
let currentFileName = "";
let currentAudioBuffer = null;
let audioContext = null;

// DOM Elements: System Telemetry
const backendStatusDot = document.getElementById("backendStatusDot");
const backendStatusText = document.getElementById("backendStatusText");

// DOM Elements: Audio Input & Waveform
const dropzone = document.getElementById("dropzone");
const audioFileInput = document.getElementById("audioFileInput");
const audioPlayer = document.getElementById("audioPlayer");
const playBtn = document.getElementById("playBtn");
const playIcon = document.getElementById("playIcon");
const playText = document.getElementById("playText");
const currentFileNameEl = document.getElementById("currentFileName");
const waveformCanvas = document.getElementById("waveformCanvas");
const waveformTime = document.getElementById("waveformTime");
const predictBtn = document.getElementById("predictBtn");
const btnText = document.getElementById("btnText");
const audioStateBadge = document.getElementById("audioStateBadge");
const inferenceStatusBadge = document.getElementById("inferenceStatusBadge");

// Warning & Error Banners
const durationWarningBanner = document.getElementById("durationWarningBanner");
const durationWarningText = document.getElementById("durationWarningText");
const oodWarningBanner = document.getElementById("oodWarningBanner");
const oodWarningContent = document.getElementById("oodWarningContent");
const inferenceErrorBanner = document.getElementById("inferenceErrorBanner");
const inferenceErrorContent = document.getElementById("inferenceErrorContent");

// Results: Primary Card
const primaryPredictedClass = document.getElementById("primaryPredictedClass");
const confidenceTierPill = document.getElementById("confidenceTierPill");
const eligibilityPill = document.getElementById("eligibilityPill");
const primaryConfidenceVal = document.getElementById("primaryConfidenceVal");
const primaryEntropyVal = document.getElementById("primaryEntropyVal");
const predictionDisclaimerText = document.getElementById("predictionDisclaimerText");

// Results: Distribution & Bars
const probabilityBarsContainer = document.getElementById("probabilityBarsContainer");

// Results: Latency Accounting
const rtfBadge = document.getElementById("rtfBadge");
const latPreprocess = document.getElementById("latPreprocess");
const latBackbone = document.getElementById("latBackbone");
const latHead = document.getElementById("latHead");
const latOod = document.getElementById("latOod");
const latTotal = document.getElementById("latTotal");

// Results: Audio Quality Diagnostics
const vadBadge = document.getElementById("vadBadge");
const diagPeak = document.getElementById("diagPeak");
const diagRms = document.getElementById("diagRms");
const diagCrest = document.getElementById("diagCrest");
const diagClip = document.getElementById("diagClip");
const diagGain = document.getElementById("diagGain");
const diagOodDist = document.getElementById("diagOodDist");

// Results: Distribution Assessment Box
const distStatusTag = document.getElementById("distStatusTag");
const distNotesList = document.getElementById("distNotesList");

// Specs Telemetry
const specDuration = document.getElementById("specDuration");
const specSampleRate = document.getElementById("specSampleRate");
const specChannels = document.getElementById("specChannels");

// History Elements
const historyTableBody = document.getElementById("historyTableBody");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");
const samplesContainer = document.getElementById("samplesContainer");


// ==============================================================================
// 1. Backend Health Check & Telemetry
// ==============================================================================

async function checkBackendHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
    if (res && res.ok) {
      const data = await res.json();
      if (backendStatusDot && backendStatusText) {
        backendStatusDot.className = "status-indicator live";
        const devStr = data && data.device ? String(data.device).toUpperCase() : "CPU";
        backendStatusText.textContent = `CONNECTED (${devStr})`;
      }
    } else {
      const statusNum = res ? res.status : "OFFLINE";
      throw new Error(`HTTP ${statusNum}`);
    }
  } catch (err) {
    if (backendStatusDot && backendStatusText) {
      backendStatusDot.className = "status-indicator";
      backendStatusText.textContent = "OFFLINE (PORT 8008)";
    }
  }
}

async function loadHistory() {
  try {
    const res = await fetch(`${API_BASE}/history`, { cache: "no-store" });
    if (res && res.ok) {
      const data = await res.json();
      renderHistoryTable(data ? (data.history || []) : []);
    }
  } catch (err) {
    console.warn("Failed to load session history:", err);
  }
}

function renderHistoryTable(items) {
  if (!historyTableBody) return;
  if (!Array.isArray(items) || items.length === 0) {
    historyTableBody.innerHTML = `
      <tr class="empty-row">
        <td colspan="9">No predictions recorded in this session.</td>
      </tr>
    `;
    return;
  }

  historyTableBody.innerHTML = items.map(item => {
    if (!item) return "";
    const oodStatus = String(item.ood_status || "UNKNOWN");
    const isOOD = oodStatus === "OUT_OF_DISTRIBUTION";
    const isEligible = Boolean(item.eligible_for_interpretation);
    const oodBadge = isOOD
      ? `<span class="badge" style="background:rgba(239,68,68,0.2);color:#f87171;border:1px solid rgba(239,68,68,0.4)">OUT_OF_DISTRIBUTION</span>`
      : `<span class="badge active">IN_DISTRIBUTION</span>`;
    const eligBadge = isEligible
      ? `<span class="badge active">ELIGIBLE</span>`
      : `<span class="badge" style="background:rgba(239,68,68,0.2);color:#f87171;border:1px solid rgba(239,68,68,0.4)">INELIGIBLE</span>`;

    const rawProb = typeof item.raw_probability === "number" ? item.raw_probability : 0;
    const durSec = typeof item.duration_sec === "number" ? item.duration_sec : 0;
    const latMs = typeof item.latency_ms === "number" ? item.latency_ms : 0;

    return `
      <tr>
        <td>${item.timestamp || "—"}</td>
        <td title="${item.filename || "audio.wav"}">${item.filename || "audio.wav"}</td>
        <td>${durSec.toFixed(2)}s</td>
        <td><span class="pred-tag">${item.predicted_class || "—"}</span></td>
        <td>${(rawProb * 100).toFixed(1)}%</td>
        <td>${oodBadge}</td>
        <td>${eligBadge}</td>
        <td>${latMs.toFixed(1)} ms</td>
        <td><span class="badge active">PROCESSED</span></td>
      </tr>
    `;
  }).join("");
}

if (clearHistoryBtn) {
  clearHistoryBtn.addEventListener("click", async () => {
    try {
      await fetch(`${API_BASE}/history/clear`, { method: "POST", cache: "no-store" });
      renderHistoryTable([]);
    } catch (err) {
      console.error("Failed to clear history:", err);
    }
  });
}


// ==============================================================================
// 2. Audio Loading, Decoding & Waveform Visualizer
// ==============================================================================

function getAudioContext() {
  if (!audioContext) {
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
  }
  return audioContext;
}

async function handleAudioFile(file) {
  if (!file) return;

  // Clear any existing inference errors or stale results
  clearPredictionDisplay();

  const fileNameLower = file.name ? file.name.toLowerCase() : "";
  if (!fileNameLower.endsWith(".wav") && file.type && !file.type.includes("wav") && !file.type.includes("audio")) {
    showInferenceError("Unsupported file format. Please upload an uncompressed PCM WAV audio recording.");
    return;
  }

  currentFileName = file.name || "upload.wav";
  currentAudioBlob = file;
  if (currentFileNameEl) currentFileNameEl.textContent = currentFileName;

  // Setup playback element
  try {
    const objectUrl = URL.createObjectURL(file);
    if (audioPlayer) audioPlayer.src = objectUrl;
    if (playBtn) playBtn.disabled = false;
  } catch (urlErr) {
    console.warn("Could not create object URL for audio playback:", urlErr);
  }

  // Decode audio using Web Audio API for waveform rendering & strict duration gating
  try {
    const arrayBuffer = await file.arrayBuffer();
    const ctx = getAudioContext();
    currentAudioBuffer = await ctx.decodeAudioData(arrayBuffer.slice(0));

    const duration = currentAudioBuffer.duration;
    if (specDuration) specDuration.textContent = `${duration.toFixed(2)}s`;
    if (specSampleRate) specSampleRate.textContent = `${currentAudioBuffer.sampleRate.toLocaleString()} Hz`;
    if (specChannels) specChannels.textContent = currentAudioBuffer.numberOfChannels === 1 ? "1 (Mono)" : "2 (Stereo)";
    if (waveformTime) waveformTime.textContent = `0.00s / ${duration.toFixed(2)}s`;

    // Render Waveform Canvas
    drawWaveform(currentAudioBuffer);

    // Strict Client-Side Duration Gating
    if (duration < MIN_SUPPORTED_DURATION_SEC) {
      if (durationWarningBanner && durationWarningText) {
        durationWarningBanner.classList.add("active");
        durationWarningText.textContent = `Audio duration (${duration.toFixed(2)}s) is below the minimum supported limit (${MIN_SUPPORTED_DURATION_SEC.toFixed(2)}s). Single-utterance model requires at least 0.50s of speech acoustics.`;
      }
      if (predictBtn) predictBtn.disabled = true;
      if (audioStateBadge) {
        audioStateBadge.textContent = "DURATION TOO SHORT";
        audioStateBadge.className = "badge";
      }
      return;
    } else if (duration > MAX_SUPPORTED_DURATION_SEC) {
      if (durationWarningBanner && durationWarningText) {
        durationWarningBanner.classList.add("active");
        durationWarningText.textContent = `Audio duration (${duration.toFixed(2)}s) exceeds maximum supported limit (${MAX_SUPPORTED_DURATION_SEC.toFixed(2)}s). Single-pass global pooling cannot process long audio directly; sliding window segmentation required.`;
      }
      if (predictBtn) predictBtn.disabled = true;
      if (audioStateBadge) {
        audioStateBadge.textContent = "DURATION TOO LONG";
        audioStateBadge.className = "badge";
      }
      return;
    } else {
      // Valid duration!
      if (durationWarningBanner) durationWarningBanner.classList.remove("active");
      if (predictBtn) predictBtn.disabled = false;
      if (audioStateBadge) {
        audioStateBadge.textContent = "LOADED";
        audioStateBadge.className = "badge active";
      }
    }
  } catch (err) {
    console.error("Audio decoding error:", err);
    if (specDuration) specDuration.textContent = "Error";
    if (specSampleRate) specSampleRate.textContent = "Corrupt";
    if (specChannels) specChannels.textContent = "—";
    if (predictBtn) predictBtn.disabled = true;
    if (audioStateBadge) {
      audioStateBadge.textContent = "CORRUPT AUDIO";
      audioStateBadge.className = "badge";
    }
    showInferenceError(`Failed to decode WAV file '${currentFileName}'. Ensure it is a valid, uncorrupted PCM WAV file. Details: ${err.message}`);
  }
}

function drawWaveform(buffer, progressPercent = 0, serverEnvelope = null) {
  if (!waveformCanvas) return;
  const canvas = waveformCanvas;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;

  ctx.clearRect(0, 0, width, height);

  // Background center line
  ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.stroke();

  let peaks = [];
  if (Array.isArray(serverEnvelope) && serverEnvelope.length > 0) {
    peaks = serverEnvelope;
  } else if (buffer) {
    const rawData = buffer.getChannelData(0);
    const step = Math.ceil(rawData.length / width);
    for (let i = 0; i < width; i++) {
      let min = 1.0;
      let max = -1.0;
      for (let j = 0; j < step; j++) {
        const datum = rawData[(i * step) + j];
        if (datum < min) min = datum;
        if (datum > max) max = datum;
      }
      peaks.push({ min, max });
    }
  }

  const progressX = width * (progressPercent / 100);

  if (peaks.length > 0 && typeof peaks[0] === "number") {
    const stepWidth = width / peaks.length;
    peaks.forEach((peak, i) => {
      const x = i * stepWidth;
      const barHeight = Math.max(2, peak * (height - 16));
      const y = (height - barHeight) / 2;
      ctx.fillStyle = x <= progressX ? "#38bdf8" : "#334155";
      ctx.fillRect(x, y, Math.max(1, stepWidth - 1), barHeight);
    });
  } else if (peaks.length > 0) {
    peaks.forEach((peak, i) => {
      const y1 = Math.max(0, (1 + peak.min) * (height / 2));
      const y2 = Math.min(height, (1 + peak.max) * (height / 2));
      const barHeight = Math.max(2, y2 - y1);
      ctx.fillStyle = i <= progressX ? "#38bdf8" : "#334155";
      ctx.fillRect(i, y1, 1, barHeight);
    });
  }

  // Playhead line
  if (progressPercent > 0 && progressPercent < 100) {
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(progressX, 0);
    ctx.lineTo(progressX, height);
    ctx.stroke();
  }
}

// Audio Player Handlers
if (playBtn && audioPlayer) {
  playBtn.addEventListener("click", () => {
    if (audioPlayer.paused) {
      audioPlayer.play();
      if (playIcon) playIcon.textContent = "⏸";
      if (playText) playText.textContent = "Pause";
    } else {
      audioPlayer.pause();
      if (playIcon) playIcon.textContent = "▶";
      if (playText) playText.textContent = "Play";
    }
  });

  audioPlayer.addEventListener("timeupdate", () => {
    if (audioPlayer.duration) {
      const current = audioPlayer.currentTime;
      const total = audioPlayer.duration;
      const pct = (current / total) * 100;
      if (waveformTime) waveformTime.textContent = `${current.toFixed(2)}s / ${total.toFixed(2)}s`;
      drawWaveform(currentAudioBuffer, pct);
    }
  });

  audioPlayer.addEventListener("ended", () => {
    if (playIcon) playIcon.textContent = "▶";
    if (playText) playText.textContent = "Play";
    drawWaveform(currentAudioBuffer, 0);
  });
}


// ==============================================================================
// 3. Drag and Drop & File Upload Listeners
// ==============================================================================

if (dropzone && audioFileInput) {
  dropzone.addEventListener("click", () => audioFileInput.click());

  audioFileInput.addEventListener("change", (e) => {
    if (e.target && e.target.files && e.target.files.length > 0) {
      handleAudioFile(e.target.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleAudioFile(e.dataTransfer.files[0]);
    }
  });
}


// ==============================================================================
// 4. Quick Benchmark Samples Loader
// ==============================================================================

document.querySelectorAll(".sample-btn").forEach(btn => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll(".sample-btn").forEach(b => b.classList.remove("selected"));
    btn.classList.add("selected");

    const filename = btn.getAttribute("data-file");
    const emotion = btn.getAttribute("data-emotion");

    if (audioStateBadge) {
      audioStateBadge.textContent = "DOWNLOADING...";
      audioStateBadge.className = "badge";
    }

    try {
      const res = await fetch(`${API_BASE}/samples/${filename}`, { cache: "no-store" });
      if (!res || !res.ok) {
        throw new Error(`Failed to download benchmark sample '${filename}' (HTTP ${res ? res.status : 'OFFLINE'})`);
      }

      const blob = await res.blob();
      const file = new File([blob], `sample_${emotion}_${filename}`, { type: "audio/wav" });
      await handleAudioFile(file);
    } catch (err) {
      console.error("Failed to load sample audio:", err);
      showInferenceError(`Could not load sample audio: ${err.message}`);
      if (audioStateBadge) {
        audioStateBadge.textContent = "ERROR";
        audioStateBadge.className = "badge";
      }
    }
  });
});


// ==============================================================================
// 5. Prediction Response Validation & Error Guardrails
// ==============================================================================

/**
 * Validates the raw backend JSON object.
 * Returns null if valid; returns a descriptive error string if invalid.
 */
function validatePredictionPayload(data) {
  if (!data || typeof data !== "object") {
    return "Received empty or non-object response from inference server.";
  }
  if (data.status && data.status !== "SUCCESS") {
    return data.message || `Server returned error status '${data.status}'.`;
  }
  if (!data.prediction || typeof data.prediction !== "object") {
    return "Response payload is missing the required 'prediction' structure.";
  }
  const ood = data.ood_diagnostics || data.distribution_assessment || {};
  if (ood.status === "OUT_OF_DISTRIBUTION" || data.prediction.eligible_for_interpretation === false) {
    // In OUT_OF_DISTRIBUTION, predicted_class and probabilities are intentionally suppressed
    return null;
  }
  if (typeof data.prediction.predicted_class !== "string") {
    return "Prediction payload missing 'predicted_class' field.";
  }
  const hasProb = typeof data.prediction.raw_probability === "number" || typeof data.prediction.confidence === "number";
  if (!hasProb) {
    return "Prediction payload missing probability/confidence value.";
  }
  if (!data.prediction.probabilities || typeof data.prediction.probabilities !== "object") {
    return "Prediction payload missing 'probabilities' dictionary.";
  }
  return null;
}

/**
 * Clears prediction UI fields so stale results are never shown after an error.
 */
function clearPredictionDisplay() {
  if (primaryPredictedClass) primaryPredictedClass.textContent = "—";
  if (primaryConfidenceVal) primaryConfidenceVal.textContent = "0.0%";
  if (primaryEntropyVal) primaryEntropyVal.textContent = "—";

  if (confidenceTierPill) {
    confidenceTierPill.textContent = "STANDBY";
    confidenceTierPill.className = "tier-pill";
  }

  if (eligibilityPill) {
    eligibilityPill.textContent = "AWAITING EVAL";
    eligibilityPill.className = "eligibility-pill";
  }

  if (oodWarningBanner) oodWarningBanner.classList.remove("active");
  if (inferenceErrorBanner) inferenceErrorBanner.classList.remove("active");

  if (probabilityBarsContainer) {
    probabilityBarsContainer.innerHTML = '<div class="empty-state-notice">Awaiting audio evaluation to display class probabilities.</div>';
  }

  if (latPreprocess) latPreprocess.textContent = "—";
  if (latBackbone) latBackbone.textContent = "—";
  if (latHead) latHead.textContent = "—";
  if (latOod) latOod.textContent = "—";
  if (latTotal) latTotal.textContent = "—";
  if (rtfBadge) rtfBadge.textContent = "RTF: —";

  if (vadBadge) vadBadge.textContent = "VAD: —";
  if (diagPeak) diagPeak.textContent = "—";
  if (diagRms) diagRms.textContent = "—";
  if (diagCrest) diagCrest.textContent = "—";
  if (diagClip) diagClip.textContent = "—";
  if (diagGain) diagGain.textContent = "—";
  if (diagOodDist) diagOodDist.textContent = "—";

  if (distStatusTag) {
    distStatusTag.textContent = "DISTRIBUTION CHECK: STANDBY";
    distStatusTag.className = "dist-status-tag";
  }
  if (distNotesList) {
    distNotesList.innerHTML = "<li>Awaiting audio evaluation to test acoustic domain boundaries.</li>";
  }
  if (predictionDisclaimerText) {
    predictionDisclaimerText.textContent = "* Target corresponds to the 8-class RAVDESS acoustic affect taxonomy. Evaluated using frozen WavLM Layer 5 global concatenation.";
  }
}

/**
 * Displays an error banner without crashing the interface or preserving stale results.
 */
function showInferenceError(message, errorType = "INVALID_AUDIO") {
  clearPredictionDisplay();

  const isNoSpeech = errorType === "NO_SPEECH_DETECTED" || message.includes("NO_SPEECH_DETECTED");

  if (inferenceErrorBanner && inferenceErrorContent) {
    inferenceErrorContent.textContent = message;
    inferenceErrorBanner.classList.add("active");
  }

  if (inferenceStatusBadge) {
    inferenceStatusBadge.textContent = isNoSpeech ? "NO SPEECH" : "FAILED";
    inferenceStatusBadge.className = "badge";
  }

  if (confidenceTierPill) {
    confidenceTierPill.textContent = isNoSpeech ? "NO SPEECH DETECTED" : "INPUT INVALID";
    confidenceTierPill.className = "tier-pill tier-low";
  }

  if (eligibilityPill) {
    eligibilityPill.textContent = isNoSpeech ? "NO VOCAL ACTIVITY" : "INVALID AUDIO";
    eligibilityPill.className = "eligibility-pill ineligible";
  }

  if (probabilityBarsContainer) {
    probabilityBarsContainer.innerHTML = `<div class="empty-state-notice" style="color:#f87171;">${isNoSpeech ? 'Speech required: ' : 'Validation error: '}${message}</div>`;
  }

  if (distStatusTag) {
    distStatusTag.textContent = isNoSpeech ? "SIGNAL CHECK: NO SPEECH DETECTED" : "SIGNAL CHECK: INVALID AUDIO";
    distStatusTag.className = "dist-status-tag out-dist";
  }
  if (distNotesList) {
    distNotesList.innerHTML = `<li>${message}</li><li>Guidance: Ensure the recording is audible, unclipped, between 0.5s and 10.0s, and contains clear vocal speech.</li>`;
  }
}


// ==============================================================================
// 6. Prediction Execution & Safe Rendering
// ==============================================================================

if (predictBtn) {
  predictBtn.addEventListener("click", async () => {
    if (!currentAudioBlob) {
      showInferenceError("No audio file loaded. Please select or drop a WAV audio file first.");
      return;
    }

    // Set Loading UI State
    predictBtn.disabled = true;
    predictBtn.classList.add("loading");
    if (btnText) btnText.textContent = "Extracting L5 Representations & Predicting...";
    if (inferenceStatusBadge) {
      inferenceStatusBadge.textContent = "COMPUTING";
      inferenceStatusBadge.className = "badge active";
    }
    if (inferenceErrorBanner) inferenceErrorBanner.classList.remove("active");

    const formData = new FormData();
    formData.append("file", currentAudioBlob, currentFileName);

    const t0_client = performance.now();

    try {
      let res;
      try {
        res = await fetch(`${API_BASE}/predict`, {
          method: "POST",
          body: formData,
          cache: "no-store"
        });
      } catch (netErr) {
        throw new Error(
          `Network connection to backend failed (${API_BASE || 'localhost'}). ` +
          `Verify that the VYRA backend is running on port 8008. Details: ${netErr.message}`
        );
      }

      const client_roundtrip_ms = (performance.now() - t0_client).toFixed(1);

      if (!res.ok) {
        let errMessage = `Server returned HTTP ${res.status}`;
        try {
          const errData = await res.json();
          if (errData && errData.message) {
            errMessage = errData.message;
            if (errData.error_type) {
              errMessage = `[${errData.error_type}] ${errMessage}`;
            }
          }
        } catch (_) {
          // If response body is not JSON, retain HTTP status message
        }
        throw new Error(errMessage);
      }

      let result;
      try {
        result = await res.json();
      } catch (parseErr) {
        throw new Error(`Failed to parse backend response as JSON: ${parseErr.message}`);
      }

      // Validate schema before rendering
      const validationError = validatePredictionPayload(result);
      if (validationError) {
        throw new Error(`Invalid API response structure: ${validationError}`);
      }

      renderPredictionResults(result, client_roundtrip_ms);
      loadHistory(); // Refresh history table safely
    } catch (err) {
      console.error("Prediction pipeline failure:", err);
      showInferenceError(err.message || "An unexpected error occurred during inference.");
    } finally {
      predictBtn.disabled = false;
      predictBtn.classList.remove("loading");
      if (btnText) btnText.textContent = "Execute Paralinguistic Inference";
      if (inferenceStatusBadge && inferenceStatusBadge.textContent !== "FAILED") {
        inferenceStatusBadge.textContent = "READY";
      }
    }
  });
}

function renderPredictionResults(data, client_roundtrip_ms) {
  if (!data || !data.prediction) {
    showInferenceError("Render failed: missing prediction data.");
    return;
  }

  const pred = data.prediction;
  const audio = data.audio || {};
  const lat = data.latency || {};
  const diag = audio.diagnostics || {};

  // Backward and forward compatibility: support distribution_assessment or ood_diagnostics
  const ood = data.distribution_assessment || data.ood_diagnostics || {};
  const abstentionTier = String(pred.abstention_tier || ood.abstention_tier || ood.status || "IN_DISTRIBUTION");
  const minCentroidDist = typeof ood.min_centroid_distance === "number" 
    ? ood.min_centroid_distance 
    : (typeof ood.cosine_distance === "number" ? ood.cosine_distance : 0.0);
  const tauIn = typeof ood.threshold_in_distribution === "number" ? ood.threshold_in_distribution : 0.027;
  const tauOut = typeof ood.threshold_out_of_distribution === "number" ? ood.threshold_out_of_distribution : 0.042;
  const isSuppressed = Boolean(pred.suppressed || abstentionTier === "OUT_OF_DISTRIBUTION");

  // 1. Diagnostics Grid (EXP-06E / EXP-06F Gate)
  if (diagPeak) {
    const pkLin = typeof diag.raw_peak_linear === "number" ? diag.raw_peak_linear.toFixed(3) : "—";
    const pkDb = typeof diag.raw_peak_dbfs === "number" ? `${diag.raw_peak_dbfs.toFixed(1)} dBFS` : "";
    diagPeak.textContent = `${pkLin} (${pkDb})`;
  }
  if (diagRms) {
    const rmsLin = typeof diag.raw_rms_linear === "number" ? diag.raw_rms_linear.toFixed(4) : "—";
    const rmsDb = typeof diag.raw_rms_dbfs === "number" ? `${diag.raw_rms_dbfs.toFixed(1)} dBFS` : "";
    diagRms.textContent = `${rmsLin} (${rmsDb})`;
  }
  if (diagCrest) {
    diagCrest.textContent = typeof diag.crest_factor === "number" ? diag.crest_factor.toFixed(2) : "—";
  }
  if (diagClip) {
    diagClip.textContent = typeof diag.clipping_ratio === "number" ? `${(diag.clipping_ratio * 100).toFixed(2)}%` : "0.00%";
  }
  if (diagGain) {
    const gainDb = typeof diag.gain_applied_db === "number" ? diag.gain_applied_db.toFixed(1) : "0.0";
    const gainLin = typeof diag.gain_applied_linear === "number" ? diag.gain_applied_linear.toFixed(2) : "1.00";
    diagGain.textContent = `+${gainDb} dB (${gainLin}x)`;
  }
  if (diagOodDist) {
    diagOodDist.textContent = `${minCentroidDist.toFixed(4)} (cos)`;
  }
  if (vadBadge) {
    const actDur = typeof diag.active_speech_duration_sec === "number" ? diag.active_speech_duration_sec.toFixed(2) : "—";
    const actFrac = typeof diag.active_speech_fraction === "number" ? (diag.active_speech_fraction * 100).toFixed(0) : "—";
    vadBadge.textContent = `VAD: ${actDur}s (${actFrac}%)`;
  }

  // 2. Primary Headline & Badges based on 5-Tier Logic
  const predClass = String(pred.predicted_class || "unknown").toUpperCase();
  const rawProb = typeof pred.raw_probability === "number" 
    ? pred.raw_probability 
    : (typeof pred.confidence === "number" ? pred.confidence : 0.0);
  const entropy = typeof pred.normalized_entropy === "number" ? pred.normalized_entropy : 0.0;

  if (abstentionTier === "OUT_OF_DISTRIBUTION" || isSuppressed) {
    if (primaryPredictedClass) primaryPredictedClass.textContent = "SUPPRESSED (OUT OF DISTRIBUTION)";
    if (primaryConfidenceVal) primaryConfidenceVal.textContent = "—";
    if (primaryEntropyVal) primaryEntropyVal.textContent = entropy.toFixed(3);

    if (confidenceTierPill) {
      confidenceTierPill.textContent = "SUPPRESSED";
      confidenceTierPill.className = "tier-pill tier-suppressed";
    }
    if (eligibilityPill) {
      eligibilityPill.textContent = "INELIGIBLE (DOMAIN MISMATCH)";
      eligibilityPill.className = "eligibility-pill suppressed";
    }

    if (oodWarningBanner && oodWarningContent) {
      oodWarningBanner.classList.add("active");
      oodWarningContent.innerHTML = `
        <strong>Domain Shift Warning:</strong> Nearest training centroid cosine distance is <strong>${minCentroidDist.toFixed(4)}</strong> (exceeds threshold τ_out = ${tauOut.toFixed(4)}).
        <br>Classification probabilities are <strong>SUPPRESSED</strong> to prevent misleading high-confidence predictions on non-laboratory acoustic speech.
        <br><em>This recording differs acoustically from clean laboratory actor speech (RAVDESS). Affect prediction cannot be reliably interpreted.</em>
      `;
    }
    if (predictionDisclaimerText) {
      predictionDisclaimerText.textContent = "⚠ Prediction is suppressed and ineligible for affective interpretation due to severe acoustic manifold shift.";
    }

    if (probabilityBarsContainer) {
      probabilityBarsContainer.innerHTML = `
        <div class="empty-state-notice" style="color: #f87171; padding: 24px; border: 1px dashed rgba(239, 68, 68, 0.4); border-radius: 6px;">
          <strong>PROBABILITIES SUPPRESSED (OOD):</strong><br>
          Nearest class cosine distance is <strong>${minCentroidDist.toFixed(4)}</strong> (threshold τ_out = ${tauOut.toFixed(4)}).
          To protect affective inference integrity and prevent deceptive uncalibrated confidence (e.g. 99% sad on narration), softmax projections are not rendered.
        </div>
      `;
    }
  } else if (abstentionTier === "UNCERTAIN") {
    if (primaryPredictedClass) primaryPredictedClass.textContent = `${predClass} (UNCERTAIN)`;
    if (primaryConfidenceVal) primaryConfidenceVal.textContent = `${(rawProb * 100).toFixed(1)}%`;
    if (primaryEntropyVal) primaryEntropyVal.textContent = entropy.toFixed(3);

    if (confidenceTierPill) {
      confidenceTierPill.textContent = "UNCERTAIN";
      confidenceTierPill.className = "tier-pill tier-uncertain";
    }
    if (eligibilityPill) {
      eligibilityPill.textContent = "CAUTION (UNCERTAIN)";
      eligibilityPill.className = "eligibility-pill uncertain";
    }

    if (oodWarningBanner && oodWarningContent) {
      oodWarningBanner.classList.add("active");
      oodWarningContent.innerHTML = `
        <strong>Acoustic Manifold Caution (UNCERTAIN):</strong> Nearest training centroid cosine distance is <strong>${minCentroidDist.toFixed(4)}</strong> (threshold range: ${tauIn.toFixed(4)} – ${tauOut.toFixed(4)}).
        <br>Audio acoustic characteristics deviate moderately from laboratory actor speech. Exercise caution when interpreting affective classifications.
      `;
    }
    if (predictionDisclaimerText) {
      predictionDisclaimerText.textContent = "⚠ Classification carries elevated uncertainty due to acoustic deviation from the training manifold.";
    }

    renderRankedBars(pred);
  } else {
    // IN_DISTRIBUTION
    if (primaryPredictedClass) primaryPredictedClass.textContent = predClass;
    if (primaryConfidenceVal) primaryConfidenceVal.textContent = `${(rawProb * 100).toFixed(1)}%`;
    if (primaryEntropyVal) primaryEntropyVal.textContent = entropy.toFixed(3);

    if (confidenceTierPill) {
      const confTier = String(pred.confidence_tier || "MODERATE");
      confidenceTierPill.textContent = confTier;
      confidenceTierPill.className = "tier-pill";
      if (rawProb >= 0.50) confidenceTierPill.classList.add("tier-high");
      else if (rawProb >= 0.30) confidenceTierPill.classList.add("tier-mod");
      else confidenceTierPill.classList.add("tier-low");
    }

    if (eligibilityPill) {
      eligibilityPill.textContent = "VALID IN-DISTRIBUTION";
      eligibilityPill.className = "eligibility-pill eligible";
    }

    if (oodWarningBanner) oodWarningBanner.classList.remove("active");
    if (predictionDisclaimerText) {
      predictionDisclaimerText.textContent = "* Target corresponds to the 8-class RAVDESS acoustic affect taxonomy. Evaluated using frozen WavLM Layer 5 global concatenation.";
    }

    renderRankedBars(pred);
  }

  // 3. High-Precision Latency Metrics
  if (latPreprocess) latPreprocess.textContent = typeof lat.preprocess_ms === "number" ? `${lat.preprocess_ms.toFixed(1)} ms` : "—";
  if (latBackbone) latBackbone.textContent = typeof lat.feature_extraction_ms === "number" ? `${lat.feature_extraction_ms.toFixed(1)} ms` : "—";
  if (latHead) latHead.textContent = typeof lat.classifier_head_ms === "number" ? `${lat.classifier_head_ms.toFixed(3)} ms` : "—";
  if (latOod) latOod.textContent = typeof lat.ood_evaluation_ms === "number" ? `${lat.ood_evaluation_ms.toFixed(3)} ms` : "—";
  if (latTotal) {
    const totalMs = typeof lat.total_pipeline_ms === "number" ? lat.total_pipeline_ms.toFixed(1) : "—";
    latTotal.textContent = `${totalMs} ms (RT: ${client_roundtrip_ms} ms)`;
  }
  if (rtfBadge) {
    rtfBadge.textContent = typeof lat.real_time_factor === "number" ? `RTF: ${lat.real_time_factor.toFixed(3)}x` : "RTF: —";
  }

  // 4. Distribution Assessment Box
  if (distStatusTag) {
    distStatusTag.textContent = `DISTRIBUTION STATUS: ${abstentionTier} (d_cos=${minCentroidDist.toFixed(4)})`;
    distStatusTag.className = "dist-status-tag";
    if (abstentionTier === "IN_DISTRIBUTION") {
      distStatusTag.classList.add("in-dist");
    } else {
      distStatusTag.classList.add("out-dist");
    }
  }

  if (distNotesList) {
    if (Array.isArray(ood.notes) && ood.notes.length > 0) {
      distNotesList.innerHTML = ood.notes.map(note => `<li>${note}</li>`).join("");
    } else {
      distNotesList.innerHTML = "<li>Within verified acoustic domain parameters.</li>";
    }
  }

  // Redraw waveform with server envelope if provided
  if (Array.isArray(audio.waveform_envelope) && audio.waveform_envelope.length > 0) {
    drawWaveform(null, 0, audio.waveform_envelope);
  }
}

function renderRankedBars(pred) {
  let rankedList = [];
  if (Array.isArray(pred.ranked_probabilities) && pred.ranked_probabilities.length > 0) {
    rankedList = pred.ranked_probabilities;
  } else if (pred.probabilities && typeof pred.probabilities === "object") {
    rankedList = Object.entries(pred.probabilities)
      .map(([emotion, probability]) => ({ emotion, probability: Number(probability) }))
      .sort((a, b) => b.probability - a.probability);
  }

  if (probabilityBarsContainer) {
    if (rankedList.length > 0) {
      probabilityBarsContainer.innerHTML = rankedList.map((item, idx) => {
        const probVal = typeof item.probability === "number" ? item.probability : 0;
        const pct = (probVal * 100).toFixed(1);
        const isWinner = idx === 0;
        return `
          <div class="prob-row">
            <span class="prob-class-name ${isWinner ? 'winner' : ''}">${item.emotion}</span>
            <div class="prob-track">
              <div class="prob-fill ${isWinner ? 'winner' : ''}" style="width: ${pct}%"></div>
            </div>
            <span class="prob-percentage ${isWinner ? 'winner' : ''}">${pct}%</span>
          </div>
        `;
      }).join("");
    } else {
      probabilityBarsContainer.innerHTML = '<div class="empty-state-notice">No probability distribution available.</div>';
    }
  }
}

// Initial Bootstrapping
checkBackendHealth();
loadHistory();
setInterval(checkBackendHealth, 5000);

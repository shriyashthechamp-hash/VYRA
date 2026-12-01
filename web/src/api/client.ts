import { PredictResponse, BackendHealthResponse, SampleItem } from "../types/inference";

// In dev or frontend server, connects directly to backend on :8008 with CORS
const API_BASE = window.location.port === "8008"
  ? ""
  : "http://localhost:8008";

export async function checkBackendHealth(): Promise<BackendHealthResponse> {
  const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Health check failed: HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchSampleAudios(): Promise<SampleItem[]> {
  try {
    const res = await fetch(`${API_BASE}/samples`, { cache: "no-store" });
    if (!res.ok) return [];
    const data = await res.json();
    return (data.samples || []).map((s: SampleItem) => ({
      ...s,
      url: s.url.startsWith("http") ? s.url : `${API_BASE}${s.url}`,
    }));
  } catch (err) {
    console.warn("Failed to fetch samples:", err);
    return [];
  }
}

export async function runInference(file: File | Blob, filename: string): Promise<PredictResponse> {
  const formData = new FormData();
  formData.append("file", file, filename);

  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    body: formData,
  });

  const data = await res.json();
  if (!res.ok) {
    const errorMsg = data.message || data.error || `HTTP ${res.status}: Inference failed`;
    const err = new Error(errorMsg);
    (err as any).response = data;
    throw err;
  }
  return data;
}

export async function fetchSessionHistory(): Promise<any[]> {
  try {
    const res = await fetch(`${API_BASE}/history`, { cache: "no-store" });
    if (!res.ok) return [];
    const data = await res.json();
    return data.history || [];
  } catch {
    return [];
  }
}

export async function clearSessionHistory(): Promise<void> {
  await fetch(`${API_BASE}/history/clear`, { method: "POST" });
}

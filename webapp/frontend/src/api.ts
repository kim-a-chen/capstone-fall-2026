/** Calls to the backend (webapp/backend/main.py). */
import type { DemoConfig, Example, OutcomeCount, Recogniser, Utterance } from "./types";

export const API_BASE: string = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new Error(`The backend at ${API_BASE} is not answering. Start it with: uv run python webapp/backend/main.py`);
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body?.detail ?? `The backend answered ${response.status}.`);
  }
  return response.json();
}

export const getConfig = () => call<DemoConfig>("/config");
export const getOutcomes = () => call<OutcomeCount[]>("/replay/outcomes");
export const getExamples = () => call<Example[]>("/examples");
export const audioUrl = (id: string) => `${API_BASE}/examples/${encodeURIComponent(id)}/audio`;

export function drawUtterance(opts: { outcome?: string; seed?: number; id?: string }) {
  const q = new URLSearchParams();
  if (opts.outcome) q.set("outcome", opts.outcome);
  if (opts.seed !== undefined) q.set("seed", String(opts.seed));
  if (opts.id) q.set("id", opts.id);
  return call<Utterance>(`/replay/draw?${q}`);
}

export const runExample = (id: string, recognizer: Recogniser) =>
  call<Utterance>(`/examples/${encodeURIComponent(id)}/run?recognizer=${recognizer}`, { method: "POST" });

export function transcribe(file: File, recognizer: Recogniser) {
  const form = new FormData();
  form.append("audio", file);
  return call<Utterance>(`/transcribe?recognizer=${recognizer}`, { method: "POST", body: form });
}

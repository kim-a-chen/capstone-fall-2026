/**
 * useTranscribe — handles file upload and /transcribe API call.
 *
 * Usage:
 *   const { transcribe, result, isLoading, error, reset } = useTranscribe();
 *   <input type="file" accept="audio/*" onChange={e => transcribe(e.target.files![0])} />
 */
import { useState } from "react";
import type { TranscribeResponse } from "../types";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";

interface UseTranscribeReturn {
  transcribe: (file: File) => Promise<void>;
  result: TranscribeResponse | null;
  isLoading: boolean;
  error: string | null;
  reset: () => void;
}

export function useTranscribe(): UseTranscribeReturn {
  const [result, setResult] = useState<TranscribeResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function transcribe(file: File): Promise<void> {
    setIsLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append("audio", file);

    try {
      const response = await fetch(`${API_BASE}/transcribe`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(detail?.detail ?? `Server error: ${response.status}`);
      }

      const data: TranscribeResponse = await response.json();
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      setIsLoading(false);
    }
  }

  function reset() {
    setResult(null);
    setError(null);
  }

  return { transcribe, result, isLoading, error, reset };
}

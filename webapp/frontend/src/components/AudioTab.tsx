/**
 * AudioTab — Part 2: the same layer, nothing retrained, on audio from speakers it never saw.
 *
 * A prepared TORGO clip (or an uploaded file) is decoded into a candidate list, then read by the gate and the
 * corrector. The recogniser control switches between the recogniser the layer was trained behind and Whisper as
 * released, so one clip can be run both ways.
 */
import { useEffect, useState } from "react";
import { audioUrl, getExamples, runExample, transcribe } from "../api";
import type { DemoConfig, Example, Recogniser, Utterance } from "../types";
import { BeforeAfter } from "./BeforeAfter";
import { FileUploader } from "./FileUploader";

const RECOGNISERS: { key: Recogniser; label: string; note: string }[] = [
  { key: "sap_tuned", label: "Tuned on SAP speech", note: "the recogniser the layer was trained behind" },
  { key: "plain", label: "Off the shelf", note: "Whisper large-v2 as released" },
];

export function AudioTab({ config }: { config: DemoConfig }) {
  const [examples, setExamples] = useState<Example[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [recognizer, setRecognizer] = useState<Recogniser>("plain");
  const [utterance, setUtterance] = useState<Utterance | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getExamples()
      .then((ex) => {
        setExamples(ex);
        setSelected(ex.find((e) => e.lead)?.id ?? ex[0]?.id ?? null);
      })
      .catch((e) => setError(e.message));
  }, []);

  function run(job: Promise<Utterance>) {
    setBusy(true);
    setError(null);
    setUtterance(null);
    job
      .then(setUtterance)
      .catch((e) => setError(e.message))
      .finally(() => setBusy(false));
  }

  return (
    <div className="space-y-5">
      <p className="max-w-3xl text-sm text-gray-600">
        Recordings from TORGO: speakers with cerebral palsy or ALS, a corpus the layer never saw. Nothing is retrained. The
        clips are played from this computer only (Rudzicz, Namasivayam and Wolff, 2012).
      </p>

      <div className="flex flex-wrap items-start gap-x-10 gap-y-4">
      {/* Recogniser */}
      <div>
        <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-gray-400">Recogniser</div>
        <div className="inline-flex overflow-hidden rounded-lg border border-gray-300">
          {RECOGNISERS.map((r) => (
            <button
              key={r.key}
              onClick={() => setRecognizer(r.key)}
              aria-pressed={recognizer === r.key}
              className={`px-4 py-2 text-left text-sm ${
                recognizer === r.key ? "bg-indigo-600 text-white" : "bg-white text-gray-700 hover:bg-gray-50"
              }`}
            >
              <div className="font-semibold">{r.label}</div>
              <div className={`text-xs ${recognizer === r.key ? "text-indigo-100" : "text-gray-400"}`}>{r.note}</div>
            </button>
          ))}
        </div>
      </div>

      {/* Clips */}
      {examples.length > 0 && (
        <div className="min-w-0 flex-1 space-y-3">
          <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-gray-400">Recording</div>
          <div className="flex flex-wrap gap-2">
            {examples.map((e) => (
              <button
                key={e.id}
                onClick={() => {
                  setSelected(e.id);
                  setUtterance(null);
                }}
                className={`rounded-lg border px-3 py-1.5 text-sm font-medium ${
                  selected === e.id ? "border-indigo-600 bg-indigo-50 text-indigo-800" : "border-gray-300 bg-white text-gray-700 hover:bg-gray-50"
                }`}
              >
                {e.label}
              </button>
            ))}
          </div>
          {selected && (
            <div className="flex flex-wrap items-center gap-3">
              <audio key={selected} controls src={audioUrl(selected)} className="h-10" />
              <button
                onClick={() => run(runExample(selected, recognizer))}
                disabled={busy}
                className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                Transcribe this clip
              </button>
            </div>
          )}
        </div>
      )}

      </div>

      {busy && (
        <div className="flex items-center gap-3 text-gray-500" role="status" aria-live="polite">
          <div className="h-6 w-6 animate-spin rounded-full border-4 border-indigo-200 border-t-indigo-600" />
          Decoding, then the gate and the corrector…
        </div>
      )}
      {error && <p className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">{error}</p>}
      {utterance && <BeforeAfter utterance={utterance} />}

      {!config.precomputed && (
        <details className="text-sm">
          <summary className="cursor-pointer font-semibold text-gray-600">Try another recording</summary>
          <div className="mt-3">
            <FileUploader onFile={(f) => run(transcribe(f, recognizer))} disabled={busy} />
          </div>
        </details>
      )}
    </div>
  );
}

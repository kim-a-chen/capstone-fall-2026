/**
 * AudioTab — the layer on TORGO recordings, for two tabs of the page.
 *
 * mode "demo"   The flow of the layer: a clip goes through one recogniser (Whisper as released) and then the gate
 *               and the corrector. Three prepared clips, one per state: Confident, Uncertain, Withheld.
 * mode "tests"  The two tests on new speech: each clip goes through both recognisers and each list of guesses is
 *               read by the same layer, shown side by side: the recogniser the layer was trained with (only the
 *               speech is new), and Whisper as released (the recogniser is new too). It opens with its own
 *               prepared clips; any other TORGO clip can be drawn, and with --live a file can be uploaded.
 */
import { useEffect, useState } from "react";
import { audioUrl, drawClip, getClipOutcomes, getExamples, runExampleBoth, transcribeBoth } from "../api";
import type { Both, DemoConfig, Example, OutcomeCount, Recogniser } from "../types";
import { BeforeAfter, Row } from "./BeforeAfter";
import { FileUploader } from "./FileUploader";

const TESTS: { key: Recogniser; title: string; note: string }[] = [
  { key: "sap_tuned", title: "Test 1: new speech", note: "Whisper fine-tuned on Speech Accessibility Project speech, the kind of recogniser the layer was trained with" },
  { key: "plain", title: "Test 2: new speech, new recogniser", note: "Whisper large-v2 as released, never trained on dysarthric speech" },
];
const SINGLE: Recogniser = "plain";   // the recogniser the "Demo" tab shows

export function AudioTab({ config, mode }: { config: DemoConfig; mode: "demo" | "tests" }) {
  const compare = mode === "tests";   // both recognisers side by side
  const [examples, setExamples] = useState<Example[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [both, setBoth] = useState<Both | null>(null);
  const [expand, setExpand] = useState(false);
  const [played, setPlayed] = useState(false);   // the selected clip has been played to its end once
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [outcomes, setOutcomes] = useState<OutcomeCount[]>([]);
  const [outcome, setOutcome] = useState("");

  useEffect(() => {
    getExamples(mode)
      .then((ex) => {
        setExamples(ex);
        setSelected(ex.find((e) => e.lead)?.id ?? ex[0]?.id ?? null);
      })
      .catch((e) => setError(e.message));
    if (compare)
      getClipOutcomes()
        .then(setOutcomes)
        .catch(() => setOutcomes([]));
  }, [mode]);

  function run(job: Promise<Both>) {
    setBusy(true);
    setError(null);
    setBoth(null);
    setExpand(false);
    job
      .then(setBoth)
      .catch((e) => setError(e.message))
      .finally(() => setBusy(false));
  }

  function pick(id: string) {
    setSelected(id);
    setBoth(null);
    setExpand(false);
  }

  // Answering from stored results is immediate, so there is no button: the results of the chosen clip are fetched
  // at once and held back until the clip has been played to its end, so the audience hears it before reading any
  // transcript. When the backend decodes live (--live), the presenter starts it with "Transcribe this clip".
  useEffect(() => {
    setPlayed(false);
    if (config.precomputed && selected) run(runExampleBoth(selected));
  }, [config.precomputed, selected]);
  const visible = both !== null && (played || !config.precomputed);

  /** Another TORGO clip, at random within an outcome: it takes the place of the selected clip. */
  function drawAnother() {
    setError(null);
    drawClip(outcome || undefined)
      .then((clip) => pick(clip.id))
      .catch((e) => setError(e.message));
  }
  const drawn = selected !== null && !examples.some((e) => e.id === selected);

  return (
    <div className="space-y-5">
      <p className="max-w-3xl text-sm text-gray-600">
        {compare
          ? "The two tests on new speech. Recordings of speakers with dysarthria from TORGO, which the layer was not trained on. Nothing is retrained. Each clip goes through two recognisers, and the same layer reads each one's guesses."
          : "Recordings of speakers with dysarthria, from the public TORGO recordings. Each clip goes through a speech recogniser, and then our layer reads the recogniser's guesses."}
      </p>

      {/* Clips */}
      {examples.length > 0 && (
        <div className="space-y-3">
          <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-gray-400">Recording</div>
          <div className="flex flex-wrap gap-2">
            {examples.map((e) => (
              <button
                key={e.id}
                onClick={() => pick(e.id)}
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
              {drawn && <span className="rounded-lg border border-indigo-600 bg-indigo-50 px-3 py-1.5 text-sm font-medium text-indigo-800">Another TORGO clip</span>}
              <audio key={selected} controls src={audioUrl(selected)} onEnded={() => setPlayed(true)} className="h-10" />
              {!config.precomputed && (
                <button
                  onClick={() => run(runExampleBoth(selected))}
                  disabled={busy}
                  className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  Transcribe this clip
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {busy && !config.precomputed && (
        <div className="flex items-center gap-3 text-gray-500" role="status" aria-live="polite">
          <div className="h-6 w-6 animate-spin rounded-full border-4 border-indigo-200 border-t-indigo-600" />
          Decoding, then the gate and the corrector…
        </div>
      )}
      {error && <p className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">{error}</p>}

      {config.precomputed && both && !played && (
        <p className="text-sm text-gray-500">
          Play the clip to its end to see what {compare ? "each recogniser" : "the recogniser"} made of it.{" "}
          <button onClick={() => setPlayed(true)} className="underline decoration-dotted hover:text-gray-700">
            Show without playing
          </button>
        </p>
      )}

      {visible && both && (
        <div className="space-y-3">
          {both.what_was_said && (
            <Row label="What was said" tone="said">
              {both.what_was_said}
            </Row>
          )}
          {/* one recogniser: the card has its own "Show the steps" link */}
          {compare && !expand && (
            <button
              onClick={() => setExpand(true)}
              className="text-sm text-gray-500 underline decoration-dotted hover:text-gray-700"
            >
              Show the steps, for both
            </button>
          )}
          {compare ? (
            <div className="grid gap-5 lg:grid-cols-2">
              {TESTS.map((t) => {
                const u = both.results[t.key];
                return (
                  <div key={t.key} className="space-y-2">
                    <div>
                      <h2 className="text-base font-semibold text-gray-900">{t.title}</h2>
                      <p className="text-xs text-gray-500">{t.note}</p>
                    </div>
                    {u ? (
                      <BeforeAfter utterance={{ ...u, what_was_said: null }} compact expand={expand} />
                    ) : (
                      <p className="text-sm text-gray-500">No stored list of guesses for this clip under this recogniser.</p>
                    )}
                  </div>
                );
              })}
            </div>
          ) : both.results[SINGLE] ? (
            <BeforeAfter utterance={{ ...both.results[SINGLE]!, what_was_said: null }} expand={expand} />
          ) : (
            <p className="text-sm text-gray-500">No stored list of guesses for this clip.</p>
          )}
        </div>
      )}

      {/* Any other TORGO clip, at random within an outcome: for questions */}
      {compare && outcomes.length > 0 && (
        <details className="text-sm">
          <summary className="cursor-pointer font-semibold text-gray-500">Try other TORGO audio clips</summary>
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <select
              value={outcome}
              onChange={(e) => setOutcome(e.target.value)}
              className="rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm"
              aria-label="Draw from"
            >
              <option value="">any clip</option>
              {outcomes.map((o) => (
                <option key={o.outcome} value={o.outcome}>
                  {o.label}
                </option>
              ))}
            </select>
            <button onClick={drawAnother} className="rounded-lg border border-gray-300 bg-white px-4 py-2 text-sm font-semibold text-gray-700 hover:bg-gray-50">
              Draw a clip
            </button>
            <span className="text-gray-500">It takes the place of the clip above. The outcome is the one in test 2, with the recogniser as released.</span>
          </div>
        </details>
      )}

      {compare && !config.precomputed && (
        <details className="text-sm">
          <summary className="cursor-pointer font-semibold text-gray-500">Upload an audio clip</summary>
          <div className="mt-3">
            <FileUploader onFile={(f) => run(transcribeBoth(f))} disabled={busy} />
          </div>
        </details>
      )}
    </div>
  );
}

/**
 * ReplayTab — the layer on the SAP-Hypo5 benchmark's sentences, where the results were measured.
 *
 * No recogniser runs here: each row is the five-best output of the recogniser the benchmark's authors used, and
 * the layer reads only that list. Four chosen development sentences; any test sentence can be drawn at
 * random within an outcome.
 */
import { useEffect, useState } from "react";
import { drawUtterance, getOutcomes } from "../api";
import type { DemoConfig, OutcomeCount, Utterance } from "../types";
import { BeforeAfter } from "./BeforeAfter";

export function ReplayTab({ config }: { config: DemoConfig }) {
  const [outcomes, setOutcomes] = useState<OutcomeCount[]>([]);
  const [outcome, setOutcome] = useState("");
  const [seed, setSeed] = useState(0);
  const [utterance, setUtterance] = useState<Utterance | null>(null);
  const [error, setError] = useState<string | null>(null);

  const show = (p: Promise<Utterance>) => p.then((u) => (setUtterance(u), setError(null))).catch((e) => setError(e.message));

  const showcase = config.showcase ?? [];
  const first = showcase[0]?.id;
  useEffect(() => {
    getOutcomes().then(setOutcomes).catch((e) => setError(e.message));
    if (first) show(drawUtterance({ id: first }));
  }, [first]);

  function draw() {
    const next = seed + 1;
    setSeed(next);
    show(drawUtterance({ outcome: outcome || undefined, seed: next }));
  }

  return (
    <div className="space-y-5">
      <p className="max-w-3xl text-sm text-gray-600">
        Sentences from the benchmark: for each one, the list of guesses a speech recogniser produced for a speaker with
        dysarthria. Our layer reads only that list. The four examples are from the benchmark's development sentences
        {outcomes.length > 0 ? "; any sentence of its test set can be drawn below." : "."}
      </p>

      {/* The four prepared sentences */}
      <div className="flex flex-wrap gap-2">
        {showcase.map((ex) => (
          <button
            key={ex.role}
            onClick={() => show(drawUtterance({ id: ex.id }))}
            className={`rounded-lg border px-4 py-2 text-sm font-semibold ${
              utterance?.id === ex.id ? "border-indigo-600 bg-indigo-50 text-indigo-800" : "border-gray-300 bg-white text-gray-700 hover:bg-gray-50"
            }`}
          >
            {ex.label}
          </button>
        ))}
      </div>

      {error && <p className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">{error}</p>}
      {utterance && <BeforeAfter utterance={utterance} />}

      {/* Any other test sentence, at random within an outcome: for questions */}
      {outcomes.length > 0 && (
      <details className="text-sm">
        <summary className="cursor-pointer font-semibold text-gray-500">Another sentence from the test set</summary>
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <select
            value={outcome}
            onChange={(e) => setOutcome(e.target.value)}
            className="rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm"
            aria-label="Draw from"
          >
            <option value="">any sentence</option>
            {outcomes.map((o) => (
              <option key={o.outcome} value={o.outcome}>
                {o.label}
              </option>
            ))}
          </select>
          <button onClick={draw} className="rounded-lg border border-gray-300 bg-white px-4 py-2 text-sm font-semibold text-gray-700 hover:bg-gray-50">
            Draw a sentence
          </button>
        </div>
      </details>
      )}
    </div>
  );
}

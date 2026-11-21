/**
 * App — the presentation demo (docs/demo.md), in two parts:
 *   Test set replay   the evaluated system on the SAP-Hypo5 test utterances
 *   From audio        the same layer on TORGO recordings, through a recogniser
 * Both show the recogniser alone beside the recogniser with the correction layer.
 */
import { useEffect, useState } from "react";
import { getConfig } from "./api";
import { AudioTab } from "./components/AudioTab";
import { ReplayTab } from "./components/ReplayTab";
import type { DemoConfig } from "./types";

const TABS = [
  { key: "replay", label: "Test set replay" },
  { key: "audio", label: "From audio" },
] as const;

export default function App() {
  const [tab, setTab] = useState<(typeof TABS)[number]["key"]>("replay");
  const [config, setConfig] = useState<DemoConfig | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getConfig().then(setConfig).catch((e) => setError(e.message));
  }, []);

  return (
    <div className="min-h-screen bg-gradient-to-b from-indigo-50 to-white">
      <header className="border-b bg-white/80 px-6 py-4 backdrop-blur-sm">
        <div className="mx-auto flex max-w-7xl flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-indigo-700">A correction layer for dysarthric speech recognition</h1>
            <p className="mt-0.5 text-xs text-gray-500">Deliver, correct, or say it is not sure. Nothing is needed from the speaker in advance.</p>
          </div>
          <nav className="inline-flex overflow-hidden rounded-lg border border-gray-300" aria-label="Parts of the demo">
            {TABS.map((t) => (
              <button
                key={t.key}
                onClick={() => setTab(t.key)}
                aria-pressed={tab === t.key}
                className={`px-4 py-2 text-sm font-semibold ${tab === t.key ? "bg-indigo-600 text-white" : "bg-white text-gray-700 hover:bg-gray-50"}`}
              >
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-6">
        {error && (
          <p className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700" role="alert">
            {error}
          </p>
        )}
        {config && tab === "replay" && <ReplayTab config={config} />}
        {config && tab === "audio" && <AudioTab config={config} />}
      </main>

      <footer className="pb-8 text-center text-xs text-gray-400">
        UC Berkeley MIDS capstone, Fall 2026 &middot; Kim Chen &middot; Niha Malhotra &middot; Kevin Pradjinata
      </footer>
    </div>
  );
}

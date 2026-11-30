/**
 * The project website's embedded demo: the app's "Test set replay" view on its own, reading a file (api.ts).
 * No recogniser and no backend: each sentence comes with the list of guesses the benchmark's recogniser produced,
 * and with what the layer did with that list.
 */
import { useEffect, useState } from "react";
import { getConfig } from "./api";
import { ReplayTab } from "./components/ReplayTab";
import type { DemoConfig } from "./types";

export default function App() {
  const [config, setConfig] = useState<DemoConfig | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getConfig().then(setConfig).catch((e) => setError(e.message));
  }, []);

  return (
    <main className="mx-auto max-w-7xl px-4 py-5 sm:px-6">
      {error && (
        <p className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700" role="alert">
          {error}
        </p>
      )}
      {config && <ReplayTab config={config} />}
    </main>
  );
}

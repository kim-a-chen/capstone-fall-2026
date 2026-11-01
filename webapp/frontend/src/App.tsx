/**
 * App — root component.
 *
 * Layout:
 *   - Header with project name
 *   - FileUploader (shown when no result / after reset)
 *   - Loading spinner (while processing)
 *   - TranscriptCard (when result available)
 *   - Error message (on API failure)
 */
import { FileUploader } from "./components/FileUploader";
import { TranscriptCard } from "./components/TranscriptCard";
import { useTranscribe } from "./hooks/useTranscribe";

export default function App() {
  const { transcribe, result, isLoading, error, reset } = useTranscribe();

  return (
    <div className="min-h-screen bg-gradient-to-b from-indigo-50 to-white">
      {/* ── Header ── */}
      <header className="border-b bg-white/80 backdrop-blur-sm px-6 py-4">
        <h1 className="text-xl font-bold text-indigo-700 tracking-tight">
          AI Communication Companion
        </h1>
        <p className="text-xs text-gray-400 mt-0.5">
          Zero enrollment &middot; Always ready
        </p>
      </header>

      {/* ── Main ── */}
      <main className="mx-auto max-w-2xl px-4 py-12 space-y-8">
        {/* File uploader — hidden while loading or showing a result */}
        {!isLoading && !result && (
          <FileUploader onFile={transcribe} disabled={isLoading} />
        )}

        {/* Loading state */}
        {isLoading && (
          <div
            className="flex flex-col items-center gap-4 py-16"
            role="status"
            aria-live="polite"
          >
            <div className="h-12 w-12 animate-spin rounded-full border-4 border-indigo-300 border-t-indigo-600" />
            <p className="text-gray-500">Transcribing &amp; correcting&hellip;</p>
          </div>
        )}

        {/* Error state */}
        {error && !isLoading && (
          <div
            className="rounded-xl border border-red-200 bg-red-50 p-6 space-y-3"
            role="alert"
          >
            <p className="font-semibold text-red-700">Something went wrong</p>
            <p className="text-sm text-red-600">{error}</p>
            <button
              onClick={reset}
              className="rounded-lg border border-red-300 px-4 py-2 text-sm text-red-700 hover:bg-red-100 focus:outline-none focus:ring-2 focus:ring-red-400"
            >
              Try again
            </button>
          </div>
        )}

        {/* Result */}
        {result && !isLoading && (
          <TranscriptCard result={result} onReset={reset} />
        )}
      </main>

      {/* ── Footer ── */}
      <footer className="pb-8 text-center text-xs text-gray-300">
        UC Berkeley Capstone 2026 &middot; Kim Chen · Niha Malhotra · Kevin Pradjinata
      </footer>
    </div>
  );
}

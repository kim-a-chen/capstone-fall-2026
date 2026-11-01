/**
 * TranscriptCard — displays the result of a single transcription.
 *
 * Renders differently based on state:
 *   confident  → clean transcript, green badge
 *   uncertain  → corrected transcript + original raw, yellow badge, verify buttons
 *   abstain    → error message, red badge
 */
import type { TranscribeResponse } from "../types";
import { StateBadge } from "./StateBadge";

interface Props {
  result: TranscribeResponse;
  onReset: () => void;
}

export function TranscriptCard({ result, onReset }: Props) {
  const { state, transcript, top1_raw } = result;

  return (
    <div className="rounded-2xl border bg-white p-6 shadow-sm space-y-4">
      <StateBadge state={state} />

      {/* Main transcript or abstain message */}
      {state === "abstain" ? (
        <p className="text-lg text-gray-500 italic">
          The speech was too unclear to transcribe reliably.
        </p>
      ) : (
        <p className="text-2xl font-medium text-gray-900">
          &ldquo;{transcript}&rdquo;
        </p>
      )}

      {/* Show original Whisper output when correction was applied */}
      {state === "uncertain" && top1_raw && top1_raw !== transcript && (
        <p className="text-sm text-gray-400">
          Originally heard:{" "}
          <span className="font-mono text-gray-600">&ldquo;{top1_raw}&rdquo;</span>
        </p>
      )}

      {/* Verify buttons for uncertain state */}
      {state === "uncertain" && (
        <div className="flex gap-3 pt-1">
          <button
            onClick={onReset}
            className="rounded-lg bg-green-600 px-4 py-2 text-sm font-semibold text-white hover:bg-green-700 focus:outline-none focus:ring-2 focus:ring-green-500"
            aria-label="Confirm this transcript is correct"
          >
            ✓ That&apos;s right
          </button>
          <button
            onClick={onReset}
            className="rounded-lg border border-gray-300 px-4 py-2 text-sm font-semibold text-gray-700 hover:bg-gray-50 focus:outline-none focus:ring-2 focus:ring-gray-400"
            aria-label="Try uploading again"
          >
            ✗ Try again
          </button>
        </div>
      )}

      {/* Reset button for confident / abstain states */}
      {state !== "uncertain" && (
        <button
          onClick={onReset}
          className="rounded-lg border border-gray-300 px-4 py-2 text-sm text-gray-600 hover:bg-gray-50 focus:outline-none focus:ring-2 focus:ring-gray-400"
        >
          Upload another file
        </button>
      )}
    </div>
  );
}

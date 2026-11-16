/**
 * TranscriptCard — displays the result of a single transcription.
 *
 * Renders differently based on state:
 *   confident  → clean transcript, green badge
 *   uncertain  → corrected transcript + original raw, yellow badge, verify buttons
 *   abstain    → error message, red badge
 *
 * Also includes an expandable debug panel showing:
 *   - Top-N ASR beam search candidates with confidence scores
 *   - Gate P(Meaning Error) metric and pipeline decision
 *   - Processing latency breakdown
 */
import type { TranscribeResponse } from "../types";
import { StateBadge } from "./StateBadge";

interface Props {
  result: TranscribeResponse;
  onReset: () => void;
}

export function TranscriptCard({ result, onReset }: Props) {
  const { state, transcript, top1_raw, candidates, gate_p_error, gate_decision, processing_time_ms } = result;

  return (
    <div className="rounded-2xl border bg-white p-6 shadow-sm space-y-5">
      <div className="flex items-center justify-between">
        <StateBadge state={state} />
        {processing_time_ms !== undefined && (
          <span className="text-xs text-gray-400 font-mono">
            {processing_time_ms >= 1000
              ? `${(processing_time_ms / 1000).toFixed(2)}s`
              : `${processing_time_ms.toFixed(0)}ms`}
          </span>
        )}
      </div>

      {/* Main transcript or abstain message */}
      {state === "abstain" ? (
        <p className="text-lg text-gray-500 italic">
          The speech was too unclear to transcribe reliably. Please try speaking again.
        </p>
      ) : (
        <p className="text-2xl font-medium text-gray-900 leading-snug">
          &ldquo;{transcript}&rdquo;
        </p>
      )}

      {/* Show original Whisper output when correction was applied */}
      {state === "uncertain" && top1_raw && top1_raw !== transcript && (
        <div className="rounded-lg bg-amber-50 border border-amber-200 p-3 text-sm text-amber-800">
          <span className="font-semibold">Raw ASR hypothesis:</span> &ldquo;{top1_raw}&rdquo;
        </div>
      )}

      {/* Verify buttons for uncertain state */}
      {state === "uncertain" && (
        <div className="flex gap-3 pt-1">
          <button
            onClick={onReset}
            className="rounded-lg bg-green-600 px-4 py-2 text-sm font-semibold text-white hover:bg-green-700 focus:outline-none focus:ring-2 focus:ring-green-500 transition-colors"
            aria-label="Confirm this transcript is correct"
          >
            ✓ That&apos;s right
          </button>
          <button
            onClick={onReset}
            className="rounded-lg border border-gray-300 px-4 py-2 text-sm font-semibold text-gray-700 hover:bg-gray-50 focus:outline-none focus:ring-2 focus:ring-gray-400 transition-colors"
            aria-label="Try uploading again"
          >
            ✗ Try again
          </button>
        </div>
      )}

      {/* Reset button for confident / abstain states */}
      {state !== "uncertain" && (
        <div>
          <button
            onClick={onReset}
            className="rounded-lg border border-gray-300 px-4 py-2 text-sm font-medium text-gray-600 hover:bg-gray-50 focus:outline-none focus:ring-2 focus:ring-gray-400 transition-colors"
          >
            Upload another file
          </button>
        </div>
      )}

      {/* Expandable Debug & Top-N Candidates Inspection */}
      <details open className="group border-t border-gray-100 pt-3">
        <summary className="flex cursor-pointer items-center justify-between text-xs font-semibold uppercase tracking-wider text-gray-400 hover:text-gray-600">
          <span>Pipeline Details &amp; Top-{candidates?.length ?? 0} Candidates</span>
          <span className="transition-transform group-open:rotate-180">▾</span>
        </summary>

        <div className="mt-4 space-y-4 text-sm">
          {/* Gate Metric Badge */}
          {gate_p_error !== undefined && (
            <div className="flex flex-wrap items-center gap-2 rounded-lg bg-gray-50 p-3 text-xs border border-gray-100">
              <span className="font-semibold text-gray-600">Gate Prediction:</span>
              <span className="rounded bg-white px-2 py-0.5 border font-mono font-medium text-gray-700">
                P(Meaning Error) = {(gate_p_error * 100).toFixed(1)}%
              </span>
              {gate_decision && (
                <span className="rounded bg-indigo-50 px-2 py-0.5 font-mono font-semibold text-indigo-700">
                  Decision: {gate_decision.toUpperCase()}
                </span>
              )}
            </div>
          )}

          {/* Top-N Candidates List */}
          {candidates && candidates.length > 0 && (
            <div className="space-y-1.5">
              <div className="text-xs font-medium text-gray-500">
                ASR Beam Search Hypotheses:
              </div>
              <div className="rounded-lg border border-gray-200 divide-y divide-gray-100 overflow-hidden bg-gray-50/50">
                {candidates.map((cand, idx) => (
                  <div
                    key={idx}
                    className={`flex items-center justify-between p-2.5 text-xs ${
                      idx === 0 ? "bg-indigo-50/60 font-medium text-indigo-950" : "text-gray-700"
                    }`}
                  >
                    <div className="flex items-center gap-2.5 min-w-0 pr-2">
                      <span className="flex-shrink-0 font-mono text-gray-400 w-4 text-right">
                        {idx + 1}.
                      </span>
                      <span className="truncate">&ldquo;{cand.text || "—"}&rdquo;</span>
                      {idx === 0 && (
                        <span className="flex-shrink-0 text-[10px] bg-indigo-200/70 text-indigo-800 px-1.5 py-0.2 rounded font-medium">
                          Top-1
                        </span>
                      )}
                    </div>
                    <span className="flex-shrink-0 font-mono text-gray-400 text-[11px]">
                      {cand.score > -9 ? cand.score.toFixed(2) : "-∞"}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </details>
    </div>
  );
}

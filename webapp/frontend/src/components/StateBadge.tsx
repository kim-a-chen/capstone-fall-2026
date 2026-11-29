/**
 * StateBadge — the label shown with a transcript.
 *
 * confident → green, uncertain → amber (words in doubt are marked), withheld → red (no transcript is shown)
 */
import type { ListenerState } from "../types";

const CONFIG: Record<ListenerState, { label: string; classes: string; icon: string }> = {
  confident: { label: "Confident", classes: "bg-green-100 text-green-800 border-green-300", icon: "●" },
  uncertain: { label: "Uncertain: the words in doubt are marked", classes: "bg-amber-100 text-amber-900 border-amber-300", icon: "⚠" },
  not_sure: { label: "Withheld", classes: "bg-red-100 text-red-800 border-red-300", icon: "✕" },
};

export function StateBadge({ state }: { state: ListenerState }) {
  const { label, classes, icon } = CONFIG[state];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-sm font-semibold ${classes}`}
      role="status"
      aria-label={label}
    >
      <span aria-hidden="true">{icon}</span>
      {label}
    </span>
  );
}

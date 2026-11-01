/**
 * StateBadge — shows the pipeline decision as a colored pill.
 *
 * confident → green
 * uncertain → yellow
 * abstain   → red
 */
import type { TranscriptState } from "../types";

interface Props {
  state: TranscriptState;
}

const CONFIG: Record<
  TranscriptState,
  { label: string; classes: string; icon: string }
> = {
  confident: {
    label: "CONFIDENT",
    classes: "bg-green-100 text-green-800 border-green-300",
    icon: "●",
  },
  uncertain: {
    label: "UNCERTAIN — please verify",
    classes: "bg-yellow-100 text-yellow-800 border-yellow-300",
    icon: "⚠",
  },
  abstain: {
    label: "COULD NOT UNDERSTAND",
    classes: "bg-red-100 text-red-800 border-red-300",
    icon: "✕",
  },
};

export function StateBadge({ state }: Props) {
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

/**
 * BeforeAfter — one utterance, the recogniser alone beside the correction layer.
 *
 * Top to bottom: what was said, what the recogniser alone made of it, then, on one click, the layer's steps: the
 * recogniser's candidates, the gate's estimate and decision, what the corrector did, and what the listener gets.
 * Used by both tabs.
 */
import { useEffect, useState, type ReactNode } from "react";
import type { SystemView, Utterance } from "../types";
import { StateBadge } from "./StateBadge";

const RECOGNISER_LABEL = { plain: "Whisper large-v2, off the shelf", sap_tuned: "Whisper large-v2 tuned on SAP speech" };
const STEPS = 4;
const pct = (x: number) => `${Math.round(100 * x)}%`;
const seconds = (ms: number | undefined) => (ms === undefined ? null : `${(ms / 1000).toFixed(1)} s`);

/** The transcript with the words in doubt on amber and the words the corrector changed underlined in indigo. */
function Marked({ text, doubtful, changed }: { text: string; doubtful: number[]; changed: number[] }) {
  const doubt = new Set(doubtful);
  const edits = new Set(changed);
  return (
    <>
      {text.split(" ").map((word, i) => {
        // <mark> has a browser default background, so a word that is only underlined clears it explicitly
        const classes = [
          doubt.has(i) ? "rounded bg-amber-200 px-1 text-amber-950" : "bg-transparent text-inherit",
          edits.has(i) ? "underline decoration-indigo-500 decoration-4 underline-offset-4" : "",
        ].join(" ");
        return (
          <span key={i}>
            {doubt.has(i) || edits.has(i) ? <mark className={classes}>{word}</mark> : word}{" "}
          </span>
        );
      })}
    </>
  );
}

function Step({ n, title, time, children }: { n: number; title: string; time?: string | null; children: ReactNode }) {
  return (
    <div className="flex gap-3">
      <div className="flex h-7 w-7 flex-none items-center justify-center rounded-full bg-indigo-100 text-sm font-bold text-indigo-700">{n}</div>
      <div className="min-w-0 flex-1 space-y-2 pb-1">
        <div className="flex items-baseline justify-between gap-2">
          <h4 className="text-sm font-semibold text-gray-900">{title}</h4>
          {time && <span className="font-mono text-xs text-gray-400">{time}</span>}
        </div>
        {children}
      </div>
    </div>
  );
}

function Chip({ tone, children }: { tone: "green" | "indigo" | "red"; children: ReactNode }) {
  const tones = {
    green: "border-green-300 bg-green-50 text-green-800",
    indigo: "border-indigo-300 bg-indigo-50 text-indigo-800",
    red: "border-red-300 bg-red-50 text-red-800",
  };
  return <span className={`inline-block rounded-md border px-2.5 py-1 text-sm font-semibold ${tones[tone]}`}>{children}</span>;
}

/** The gate's estimate on a 0 to 100% bar, with the thresholds it is compared against: each mark is the estimate
 *  from which that happens (sent to the corrector, marked uncertain, held back). */
function GateMeter({ system }: { system: SystemView }) {
  const { gate_score: p, thresholds: t } = system;
  const marks = [
    ...(t.flag !== t.route
      ? [
          { at: t.route, label: "correct" },
          { at: t.flag, label: "uncertain" },
        ]
      : [{ at: t.route, label: "correct / uncertain" }]),
    { at: t.abstain, label: "hold back" },
  ];
  const tone = p >= t.abstain ? "bg-red-500" : p >= t.flag ? "bg-amber-500" : "bg-green-500";
  return (
    <div className="pt-1">
      <div className="relative h-3 rounded-full bg-gray-100">
        <div className={`h-3 rounded-full ${tone}`} style={{ width: `${Math.max(100 * p, 1.5)}%` }} />
        {marks.map((m) => (
          <div key={m.label} className="absolute -top-1 h-5 w-0.5 bg-gray-500" style={{ left: `${100 * m.at}%` }} />
        ))}
      </div>
      <div className="relative h-5 text-[11px] text-gray-500">
        {marks.map((m, i) =>
          i === marks.length - 1 ? (
            // the last label sits against the right edge, clear of the one before it
            <span key={m.label} className="absolute right-0 whitespace-nowrap pt-1">
              {m.label} {pct(m.at)}
            </span>
          ) : (
            <span key={m.label} className="absolute -translate-x-1/2 whitespace-nowrap pt-1" style={{ left: `${100 * m.at}%` }}>
              {m.label} {pct(m.at)}
            </span>
          ),
        )}
      </div>
    </div>
  );
}

function gateDecision(system: SystemView) {
  const { gate_decision: d, thresholds: t, corrector: c } = system;
  if (d === "hold_back") return <Chip tone="red">Hold back</Chip>;
  if (d === "correct") return <Chip tone="indigo">Send to the corrector</Chip>;
  return (
    <>
      <Chip tone="green">Deliver the recogniser's transcript</Chip>
      {c.why_not === "too_short" && (
        <span className="ml-2 text-xs text-gray-500">under {t.min_words} words, so not sent to the corrector</span>
      )}
    </>
  );
}

function correctorStep(system: SystemView) {
  const c = system.corrector;
  if (!c.used) return <p className="text-sm text-gray-500">Not asked.</p>;
  if (c.declined) return <p className="text-sm text-gray-700">Returned nothing: it could not read the candidates as speech.</p>;
  const how =
    c.picked === 0
      ? "It kept the recogniser's top transcript."
      : c.picked !== null
        ? `It chose candidate ${c.picked + 1} from the list.`
        : "It wrote its own answer, not one of the candidates.";
  return (
    <div className="space-y-1">
      <p className="text-base text-gray-900">{c.answer}</p>
      <p className="text-sm text-gray-500">{how}</p>
    </div>
  );
}

/** One full-width row: a label on the left, a sentence on the right. */
function Row({ label, note, tone, children }: { label: string; note?: ReactNode; tone: "said" | "alone"; children: ReactNode }) {
  const tones = { said: "border-dashed border-gray-300 bg-gray-50", alone: "bg-white shadow-sm" };
  return (
    <section className={`grid items-baseline gap-x-6 gap-y-1 rounded-2xl border px-6 py-4 md:grid-cols-[17rem_1fr] ${tones[tone]}`}>
      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wider text-gray-500">{label}</h3>
        {note && <div className="mt-0.5 text-xs text-gray-400">{note}</div>}
      </div>
      <p className="text-2xl font-medium leading-snug text-gray-900">{children}</p>
    </section>
  );
}

export function BeforeAfter({ utterance }: { utterance: Utterance }) {
  const [shown, setShown] = useState(0);
  const key = `${utterance.id}|${utterance.recognizer}`;
  useEffect(() => setShown(0), [key]);

  const { baseline, system, what_was_said, latency_ms } = utterance;

  return (
    <div className="space-y-3">
      {/* What was said, then what the recogniser alone made of it, then the layer step by step */}
      {what_was_said && (
        <Row label="What was said" tone="said">
          {what_was_said}
        </Row>
      )}

      <Row
        label="Recogniser alone"
        tone="alone"
        note={
          <>
            {utterance.recognizer && RECOGNISER_LABEL[utterance.recognizer]}
            {utterance.source === "stored" && utterance.recognizer && ", stored list"}
            {seconds(latency_ms?.recogniser) && ` · ${seconds(latency_ms?.recogniser)}`}
          </>
        }
      >
        {baseline.transcript}
      </Row>

      <section className="rounded-2xl border bg-white px-6 py-5 shadow-sm space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-indigo-600">With the correction layer</h3>
          {shown < STEPS && (
            <button
              onClick={() => setShown(STEPS)}
              className="rounded-lg bg-indigo-600 px-4 py-1.5 text-sm font-semibold text-white hover:bg-indigo-700 focus:outline-none focus:ring-2 focus:ring-indigo-400"
            >
              Show what the layer does
            </button>
          )}
        </div>

        {shown >= 1 && (
          <div className="grid gap-x-8 gap-y-5 lg:grid-cols-3">
            <Step n={1} title="The recogniser's candidates">
              <div className="overflow-hidden rounded-lg border border-gray-200 divide-y divide-gray-100 text-sm">
                {system.candidates.map((c, i) => (
                  <div key={i} className={`flex justify-between gap-3 px-2 py-1.5 ${i === 0 ? "bg-gray-50" : ""}`}>
                    <span>
                      <span className="mr-2 font-mono text-gray-400">{i + 1}.</span>
                      {c.text || "—"}
                    </span>
                    {c.score !== null && <span className="font-mono text-gray-400">{c.score.toFixed(2)}</span>}
                  </div>
                ))}
              </div>
              <p className="text-xs text-gray-500">
                {system.candidates.length === 1
                  ? "One distinct candidate: the recogniser's search did not disagree with itself."
                  : "Best first, with the recogniser's own score. The layer reads only this list."}
              </p>
            </Step>

            <div className="space-y-5">
              {shown >= 2 && (
                <Step n={2} title="The gate" time={seconds(latency_ms?.gate)}>
                  <p className="text-sm text-gray-600">
                    Its estimate that the top transcript carries a meaning error:{" "}
                    <span className="text-lg font-semibold text-gray-900">{pct(system.gate_score)}</span>
                  </p>
                  <GateMeter system={system} />
                  <div>{gateDecision(system)}</div>
                </Step>
              )}
              {shown >= 3 && (
                <Step n={3} title="The corrector" time={seconds(latency_ms?.corrector)}>
                  {correctorStep(system)}
                </Step>
              )}
            </div>

            <div>
              {shown >= 4 && (
              <Step n={4} title="What the listener gets">
                <div className="space-y-3 rounded-xl border border-indigo-200 bg-indigo-50/40 p-4">
                  <div className="flex flex-wrap items-center gap-2">
                    <StateBadge state={system.state} />
                    {system.corrected && (
                      <span className="rounded-full border border-indigo-300 bg-indigo-50 px-3 py-1 text-sm font-semibold text-indigo-800">
                        Corrected
                      </span>
                    )}
                    {system.corrected && <span className="text-sm text-gray-500">The underlined words are the corrector's.</span>}
                  </div>
                  {system.transcript === null ? (
                    <p className="text-xl italic leading-snug text-gray-600">
                      No transcript is shown. The listener is told the system is not sure and can ask again.
                    </p>
                  ) : (
                    <p className="text-xl font-medium leading-snug text-gray-900">
                      <Marked text={system.transcript} doubtful={system.doubtful_words} changed={system.changed_words} />
                    </p>
                  )}
                </div>
                {utterance.outcome_label && <p className="text-sm text-gray-500">By our meaning-error measure: {utterance.outcome_label}.</p>}
              </Step>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

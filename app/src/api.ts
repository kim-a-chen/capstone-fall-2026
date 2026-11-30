/**
 * The page's data, read from one file instead of a backend.
 *
 * replay.json holds what the project's app returns for the four example sentences and for a fixed sample of test
 * sentences (tools/export_replay.py writes it with the app's own code). Drawing a sentence picks one from that
 * sample in the browser. The function names match the app's api.ts, so the copied components are unchanged.
 */
import type { DemoConfig, OutcomeCount, Utterance } from "./types";

interface ReplayFile {
  config: DemoConfig;
  examples: Record<string, Utterance>;
  sample: Utterance[];
  outcomes: OutcomeCount[];
}

let file: Promise<ReplayFile> | null = null;
function load(): Promise<ReplayFile> {
  // "no-cache": the browser checks with the server before reusing a stored copy, so a rebuilt file is picked up
  file ??= fetch(`${import.meta.env.BASE_URL}replay.json`, { cache: "no-cache" }).then((r) => {
    if (!r.ok) throw new Error("The example sentences could not be loaded.");
    return r.json();
  });
  return file;
}

export const getConfig = () => load().then((f) => f.config);
export const getOutcomes = () => load().then((f) => f.outcomes);

let last: string | null = null;
export async function drawUtterance(opts: { outcome?: string; seed?: number; id?: string }): Promise<Utterance> {
  const f = await load();
  if (opts.id) {
    const u = f.examples[opts.id] ?? f.sample.find((s) => s.id === opts.id);
    if (!u) throw new Error("That sentence is not among the ones on this page.");
    return u;
  }
  const pool = f.sample.filter((s) => !opts.outcome || s.outcome === opts.outcome);
  if (pool.length === 0) throw new Error("No sentence of that kind is on this page.");
  const others = pool.length > 1 ? pool.filter((s) => s.id !== last) : pool;   // not the same sentence twice in a row
  const u = others[Math.floor(Math.random() * others.length)];
  last = u.id;
  return u;
}

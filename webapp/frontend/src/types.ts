/** Shapes of the backend's answers (webapp/backend/schemas.py and service.py). */

export type ListenerState = "confident" | "uncertain" | "not_sure";
export type Recogniser = "plain" | "sap_tuned";

export interface Candidate {
  text: string;
  score: number | null;
}

export interface SystemView {
  state: ListenerState;
  transcript: string | null;
  doubtful_words: number[];
  changed_words: number[];
  sent_to_corrector: boolean;
  corrected: boolean;
  original: string | null;
  gate_score: number;
  predicted_semscore: number;
  gate_decision: "deliver" | "correct" | "hold_back";
  thresholds: { abstain: number; flag: number; route: number; min_words: number };
  corrector: {
    used: boolean;
    why_not: "held_back" | "below_route" | "too_short" | null;
    answer: string | null;
    picked: number | null;
    declined: boolean;
  };
  candidates: Candidate[];
}

export interface Utterance {
  id: string;
  baseline: { transcript: string };
  system: SystemView;
  what_was_said: string | null;
  outcome: string | null;
  outcome_label: string | null;
  semscore?: { recogniser: number; delivered: number | null } | null;
  recognizer: Recogniser | null;
  source: "live" | "stored" | null;
  latency_ms: Record<string, number> | null;
}

export interface Both {
  id: string;
  what_was_said: string | null;
  results: Partial<Record<Recogniser, Utterance>>;
}

export interface Example {
  id: string;
  label: string;
  lead: boolean;
}

export interface OutcomeCount {
  outcome: string;
  label: string;
  n: number;
}

export interface DemoConfig {
  gate: { abstain: number; flag: number; min_words: number };
  route: { sap: number; torgo: number };
  showcase: { role: string; label: string; id: string }[];
  lead_clip: string | null;
  precomputed: boolean;
}

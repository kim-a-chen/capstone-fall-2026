/**
 * Types shared across the frontend, mirroring backend schemas.py
 */

export type TranscriptState = "confident" | "uncertain" | "abstain";

export interface Candidate {
  text: string;
  score: number;
}

export interface TranscribeResponse {
  state: TranscriptState;
  transcript: string | null;
  top1_raw: string;
  candidates: Candidate[];
  gate_p_error?: number;
  gate_decision?: string;
  processing_time_ms?: number;
}

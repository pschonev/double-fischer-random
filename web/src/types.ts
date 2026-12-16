import type { OperationCode, Symmetry } from "./siblings";

/**
 * positions.json and first-page.json: one array per column, all of the same length
 * (see src/dfrc_analysis/web/export.py). `sw` and `sb` are sharpness in whole hundredths, `run` indexes `Meta.runs`.
 */
export interface PositionColumns {
  id: number[];
  cp: (number | null)[];
  mate: (number | null)[];
  sw: (number | null)[];
  sb: (number | null)[];
  run: number[];
}

/** A row of the explorer: the stored values plus everything derived from them in the browser. */
export interface Position {
  id: number;
  whiteId: number;
  blackId: number;
  symmetry: Symmetry;
  groupId: number;
  opCode: OperationCode;
  rootCp: number | null;
  rootMate: number | null;
  /** Root eval in pawns from White's view, mate as +-100; null when unknown. Used for sorting and filtering. */
  evalPawns: number | null;
  balance: number | null;
  sharpWhite: number | null;
  sharpBlack: number | null;
  sharpTotal: number | null;
  playability: number | null;
  run: RunInfo;
}

export interface ScoreDefinition {
  variant: string;
  params: Record<string, number | boolean | string>;
  balance_zero_at: number;
  forgiveness_good: number;
  forgiveness_cap: number;
  forgiveness_shape: string;
}

export interface RunInfo {
  name: string;
  config: string;
  engine: string | null;
  analysed_from: string | null;
  analysed_to: string | null;
}

export interface Meta {
  generated_at: string;
  n_positions: number;
  configs: Record<string, number>;
  symmetry: Record<string, number>;
  runs: RunInfo[];
  score: ScoreDefinition;
}

export interface Dataset {
  rows: Position[];
  byId: Map<number, Position>;
  meta: Meta;
  /** False while only the first page is loaded. */
  complete: boolean;
}

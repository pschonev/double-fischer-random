import type { OperationCode, Symmetry } from "./siblings";

/** positions.json: one array per column, all of the same length (see src/dfrc_analysis/web/export.py). */
export interface PositionColumns {
  dfrc_id: number[];
  white_id: number[];
  black_id: number[];
  white: string[];
  black: string[];
  symmetry: Symmetry[];
  group_id: number[];
  op_code: OperationCode[];
  root_cp: (number | null)[];
  root_mate: (number | null)[];
  balance: (number | null)[];
  sharp_white: (number | null)[];
  sharp_black: (number | null)[];
  sharp_total: (number | null)[];
  playability: (number | null)[];
  run: string[];
  config: string[];
  engine: (string | null)[];
  analysed_at: (string | null)[];
  n_results: number[];
  fen: string[];
}

export interface Position {
  id: number;
  whiteId: number;
  blackId: number;
  white: string;
  black: string;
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
  run: string;
  config: string;
  engine: string | null;
  analysedAt: string | null;
  nResults: number;
  fen: string;
}

export interface ScoreDefinition {
  variant: string;
  params: Record<string, number | boolean | string>;
  balance_zero_at: number;
  forgiveness_good: number;
  forgiveness_cap: number;
  forgiveness_shape: string;
}

export interface Meta {
  generated_at: string;
  n_positions: number;
  configs: Record<string, number>;
  symmetry: Record<string, number>;
  score: ScoreDefinition;
}

export interface Dataset {
  rows: Position[];
  byId: Map<number, Position>;
  meta: Meta;
}

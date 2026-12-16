import { formatDate, formatEval, formatScore } from "./format";
import { setupOf } from "./setups";
import type { Position } from "./types";

export type ColumnId =
  | "id"
  | "whiteId"
  | "blackId"
  | "white"
  | "black"
  | "symmetry"
  | "eval"
  | "sharp"
  | "playability"
  | "balance"
  | "sharpWhite"
  | "sharpBlack"
  | "group"
  | "code"
  | "config"
  | "run"
  | "engine"
  | "analysed";

export type FilterKind = "range" | "list" | "text";

export interface ColumnSpec {
  id: ColumnId;
  label: string;
  numeric: boolean;
  /** Shown only when the table is expanded. */
  extra: boolean;
  filter: FilterKind | null;
  /** Raw value for sorting and filtering. */
  value: (p: Position) => string | number | undefined;
  text: (p: Position) => string;
}

const known = (value: number | null): number | undefined => value ?? undefined;

export const COLUMNS: ColumnSpec[] = [
  { id: "id", label: "Id", numeric: true, extra: false, filter: "range", value: (p) => p.id, text: (p) => String(p.id) },
  { id: "whiteId", label: "White #", numeric: true, extra: false, filter: "range", value: (p) => p.whiteId, text: (p) => String(p.whiteId) },
  { id: "blackId", label: "Black #", numeric: true, extra: false, filter: "range", value: (p) => p.blackId, text: (p) => String(p.blackId) },
  { id: "white", label: "White", numeric: false, extra: false, filter: "text", value: (p) => setupOf(p.whiteId), text: (p) => setupOf(p.whiteId).toUpperCase() },
  { id: "black", label: "Black", numeric: false, extra: false, filter: "text", value: (p) => setupOf(p.blackId), text: (p) => setupOf(p.blackId) },
  { id: "symmetry", label: "Symmetry", numeric: false, extra: false, filter: "list", value: (p) => p.symmetry, text: (p) => p.symmetry },
  { id: "eval", label: "Eval", numeric: true, extra: false, filter: "range", value: (p) => known(p.evalPawns), text: (p) => formatEval(p.rootCp, p.rootMate) },
  { id: "sharp", label: "Sharpness", numeric: true, extra: false, filter: "range", value: (p) => known(p.sharpTotal), text: (p) => formatScore(p.sharpTotal) },
  { id: "playability", label: "Playability", numeric: true, extra: false, filter: "range", value: (p) => known(p.playability), text: (p) => formatScore(p.playability) },
  { id: "balance", label: "Balance", numeric: true, extra: true, filter: "range", value: (p) => known(p.balance), text: (p) => formatScore(p.balance) },
  { id: "sharpWhite", label: "Sharpness W", numeric: true, extra: true, filter: "range", value: (p) => known(p.sharpWhite), text: (p) => formatScore(p.sharpWhite) },
  { id: "sharpBlack", label: "Sharpness B", numeric: true, extra: true, filter: "range", value: (p) => known(p.sharpBlack), text: (p) => formatScore(p.sharpBlack) },
  { id: "group", label: "Group", numeric: true, extra: true, filter: "range", value: (p) => p.groupId, text: (p) => String(p.groupId) },
  { id: "code", label: "Code", numeric: false, extra: true, filter: null, value: (p) => p.opCode, text: (p) => p.opCode },
  { id: "config", label: "Config", numeric: false, extra: true, filter: "list", value: (p) => p.run.config, text: (p) => p.run.config },
  { id: "run", label: "Run", numeric: false, extra: true, filter: null, value: (p) => p.run.name, text: (p) => p.run.name || "—" },
  { id: "engine", label: "Engine", numeric: false, extra: true, filter: null, value: (p) => p.run.engine ?? undefined, text: (p) => p.run.engine ?? "—" },
  { id: "analysed", label: "Analysed", numeric: false, extra: true, filter: null, value: (p) => p.run.analysed_to ?? undefined, text: (p) => formatDate(p.run.analysed_to) },
];

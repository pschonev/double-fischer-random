import { COLUMNS, type ColumnId, type ColumnSpec } from "./columns";
import { setupOf } from "./setups";
import type { Position } from "./types";
import type { ColumnFilters, ViewState } from "./utils/urlState";

export function splitRange(raw: string): [string, string] {
  const [min = "", max = ""] = raw.split(":");
  return [min, max];
}

export function joinRange(min: string, max: string): string {
  return min === "" && max === "" ? "" : `${min}:${max}`;
}

export function splitList(raw: string): string[] {
  return raw.split(",").filter((part) => part !== "");
}

/** Copy of the filters with one column set, or removed when the text is empty. */
export function withFilter(filters: ColumnFilters, id: ColumnId, raw: string): ColumnFilters {
  const next: ColumnFilters = { ...filters, [id]: raw };
  if (raw === "") delete next[id];
  return next;
}

function bound(text: string): number | null {
  if (text.trim() === "") return null;
  const value = Number(text);
  return Number.isFinite(value) ? value : null;
}

function inRange(value: number | undefined, raw: string): boolean {
  const [minText, maxText] = splitRange(raw);
  const min = bound(minText);
  const max = bound(maxText);
  if (min === null && max === null) return true;
  if (value === undefined) return false;
  return (min === null || value >= min) && (max === null || value <= max);
}

function matchesColumn(p: Position, spec: ColumnSpec, raw: string): boolean {
  const value = spec.value(p);
  if (spec.filter === "range") return inRange(value as number | undefined, raw);
  if (spec.filter === "list") return splitList(raw).includes(String(value));
  return String(value ?? "").includes(raw.trim().toLowerCase());
}

/** "518/0" (White/Black Chess960 numbers); either side may be "*" or empty. */
const PAIR = /^(\d{1,3}|\*)?\s*\/\s*(\d{1,3}|\*)?$/;

function matchesPair(p: Position, white: string | undefined, black: string | undefined): boolean {
  const side = (value: string | undefined, id: number) => value === undefined || value === "*" || Number(value) === id;
  return side(white, p.whiteId) && side(black, p.blackId);
}

function matchesSearch(p: Position, query: string): boolean {
  const text = query.trim().toLowerCase();
  if (text === "") return true;
  const pair = PAIR.exec(text);
  if (pair) return matchesPair(p, pair[1], pair[2]);
  return String(p.id).includes(text) || setupOf(p.whiteId).includes(text) || setupOf(p.blackId).includes(text);
}

export function applyFilters(rows: Position[], view: ViewState): Position[] {
  const active = COLUMNS.filter((spec) => view.filters[spec.id]);
  return rows.filter(
    (p) => matchesSearch(p, view.search) && active.every((spec) => matchesColumn(p, spec, view.filters[spec.id] ?? "")),
  );
}

export function hasFilters(view: ViewState): boolean {
  return view.search !== "" || Object.keys(view.filters).length > 0;
}

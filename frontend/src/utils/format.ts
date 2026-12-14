import type { MetricKind, MetricValue, PositionSummary } from "../api";

const DASH = "–";
const MATE_SORT_VALUE = 1_000_000;

export function rootSortValue(position: PositionSummary): number | null {
  if (position.root_mate !== null) return position.root_mate > 0 ? MATE_SORT_VALUE : -MATE_SORT_VALUE;
  return position.root_cp;
}

export function formatNumber(value: number | null | undefined, digits = 4): string {
  return value === null || value === undefined ? DASH : value.toFixed(digits);
}

export function formatEval(cp: number | null, mate: number | null): string {
  if (mate !== null) return `${mate > 0 ? "" : "-"}M${Math.abs(mate)}`;
  if (cp === null) return DASH;
  const pawns = (cp / 100).toFixed(2);
  return cp >= 0 ? `+${pawns}` : pawns;
}

export function formatMetric(kind: MetricKind, value: MetricValue | undefined): string {
  if (value === null || value === undefined) return DASH;
  if (typeof value === "boolean") return value ? "yes" : "no";
  return kind === "flag" ? String(value) : value.toFixed(4);
}

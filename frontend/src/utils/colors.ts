import type { MetricKind, MetricValue } from "../api";

type Rgb = readonly [number, number, number];

const ORANGE = "#d95f02";
const NEUTRAL = "#f0f0f0";
const BLUE = "#1b6ca8";

export const FLAG_TRUE = BLUE;
export const FLAG_FALSE = "#d9d9d9";
export const NULL_FILL = "#ffffff";
export const SCORE_GRADIENT = `linear-gradient(to right, ${ORANGE}, ${NEUTRAL}, ${BLUE})`;
export const SCALAR_GRADIENT = `linear-gradient(to right, ${NEUTRAL}, ${BLUE})`;

const LIGHT_TEXT_THRESHOLD = 140;

function parse(hex: string): Rgb {
  return [
    Number.parseInt(hex.slice(1, 3), 16),
    Number.parseInt(hex.slice(3, 5), 16),
    Number.parseInt(hex.slice(5, 7), 16),
  ];
}

const ORANGE_RGB = parse(ORANGE);
const NEUTRAL_RGB = parse(NEUTRAL);
const BLUE_RGB = parse(BLUE);

function clamp01(t: number): number {
  return Number.isFinite(t) ? Math.min(1, Math.max(0, t)) : 0;
}

function mix(a: Rgb, b: Rgb, t: number): Rgb {
  const u = clamp01(t);
  return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u];
}

function css(c: Rgb): string {
  return `rgb(${Math.round(c[0])}, ${Math.round(c[1])}, ${Math.round(c[2])})`;
}

function scoreRgb(v: number): Rgb {
  return v < 0.5 ? mix(ORANGE_RGB, NEUTRAL_RGB, v * 2) : mix(NEUTRAL_RGB, BLUE_RGB, (v - 0.5) * 2);
}

export function metricFill(kind: MetricKind, value: MetricValue | undefined, max: number): string {
  if (value === undefined || value === null) return NULL_FILL;
  if (kind === "flag") {
    if (typeof value !== "boolean") return NULL_FILL;
    return value ? FLAG_TRUE : FLAG_FALSE;
  }
  if (typeof value !== "number") return NULL_FILL;
  if (kind === "score") return css(scoreRgb(value));
  return css(mix(NEUTRAL_RGB, BLUE_RGB, max > 0 ? value / max : 0));
}

export interface CellColors {
  background: string;
  color: string;
}

export function correlationColors(value: number | null): CellColors {
  if (value === null) return { background: "var(--panel)", color: "var(--muted)" };
  const rgb = scoreRgb((value + 1) / 2);
  const luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
  return { background: css(rgb), color: luminance > LIGHT_TEXT_THRESHOLD ? "#111111" : "#ffffff" };
}
